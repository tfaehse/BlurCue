//! Resource resolution for the installed application (engine-owned so every
//! consumer — desktop, CLI, selfcheck — agrees).
//!
//! Assets (bundled detector, canonical config) resolve from the installed
//! location first — never from a development checkout — with CWD fallbacks
//! for development runs. The working directory may be anywhere; installed
//! smokes rely on that.

use std::path::{Path, PathBuf};

/// Executable directory (`.app/Contents/MacOS`, `C:\...\BlurCue`,
/// `AppDir/usr/bin`).
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(Path::to_path_buf)
}

/// Resource root candidates in priority order:
/// 1. macOS bundle: `<exe>/../Resources`
/// 2. Linux/Windows layout: `<exe>/../share/blurcue` (AppImage/desktop)
/// 3. Windows install dir: `<exe>/resources`
/// 4. Development checkout: CWD, then each parent up to the repo root
///    (test binaries and nested cargo invocations run from crate dirs)
pub fn resource_roots() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(dir) = exe_dir() {
        if let Some(parent) = dir.parent() {
            out.push(parent.join("Resources")); // macOS .app
            out.push(parent.join("share/blurcue")); // Linux AppDir layout
            out.push(parent.join("resources")); // Windows installer layout
        }
        out.push(dir.join("resources"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        out.push(cwd.clone());
        // Walk up while a plausible repo root exists (marker: .git or Cargo.toml).
        let mut cur = cwd;
        for _ in 0..6 {
            if !cur.pop() {
                break;
            }
            if cur.join(".git").exists() || cur.join("Cargo.toml").exists() {
                out.push(cur.clone());
            }
        }
    }
    out
}

/// Find `relative` under any resource root; first hit wins.
pub fn find_resource(relative: &str) -> Option<PathBuf> {
    resource_roots()
        .into_iter()
        .map(|root| root.join(relative))
        .find(|p| p.is_file())
}

/// Detector (model, manifest) pair resolution. ONE decision for both files
/// so the pair can never mix sources:
/// 1. the USER-INSTALLED detector (download or verified import), preferring
///    Large 704 -> Medium 576 -> Nano 384 (`DetectorVariantChoice::Auto`),
/// 2. development/resource-root layout: `<resource root>/models/detection/…`.
pub fn resolve_detector() -> Option<(PathBuf, PathBuf)> {
    resolve_detector_for_choice(crate::settings::DetectorVariantChoice::Auto)
}

/// Resolve the detector (model, manifest) pair for an explicit or `Auto`
/// detector variant choice.
pub fn resolve_detector_for_choice(
    choice: crate::settings::DetectorVariantChoice,
) -> Option<(PathBuf, PathBuf)> {
    use crate::settings::DetectorVariantChoice;
    match choice {
        DetectorVariantChoice::Auto => {
            if let Some(pair) = installed_detector() {
                return Some(pair);
            }
            for subdir in [
                "models/detection",
                "models/detection-medium",
                "models/detection-nano",
            ] {
                if let Some(pair) = resource_detector_in_subdir(subdir) {
                    return Some(pair);
                }
            }
            None
        }
        DetectorVariantChoice::Large => installed_detector_in_subdir("models/detection")
            .or_else(|| resource_detector_in_subdir("models/detection")),
        DetectorVariantChoice::Medium => installed_detector_in_subdir("models/detection-medium")
            .or_else(|| {
                installed_detector_in_subdir("models/detection")
                    .filter(|(_, m)| detector_manifest_size(m) == Some(576))
            })
            .or_else(|| resource_detector_in_subdir("models/detection-medium")),
        DetectorVariantChoice::Nano => installed_detector_in_subdir("models/detection-nano")
            .or_else(|| {
                installed_detector_in_subdir("models/detection")
                    .filter(|(_, m)| detector_manifest_size(m) == Some(384))
            })
            .or_else(|| resource_detector_in_subdir("models/detection-nano"))
            .or_else(|| {
                resource_detector_in_subdir("models/detection")
                    .filter(|(_, m)| detector_manifest_size(m) == Some(384))
            }),
    }
}

fn detector_manifest_size(manifest_path: &Path) -> Option<i64> {
    let m = blurcue_inference::DetectorManifest::load(manifest_path).ok()?;
    m.io.input_shape.get(2).copied()
}

fn resource_detector_in_subdir(subdir: &str) -> Option<(PathBuf, PathBuf)> {
    let rel = format!("{subdir}/manifest.toml");
    let manifest = find_resource(&rel)?;
    let m = blurcue_inference::DetectorManifest::load(&manifest).ok()?;
    let model = manifest.parent()?.join(&m.model.file);
    if model.is_file() {
        return Some((model, manifest));
    }
    None
}

/// Detector model path (the pair's model half).
pub fn bundled_detector_model() -> Option<PathBuf> {
    resolve_detector().map(|(model, _)| model)
}

/// Detector manifest path (the pair's manifest half).
pub fn bundled_detector_manifest() -> Option<PathBuf> {
    resolve_detector().map(|(_, manifest)| manifest)
}

/// OS user directories for disposable caches and installed model packs.
pub fn user_data_dir() -> PathBuf {
    {
        let overridden = USER_DATA_DIR_OVERRIDE
            .lock()
            .expect("user dir lock")
            .clone();
        if let Some(dir) = overridden {
            return dir;
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs_home().join("Library/Application Support/BlurCue")
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| dirs_home().join("AppData/Roaming/BlurCue"))
            .join("BlurCue")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::env::var("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| dirs_home().join(".local/share"))
            .join("blurcue")
    }
}

/// Redirect every per-user location (pack installs, staging, detector) to
/// `dir`. TEST HARNESS ONLY (`#[doc(hidden)]`): the installed app always
/// uses the OS user directory; suites use this to run hermetically.
#[doc(hidden)]
pub fn set_user_data_dir_for_tests(dir: PathBuf) {
    *USER_DATA_DIR_OVERRIDE.lock().expect("user dir lock") = Some(dir);
}

#[doc(hidden)]
static USER_DATA_DIR_OVERRIDE: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

fn dirs_home() -> PathBuf {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Optional model pack kinds and their install locations. Weights live in
/// the OS user directory; the app never writes inside a verified pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackKind {
    /// UETrack-S visual tracker (recovery + user-directed propagation).
    /// Low-resource comparison option; existing installs stay valid.
    Tracking,
    /// UETrack-B visual tracker — the preferred/default variant (same
    /// recipe, larger backbone). Installed separately from Small so a
    /// cached Small install keeps working.
    TrackingBase,
    /// EfficientViT-SAM-L0 masks (encoder + decoder as one pair).
    Segmentation,
}

impl PackKind {
    pub fn dir_name(self) -> &'static str {
        match self {
            PackKind::Tracking => "tracking-pack",
            PackKind::TrackingBase => "tracking-pack-base",
            PackKind::Segmentation => "segmentation-pack",
        }
    }

    /// The qualified pack revision this build was validated against.
    pub fn qualified_revision(self) -> &'static str {
        match self {
            PackKind::Tracking => "uetrack-s-rgb-onnx-v1",
            PackKind::TrackingBase => "uetrack-b-rgb-onnx-v1",
            PackKind::Segmentation => "efficientvit-sam-l0-onnx-v1",
        }
    }

    /// The visual-tracker variant this pack kind provides.
    pub fn tracker_variant(self) -> Option<blurcue_inference::tracking::TrackerVariant> {
        match self {
            PackKind::Tracking => Some(blurcue_inference::tracking::TrackerVariant::Small),
            PackKind::TrackingBase => Some(blurcue_inference::tracking::TrackerVariant::Base),
            PackKind::Segmentation => None,
        }
    }
}

/// The preferred tracking pack resolution: UETrack-B when a verified pack
/// is installed, otherwise UETrack-S (explicit low-resource fallback — the
/// caller surfaces which variant actually runs). Returns the pack kind and
/// its install directory.
pub fn preferred_tracking_pack() -> Option<(PackKind, PathBuf)> {
    [PackKind::TrackingBase, PackKind::Tracking]
        .into_iter()
        .find_map(|kind| {
            let path = model_pack_dir(kind);
            path.join("pack.toml").is_file().then_some((kind, path))
        })
}

/// Whether a tracking pack of ANY variant is installed.
pub fn tracking_pack_installed() -> bool {
    preferred_tracking_pack().is_some()
}

/// Resolve a tracker variant choice against the installed packs. `Auto`
/// prefers Base and falls back to an installed Small; an explicit choice
/// with its pack missing returns None (the caller surfaces one explicit
/// download/import request for the missing pack).
pub fn resolve_tracker_variant(
    choice: crate::settings::TrackerVariantChoice,
) -> Option<blurcue_inference::tracking::TrackerVariant> {
    use crate::settings::TrackerVariantChoice;
    match choice {
        TrackerVariantChoice::Auto => {
            preferred_tracking_pack().and_then(|(kind, _)| kind.tracker_variant())
        }
        TrackerVariantChoice::Base => installed_model_pack(PackKind::TrackingBase)
            .and_then(|_| PackKind::TrackingBase.tracker_variant()),
        TrackerVariantChoice::Small => installed_model_pack(PackKind::Tracking)
            .and_then(|_| PackKind::Tracking.tracker_variant()),
    }
}

/// The pack kind that provides a tracker variant.
pub fn pack_kind_for_variant(variant: blurcue_inference::tracking::TrackerVariant) -> PackKind {
    match variant {
        blurcue_inference::tracking::TrackerVariant::Base => PackKind::TrackingBase,
        blurcue_inference::tracking::TrackerVariant::Small => PackKind::Tracking,
    }
}

/// Install location of an optional model pack (`pack.toml` + artifacts).
pub fn model_pack_dir(kind: PackKind) -> PathBuf {
    user_data_dir().join(kind.dir_name())
}

/// Pack dir when a pack.toml is actually present there.
pub fn installed_model_pack(kind: PackKind) -> Option<PathBuf> {
    let dir = model_pack_dir(kind);
    if dir.join("pack.toml").is_file() {
        Some(dir)
    } else {
        None
    }
}

/// Activate a VERIFIED pack by installing it into its managed location.
pub fn activate_model_pack(src: &Path, kind: PackKind) -> Result<PathBuf, String> {
    activate_model_pack_common(src, model_pack_dir(kind), kind.dir_name())
}

/// Shared verify→stage→re-verify→atomic-publish activation. Returns the
/// installed path. Verification happens here, not in the caller's trust.
pub fn activate_model_pack_common(src: &Path, dst: PathBuf, name: &str) -> Result<PathBuf, String> {
    // Verify the source before copying anything.
    let _manifest = blurcue_inference::model_pack::verify_pack(src).map_err(|e| e.to_string())?;
    let (src_digest, _) =
        blurcue_inference::model_pack::dir_digest(src).map_err(|e| e.to_string())?;

    let parent = dst
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(|e| format!("create {}: {e}", parent.display()))?;

    let staging = parent.join(format!(
        "{}.staging-{}-{}",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&staging);
    copy_dir_recursive(src, &staging).map_err(|e| format!("stage pack: {e}"))?;

    // The staged copy must be byte-identical before publication.
    let (staged_digest, _) = blurcue_inference::model_pack::dir_digest(&staging)
        .map_err(|e| format!("digest staged pack: {e}"))?;
    if staged_digest != src_digest {
        let _ = std::fs::remove_dir_all(&staging);
        return Err("staged pack digest differs from source; aborting activation".into());
    }

    publish_staged_dir(&staging, dst, name)
}

/// Publish an ALREADY-VERIFIED staged directory to its final location
/// atomically: rotate any existing installation aside, rename the staging
/// dir in, restore the old installation if the rename fails. The staging
/// directory is consumed (renamed away) on success. Used by pack import
/// (after `verify_pack` + digest re-check) and by downloads (after the
/// streamed bytes were digest-verified at receipt).
pub fn publish_staged_dir(staging: &Path, dst: PathBuf, name: &str) -> Result<PathBuf, String> {
    let parent = dst
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(|e| format!("create {}: {e}", parent.display()))?;

    // Rotate any existing installation aside, then publish.
    if dst.exists() {
        let old = parent.join(format!("{}.old-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&old);
        std::fs::rename(&dst, &old).map_err(|e| format!("rotate old pack: {e}"))?;
        if let Err(e) = std::fs::rename(staging, &dst) {
            // Restore the old installation rather than leaving nothing.
            let _ = std::fs::rename(&old, &dst);
            return Err(format!("publish pack: {e}"));
        }
        let _ = std::fs::remove_dir_all(&old);
    } else {
        std::fs::rename(staging, &dst).map_err(|e| format!("publish pack: {e}"))?;
    }
    Ok(dst)
}

/// Verify a detector-style directory (manifest.toml + graph file): the
/// manifest must parse and validate against the pinned contract, the model
/// file must match the manifest digest exactly, and the directory must not
/// carry undeclared files beyond the optional LICENSE/NOTICE metadata.
pub fn verify_detector_dir(
    dir: &Path,
) -> Result<(blurcue_inference::DetectorManifest, String), String> {
    let manifest_path = dir.join("manifest.toml");
    if !manifest_path.is_file() {
        return Err(format!(
            "detector manifest {} is missing",
            manifest_path.display()
        ));
    }
    let manifest = blurcue_inference::DetectorManifest::load(&manifest_path)
        .map_err(|e| format!("detector manifest: {e}"))?;
    let model_path = dir.join(&manifest.model.file);
    if !model_path.is_file() {
        return Err(format!(
            "interrupted detector install: model file {} is missing",
            model_path.display()
        ));
    }
    blurcue_inference::model_pack::verify_file(&model_path, &manifest.model.sha256)
        .map_err(|e| format!("detector model digest: {e}"))?;

    // Directory hygiene: everything present must be one of manifest, model
    // or the pack's own license/notices (same rule the pack verifier uses —
    // no stowaways).
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("read {}: {e}", dir.display()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == "manifest.toml" || name == manifest.model.file {
            continue;
        }
        if name == "LICENSE" || name == "NOTICE.txt" {
            continue;
        }
        return Err(format!(
            "undeclared file {name:?} in detector directory {}",
            dir.display()
        ));
    }
    let sha = blurcue_inference::model_pack::file_sha256(&manifest_path)
        .map_err(|e| format!("digest manifest: {e}"))?;
    Ok((manifest, sha))
}

/// Install a verified detector directory into the per-user model root
/// (`models/detection`).
pub fn install_detector_dir(src: &Path) -> Result<PathBuf, String> {
    install_detector_dir_at(src, "models/detection")
}

/// Install a verified detector directory into `install_subdir` under the
/// per-user model root (e.g. `models/detection`, `models/detection-medium`,
/// `models/detection-nano`).
pub fn install_detector_dir_at(src: &Path, install_subdir: &str) -> Result<PathBuf, String> {
    verify_detector_dir(src)?;
    let dst = user_data_dir().join(install_subdir);
    let tag = install_subdir.replace('/', "-");
    // Stage-copy + digest re-check, exactly like packs, then publish.
    let (src_digest, _) = blurcue_inference::model_pack::dir_digest(src)
        .map_err(|e| format!("digest detector dir: {e}"))?;
    let parent = dst
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    let staging = parent.join(format!(
        "{tag}.staging-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&staging);
    copy_dir_recursive(src, &staging).map_err(|e| format!("stage detector: {e}"))?;
    let (staged_digest, _) = blurcue_inference::model_pack::dir_digest(&staging)
        .map_err(|e| format!("digest staged detector: {e}"))?;
    if staged_digest != src_digest {
        let _ = std::fs::remove_dir_all(&staging);
        return Err("staged detector digest differs from source; aborting activation".into());
    }
    publish_staged_dir(&staging, dst, &tag)
}

/// The per-user installed detector directory (`models/detection` under the
/// OS user directory). The installed app has NO bundled detector; this is
/// where downloads and offline imports activate.
pub fn installed_detector_dir() -> PathBuf {
    user_data_dir().join("models/detection")
}

/// The user-installed detector (model + manifest) inside `install_subdir`,
/// when present.
pub fn installed_detector_in_subdir(install_subdir: &str) -> Option<(PathBuf, PathBuf)> {
    let dir = user_data_dir().join(install_subdir);
    let manifest = dir.join("manifest.toml");
    if manifest.is_file() {
        if let Ok(m) = blurcue_inference::DetectorManifest::load(&manifest) {
            let model = dir.join(&m.model.file);
            if model.is_file() {
                return Some((model, manifest));
            }
        }
    }
    None
}

/// The preferred user-installed detector (model + manifest), when present:
/// checks Large (`models/detection`), then Medium (`models/detection-medium`),
/// then Nano (`models/detection-nano`).
pub fn installed_detector() -> Option<(PathBuf, PathBuf)> {
    [
        "models/detection",
        "models/detection-medium",
        "models/detection-nano",
    ]
    .into_iter()
    .find_map(installed_detector_in_subdir)
}

/// Content fingerprint of an arbitrary file (media probe), for the relink
/// dialog. Engine-side facade: the desktop never names blurcue-media.
/// True when the video at `path` is HDR (PQ / HLG) and therefore tone
/// mapped to SDR on decode. A missing or unreadable file is not HDR.
pub fn source_is_hdr(path: &Path) -> bool {
    blurcue_media::SourceReader::open(path)
        .ok()
        .and_then(|r| r.probe().video.as_ref().map(|v| v.is_hdr()))
        .unwrap_or(false)
}

pub fn probe_file_fingerprint(path: &Path) -> Result<String, String> {
    blurcue_media::probe::fingerprint(path)
        .map(|fp| fp.content)
        .map_err(|e| e.to_string())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let d = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &d)?;
        } else {
            std::fs::copy(&p, &d)?;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_never_empty() {
        assert!(!resource_roots().is_empty());
    }

    #[test]
    fn user_data_dir_nonempty() {
        assert!(!user_data_dir().as_os_str().is_empty());
    }
}

/// Temp files a job leaves behind when the process dies mid-job (crash,
/// force quit, power loss): analysis staging projects
/// (`<project>.blurcue-staging-<pid>-<thread>`), staged export outputs
/// (`<video>.tmp-<pid>`) and direct-export scratch projects
/// (`.<stem>.auto-<pid>.blurcue`), each with SQLite `-wal`/`-shm`
/// sidecars. Only files from OTHER processes that have not been touched for
/// `min_age` are removed, so a second running instance is never disturbed.
pub fn sweep_stale_job_files(dir: &Path, min_age: std::time::Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let own_pid = std::process::id();
    let mut removed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(pid) = stale_job_file_pid(&name) else {
            continue;
        };
        if pid == own_pid {
            continue;
        }
        let old_enough = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age >= min_age);
        if old_enough && std::fs::remove_file(entry.path()).is_ok() {
            log::info!("removed stale job file {}", entry.path().display());
            removed += 1;
        }
    }
    removed
}

/// The owning pid when `name` is one of BlurCue's job temp files.
fn stale_job_file_pid(name: &str) -> Option<u32> {
    let base = name
        .strip_suffix("-wal")
        .or_else(|| name.strip_suffix("-shm"))
        .unwrap_or(name);
    let digits = |s: &str| -> Option<u32> {
        let d: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
        if d.is_empty() { None } else { d.parse().ok() }
    };
    if let Some((_, rest)) = base.split_once(".blurcue-staging-") {
        return digits(rest);
    }
    if let Some((stem, pid)) = base.rsplit_once(".tmp-") {
        let video = [".mp4", ".mov", ".m4v", ".mkv"]
            .iter()
            .any(|ext| stem.to_ascii_lowercase().ends_with(ext));
        if video && !pid.is_empty() && pid.chars().all(|c| c.is_ascii_digit()) {
            return pid.parse().ok();
        }
        return None;
    }
    if base.starts_with('.')
        && let Some(rest) = base.strip_suffix(".blurcue")
        && let Some((_, pid)) = rest.rsplit_once(".auto-")
        && !pid.is_empty()
        && pid.chars().all(|c| c.is_ascii_digit())
    {
        return pid.parse().ok();
    }
    None
}

#[cfg(test)]
mod sweep_tests {
    use super::*;

    #[test]
    fn recognizes_only_job_temp_files() {
        assert_eq!(
            stale_job_file_pid("trip.blurcue-staging-4242-ThreadId(7)"),
            Some(4242)
        );
        assert_eq!(
            stale_job_file_pid("trip.blurcue-staging-4242-ThreadId(7)-wal"),
            Some(4242)
        );
        assert_eq!(stale_job_file_pid("out.mp4.tmp-99"), Some(99));
        assert_eq!(stale_job_file_pid(".out.auto-123.blurcue-shm"), Some(123));
        for keep in [
            "trip.blurcue",
            "notes.txt.tmp-12",
            "out.mp4",
            "out.mp4.tmp-abc",
            "x.auto-12.blurcue",
        ] {
            assert_eq!(stale_job_file_pid(keep), None, "{keep}");
        }
    }

    #[test]
    fn sweep_spares_own_and_fresh_files() {
        let dir = std::env::temp_dir().join(format!("blurcue-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let other = dir.join("a.mp4.tmp-1");
        let own = dir.join(format!("a.mp4.tmp-{}", std::process::id()));
        let user = dir.join("a.mp4");
        for p in [&other, &own, &user] {
            std::fs::write(p, b"x").unwrap();
        }
        // Fresh files survive a sweep with a minimum age.
        assert_eq!(
            sweep_stale_job_files(&dir, std::time::Duration::from_secs(3600)),
            0
        );
        assert_eq!(sweep_stale_job_files(&dir, std::time::Duration::ZERO), 1);
        assert!(!other.exists());
        assert!(own.exists() && user.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
