//! Resource resolution for the installed application (engine-owned so every
//! consumer — desktop, CLI, selfcheck — agrees).
//!
//! Assets (bundled detector, canonical config) resolve from the installed
//! location first — never from a development checkout — with CWD fallbacks
//! for development runs. The working directory may be anywhere; installed
//! smokes rely on that.
//!
//! Per-user state (installed model packs, staging, settings) lives under a
//! [`UserDirs`] root. Production entry points use [`UserDirs::from_os`]
//! (macOS `~/Library/Application Support/BlurCue`, Windows
//! `%APPDATA%\BlurCue`, elsewhere `$XDG_DATA_HOME/blurcue`); tests pass an
//! explicit temp root instead of redirecting process-global state. The free
//! functions below are thin wrappers over `UserDirs::from_os()`.

use std::path::{Path, PathBuf};

use blurcue_inference::InferenceError;

/// Failure resolving, verifying, installing or probing a local resource.
/// The `Display` text is user-facing (import dialogs, capability reasons).
#[derive(Debug, thiserror::Error)]
pub enum ResourceError {
    /// Model-pack / digest verification failed in the inference layer.
    #[error("{0}")]
    Verify(#[from] InferenceError),
    /// Inference-layer failure during one named step.
    #[error("{context}: {source}")]
    Inference {
        context: &'static str,
        #[source]
        source: InferenceError,
    },
    /// Filesystem failure during one named step.
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    /// The staged copy is not byte-identical to its verified source.
    #[error("staged {what} digest differs from source; aborting activation")]
    StagedDigestMismatch { what: &'static str },
    #[error("detector manifest {} is missing", .0.display())]
    DetectorManifestMissing(PathBuf),
    #[error("interrupted detector install: model file {} is missing", .0.display())]
    DetectorModelMissing(PathBuf),
    #[error("undeclared file {name:?} in detector directory {}", dir.display())]
    UndeclaredDetectorFile { name: String, dir: PathBuf },
    /// Media probe failure (fingerprint for the relink dialog).
    #[error("{0}")]
    Probe(#[from] blurcue_media::MediaError),
}

impl From<ResourceError> for crate::EngineError {
    fn from(err: ResourceError) -> Self {
        match err {
            ResourceError::Probe(e) => crate::EngineError::Media(e),
            other => crate::EngineError::Resource(other),
        }
    }
}

/// `map_err` adapter attaching a step description to an I/O error.
fn io_err(context: impl Into<String>) -> impl FnOnce(std::io::Error) -> ResourceError {
    let context = context.into();
    move |source| ResourceError::Io { context, source }
}

/// `map_err` adapter attaching a step description to an inference error.
fn inference_err(context: &'static str) -> impl FnOnce(InferenceError) -> ResourceError {
    move |source| ResourceError::Inference { context, source }
}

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

/// Detector install subdirectories under the per-user root, in `Auto`
/// preference order (Large 704 -> Medium 576 -> Nano 384).
const DETECTOR_SUBDIRS: [&str; 3] = [
    "models/detection",
    "models/detection-medium",
    "models/detection-nano",
];

/// The per-user directory root and everything resolved beneath it:
/// installed model packs, the installed detector, delivery staging and the
/// settings file. Cheap to clone; holds no open handles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserDirs {
    root: PathBuf,
}

impl UserDirs {
    /// The OS per-user data directory the installed app uses.
    pub fn from_os() -> Self {
        Self {
            root: os_user_data_dir(),
        }
    }

    /// An explicit root (tests, portable runs).
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// User settings file (`settings.toml`, shared with the CLI).
    pub fn settings_file(&self) -> PathBuf {
        crate::settings::user_settings_path(&self.root)
    }

    /// Private staging root for in-flight downloads.
    pub fn delivery_staging_dir(&self) -> PathBuf {
        self.root.join("staging/delivery")
    }

    /// Install location of an optional model pack (`pack.toml` + artifacts).
    pub fn model_pack_dir(&self, kind: PackKind) -> PathBuf {
        self.root.join(kind.dir_name())
    }

    /// Pack dir when a pack.toml is actually present there.
    pub fn installed_model_pack(&self, kind: PackKind) -> Option<PathBuf> {
        let dir = self.model_pack_dir(kind);
        dir.join("pack.toml").is_file().then_some(dir)
    }

    /// The preferred tracking pack: UETrack-B when installed, otherwise
    /// UETrack-S (explicit low-resource fallback — the caller surfaces
    /// which variant actually runs).
    pub fn preferred_tracking_pack(&self) -> Option<(PackKind, PathBuf)> {
        [PackKind::TrackingBase, PackKind::Tracking]
            .into_iter()
            .find_map(|kind| self.installed_model_pack(kind).map(|dir| (kind, dir)))
    }

    /// Resolve a tracker variant choice against the installed packs. `Auto`
    /// prefers Base and falls back to an installed Small; an explicit choice
    /// with its pack missing returns None.
    pub fn resolve_tracker_variant(
        &self,
        choice: crate::settings::TrackerVariantChoice,
    ) -> Option<blurcue_inference::tracking::TrackerVariant> {
        use crate::settings::TrackerVariantChoice;
        match choice {
            TrackerVariantChoice::Auto => self
                .preferred_tracking_pack()
                .and_then(|(kind, _)| kind.tracker_variant()),
            TrackerVariantChoice::Base => self
                .installed_model_pack(PackKind::TrackingBase)
                .and_then(|_| PackKind::TrackingBase.tracker_variant()),
            TrackerVariantChoice::Small => self
                .installed_model_pack(PackKind::Tracking)
                .and_then(|_| PackKind::Tracking.tracker_variant()),
        }
    }

    /// The per-user installed (Large) detector directory.
    pub fn installed_detector_dir(&self) -> PathBuf {
        self.root.join(DETECTOR_SUBDIRS[0])
    }

    /// The user-installed detector (model + manifest) inside
    /// `install_subdir`, when present.
    pub fn installed_detector_in_subdir(&self, install_subdir: &str) -> Option<(PathBuf, PathBuf)> {
        let dir = self.root.join(install_subdir);
        let manifest = dir.join("manifest.toml");
        if !manifest.is_file() {
            return None;
        }
        let m = blurcue_inference::DetectorManifest::load(&manifest).ok()?;
        let model = dir.join(&m.model.file);
        model.is_file().then_some((model, manifest))
    }

    /// The preferred user-installed detector: Large, then Medium, then Nano.
    pub fn installed_detector(&self) -> Option<(PathBuf, PathBuf)> {
        DETECTOR_SUBDIRS
            .into_iter()
            .find_map(|subdir| self.installed_detector_in_subdir(subdir))
    }

    /// Detector (model, manifest) pair for `Auto`.
    pub fn resolve_detector(&self) -> Option<(PathBuf, PathBuf)> {
        self.resolve_detector_for_choice(crate::settings::DetectorVariantChoice::Auto)
    }

    /// Detector (model, manifest) pair resolution. ONE decision for both
    /// files so the pair can never mix sources:
    /// 1. the USER-INSTALLED detector (download or verified import),
    ///    preferring Large 704 -> Medium 576 -> Nano 384 for `Auto`,
    /// 2. development/resource-root layout: `<resource root>/models/detection/…`.
    pub fn resolve_detector_for_choice(
        &self,
        choice: crate::settings::DetectorVariantChoice,
    ) -> Option<(PathBuf, PathBuf)> {
        use crate::settings::DetectorVariantChoice;
        let installed = |subdir| self.installed_detector_in_subdir(subdir);
        match choice {
            DetectorVariantChoice::Auto => self.installed_detector().or_else(|| {
                DETECTOR_SUBDIRS
                    .into_iter()
                    .find_map(resource_detector_in_subdir)
            }),
            DetectorVariantChoice::Large => installed("models/detection")
                .or_else(|| resource_detector_in_subdir("models/detection")),
            DetectorVariantChoice::Medium => installed("models/detection-medium")
                .or_else(|| {
                    installed("models/detection")
                        .filter(|(_, m)| detector_manifest_size(m) == Some(576))
                })
                .or_else(|| resource_detector_in_subdir("models/detection-medium")),
            DetectorVariantChoice::Nano => installed("models/detection-nano")
                .or_else(|| {
                    installed("models/detection")
                        .filter(|(_, m)| detector_manifest_size(m) == Some(384))
                })
                .or_else(|| resource_detector_in_subdir("models/detection-nano"))
                .or_else(|| {
                    resource_detector_in_subdir("models/detection")
                        .filter(|(_, m)| detector_manifest_size(m) == Some(384))
                }),
        }
    }

    /// Activate a VERIFIED pack by installing it into its managed location.
    pub fn activate_model_pack(
        &self,
        src: &Path,
        kind: PackKind,
    ) -> Result<PathBuf, ResourceError> {
        activate_model_pack_common(src, self.model_pack_dir(kind), kind.dir_name())
    }

    /// Install a verified detector directory into `install_subdir` under
    /// this root (e.g. `models/detection`, `models/detection-medium`,
    /// `models/detection-nano`).
    pub fn install_detector_dir_at(
        &self,
        src: &Path,
        install_subdir: &str,
    ) -> Result<PathBuf, ResourceError> {
        verify_detector_dir(src)?;
        let dst = self.root.join(install_subdir);
        let tag = install_subdir.replace('/', "-");
        // Stage-copy + digest re-check, exactly like packs, then publish.
        let (src_digest, _) = blurcue_inference::model_pack::dir_digest(src)
            .map_err(inference_err("digest detector dir"))?;
        let staging = staging_dir_beside(&dst, &tag)?;
        copy_dir_recursive(src, &staging).map_err(io_err("stage detector"))?;
        let (staged_digest, _) = blurcue_inference::model_pack::dir_digest(&staging)
            .map_err(inference_err("digest staged detector"))?;
        if staged_digest != src_digest {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(ResourceError::StagedDigestMismatch { what: "detector" });
        }
        publish_staged_dir(&staging, dst, &tag)
    }

    /// Install a verified detector directory into the per-user model root
    /// (`models/detection`).
    pub fn install_detector_dir(&self, src: &Path) -> Result<PathBuf, ResourceError> {
        self.install_detector_dir_at(src, DETECTOR_SUBDIRS[0])
    }
}

/// The OS per-user data directory (no overrides).
fn os_user_data_dir() -> PathBuf {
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

fn dirs_home() -> PathBuf {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// OS user directory for disposable caches, settings and installed model
/// packs (`UserDirs::from_os().root()`).
pub fn user_data_dir() -> PathBuf {
    os_user_data_dir()
}

/// Detector pair from the OS user directory or the resource roots
/// (see [`UserDirs::resolve_detector_for_choice`]).
pub fn resolve_detector() -> Option<(PathBuf, PathBuf)> {
    UserDirs::from_os().resolve_detector()
}

/// See [`UserDirs::resolve_detector_for_choice`] (OS user directory).
pub fn resolve_detector_for_choice(
    choice: crate::settings::DetectorVariantChoice,
) -> Option<(PathBuf, PathBuf)> {
    UserDirs::from_os().resolve_detector_for_choice(choice)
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
            PackKind::Segmentation => blurcue_inference::segmentation::SEGMENTATION_PACK_REVISION,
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

/// See [`UserDirs::preferred_tracking_pack`] (OS user directory).
pub fn preferred_tracking_pack() -> Option<(PackKind, PathBuf)> {
    UserDirs::from_os().preferred_tracking_pack()
}

/// Whether a tracking pack of ANY variant is installed.
pub fn tracking_pack_installed() -> bool {
    preferred_tracking_pack().is_some()
}

/// See [`UserDirs::resolve_tracker_variant`] (OS user directory).
pub fn resolve_tracker_variant(
    choice: crate::settings::TrackerVariantChoice,
) -> Option<blurcue_inference::tracking::TrackerVariant> {
    UserDirs::from_os().resolve_tracker_variant(choice)
}

/// The pack kind that provides a tracker variant.
pub fn pack_kind_for_variant(variant: blurcue_inference::tracking::TrackerVariant) -> PackKind {
    match variant {
        blurcue_inference::tracking::TrackerVariant::Base => PackKind::TrackingBase,
        blurcue_inference::tracking::TrackerVariant::Small => PackKind::Tracking,
    }
}

/// See [`UserDirs::model_pack_dir`] (OS user directory).
pub fn model_pack_dir(kind: PackKind) -> PathBuf {
    UserDirs::from_os().model_pack_dir(kind)
}

/// See [`UserDirs::installed_model_pack`] (OS user directory).
pub fn installed_model_pack(kind: PackKind) -> Option<PathBuf> {
    UserDirs::from_os().installed_model_pack(kind)
}

/// Fresh, empty staging directory beside `dst` (same filesystem, so the
/// final publish is an atomic rename).
fn staging_dir_beside(dst: &Path, tag: &str) -> Result<PathBuf, ResourceError> {
    let parent = dst
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(io_err(format!("create {}", parent.display())))?;
    let staging = parent.join(format!(
        "{tag}.staging-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&staging);
    Ok(staging)
}

/// Shared verify→stage→re-verify→atomic-publish activation. Returns the
/// installed path. Verification happens here, not in the caller's trust.
pub fn activate_model_pack_common(
    src: &Path,
    dst: PathBuf,
    name: &str,
) -> Result<PathBuf, ResourceError> {
    // Verify the source before copying anything.
    let _manifest = blurcue_inference::model_pack::verify_pack(src)?;
    let (src_digest, _) = blurcue_inference::model_pack::dir_digest(src)?;

    let staging = staging_dir_beside(&dst, name)?;
    copy_dir_recursive(src, &staging).map_err(io_err("stage pack"))?;

    // The staged copy must be byte-identical before publication.
    let (staged_digest, _) = blurcue_inference::model_pack::dir_digest(&staging)
        .map_err(inference_err("digest staged pack"))?;
    if staged_digest != src_digest {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(ResourceError::StagedDigestMismatch { what: "pack" });
    }

    publish_staged_dir(&staging, dst, name)
}

/// Publish an ALREADY-VERIFIED staged directory to its final location
/// atomically: rotate any existing installation aside, rename the staging
/// dir in, restore the old installation if the rename fails. The staging
/// directory is consumed (renamed away) on success. Used by pack import
/// (after `verify_pack` + digest re-check) and by downloads (after the
/// streamed bytes were digest-verified at receipt).
pub fn publish_staged_dir(
    staging: &Path,
    dst: PathBuf,
    name: &str,
) -> Result<PathBuf, ResourceError> {
    let parent = dst
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(io_err(format!("create {}", parent.display())))?;

    // Rotate any existing installation aside, then publish.
    if dst.exists() {
        let old = parent.join(format!("{}.old-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&old);
        std::fs::rename(&dst, &old).map_err(io_err("rotate old pack"))?;
        if let Err(e) = std::fs::rename(staging, &dst) {
            // Restore the old installation rather than leaving nothing.
            let _ = std::fs::rename(&old, &dst);
            return Err(io_err("publish pack")(e));
        }
        let _ = std::fs::remove_dir_all(&old);
    } else {
        std::fs::rename(staging, &dst).map_err(io_err("publish pack"))?;
    }
    Ok(dst)
}

/// Verify a detector-style directory (manifest.toml + graph file): the
/// manifest must parse and validate against the pinned contract, the model
/// file must match the manifest digest exactly, and the directory must not
/// carry undeclared files beyond the optional LICENSE/NOTICE metadata.
pub fn verify_detector_dir(
    dir: &Path,
) -> Result<(blurcue_inference::DetectorManifest, String), ResourceError> {
    let manifest_path = dir.join("manifest.toml");
    if !manifest_path.is_file() {
        return Err(ResourceError::DetectorManifestMissing(manifest_path));
    }
    let manifest = blurcue_inference::DetectorManifest::load(&manifest_path)
        .map_err(inference_err("detector manifest"))?;
    let model_path = dir.join(&manifest.model.file);
    if !model_path.is_file() {
        return Err(ResourceError::DetectorModelMissing(model_path));
    }
    blurcue_inference::model_pack::verify_file(&model_path, &manifest.model.sha256)
        .map_err(inference_err("detector model digest"))?;

    // Directory hygiene: everything present must be one of manifest, model
    // or the pack's own license/notices (same rule the pack verifier uses —
    // no stowaways).
    let read_ctx = || format!("read {}", dir.display());
    for entry in std::fs::read_dir(dir).map_err(io_err(read_ctx()))? {
        let entry = entry.map_err(io_err(read_ctx()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == "manifest.toml" || name == manifest.model.file {
            continue;
        }
        if name == "LICENSE" || name == "NOTICE.txt" {
            continue;
        }
        return Err(ResourceError::UndeclaredDetectorFile {
            name: name.into_owned(),
            dir: dir.to_path_buf(),
        });
    }
    let sha = blurcue_inference::model_pack::file_sha256(&manifest_path)
        .map_err(inference_err("digest manifest"))?;
    Ok((manifest, sha))
}

/// See [`UserDirs::installed_detector_dir`] (OS user directory). The
/// installed app has NO bundled detector; this is where downloads and
/// offline imports activate.
pub fn installed_detector_dir() -> PathBuf {
    UserDirs::from_os().installed_detector_dir()
}

/// See [`UserDirs::installed_detector`] (OS user directory).
pub fn installed_detector() -> Option<(PathBuf, PathBuf)> {
    UserDirs::from_os().installed_detector()
}

/// True when the video at `path` is HDR (PQ / HLG) and therefore tone
/// mapped to SDR on decode. A missing or unreadable file is not HDR.
pub fn source_is_hdr(path: &Path) -> bool {
    blurcue_media::SourceReader::open(path)
        .ok()
        .and_then(|r| r.probe().video.as_ref().map(|v| v.is_hdr()))
        .unwrap_or(false)
}

/// Content fingerprint of an arbitrary file (media probe), for the relink
/// dialog. Engine-side facade: the desktop never names blurcue-media.
pub fn probe_file_fingerprint(path: &Path) -> Result<String, ResourceError> {
    Ok(blurcue_media::probe::fingerprint(path)?.content)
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
        assert_eq!(UserDirs::from_os().root(), user_data_dir());
    }

    #[test]
    fn explicit_user_dirs_resolve_everything_under_their_root() {
        let root = std::env::temp_dir().join(format!("blurcue-userdirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dirs = UserDirs::at(&root);
        assert_eq!(dirs.settings_file(), root.join("settings.toml"));
        assert_eq!(
            dirs.model_pack_dir(PackKind::Segmentation),
            root.join("segmentation-pack")
        );
        assert_eq!(dirs.installed_detector_dir(), root.join("models/detection"));
        assert!(dirs.delivery_staging_dir().starts_with(&root));
        // Nothing installed under a fresh root, whatever the OS dir holds.
        assert!(dirs.installed_model_pack(PackKind::Segmentation).is_none());
        assert!(dirs.preferred_tracking_pack().is_none());
        assert!(dirs.installed_detector().is_none());
        std::fs::create_dir_all(dirs.model_pack_dir(PackKind::Tracking)).unwrap();
        std::fs::write(
            dirs.model_pack_dir(PackKind::Tracking).join("pack.toml"),
            "",
        )
        .unwrap();
        assert_eq!(
            dirs.preferred_tracking_pack(),
            Some((PackKind::Tracking, root.join("tracking-pack")))
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resource_errors_keep_their_user_facing_text() {
        let missing = Path::new("/nonexistent/blurcue/detector");
        let err = verify_detector_dir(missing).unwrap_err();
        assert!(matches!(err, ResourceError::DetectorManifestMissing(_)));
        assert_eq!(
            err.to_string(),
            format!(
                "detector manifest {} is missing",
                missing.join("manifest.toml").display()
            )
        );
        assert_eq!(
            ResourceError::StagedDigestMismatch { what: "pack" }.to_string(),
            "staged pack digest differs from source; aborting activation"
        );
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
