//! Capability reporting: what the running process can actually do.
//!
//! Surfaced in desktop diagnostics (app version, model IDs, selected/actual
//! device, effective settings) and in installed-artifact receipts.

/// Detector capability as measured at session setup.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectorCapability {
    /// Requested provider choice.
    pub requested: String,
    /// Provider the runtime actually used (e.g. "CUDAExecutionProvider").
    pub actual_provider: String,
    /// True when the detector runs on an accelerator, not CPU.
    pub accelerated: bool,
    /// SHA-256 of the active detector artifact.
    pub model_sha256: String,
    /// True when a VERIFIED detector resolves (user-installed download or
    /// import, a legacy bundled copy, or the development checkout). The
    /// lean installed app starts false; absence is a supported state and
    /// the UI offers the signed-catalog download.
    pub available: bool,
}

/// An optional model pack capability. Absence is a supported state, not an
/// error; the reason names what a user must install to enable the feature.
#[derive(Clone, Debug, PartialEq)]
pub struct PackCapability {
    pub available: bool,
    /// Machine-readable reason when unavailable.
    pub unavailable_reason: Option<String>,
    /// Pack digest when a verified pack is active.
    pub pack_sha256: Option<String>,
    /// Pack revision string when known.
    pub pack_revision: Option<String>,
    /// Revision this build was qualified against.
    pub qualified_revision: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlatformInfo {
    pub os: String,
    pub arch: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Capabilities {
    pub detector: DetectorCapability,
    /// UETrack-S visual recovery/propagation pack.
    pub tracking: PackCapability,
    /// EfficientViT-SAM-L0 mask pack.
    pub segmentation: PackCapability,
    pub platform: PlatformInfo,
    /// Detector + ByteTrack run without any optional pack.
    pub detection_only_possible: bool,
}

use crate::resources::UserDirs;

fn pack_capability(dirs: &UserDirs, kind: crate::resources::PackKind) -> PackCapability {
    let dir = dirs.installed_model_pack(kind);
    pack_capability_for(dir.as_deref(), kind.qualified_revision())
}

/// Tracking capability for the PREFERRED variant: UETrack-B when a verified
/// pack is installed, otherwise UETrack-S. The report always describes what
/// a job would actually open.
fn preferred_tracking_capability(dirs: &UserDirs) -> PackCapability {
    match dirs.preferred_tracking_pack() {
        Some((kind, dir)) => pack_capability_for(Some(&dir), kind.qualified_revision()),
        None => PackCapability {
            available: false,
            unavailable_reason: Some("no tracking pack installed".into()),
            pack_sha256: None,
            pack_revision: None,
            qualified_revision: crate::resources::PackKind::TrackingBase
                .qualified_revision()
                .into(),
        },
    }
}

/// Cached pack capability. Verification digests the whole pack (hundreds of
/// MB); the capability report runs per frame in the desktop, so the result
/// is cached per pack directory and recomputed only when `pack.toml`'s
/// (mtime, size) changes — which activation and imports always rewrite.
/// The explicit verification path (`verify_pack_dir`) is unchanged and used
/// at import/activation time. Keyed on the absolute pack directory AND a
/// content stamp, so distinct user roots (tests) never share an entry and a
/// reused path with different contents recomputes.
fn pack_capability_for(dir: Option<&std::path::Path>, qualified_revision: &str) -> PackCapability {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, CachedPackCapability>>,
    > = std::sync::OnceLock::new();
    let Some(dir) = dir else {
        return PackCapability {
            available: false,
            unavailable_reason: Some("no model pack installed".into()),
            pack_sha256: None,
            pack_revision: None,
            qualified_revision: qualified_revision.into(),
        };
    };
    let manifest = dir.join("pack.toml");
    // The change stamp MUST react to pack.toml content even when the
    // (mtime, size) pair stays identical: NTFS timestamp coalescing can
    // serve the same nanosecond for two rapid rewrites, and a same-length
    // tamper keeps the size. Hashing the small manifest bytes makes the
    // stamp content-sensitive at negligible cost; the whole-pack digest
    // still runs only on real changes.
    let stamp: (Option<u64>, u64) = match std::fs::read(&manifest) {
        Ok(bytes) => (Some(fnv1a(&bytes)), bytes.len() as u64),
        Err(_) => (None, 0),
    };

    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = cache.lock().expect("capability cache");
    if let Some(cached) = guard.get(dir) {
        if cached.stamp == stamp {
            let mut cap = cached.capability.clone();
            cap.qualified_revision = qualified_revision.into();
            return cap;
        }
    }

    let capability = match verify_pack_dir(dir) {
        // A verified pack from an older qualification (e.g. after an app
        // update) is not usable: the session would refuse it at open time.
        // Report it as absent so the UI offers the regular download.
        Ok((revision, ..)) if revision != qualified_revision => PackCapability {
            available: false,
            unavailable_reason: Some(format!(
                "installed pack {revision} is outdated; download {qualified_revision}"
            )),
            pack_sha256: None,
            pack_revision: Some(revision),
            qualified_revision: qualified_revision.into(),
        },
        Ok((revision, sha, _files, _bytes)) => PackCapability {
            available: true,
            unavailable_reason: None,
            pack_sha256: Some(sha),
            pack_revision: Some(revision),
            qualified_revision: qualified_revision.into(),
        },
        Err(reason) => PackCapability {
            available: false,
            unavailable_reason: Some(reason.to_string()),
            pack_sha256: None,
            pack_revision: None,
            qualified_revision: qualified_revision.into(),
        },
    };
    guard.insert(
        dir.to_path_buf(),
        CachedPackCapability {
            stamp,
            capability: capability.clone(),
        },
    );
    capability
}

struct CachedPackCapability {
    /// (pack.toml content FNV-1a, pack.toml size) at verification time.
    stamp: (Option<u64>, u64),
    capability: PackCapability,
}

/// 64-bit FNV-1a over the manifest bytes: a change stamp cheap enough to
/// compute per capability query, strong enough to never collide on a
/// same-length manifest edit (the full pack digest still verifies only on
/// stamp changes).
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x00000100000001B3);
    }
    hash
}

impl Capabilities {
    /// CPU box-mode capability baseline (no SAM, CPU detector), with pack
    /// availability read from `dirs`.
    pub fn cpu_box_mode(dirs: &UserDirs, model_sha256: String) -> Self {
        Self {
            detector: DetectorCapability {
                requested: "cpu".into(),
                actual_provider: "CPUExecutionProvider".into(),
                accelerated: false,
                available: !model_sha256.is_empty(),
                model_sha256,
            },
            tracking: preferred_tracking_capability(dirs),
            segmentation: pack_capability(dirs, crate::resources::PackKind::Segmentation),
            platform: PlatformInfo {
                os: std::env::consts::OS.into(),
                arch: std::env::consts::ARCH.into(),
            },
            detection_only_possible: true,
        }
    }
}

/// Which image a preview request wants (mirrors the desktop's ImageKind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewKind {
    /// Decoded source frame, no redaction.
    Raw,
    /// Composited preview from the pinned snapshot.
    Preview,
}

/// Produce the process capability report: probes available execution
/// providers through the inference layer, verifies the bundled detector
/// digest (cached), and reports optional pack availability from the managed
/// user-directory installs. Cheap after the first call.
/// Cached detector digest entry: resolved model path -> change stamp, digest.
type DetectorShaCache =
    std::collections::HashMap<std::path::PathBuf, (DetectorStamp, Option<String>)>;

/// Model (mtime secs, mtime nanos, size) plus the FNV-1a of the paired
/// manifest bytes. The manifest declares the model digest, so a reused path
/// (e.g. a recycled temp root) holding a different detector changes the
/// stamp even when the model's mtime/size happen to coincide.
type DetectorStamp = (u64, u64, u64, Option<u64>);

/// Digest of the detector `choice` resolves to under the OS user directory
/// (see [`detector_sha256_for_choice_in`]).
pub fn detector_sha256_for_choice(
    choice: crate::settings::DetectorVariantChoice,
) -> Option<String> {
    detector_sha256_for_choice_in(&UserDirs::from_os(), choice)
}

/// Digest of the detector `choice` resolves to under `dirs` (cached per
/// resolved path and change stamp).
pub fn detector_sha256_for_choice_in(
    dirs: &UserDirs,
    choice: crate::settings::DetectorVariantChoice,
) -> Option<String> {
    static MODEL_SHA: std::sync::OnceLock<std::sync::Mutex<DetectorShaCache>> =
        std::sync::OnceLock::new();
    let (resolved, manifest) = dirs.resolve_detector_for_choice(choice)?;
    let meta = std::fs::metadata(&resolved).ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    let manifest_stamp = std::fs::read(&manifest).ok().map(|b| fnv1a(&b));
    let stamp = (
        mtime.as_secs(),
        u64::from(mtime.subsec_nanos()),
        meta.len(),
        manifest_stamp,
    );

    let cache = MODEL_SHA.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = cache.lock().expect("model sha lock");
    if let Some((cached_stamp, sha)) = guard.get(&resolved) {
        if *cached_stamp == stamp {
            return sha.clone();
        }
    }
    let sha =
        Some(crate::pipeline::direct::sha256_of(&resolved).unwrap_or_else(|_| "unreadable".into()));
    guard.insert(resolved, (stamp, sha.clone()));
    sha
}

pub fn report(requested: &str) -> Capabilities {
    report_in(
        &UserDirs::from_os(),
        requested,
        crate::settings::DetectorVariantChoice::Auto,
    )
}

pub fn report_with_detector(
    requested: &str,
    detector_choice: crate::settings::DetectorVariantChoice,
) -> Capabilities {
    report_in(&UserDirs::from_os(), requested, detector_choice)
}

/// Capability report with packs and the installed detector read from `dirs`.
pub fn report_in(
    dirs: &UserDirs,
    requested: &str,
    detector_choice: crate::settings::DetectorVariantChoice,
) -> Capabilities {
    let model_sha = detector_sha256_for_choice_in(dirs, detector_choice);

    let devices = blurcue_inference::probe_devices();
    let accelerated_entry = devices.iter().find(|d| d.accelerated);
    let (actual, accelerated) = match accelerated_entry {
        Some(d) => (d.actual_provider.clone(), true),
        None => (
            devices
                .first()
                .map(|d| d.actual_provider.clone())
                .unwrap_or_else(|| "CPUExecutionProvider".into()),
            false,
        ),
    };

    Capabilities {
        detector: DetectorCapability {
            requested: requested.to_string(),
            actual_provider: actual,
            accelerated,
            available: model_sha.is_some(),
            model_sha256: model_sha.unwrap_or_else(|| "model-not-found".into()),
        },
        tracking: preferred_tracking_capability(dirs),
        segmentation: pack_capability(dirs, crate::resources::PackKind::Segmentation),
        platform: PlatformInfo {
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
        },
        detection_only_possible: true,
    }
}

/// Verify a model pack directory: full digest verification via the inference
/// layer, plus the canonical pack-root digest. Ok = (revision, pack sha256,
/// declared file count, total bytes); Err displays a user-presentable reason.
pub fn verify_pack_dir(
    dir: &std::path::Path,
) -> Result<(String, String, usize, u64), crate::resources::ResourceError> {
    let pack = blurcue_inference::model_pack::verify_pack(dir)?;
    let (sha, bytes) = blurcue_inference::model_pack::dir_digest(dir)?;
    Ok((pack.revision, sha, pack.files.len(), bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_pack(dir: &std::path::Path, tamper: bool) {
        std::fs::create_dir_all(dir).unwrap();
        let payload = format!("fake-graph-{}", std::process::id());
        std::fs::write(dir.join("model.onnx"), &payload).unwrap();
        use sha2::Digest;
        let mut sha = sha2::Sha256::new();
        sha.update(payload.as_bytes());
        let digest = hex::encode(sha.finalize());
        let declared = if tamper { "0".repeat(64) } else { digest };
        std::fs::write(
            dir.join("pack.toml"),
            format!(
                "revision = \"uetrack-s-rgb-onnx-v1\"\n[[files]]\nname = \"model.onnx\"\nsha256 = \"{declared}\"\nbytes = {}\n[graph_interfaces]\ninputs = 3\n",
                payload.len()
            ),
        )
        .unwrap();
    }

    #[test]
    fn pack_capability_is_cached_until_manifest_changes() {
        let dir = std::env::temp_dir().join(format!("blurcue-cap-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_pack(&dir, false);

        let first = pack_capability_for(Some(&dir), "uetrack-s-rgb-onnx-v1");
        assert!(first.available);
        let second = pack_capability_for(Some(&dir), "uetrack-s-rgb-onnx-v1");
        assert_eq!(first, second, "unchanged stamp must serve the cache");

        // Rewrite pack.toml (different stamp): the cache must recompute and
        // now report the corrupt digest.
        write_pack(&dir, true);
        let third = pack_capability_for(Some(&dir), "uetrack-s-rgb-onnx-v1");
        assert!(
            !third.available,
            "changed pack.toml must invalidate the cache"
        );
        assert!(
            third
                .unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("digest")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn outdated_pack_revision_is_unavailable() {
        let dir = std::env::temp_dir().join(format!("blurcue-cap-outdated-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_pack(&dir, false);

        let cap = pack_capability_for(Some(&dir), "uetrack-s-rgb-onnx-v2");
        assert!(
            !cap.available,
            "a verified but older pack must not be offered"
        );
        assert_eq!(cap.pack_revision.as_deref(), Some("uetrack-s-rgb-onnx-v1"));
        assert!(
            cap.unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("outdated")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn absent_pack_reports_reason_every_call() {
        let ghost = std::env::temp_dir().join(format!("blurcue-cap-absent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ghost);
        let cap = pack_capability_for(Some(&ghost), "q");
        assert!(!cap.available);
        assert!(
            cap.unavailable_reason
                .as_deref()
                .unwrap_or("")
                .contains("pack.toml")
        );
    }
}
