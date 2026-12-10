//! Headless engine selfcheck for installed-artifact validation.
//!
//! The desktop binary's `--selfcheck` entry point calls this. It exercises
//! resource resolution from the installed location, media probe + decode,
//! pinned detector load (digest verification) + one batch-one detection,
//! compositor smoke, and produces the receipt the installed-artifact
//! smoke harness consumes. Exits nonzero only on failure.

use std::time::Instant;

use blurcue_domain::{ClassId, FrameIndex, FrameKey};
use blurcue_inference::PixelView;
use blurcue_inference::detector::FrameDetector;

#[derive(Debug)]
pub struct SelfcheckRequest {
    pub fixture: std::path::PathBuf,
    /// Explicit model override (None = resolve from `user_dirs` / bundled resources).
    pub model: Option<std::path::PathBuf>,
    pub manifest: Option<std::path::PathBuf>,
    /// Per-user model root (`UserDirs::from_os()` in the app; a temp root in tests).
    pub user_dirs: crate::resources::UserDirs,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct SelfcheckReceipt {
    pub selfcheck: String,
    pub app_version: String,
    pub revision: String,
    pub platform: String,
    pub provider: String,
    pub model_sha256: String,
    /// "installed" when a detector (user-installed, bundled legacy copy or
    /// development checkout) was loaded and exercised; "absent" when the
    /// install is detector-less (downloadable in-app) — media + compositor
    /// checks still ran, and absent is NOT a failure for the lean app.
    pub detector_state: String,
    /// True when the shipped signed model catalog parsed and verified
    /// against the pinned key inside this installed binary.
    pub catalog_verified: bool,
    pub frames_decoded: u64,
    pub detections: usize,
    pub presentation_count: u64,
    pub checks: Vec<String>,
}

/// Compile-time revision: injected via `BLURCUE_REVISION` build env by CI
/// packaging; "unknown" for ad-hoc local builds.
pub fn compile_revision() -> &'static str {
    option_env!("BLURCUE_REVISION").unwrap_or("unknown")
}

/// Short form for the status bar (first 7 hex chars).
pub fn compile_revision_short() -> &'static str {
    let full = compile_revision();
    full.get(..7).unwrap_or(full)
}

pub fn platform_id() -> String {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "macos-arm64".into(),
        ("windows", "x86_64") => "windows-x64".into(),
        ("linux", "x86_64") => "linux-x86_64".into(),
        (os, arch) => format!("{os}-{arch}"),
    }
}

/// Run the selfcheck; returns the receipt on success or an error describing
/// the first failed check. Completed check names are carried in the error
/// message for diagnostics.
pub fn run_selfcheck(req: &SelfcheckRequest) -> Result<SelfcheckReceipt, SelfcheckError> {
    let mut checks: Vec<String> = Vec::new();
    run_inner(req, &mut checks).map_err(|msg| SelfcheckError {
        message: msg,
        completed: checks.clone(),
    })
}

/// Public error type carrying partial progress for failure receipts.
#[derive(Debug)]
pub struct SelfcheckError {
    pub message: String,
    pub completed: Vec<String>,
}

impl std::fmt::Display for SelfcheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (completed checks: {:?})",
            self.message, self.completed
        )
    }
}

fn run_inner(req: &SelfcheckRequest, checks: &mut Vec<String>) -> Result<SelfcheckReceipt, String> {
    // --- 0. signed model catalog (the lean app's download contract) -------
    let catalog_verified = {
        let catalog = crate::catalog::ModelCatalog::embedded();
        let verified = catalog.verify_signature().is_ok();
        checks.push(if verified {
            format!(
                "catalog: verified ({} packs, {} bytes, revision-pinned)",
                catalog.packs.len(),
                catalog.packs.iter().map(|p| p.total_bytes).sum::<u64>()
            )
        } else {
            "catalog: SIGNATURE INVALID (downloads disabled)".into()
        });
        verified
    };

    // --- 1. media probe + decode (works with NO models installed) ---------
    let mut reader = blurcue_media::SourceReader::open(&req.fixture)
        .map_err(|e| format!("open fixture: {e}"))?;
    let probe = reader.probe().clone();
    checks.push(format!(
        "media: {}x{}",
        probe.video.as_ref().map(|v| v.display_width).unwrap_or(0),
        probe.video.as_ref().map(|v| v.display_height).unwrap_or(0)
    ));

    let mut frames_decoded = 0u64;
    let mut first_frame: Option<blurcue_media::DecodedVideoFrame> = None;
    for _ in 0..10 {
        match reader.next_video() {
            Ok(Some(f)) => {
                frames_decoded += 1;
                if first_frame.is_none() {
                    first_frame = Some(f);
                }
            }
            Ok(None) => break,
            Err(e) => return Err(format!("decode: {e}")),
        }
    }
    if frames_decoded == 0 {
        return Err("fixture produced no frames".into());
    }
    let presentation_count = reader.presentation_count();
    checks.push(format!("decoded {frames_decoded} frames"));

    // --- 2. detector (optional on the lean install) -----------------------
    let resolved = req.user_dirs.resolve_detector();
    let model_path = req
        .model
        .clone()
        .or_else(|| resolved.as_ref().map(|(m, _)| m.clone()));
    let manifest_path = req.manifest.clone().or_else(|| resolved.map(|(_, m)| m));
    let (report, model_sha256, detections, compositor_shapes) = match (model_path, manifest_path) {
        (Some(model_path), Some(manifest_path)) => {
            checks.push(format!("detector: {}", model_path.display()));
            let mut detector = blurcue_inference::load_detector(
                &model_path,
                &manifest_path,
                blurcue_inference::DeviceChoice::Auto,
            )
            .map_err(|e| format!("detector load: {e}"))?;
            let report = detector.device_report().clone();
            let model_sha256 = detector.model_sha256().to_string();
            checks.push(format!("provider: {}", report.actual_provider));

            let frame = first_frame.as_ref().expect("checked above");
            let view = PixelView::new(
                frame.pixels.as_slice(),
                frame.pixels.width(),
                frame.pixels.height(),
                frame.pixels.stride(),
            );
            let cfg = blurcue_inference::DetectorConfig {
                high_score_threshold: 0.35,
                low_score_threshold: 0.10,
                selected_classes: vec![ClassId(1), ClassId(3)],
                merge_iou: 0.5,
                margin: 0.0,
                view_schedule: blurcue_inference::ViewSchedule::FullFrameOnly,
                ..blurcue_inference::DetectorConfig::default()
            };
            let started = Instant::now();
            let mut detections = Vec::new();
            let trace = detector
                .detect_frame(
                    &view,
                    FrameKey::new(blurcue_media::SOURCE_ID, FrameIndex(frame.index.0)),
                    &cfg,
                    &mut detections,
                )
                .map_err(|e| format!("detect: {e}"))?;
            checks.push(format!(
                "detector: {} view call(s), {} raw, {} kept in {:?}",
                trace.view_calls,
                trace.raw_detections,
                trace.kept_after_merge,
                started.elapsed()
            ));
            (
                report,
                model_sha256,
                trace.kept_after_merge as usize,
                detections,
            )
        }
        _ => {
            checks.push(
                "detector: not installed (downloadable in-app; media + \
                 compositor verified without it)"
                    .into(),
            );
            (
                blurcue_inference::DeviceReport {
                    requested: blurcue_inference::DeviceChoice::Cpu,
                    actual_provider: "CPUExecutionProvider".into(),
                    accelerated: false,
                    detail: "no detector installed".into(),
                },
                String::new(),
                0usize,
                Vec::<blurcue_inference::Detection>::new(),
            )
        }
    };
    let detector_state = if model_sha256.is_empty() {
        "absent"
    } else {
        "installed"
    };

    // --- 3. compositor smoke ------------------------------------------------
    let frame = first_frame.expect("checked above");
    let mut pixels = frame.pixels.as_slice().to_vec();
    let shapes = compositor_shapes
        .iter()
        .take(4)
        .map(|d| crate::compositor::ResolvedShape {
            rect_px: d
                .rect
                .grow(0.05)
                .to_pixel(frame.pixels.width(), frame.pixels.height()),
            mask: None,
            effect: crate::compositor::RedactEffect::Blackout,
            outline: crate::compositor::Outline::Rect,
        })
        .collect::<Vec<_>>();
    {
        let mut buf = crate::compositor::FrameBuf::new(
            &mut pixels,
            frame.pixels.width(),
            frame.pixels.height(),
        );
        crate::compositor::Compositor::new().apply(&mut buf, &shapes);
    }
    checks.push(format!("compositor: {} shape(s) applied", shapes.len()));

    Ok(SelfcheckReceipt {
        selfcheck: "pass".into(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        revision: compile_revision().to_string(),
        platform: platform_id(),
        provider: report.actual_provider,
        model_sha256,
        detector_state: detector_state.into(),
        catalog_verified,
        frames_decoded,
        detections,
        presentation_count,
        checks: checks.clone(),
    })
}

/// Write a failure receipt (exit-code path lives in the desktop binary).
pub fn write_receipt(receipt: &SelfcheckReceipt, path: &std::path::Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(file, receipt).map_err(|e| e.to_string())
}

/// Engine-level result of probing the safe GPU batch size for a detector variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchProbeReport {
    pub recommended: u32,
    pub max_ok: u32,
    pub provider: String,
    pub detail: String,
}

/// Probe the safe GPU batch size for `variant` on `device`.
///
/// On macOS (CoreML), batching is hardcoded to `1` without running a GPU probe.
/// On Windows/Linux CUDA/TensorRT with a dynamic-batch model, probes ascending
/// powers of two up to `32` until OOM and returns a safe setting with headroom.
pub fn probe_detector_batch_size(
    dirs: &crate::resources::UserDirs,
    variant: crate::settings::DetectorVariantChoice,
    device: blurcue_inference::DeviceChoice,
) -> Result<BatchProbeReport, crate::EngineError> {
    #[cfg(target_os = "macos")]
    {
        let _ = (dirs, variant, device);
        Ok(BatchProbeReport {
            recommended: 1,
            max_ok: 1,
            provider: "CoreMLExecutionProvider".into(),
            detail: "macOS CoreML uses batch size 1".into(),
        })
    }

    #[cfg(not(target_os = "macos"))]
    {
        let (model_path, manifest_path) =
            dirs.resolve_detector_for_choice(variant).ok_or_else(|| {
                crate::EngineError::Config(format!(
                    "detector pack '{}' is not installed — download it in Models & device first",
                    variant.catalog_pack_id()
                ))
            })?;
        let mut detector =
            blurcue_inference::detector::load_detector(&model_path, &manifest_path, device)?;
        let res = detector.probe_safe_batch_size(32);
        Ok(BatchProbeReport {
            recommended: res.recommended.max(1) as u32,
            max_ok: res.max_ok.max(1) as u32,
            provider: res.provider,
            detail: res.detail,
        })
    }
}
