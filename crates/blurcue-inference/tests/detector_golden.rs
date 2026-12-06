//! Golden integration test: runs the REAL assembled RF-DETR Nano on the
//! committed synthetic fixture and compares the full preprocess -> session ->
//! decode path against the Python-produced reference (produced by
//! `tools/model-export/verify_rfdetr_semantics.py` with onnxruntime).
//!
//! Parity checks:
//! 1. Preprocessing is BIT-EXACT: the SHA-256 of the Rust-built NCHW input
//!    tensor must equal the reference digest.
//! 2. Decoded detections match the reference top-40 query/class pairs
//!    (order-insensitive): same classes, scores within +-0.02, box coords
//!    within +-0.01.
//!
//! The model file is assembled by `./tools/ci/assemble_detector.sh`; the
//! tests are marked `#[ignore]` automatically (via the `has_detector_model`
//! cfg emitted by the crate build script) when the artifact is absent.

use std::path::{Path, PathBuf};

use blurcue_domain::ClassId;
use blurcue_inference::PixelView;
use blurcue_inference::detector::FrameDetector;
use blurcue_inference::detector::ViewRect;
use blurcue_inference::detector::preprocess::preprocess_view;
use blurcue_inference::detector::{DetectorConfig, ViewSchedule, load_detector};
use blurcue_inference::device::DeviceChoice;
use blurcue_inference::model_pack::file_sha256;

const MODEL_SHA256: &str = "b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .canonicalize()
        .expect("repo root")
}

fn fixture_dir() -> PathBuf {
    repo_root().join("tests/fixtures/detector")
}

fn model_paths() -> (PathBuf, PathBuf) {
    (
        repo_root().join("models/detection/rfdetr-nano.onnx"),
        repo_root().join("models/detection/manifest.toml"),
    )
}

fn read_reference() -> serde_json::Value {
    let path = fixture_dir().join("reference.json");
    serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())),
    )
    .expect("parse reference.json")
}

fn load_fixture_view<'a>(buf: &'a [u8]) -> (PixelView<'a>, serde_json::Value) {
    let reference = read_reference();
    let fixture = &reference["fixture"];
    let width = fixture["width"].as_u64().unwrap() as u32;
    let height = fixture["height"].as_u64().unwrap() as u32;
    let stride = fixture["stride_bytes"].as_u64().unwrap() as u32;
    let expected_len = (stride * height) as usize;
    assert_eq!(buf.len(), expected_len, "fixture byte length");
    (PixelView::new(buf, width, height, stride), reference)
}

/// Order-insensitive match of the reference pairs against Rust detections:
/// every reference pair must find an unused Rust detection of the same class
/// with score within 0.02 and box coords within 0.01, and the Rust output
/// must not contain any detection above the reference's lowest score.
#[test]
#[cfg_attr(
    not(has_detector_model),
    ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
)]
fn golden_reference_parity() {
    let reference = read_reference();
    assert_eq!(
        reference["model_sha256"].as_str().unwrap(),
        MODEL_SHA256,
        "reference was produced against a different model revision"
    );

    let raw = std::fs::read(fixture_dir().join("synthetic_scene.rgb")).expect("read fixture");
    // Fixture content digest (guards against fixture/reference divergence).
    let fixture_digest = reference["fixture"]["sha256"].as_str().unwrap();
    let actual_fixture_digest = file_sha256(&fixture_dir().join("synthetic_scene.rgb")).unwrap();
    assert_eq!(actual_fixture_digest, fixture_digest, "fixture digest");

    let (view, reference) = load_fixture_view(&raw);

    // --- Check 1: bit-exact preprocessing parity ---
    let (nchw, transform) = preprocess_view(&view, ViewRect::full_frame()).expect("preprocess");
    let nchw_digest = {
        use sha2::Digest;
        let mut hasher = sha2::Sha256::new();
        hasher.update(bytemuck_bytes(&nchw));
        hex::encode(hasher.finalize())
    };
    let want_digest = reference["preprocess"]["input_tensor_sha256"]
        .as_str()
        .unwrap();
    assert_eq!(
        nchw_digest, want_digest,
        "preprocessed input tensor differs from the Python reference"
    );
    // Full-frame view of the whole frame: crop must be the entire image.
    assert_eq!(transform.crop, (0, 0, view.width, view.height));

    // --- Check 2: decoded detection parity ---
    let (model_path, manifest_path) = model_paths();
    let mut detector =
        load_detector(&model_path, &manifest_path, DeviceChoice::Cpu).expect("load detector");

    let cfg = DetectorConfig {
        // Keep every pair so the reference top-40 can be compared directly;
        // merging is disabled (IoU > 1.0 is impossible) to avoid collapsing
        // duplicate queries the reference keeps separate.
        low_score_threshold: 0.0,
        selected_classes: (0..5).map(ClassId).collect(),
        merge_iou: 1.0,
        margin: 0.0,
        view_schedule: ViewSchedule::FullFrameOnly,
        high_score_threshold: 0.35,
        ..DetectorConfig::default()
    };
    let mut out = Vec::new();
    let key =
        blurcue_domain::FrameKey::new(blurcue_domain::SourceId(0), blurcue_domain::FrameIndex(0));
    let trace = detector
        .detect_frame(&view, key, &cfg, &mut out)
        .expect("detect");
    assert_eq!(trace.frames, 1);
    assert_eq!(trace.view_calls, 1, "one batch-one run for one view");
    assert_eq!(trace.views_per_frame, vec![1]);

    let refs: Vec<(usize, f64, [f64; 4])> = reference["detections"]
        .as_array()
        .expect("reference detections")
        .iter()
        .map(|d| {
            (
                d["class"].as_u64().unwrap() as usize,
                d["score"].as_f64().unwrap(),
                [
                    d["rect"][0].as_f64().unwrap(),
                    d["rect"][1].as_f64().unwrap(),
                    d["rect"][2].as_f64().unwrap(),
                    d["rect"][3].as_f64().unwrap(),
                ],
            )
        })
        .collect();
    assert_eq!(refs.len(), 40, "reference pair count");

    let tol_score = reference["decode"]["tolerance"]["score_abs"]
        .as_f64()
        .unwrap() as f32;
    let tol_coord = reference["decode"]["tolerance"]["coord_abs"]
        .as_f64()
        .unwrap() as f32;

    // Sort both sides by descending score for a deterministic match order.
    let mut dets: Vec<_> = out
        .iter()
        .map(|d| {
            (
                d.class.0 as usize,
                d.score,
                [d.raw_rect.x, d.raw_rect.y, d.raw_rect.w, d.raw_rect.h],
            )
        })
        .collect();
    dets.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut used = vec![false; dets.len()];
    for (ri, &(rc, rs, rr)) in refs.iter().enumerate() {
        let mut best: Option<usize> = None;
        let mut best_err = f32::INFINITY;
        for (di, &(dc, ds, dr)) in dets.iter().enumerate() {
            if used[di] || dc != rc {
                continue;
            }
            let coord_err: f64 = rr
                .iter()
                .zip(dr.iter())
                .map(|(a, b)| (a - *b as f64).abs())
                .fold(0.0, f64::max);
            let score_err = (rs - ds as f64).abs();
            let err = coord_err.max(score_err) as f32;
            if err < best_err {
                best_err = err;
                best = Some(di);
            }
        }
        let di = best.unwrap_or_else(|| {
            panic!("reference pair {ri} (class {rc}, score {rs:.4}) has no matching Rust detection")
        });
        used[di] = true;
        let (dc, ds, dr) = dets[di];
        assert_eq!(dc, rc, "pair {ri} class");
        assert!(
            (rs as f32 - ds).abs() <= tol_score,
            "pair {ri} score: ref {rs:.4} rust {ds:.4}"
        );
        for axis in 0..4 {
            assert!(
                (rr[axis] as f32 - dr[axis]).abs() <= tol_coord,
                "pair {ri} axis {axis}: ref {} rust {}",
                rr[axis],
                dr[axis]
            );
        }
    }
    // Nothing above the reference cutoff may be missing or added.
    let min_ref_score = refs.iter().map(|r| r.1).fold(f64::INFINITY, f64::min) as f32;
    let extras = dets
        .iter()
        .enumerate()
        .filter(|(i, _)| !used[*i])
        .filter(|(_, (_, s, _))| *s >= min_ref_score - 1e-6)
        .count();
    assert_eq!(
        extras, 0,
        "Rust produced detections above the reference cutoff that the reference does not have"
    );
}

/// CPU session smoke: load with a CPU device report, verify the digest is
/// surfaced, and run one real inference asserting the contract shapes and
/// finite outputs (G3/G8 device evidence on the CPU path).
#[test]
#[cfg_attr(
    not(has_detector_model),
    ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
)]
fn cpu_session_device_smoke() {
    let (model_path, manifest_path) = model_paths();
    let mut detector =
        load_detector(&model_path, &manifest_path, DeviceChoice::Cpu).expect("load detector");
    assert!(!detector.device_report().accelerated);
    assert_eq!(
        detector.device_report().actual_provider,
        "CPUExecutionProvider"
    );
    assert_eq!(detector.model_sha256(), MODEL_SHA256);
    assert_eq!(detector.device_report().requested, DeviceChoice::Cpu);

    let raw = std::fs::read(fixture_dir().join("synthetic_scene.rgb")).expect("read fixture");
    let (view, _reference) = load_fixture_view(&raw);
    let mut out = Vec::new();
    let key =
        blurcue_domain::FrameKey::new(blurcue_domain::SourceId(0), blurcue_domain::FrameIndex(0));
    let cfg = DetectorConfig::default();
    let trace = detector
        .detect_frame(&view, key, &cfg, &mut out)
        .expect("detect");
    // Real inference ran; outputs are finite by construction of decode.
    assert_eq!(trace.frames, 1);
    assert_eq!(trace.view_calls, 1);
    for d in &out {
        assert!(d.score.is_finite());
        assert!(d.raw_rect.x.is_finite() && d.raw_rect.y.is_finite());
        assert!(d.raw_rect.w.is_finite() && d.raw_rect.h.is_finite());
    }
}

/// Convert a Vec<f32> to its little-endian IEEE-754 bytes for hashing.
fn bytemuck_bytes(v: &[f32]) -> Vec<u8> {
    // std-only: f32::to_ne_bytes per element. On all supported platforms
    // (x86-64, aarch64) the native float representation is IEEE-754 and the
    // reference generator hashes the same little-endian layout.
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for f in v {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}
