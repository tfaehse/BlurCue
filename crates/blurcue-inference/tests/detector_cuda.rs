#![cfg(feature = "cuda")]

//! CUDA execution-provider parity for the pinned RF-DETR Nano detector.
//!
//! IGNORED by default; run on CUDA hardware with the assembled model:
//!
//! ```text
//! cargo test -p blurcue-inference --features cuda,ort/load-dynamic \
//!     --test detector_cuda -- --ignored --nocapture
//! ```
//!
//! The same golden fixture, tolerances and top-40 pair protocol as
//! `detector_golden.rs` (CPU), loaded in STRICT CUDA mode: a CPU fallback is
//! a hard failure and the device report must name the CUDA provider. This is
//! the G3/G4 accelerated-parity evidence for the detector lane.

use std::path::{Path, PathBuf};

use blurcue_domain::ClassId;
use blurcue_inference::PixelView;
use blurcue_inference::detector::{DetectorConfig, FrameDetector, ViewSchedule, load_detector};
use blurcue_inference::device::DeviceChoice;
use blurcue_inference::model_pack::file_sha256;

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

#[test]
#[cfg_attr(
    not(has_detector_model),
    ignore = "detector model absent; run ./tools/ci/assemble_detector.sh"
)]
#[ignore = "requires CUDA hardware; run with --ignored"]
fn cuda_detector_matches_golden_reference() {
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_dir().join("reference.json")).expect("read reference"),
    )
    .expect("parse reference.json");

    let (model_path, manifest_path) = model_paths();
    assert_eq!(
        file_sha256(&model_path).unwrap(),
        reference["model_sha256"].as_str().unwrap(),
        "model digest must match the pinned reference"
    );

    // Strict CUDA: any CPU fallback is an error at load time.
    let mut detector = load_detector(
        &model_path,
        &manifest_path,
        DeviceChoice::Cuda { device_id: 0 },
    )
    .expect("load detector in strict CUDA mode");
    let report = detector.device_report().clone();
    println!(
        "detector device: requested={:?} actual={} accelerated={} detail={}",
        report.requested, report.actual_provider, report.accelerated, report.detail
    );
    assert!(report.accelerated, "detector must run accelerated");
    assert!(
        report.actual_provider.contains("CUDA"),
        "provider must be the CUDA execution provider, got {}",
        report.actual_provider
    );

    let fixture = &reference["fixture"];
    let raw = std::fs::read(fixture_dir().join("synthetic_scene.rgb")).expect("read fixture");
    let width = fixture["width"].as_u64().unwrap() as u32;
    let height = fixture["height"].as_u64().unwrap() as u32;
    let stride = fixture["stride_bytes"].as_u64().unwrap() as u32;
    let view = PixelView::new(&raw, width, height, stride);

    let cfg = DetectorConfig {
        // Same protocol as the CPU golden test: keep every pair so the
        // reference top-40 can be compared directly.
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
            panic!("reference pair {ri} (class {rc}, score {rs:.4}) has no matching CUDA detection")
        });
        used[di] = true;
        let (dc, ds, dr) = dets[di];
        assert_eq!(dc, rc, "pair {ri} class");
        assert!(
            (rs as f32 - ds).abs() <= tol_score,
            "pair {ri} score: ref {rs:.4} cuda {ds:.4}"
        );
        for axis in 0..4 {
            assert!(
                (rr[axis] as f32 - dr[axis]).abs() <= tol_coord,
                "pair {ri} axis {axis}: ref {} cuda {}",
                rr[axis],
                dr[axis]
            );
        }
    }
    let min_ref_score = refs.iter().map(|r| r.1).fold(f64::INFINITY, f64::min) as f32;
    // The cutoff applies within the declared score tolerance: an accelerator
    // may reorder pairs that sit within +-tol_score of the reference's
    // cutoff (numerics tie), but nothing above that may appear or vanish.
    let extras = dets
        .iter()
        .enumerate()
        .filter(|(i, _)| !used[*i])
        .filter(|(_, (_, s, _))| *s >= min_ref_score + tol_score)
        .count();
    if extras > 0 {
        for (i, (c, s, r)) in dets.iter().enumerate() {
            if !used[i] && *s >= min_ref_score {
                println!(
                    "extra near cutoff: class={c} score={s:.4} rect={r:?} (ref cutoff {min_ref_score:.4}, tol {tol_score})"
                );
            }
        }
    }
    assert_eq!(
        extras, 0,
        "CUDA produced detections above the reference cutoff + tolerance that the reference does not have"
    );
}
