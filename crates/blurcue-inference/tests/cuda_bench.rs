#![cfg(feature = "cuda")]

//! CUDA benchmark + device-trace harness for the RTX 3060 checkpoint.
//!
//! IGNORED by default; run on CUDA hardware with the bundle present:
//!
//! ```text
//! BLURCUE_CUDA_BUNDLE_DIR=<bundle> OUT_DIR=<receipt dir> \
//! cargo test -p blurcue-inference --features cuda,ort/load-dynamic \
//!     --test cuda_bench -- --ignored --nocapture
//! ```
//!
//! Measures on the named reference GPU: cold/warm prompt latency, warm
//! propagation latency over >=16 frames, detector (CPU vs CUDA) frames/s,
//! peak dedicated VRAM (detector alone, SAM alone, both resident), and the
//! SessionTrace transfer accounting. Writes a JSON receipt for the release
//! evidence chain when OUT_DIR is set.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blurcue_domain::FrameIndex;
use blurcue_inference::PixelView;
use blurcue_inference::detector::{DetectorConfig, FrameDetector, ViewSchedule, load_detector};
use blurcue_inference::device::DeviceChoice;
use blurcue_inference::model_pack::dir_digest;
use blurcue_inference::model_pack::file_sha256;
use blurcue_inference::sam::SamPrompt;
use blurcue_inference::sam::cuda::CudaSamSession;

fn bundle_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("BLURCUE_CUDA_BUNDLE_DIR")
            .expect("set BLURCUE_CUDA_BUNDLE_DIR to the CUDA bundle directory"),
    )
}

fn out_dir() -> PathBuf {
    PathBuf::from(std::env::var("OUT_DIR").unwrap_or_else(|_| ".".into()))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .canonicalize()
        .unwrap()
}

/// Dedicated VRAM in use (MiB) as reported by the driver, sampled over all
/// visible processes on device 0 via nvidia-smi.
fn vram_used_mib() -> Option<f64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines().next()?.trim().parse::<f64>().ok()
}

struct VramSampler {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<f64>>,
}

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

impl VramSampler {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handle = std::thread::spawn(move || {
            let mut peak = 0f64;
            while !stop2.load(Ordering::SeqCst) {
                if let Some(v) = vram_used_mib() {
                    peak = peak.max(v);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            peak
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn finish(mut self) -> f64 {
        self.stop.store(true, Ordering::SeqCst);
        self.handle
            .take()
            .map(|h| h.join().unwrap_or(0.0))
            .unwrap_or(0.0)
    }
}

fn build_pack(bundle: &Path, pack_dir: &Path) {
    for entry in [
        "graphs",
        "fixtures",
        "manifests",
        "reports",
        "capture",
        "LICENSE",
        "README.md",
    ] {
        let src = bundle.join(entry);
        let dst = pack_dir.join(entry);
        if src.is_dir() {
            copy_dir(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
    let graph_files = [
        "graphs/multiplex_frame_encode.onnx",
        "graphs/multiplex_frame_encode.onnx.data",
        "graphs/multiplex_interaction_preview_multimask3.onnx",
        "graphs/multiplex_interaction_preview_multimask3.onnx.data",
        "graphs/multiplex_interaction_preview_single1.onnx",
        "graphs/multiplex_interaction_preview_single1.onnx.data",
        "graphs/multiplex_memory_commit_bucket1.onnx",
        "graphs/multiplex_memory_commit_bucket1.onnx.data",
        "graphs/multiplex_propagation_bucket1.onnx",
        "graphs/multiplex_propagation_bucket1.onnx.data",
        "graphs/multiplex_scatter_replace_commit_bucket1.onnx",
        "graphs/multiplex_scatter_replace_commit_bucket1.onnx.data",
    ];
    let mut toml_src =
        String::from("revision = \"sam3_1_multiplex_video_tracking_ortcuda_v1\"\n\n");
    for dir in ["graphs", "fixtures", "manifests", "reports", "capture"] {
        let (digest, bytes) = dir_digest(&pack_dir.join(dir)).unwrap();
        toml_src.push_str(&format!(
            "[[files]]\nname = \"{dir}\"\nkind = \"dir\"\nsha256 = \"{digest}\"\nbytes = {bytes}\n\n"
        ));
    }
    for file in ["LICENSE", "README.md"] {
        let digest = file_sha256(&pack_dir.join(file)).unwrap();
        let bytes = std::fs::metadata(pack_dir.join(file)).unwrap().len();
        toml_src.push_str(&format!(
            "[[files]]\nname = \"{file}\"\nsha256 = \"{digest}\"\nbytes = {bytes}\n\n"
        ));
    }
    for file in graph_files {
        let digest = file_sha256(&pack_dir.join(file)).unwrap();
        let bytes = std::fs::metadata(pack_dir.join(file)).unwrap().len();
        toml_src.push_str(&format!(
            "[[files]]\nname = \"{file}\"\nsha256 = \"{digest}\"\nbytes = {bytes}\n\n"
        ));
    }
    toml_src.push_str("\n[graph_interfaces]\nformat = \"sam3-deployment-manifest-v2\"\nmanifest = \"manifests/sam3_1_multiplex_video_tracking_ortcuda_v1.json\"\nbucket_capacity = 16\nimage_size = 1008\n");
    std::fs::write(pack_dir.join("pack.toml"), toml_src).unwrap();
}

fn copy_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        let d = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir(&p, &d);
        } else {
            std::fs::copy(&p, &d).unwrap();
        }
    }
}

fn load_frame_rgb(bundle: &Path, index: usize) -> (Vec<u8>, u32, u32, u32) {
    let path = bundle.join(format!("fixtures/frames/frame_00{index}.png"));
    let img = image::open(&path).expect("open frame").to_rgb8();
    let (w, h) = (img.width(), img.height());
    (img.into_raw(), w, h, w * 3)
}

fn points_prompt(points: &[(f32, f32)]) -> SamPrompt {
    SamPrompt {
        box_norm: blurcue_domain::NormalizedRect::new(0.0, 0.0, 1.0, 1.0).unwrap(),
        positive_points: points.to_vec(),
        negative_points: Vec::new(),
    }
}

#[test]
#[ignore = "requires CUDA hardware + BLURCUE_CUDA_BUNDLE_DIR"]
fn cuda_benchmark_and_device_trace() {
    let bundle = bundle_dir();
    let pack_dir =
        std::env::temp_dir().join(format!("blurcue-sam-cuda-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&pack_dir);
    std::fs::create_dir_all(&pack_dir).unwrap();
    build_pack(&bundle, &pack_dir);

    let mut receipt = String::from("{\n");
    let _ = writeln!(
        receipt,
        "  \"format\": \"blurcue-windows-cuda-benchmark-v1\","
    );
    let _ = writeln!(receipt, "  \"gpu\": {{");
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ])
        .output()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let _ = writeln!(receipt, "    \"identity\": \"{s}\",");
    }
    match vram_used_mib() {
        Some(v) => {
            let _ = writeln!(receipt, "    \"vram_baseline_used_mib\": {v:.0}");
        }
        None => {
            let _ = writeln!(receipt, "    \"vram_baseline_used_mib\": null");
        }
    }
    let _ = writeln!(receipt, "  }},");

    let frames: Vec<(Vec<u8>, u32, u32, u32)> =
        (0..3).map(|i| load_frame_rgb(&bundle, i)).collect();

    // ---- SAM cold/warm prompt + 16-frame propagation ----------------------
    let mut sam = CudaSamSession::open_session(&pack_dir, 0).expect("open SAM CUDA session");

    let t0 = Instant::now();
    let (f0, w0, h0, s0) = &frames[0];
    let view0 = PixelView::new(f0, *w0, *h0, *s0);
    let prompt = points_prompt(&[(0.500, 0.550)]);
    let cold = sam
        .prompt_on_frame(&view0, FrameIndex(0), &prompt)
        .expect("cold prompt");
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let warm = sam
        .prompt_on_frame(&view0, FrameIndex(0), &prompt)
        .expect("warm prompt");
    let warm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let _ = cold.candidate.as_ref().expect("cold mask");
    let _ = warm.candidate.as_ref().expect("warm mask");

    // Propagation over >=16 frames. On a 12 GiB GPU the bundle's fixed
    // bucket-16 propagation profile exceeds the card's usable budget
    // (bundle receipt: 11.94 GiB peak, object-count-independent). The
    // failure is a MEASURED CAPACITY LIMITATION, recorded in the receipt;
    // the benchmark continues with the operations that do fit.
    let steps = 18usize;
    let mut step_ms = Vec::new();
    let mut steps_ok = 0usize;
    let mut propagation_error: Option<String> = None;
    let mut vram_at_failure_mib: Option<f64> = None;
    for i in 0..steps {
        let idx = (i + 1) % 3;
        let (f, w, h, s) = &frames[idx];
        let v = PixelView::new(f, *w, *h, *s);
        let t0 = Instant::now();
        match sam.step_frame(&v, FrameIndex(i as u32 + 1)) {
            Ok((cand, _)) => {
                step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                if cand.is_some() {
                    steps_ok += 1;
                }
            }
            Err(e) => {
                propagation_error = Some(e.to_string());
                vram_at_failure_mib = vram_used_mib();
                break;
            }
        }
    }
    let propagation_completed = step_ms.len();
    step_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = if propagation_completed > 0 {
        step_ms[propagation_completed / 2]
    } else {
        0.0
    };
    let p95 = if propagation_completed > 0 {
        step_ms[(propagation_completed * 95).min(propagation_completed * 100 - 1) / 100]
    } else {
        0.0
    };
    let trace = sam.trace.clone();
    // Release the SAM session (its arena holds GiB-scale reserved memory)
    // before the detector phases so each measurement starts clean.
    drop(sam);

    // ---- Detector on CUDA + CPU, frames/s ---------------------------------
    let model = repo_root().join("models/detection/rfdetr-nano.onnx");
    let manifest = repo_root().join("models/detection/manifest.toml");
    let cfg = DetectorConfig {
        low_score_threshold: 0.3,
        selected_classes: (0..5).map(blurcue_domain::ClassId).collect(),
        merge_iou: 1.0,
        margin: 0.0,
        view_schedule: ViewSchedule::FullFrameOnly,
        high_score_threshold: 0.35,
        ..DetectorConfig::default()
    };
    let n_frames = 30usize;
    let mut cuda_detector = load_detector(&model, &manifest, DeviceChoice::Cuda { device_id: 0 })
        .expect("load CUDA detector");
    let mut out = Vec::new();
    let t0 = Instant::now();
    for i in 0..n_frames {
        out.clear();
        cuda_detector
            .detect_frame(
                &view0,
                blurcue_domain::FrameKey::new(blurcue_domain::SourceId(0), FrameIndex(i as u32)),
                &cfg,
                &mut out,
            )
            .expect("detect cuda");
    }
    let detector_cuda_ms = t0.elapsed().as_secs_f64() * 1000.0 / n_frames as f64;
    let det_report = cuda_detector.device_report().clone();

    let mut cpu_detector =
        load_detector(&model, &manifest, DeviceChoice::Cpu).expect("load CPU detector");
    let t0 = Instant::now();
    for i in 0..n_frames {
        out.clear();
        cpu_detector
            .detect_frame(
                &view0,
                blurcue_domain::FrameKey::new(blurcue_domain::SourceId(0), FrameIndex(i as u32)),
                &cfg,
                &mut out,
            )
            .expect("detect cpu");
    }
    let detector_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / n_frames as f64;

    // ---- Peak VRAM: detector only, SAM only, both resident ----------------
    // Each phase is best-effort: on a 12 GB card even session co-residency
    // can exceed the budget; every failure is recorded as a measured
    // limitation, never a panic.
    let mut both_resident_error: Option<String> = None;
    let mut sam_device_provider = String::from("(unavailable)");
    let mut sam_accelerated = false;

    let s1 = VramSampler::start();
    let peak_detector_only;
    match load_detector(&model, &manifest, DeviceChoice::Cuda { device_id: 0 }) {
        Ok(mut det_only) => {
            out.clear();
            let _ = det_only.detect_frame(
                &view0,
                blurcue_domain::FrameKey::new(blurcue_domain::SourceId(0), FrameIndex(0)),
                &cfg,
                &mut out,
            );
            std::thread::sleep(Duration::from_millis(300));
            peak_detector_only = s1.finish();
        }
        Err(e) => {
            peak_detector_only = s1.finish();
            both_resident_error = Some(format!("detector-only load failed: {e}"));
        }
    }

    let s2 = VramSampler::start();
    let peak_sam_only;
    match CudaSamSession::open_session(&pack_dir, 0) {
        Ok(mut sam2) => {
            sam_device_provider = sam2.device_report().actual_provider.clone();
            sam_accelerated = sam2.device_report().accelerated;
            let _ = sam2.prompt_on_frame(&view0, FrameIndex(0), &prompt);
            // Propagation may hit the 12 GB capacity limitation; VRAM is
            // still sampled.
            let _ = sam2.step_frame(
                &PixelView::new(&frames[1].0, frames[1].1, frames[1].2, frames[1].3),
                FrameIndex(1),
            );
            std::thread::sleep(Duration::from_millis(300));
            peak_sam_only = s2.finish();
            drop(sam2);
        }
        Err(e) => {
            peak_sam_only = s2.finish();
            both_resident_error = Some(format!("sam-only load failed: {e}"));
        }
    }

    // Both resident: the detector re-loads while a fresh SAM session holds
    // its weights (the realistic "detector + live mask" workload).
    let s3 = VramSampler::start();
    let peak_both;
    match CudaSamSession::open_session(&pack_dir, 0) {
        Ok(mut sam3) => {
            match load_detector(&model, &manifest, DeviceChoice::Cuda { device_id: 0 }) {
                Ok(mut det_both) => {
                    out.clear();
                    let _ = det_both.detect_frame(
                        &view0,
                        blurcue_domain::FrameKey::new(blurcue_domain::SourceId(0), FrameIndex(0)),
                        &cfg,
                        &mut out,
                    );
                    let _ = sam3.prompt_on_frame(&view0, FrameIndex(0), &prompt);
                    std::thread::sleep(Duration::from_millis(300));
                    peak_both = s3.finish();
                }
                Err(e) => {
                    peak_both = s3.finish();
                    both_resident_error =
                        Some(format!("detector load with SAM resident failed: {e}"));
                }
            }
        }
        Err(e) => {
            peak_both = s3.finish();
            both_resident_error = Some(format!("sam session with detector resident failed: {e}"));
        }
    }

    // ---- Receipt -----------------------------------------------------------
    let _ = writeln!(receipt, "  \"sam\": {{");
    let _ = writeln!(
        receipt,
        "    \"device\": {{\"requested\": \"cuda\", \"actual\": \"{}\", \"accelerated\": {}}},",
        sam_device_provider, sam_accelerated
    );
    let _ = writeln!(receipt, "    \"prompt_cold_ms\": {cold_ms:.1},");
    let _ = writeln!(receipt, "    \"prompt_warm_ms\": {warm_ms:.1},");
    let _ = writeln!(receipt, "    \"propagation_p50_ms\": {p50:.1},");
    let _ = writeln!(receipt, "    \"propagation_p95_ms\": {p95:.1},");
    let _ = writeln!(receipt, "    \"propagation_steps_attempted\": {steps},");
    let _ = writeln!(
        receipt,
        "    \"propagation_steps_completed\": {propagation_completed},"
    );
    let _ = writeln!(receipt, "    \"propagation_nonempty\": {steps_ok},");
    match (&propagation_error, vram_at_failure_mib) {
        (Some(err), Some(vram)) => {
            let err = sanitize_json_str(err);
            let _ = writeln!(
                receipt,
                "    \"propagation_capacity_limitation\": {{\"error\": \"{err}\", \"vram_used_at_failure_mib\": {vram:.0}, \"note\": \"bundle fixed bucket-16 profile: bundle-measured peak 11.94 GiB, object-count-independent; RTX 3060 12 GB usable ~11.5 GiB with display active\"}},"
            );
        }
        (Some(err), None) => {
            let err = sanitize_json_str(err);
            let _ = writeln!(
                receipt,
                "    \"propagation_capacity_limitation\": {{\"error\": \"{err}\"}},"
            );
        }
        (None, _) => {}
    }
    let _ = writeln!(
        receipt,
        "    \"trace\": {{\"bytes_h2d\": {}, \"bytes_d2h\": {}, \"frame_encodes\": {}, \"propagations\": {}, \"previews\": {}, \"commits\": {}, \"scatter_replaces\": {}}}",
        trace.bytes_h2d,
        trace.bytes_d2h,
        trace.frame_encodes,
        trace.propagations,
        trace.previews,
        trace.commits,
        trace.scatter_replaces
    );
    let _ = writeln!(receipt, "  }},");
    let _ = writeln!(receipt, "  \"detector\": {{");
    let _ = writeln!(
        receipt,
        "    \"device\": {{\"requested\": \"cuda\", \"actual\": \"{}\", \"accelerated\": {}}},",
        det_report.actual_provider, det_report.accelerated
    );
    let _ = writeln!(receipt, "    \"cuda_ms_per_frame\": {detector_cuda_ms:.1},");
    let _ = writeln!(receipt, "    \"cpu_ms_per_frame\": {detector_cpu_ms:.1}");
    let _ = writeln!(receipt, "  }},");
    let _ = writeln!(receipt, "  \"peak_dedicated_vram_mib\": {{");
    let _ = writeln!(receipt, "    \"detector_only\": {peak_detector_only:.0},");
    let _ = writeln!(receipt, "    \"sam_only\": {peak_sam_only:.0},");
    let _ = writeln!(receipt, "    \"both_resident\": {peak_both:.0}");
    match &both_resident_error {
        Some(e) => {
            let e = sanitize_json_str(e);
            let _ = writeln!(
                receipt,
                "  }},\n  \"co_residency_limitation\": {{\"error\": \"{e}\", \"note\": \"12 GiB card: SAM session + CUDA detector cannot always be co-resident; the app serializes sessions per device\"}}\n}}"
            );
        }
        None => {
            let _ = writeln!(receipt, "  }}");
            receipt.push_str("}\n");
        }
    }

    let out_path = out_dir().join("windows-cuda-benchmark.json");
    std::fs::write(&out_path, &receipt).unwrap();
    println!("{receipt}");
    println!("receipt written to {}", out_path.display());
}

use std::fmt::Write as _;

/// JSON-string sanitize for embedded ORT error text (backslashes, quotes,
/// control newlines).
fn sanitize_json_str(s: &str) -> String {
    s.replace('\\', "/")
        .replace('"', "'")
        .replace(['\n', '\r', '\t'], " ")
}
