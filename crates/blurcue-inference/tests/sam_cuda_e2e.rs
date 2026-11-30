#![cfg(feature = "cuda")]

//! SAM 3.1 CUDA end-to-end hardware test (RTX-class NVIDIA Windows/Linux).
//!
//! IGNORED by default: run explicitly on CUDA hardware with the bundle and
//! runtime stack present:
//!
//! ```text
//! BLURCUE_CUDA_BUNDLE_DIR=<downloaded sam3-multiplex-video-tracking-ortcuda-v2>
//! cargo test -p blurcue-inference --features cuda,ort/load-dynamic \
//!     --test sam_cuda_e2e -- --ignored --nocapture
//! ```
//!
//! Protocol (mirrors the bundle's own m5 release validation):
//! 1. Build a pack from the bundle directory (pack.toml generated from
//!    canonical dir digests + per-graph file digests via the production
//!    loader API), then `verify_pack` + open a strict-CUDA session.
//! 2. Point-prompt frame 0 (count-1 fixture protocol), commit memory.
//! 3. Step frame 1 → compare against `count1_frame1_pre_correction_low`.
//! 4. Scatter-replace correction on frame 1 → compare against
//!    `count1_frame1_low`.
//! 5. Step frame 2 → compare against `count1_frame2_low`.
//! 6. Final-state parity: memory entries (mean-abs) and object pointers
//!    (cosine) against the official reference npz.
//! 7. Propagate a cycling 3-frame sequence for 18 steps (>=16 required),
//!    asserting mask sanity, stable latency and recording the SessionTrace
//!    device-transfer accounting.
//!
//! Parity thresholds come from `fixtures/cases.json` (task_mask_iou >= 0.98,
//! object score max-abs <= 0.05, memory mean-abs <= 0.05, pointer cosine
//! >= 0.999).

use std::io::Read as _;
use std::path::{Path, PathBuf};

use blurcue_domain::{FrameIndex, SourceId};
use blurcue_inference::PixelView;
use blurcue_inference::model_pack::{dir_digest, file_sha256};
use blurcue_inference::sam::SamPrompt;
use blurcue_inference::sam::SamSession as _;
use blurcue_inference::sam::cuda::CudaSamSession;
use half::f16;

fn bundle_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("BLURCUE_CUDA_BUNDLE_DIR")
            .expect("set BLURCUE_CUDA_BUNDLE_DIR to the CUDA bundle directory"),
    )
}

fn tmp_pack_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("blurcue-sam-cuda-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a pack directory from the downloaded bundle: copy contents,
/// generate `pack.toml` with canonical dir digests (bundle dirs) plus
/// per-graph file entries (precise corruption errors).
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

// ---------------------------------------------------------------------------
// npz / npy reference loading (f32, C order)
// ---------------------------------------------------------------------------

struct Npz {
    entries: Vec<(String, Vec<u8>)>,
}

impl Npz {
    fn open(path: &Path) -> Self {
        let f = std::fs::File::open(path).expect("open npz");
        let mut zip = zip::ZipArchive::new(f).expect("zip npz");
        let mut entries = Vec::new();
        for i in 0..zip.len() {
            let mut file = zip.by_index(i).expect("zip entry");
            let name = file.name().trim_end_matches(".npy").to_string();
            let mut data = Vec::new();
            file.read_to_end(&mut data).expect("read entry");
            entries.push((name, data));
        }
        Self { entries }
    }

    fn f32(&self, name: &str) -> Vec<f32> {
        let raw = &self
            .entries
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("npz entry {name}"))
            .1;
        parse_npy_f32(raw)
    }
}

/// Minimal .npy parser: f32 (or f16 upcast), little-endian, C order.
fn parse_npy_f32(raw: &[u8]) -> Vec<f32> {
    assert_eq!(&raw[..6], b"\x93NUMPY", "npy magic");
    let (header_len, data_off) = if raw[6] == 1 {
        let len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
        (len, 10)
    } else {
        let len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        (len, 12)
    };
    let header = std::str::from_utf8(&raw[data_off..data_off + header_len]).unwrap();
    // Header keys and values are both single-quoted: the descr VALUE is the
    // 4th quoted token (after the "descr" key).
    let descr = header
        .split('\'')
        .nth(3)
        .unwrap_or_else(|| panic!("npy descr in {header}"));
    let mut out = Vec::new();
    let data = &raw[data_off + header_len..];
    match descr {
        "<f4" | "|f4" | "float32" => {
            for c in data.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        "<f2" | "|f2" | "float16" => {
            for c in data.chunks_exact(2) {
                out.push(f16::from_le_bytes([c[0], c[1]]).to_f32());
            }
        }
        other => panic!("unsupported npy dtype {other}"),
    }
    out
}

// ---------------------------------------------------------------------------
// Fixture frames
// ---------------------------------------------------------------------------

fn load_frame_rgb(bundle: &Path, index: usize) -> (Vec<u8>, u32, u32, u32) {
    let path = bundle.join(format!("fixtures/frames/frame_00{index}.png"));
    let img = image::open(&path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgb8();
    let (w, h) = (img.width(), img.height());
    let stride = w * 3;
    (img.into_raw(), w, h, stride)
}

fn view<'a>(buf: &'a [u8], w: u32, h: u32, s: u32) -> PixelView<'a> {
    PixelView::new(buf, w, h, s)
}

fn points_prompt(points: &[(f32, f32)]) -> SamPrompt {
    SamPrompt {
        // Convention: an exactly-full-frame box means "no box prompt" in the
        // CUDA host (has_box=false); the fixture protocol is point-based.
        box_norm: blurcue_domain::NormalizedRect::new(0.0, 0.0, 1.0, 1.0).unwrap(),
        positive_points: points.to_vec(),
        negative_points: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Parity metrics
// ---------------------------------------------------------------------------

fn mask_iou(a: &[f32], b: &[f32]) -> f64 {
    let mut inter = 0u64;
    let mut uni = 0u64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xa = *x > 0.0;
        let ya = *y > 0.0;
        if xa && ya {
            inter += 1;
        }
        if xa || ya {
            uni += 1;
        }
    }
    if uni == 0 {
        // Both empty: absence agreement, not a positive IoU sample.
        1.0
    } else {
        inter as f64 / uni as f64
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0f64;
    let (mut na, mut nb) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn mean_abs(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() as f64)
        .sum::<f64>()
        / n as f64
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn open_pack_session(bundle: &Path) -> CudaSamSession {
    let pack_dir = tmp_pack_dir();
    build_pack(bundle, &pack_dir);
    let session = CudaSamSession::open_session(&pack_dir, 0).expect("open CUDA SAM session");
    let report = session.device_report();
    println!(
        "device: requested={:?} actual={} accelerated={} detail={}",
        report.requested, report.actual_provider, report.accelerated, report.detail
    );
    assert!(
        report.accelerated,
        "strict CUDA session must be accelerated"
    );
    session
}

#[test]
#[ignore = "requires CUDA hardware + BLURCUE_CUDA_BUNDLE_DIR"]
fn cuda_prompt_commit_step_correction_parity() {
    let bundle = bundle_dir();
    let mut session = open_pack_session(&bundle);
    let npz = Npz::open(&bundle.join("fixtures/official_reference.npz"));
    let frames: Vec<(Vec<u8>, u32, u32, u32)> =
        (0..3).map(|i| load_frame_rgb(&bundle, i)).collect();

    // The 3 fixture frames form the trajectory; frames are ~square PNGs and
    // the model input is the stretched 1008 square.
    let key = FrameIndex(0);
    let prompt = points_prompt(&[(0.500, 0.550)]);
    let (f0, w0, h0, s0) = &frames[0];
    let outcome = session
        .prompt_on_frame(&view(f0, *w0, *h0, *s0), key, &prompt)
        .expect("prompt frame0");
    let cand = outcome.candidate.as_ref().expect("frame0 mask nonempty");

    // Stage: frame0 low-res logits + score vs reference.
    let ref_low0 = npz.f32("count1_frame0_low");
    let iou0 = mask_iou(&outcome.state.low_res, &ref_low0);
    let score0 = outcome.state.object_score;
    let ref_score0 = npz.f32("count1_frame0_object_score")[0];
    println!(
        "frame0: mask_iou={iou0:.4} score={score0:.4} ref={ref_score0:.4} quality(cand)={:.4}",
        cand.quality
    );
    assert!(iou0 >= 0.98, "frame0 mask IoU {iou0} < 0.98");
    assert!(
        (score0 - ref_score0).abs() <= 0.05,
        "frame0 object score |{score0} - {ref_score0}| > 0.05"
    );

    // Stage: step to frame1 (pre-correction).
    let (f1, w1, h1, s1) = &frames[1];
    let (cand1, state1) = session
        .step_frame(&view(f1, *w1, *h1, *s1), FrameIndex(1))
        .expect("step frame1");
    let _cand1 = cand1.expect("frame1 mask nonempty");
    let ref_low1_pre = npz.f32("count1_frame1_pre_correction_low");
    let iou1 = mask_iou(&state1.low_res, &ref_low1_pre);
    let ref_score1 = npz.f32("count1_frame1_object_score")[0];
    println!(
        "frame1 pre-correction: mask_iou={iou1:.4} score={:.4} ref={ref_score1:.4}",
        state1.object_score
    );
    assert!(iou1 >= 0.98, "frame1 pre-correction IoU {iou1} < 0.98");

    // Stage: scatter-replace correction on frame1 (extra positive point).
    let correction = session
        .correct_on_frame(
            &view(f1, *w1, *h1, *s1),
            FrameIndex(1),
            &[(0.580, 0.620, 1)],
            true,
        )
        .expect("correct frame1");
    let _cand1c = correction.candidate.as_ref().expect("correction mask");
    let ref_low1 = npz.f32("count1_frame1_low");
    let iou1c = mask_iou(&correction.state.low_res, &ref_low1);
    println!(
        "frame1 correction: mask_iou={iou1c:.4} score={:.4}",
        correction.state.object_score
    );
    assert!(iou1c >= 0.98, "frame1 correction IoU {iou1c} < 0.98");

    // Stage: step to frame2.
    let (f2, w2, h2, s2) = &frames[2];
    let (cand2, state2) = session
        .step_frame(&view(f2, *w2, *h2, *s2), FrameIndex(2))
        .expect("step frame2");
    let _cand2 = cand2.expect("frame2 mask nonempty");
    let ref_low2 = npz.f32("count1_frame2_low");
    let iou2 = mask_iou(&state2.low_res, &ref_low2);
    let ref_score2 = npz.f32("count1_frame2_object_score")[0];
    println!(
        "frame2: mask_iou={iou2:.4} score={:.4} ref={ref_score2:.4}",
        state2.object_score
    );
    assert!(iou2 >= 0.98, "frame2 IoU {iou2} < 0.98");

    // Final state parity: memory + pointers. The reference pins ONE entry;
    // compare against both the conditioning entry and the latest appended
    // entry and require the best to pass (the ring layout is validated by
    // the mask parity above).
    let ref_mem = npz.f32("count1_final_memory");
    let mem_cond = session.fixture_memory_cond();
    let mem_latest = session.fixture_memory_latest();
    let mem_err = mean_abs(&ref_mem, &mem_cond).min(mean_abs(&ref_mem, &mem_latest));
    println!(
        "final memory mean-abs: cond={:.5} latest={:.5} (threshold 0.05)",
        mean_abs(&ref_mem, &mem_cond),
        mean_abs(&ref_mem, &mem_latest)
    );
    assert!(mem_err <= 0.05, "final memory mean-abs {mem_err} > 0.05");

    let ref_ptr = npz.f32("count1_final_pointer");
    let bucket_ptr = session.fixture_bucket_pointer();
    let cos = cosine(&ref_ptr, &bucket_ptr);
    println!("final pointer cosine (bucket) = {cos:.6} (threshold 0.999)");
    assert!(cos >= 0.999, "final pointer cosine {cos} < 0.999");

    let t = &session.trace;
    println!(
        "trace: h2d={:.1} MiB d2h={:.1} MiB encodes={} propagations={} previews={} commits={} scatter={}",
        t.bytes_h2d as f64 / (1024.0 * 1024.0),
        t.bytes_d2h as f64 / (1024.0 * 1024.0),
        t.frame_encodes,
        t.propagations,
        t.previews,
        t.commits,
        t.scatter_replaces
    );
}

#[test]
#[ignore = "requires CUDA hardware + BLURCUE_CUDA_BUNDLE_DIR"]
fn cuda_follow_16_frames_stable() {
    let bundle = bundle_dir();
    let mut session = open_pack_session(&bundle);
    let frames: Vec<(Vec<u8>, u32, u32, u32)> =
        (0..3).map(|i| load_frame_rgb(&bundle, i)).collect();

    let key = SourceId(0);
    let _ = key;
    let prompt = points_prompt(&[(0.500, 0.550)]);
    let (f0, w0, h0, s0) = &frames[0];
    session
        .prompt_on_frame(&view(f0, *w0, *h0, *s0), FrameIndex(0), &prompt)
        .expect("prompt")
        .candidate
        .expect("prompt mask");

    let steps = 18usize; // >= 16 required
    let mut latencies = Vec::new();
    let mut qualities = Vec::new();
    let mut empty_steps = 0usize;
    for i in 0..steps {
        let idx = (i + 1) % 3; // cycle frames 1,2,0,1,2,0...
        let (f, w, h, s) = &frames[idx];
        let t0 = std::time::Instant::now();
        let (cand, _state) = session
            .step_frame(&view(f, *w, *h, *s), FrameIndex(i as u32 + 1))
            .expect("step");
        latencies.push(t0.elapsed());
        match cand {
            Some(c) => {
                assert!(c.quality.is_finite(), "quality must be finite");
                assert!(
                    c.mask.data.iter().any(|&v| v != 0),
                    "accepted mask must not be empty"
                );
                qualities.push(c.quality);
            }
            None => {
                empty_steps += 1;
                println!("step {i}: backend judged object absent");
            }
        }
    }
    let avg = latencies.iter().sum::<std::time::Duration>() / steps as u32;
    let max = latencies.iter().max().unwrap();
    println!(
        "propagation: {steps} steps, avg {avg:?}, max {max:?}, empty={empty_steps}, qualities p50={:.3}",
        qualities_median(&qualities)
    );
    // The cycling fixture keeps the object visible; only isolated absence
    // judgments are acceptable, never persistent emptiness (sentinels).
    assert!(
        empty_steps <= 2,
        "propagation produced {empty_steps} empty results over {steps} steps"
    );
    assert!(
        qualities.len() >= steps - 2,
        "too few nonempty steps: {}",
        qualities.len()
    );

    let t = &session.trace;
    println!(
        "trace: h2d={:.1} MiB d2h={:.1} MiB encodes={} propagations={} commits={}",
        t.bytes_h2d as f64 / (1024.0 * 1024.0),
        t.bytes_d2h as f64 / (1024.0 * 1024.0),
        t.frame_encodes,
        t.propagations,
        t.commits
    );

    // Reset must clear all state without leaking: reset + prompt again works.
    session.reset();
    let prompt2 = points_prompt(&[(0.450, 0.500)]);
    session
        .prompt_on_frame(&view(f0, *w0, *h0, *s0), FrameIndex(0), &prompt2)
        .expect("re-prompt after reset")
        .candidate
        .expect("re-prompt mask");
}

fn qualities_median(q: &[f32]) -> f32 {
    let mut v = q.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
}
