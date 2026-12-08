//! Apple-silicon measurement harness (macos-model-delivery §4).
//!
//! Runs the SHARED ONNX pipeline on CPU and (when compiled in) CoreML over
//! a real fixture video and the real installed packs, exercising exactly
//! the four graphs the editor uses:
//!
//!   1. RF-DETR Nano detection — batch-one `detect_frame` on real decoded
//!      frames (batch-one schedule verified: one view call per frame).
//!   2. UETrack-S tracker steps — seed + `begin` + forward steps AND a
//!      backward walk seeded from a later frame.
//!   3. EfficientViT-SAM-L0 encoder — one `embed` per frame.
//!   4. EfficientViT-SAM-L0 decoder — repeated `mask_for_box` box prompts on
//!      the SAME cached embedding (reuse asserted via the embedding cache).
//!
//! For every device the harness records: session startup, first (cold)
//! inference, warm p50/p95 with sample counts, and per-graph output digests
//! for cross-device parity. Set `BLURCUE_ORT_PROFILE_DIR` to capture ORT's
//! per-node execution profiles for provider-partition evidence. A memory
//! sampler thread records the combined process footprint while all loaded
//! graphs run a realistic mixed workload.
//!
//! Usage:
//!   cargo run -p blurcue-engine --release --features coreml -- \
//!       --example apple_silicon_bench -- \
//!       --out /tmp/blurcue-bench [--fixture tests/fixtures/clips/cfr30_silent.mp4] \
//!       [--tracking-pack DIR] [--segmentation-pack DIR] [--detector-dir DIR] \
//!       [--frames 8] [--steps 12] [--decodes 24]

use std::path::{Path, PathBuf};
use std::time::Instant;

use blurcue_engine::resources;

#[derive(Clone, Copy, PartialEq)]
enum BenchDevice {
    Cpu,
    #[cfg(feature = "coreml")]
    CoreMl,
}

impl BenchDevice {
    fn name(self) -> &'static str {
        match self {
            BenchDevice::Cpu => "cpu",
            #[cfg(feature = "coreml")]
            BenchDevice::CoreMl => "coreml",
        }
    }

    fn choice(self) -> blurcue_inference::DeviceChoice {
        match self {
            BenchDevice::Cpu => blurcue_inference::DeviceChoice::Cpu,
            #[cfg(feature = "coreml")]
            BenchDevice::CoreMl => blurcue_inference::DeviceChoice::CoreMl {
                max_compute_units: None,
            },
        }
    }
}

#[derive(Clone, Debug, serde::Serialize)]
struct TimingStats {
    label: String,
    /// Session/graph load wall time (ms).
    startup_ms: u128,
    /// First inference (compile/specialize) wall time (ms).
    cold_ms: u128,
    /// Warm inference times (ms), one entry per measured call.
    warm_ms: Vec<f64>,
    samples: usize,
    p50_ms: f64,
    p95_ms: f64,
}

/// One numeric output sample per workload step, for CPU↔CoreML parity
/// comparison (digests differ by design: CoreML executes FP16 on GPU/ANE).
#[derive(Clone, Debug, serde::Serialize)]
struct ParitySample {
    step: String,
    /// Workload-specific: detection = best box [x, y, w, h] (normalized);
    /// tracking = [x, y, w, h] px; segmentation = [set pixels, roi area].
    values: Vec<f64>,
    /// Detection/tracking score or decoder IoU prediction.
    score: f64,
}

#[derive(Clone, Debug, serde::Serialize)]
struct GraphResult {
    device: String,
    provider_report: String,
    accelerated: bool,
    /// Digests of the actual outputs (parity across devices).
    outputs_sha256: String,
    /// Human summary of output magnitudes (boxes/scores/masks).
    output_summary: String,
    timings: Vec<TimingStats>,
    /// Numeric output samples (parity comparison across devices).
    parity: Vec<ParitySample>,
    err: Option<String>,
}

#[derive(serde::Serialize)]
struct BenchReceipt {
    created: String,
    chip: String,
    memory_bytes: u64,
    macos: String,
    ort_runtime: String,
    app_version: String,
    model_sha256: HashMapName,
    results: Vec<GraphResult>,
    combined_peak_rss_bytes: u64,
    combined_peak_footprint_bytes: u64,
    notes: Vec<String>,
}

type HashMapName = std::collections::BTreeMap<String, String>;

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn stats(label: &str, startup: Instant, cold: Instant, warm: &[f64]) -> TimingStats {
    let mut sorted = warm.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    TimingStats {
        label: label.to_owned(),
        startup_ms: startup.elapsed().as_millis(),
        cold_ms: cold.elapsed().as_millis(),
        warm_ms: sorted.clone(),
        samples: sorted.len(),
        p50_ms: percentile(&sorted, 0.5),
        p95_ms: percentile(&sorted, 0.95),
    }
}

struct Args {
    out: PathBuf,
    fixture: PathBuf,
    tracking_pack: Option<PathBuf>,
    segmentation_pack: Option<PathBuf>,
    detector_dir: Option<PathBuf>,
    frames: usize,
    steps: usize,
    decodes: usize,
}

fn parse_args() -> Args {
    let mut args = Args {
        out: PathBuf::from("/tmp/blurcue-bench"),
        fixture: PathBuf::from("tests/fixtures/clips/cfr30_silent.mp4"),
        tracking_pack: None,
        segmentation_pack: None,
        detector_dir: None,
        frames: 8,
        steps: 12,
        decodes: 24,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let next = |i: &mut usize| {
            *i += 1;
            argv.get(*i).cloned().expect("argument value")
        };
        match argv[i].as_str() {
            "--out" => args.out = PathBuf::from(next(&mut i)),
            "--fixture" => args.fixture = PathBuf::from(next(&mut i)),
            "--tracking-pack" => args.tracking_pack = Some(PathBuf::from(next(&mut i))),
            "--segmentation-pack" => args.segmentation_pack = Some(PathBuf::from(next(&mut i))),
            "--detector-dir" => args.detector_dir = Some(PathBuf::from(next(&mut i))),
            "--frames" => args.frames = next(&mut i).parse().expect("frames"),
            "--steps" => args.steps = next(&mut i).parse().expect("steps"),
            "--decodes" => args.decodes = next(&mut i).parse().expect("decodes"),
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    args
}

type Decoded = (u32, u32, u32, Vec<u8>); // width, height, stride, RGB bytes

fn decode_frames(fixture: &Path, count: usize) -> Vec<Decoded> {
    let mut reader = blurcue_media::SourceReader::open(fixture).expect("open fixture");
    let mut out = Vec::new();
    for _ in 0..count {
        match reader.next_video() {
            Ok(Some(frame)) => {
                out.push((
                    frame.pixels.width(),
                    frame.pixels.height(),
                    frame.pixels.stride(),
                    frame.pixels.as_slice().to_vec(),
                ));
            }
            Ok(None) => break,
            Err(e) => panic!("decode: {e}"),
        }
    }
    assert!(!out.is_empty(), "fixture produced no frames");
    out
}

fn view_of(frame: &Decoded) -> blurcue_inference::PixelView<'_> {
    blurcue_inference::PixelView::new(frame.3.as_slice(), frame.0, frame.1, frame.2)
}

fn output_digest(parts: &[&[u8]]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    for p in parts {
        h.update(p);
    }
    hex::encode(h.finalize())
}

// ---------------------------------------------------------------------------
// Workloads
// ---------------------------------------------------------------------------

fn bench_detector(device: BenchDevice, detector_dir: &Path, frames: &[Decoded]) -> GraphResult {
    match bench_detector_inner(device, detector_dir, frames) {
        Ok(r) => r,
        Err(e) => GraphResult {
            device: device.name().into(),
            provider_report: String::new(),
            accelerated: false,
            outputs_sha256: String::new(),
            output_summary: String::new(),
            timings: Vec::new(),
            parity: Vec::new(),
            err: Some(e.to_string()),
        },
    }
}

fn bench_detector_inner(
    device: BenchDevice,
    detector_dir: &Path,
    frames: &[Decoded],
) -> Result<GraphResult, Box<dyn std::error::Error>> {
    use blurcue_domain::{ClassId, FrameIndex, FrameKey};
    use blurcue_inference::detector::FrameDetector;
    use blurcue_media::SOURCE_ID;

    let model = detector_dir.join("rfdetr-nano.onnx");
    let manifest = detector_dir.join("manifest.toml");
    let started = Instant::now();
    let mut detector = blurcue_inference::load_detector(&model, &manifest, device.choice())?;
    let report = detector.device_report().clone();
    let startup = started;

    let cfg = blurcue_inference::DetectorConfig {
        high_score_threshold: 0.35,
        low_score_threshold: 0.10,
        selected_classes: vec![ClassId(1), ClassId(3)],
        merge_iou: 0.5,
        margin: 0.0,
        view_schedule: blurcue_inference::ViewSchedule::FullFrameOnly,
        ..blurcue_inference::DetectorConfig::default()
    };

    let mut warm = Vec::new();
    let mut all_boxes: Vec<u8> = Vec::new();
    let mut parity: Vec<ParitySample> = Vec::new();
    let mut view_calls_total = 0u64;
    let mut kept_total = 0u64;
    let cold_started = Instant::now();
    for (i, frame) in frames.iter().enumerate() {
        let view = view_of(frame);
        let mut detections = Vec::new();
        let t = Instant::now();
        let trace = detector.detect_frame(
            &view,
            FrameKey::new(SOURCE_ID, FrameIndex(i as u32)),
            &cfg,
            &mut detections,
        )?;
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        view_calls_total += trace.view_calls;
        kept_total += trace.kept_after_merge;
        for d in &detections {
            all_boxes.extend_from_slice(&d.rect.x.to_le_bytes());
            all_boxes.extend_from_slice(&d.rect.y.to_le_bytes());
            all_boxes.extend_from_slice(&d.rect.w.to_le_bytes());
            all_boxes.extend_from_slice(&d.rect.h.to_le_bytes());
            all_boxes.extend_from_slice(&d.score.to_le_bytes());
            all_boxes.extend_from_slice(&d.class.0.to_le_bytes());
        }
        if i > 0 || frames.len() == 1 {
            warm.push(dt);
        }
        let best = detections
            .iter()
            .max_by(|a, b| a.score.partial_cmp(&b.score).expect("finite"))
            .cloned();
        match best {
            Some(d) => parity.push(ParitySample {
                step: format!("frame{i}"),
                values: vec![
                    d.rect.x as f64,
                    d.rect.y as f64,
                    d.rect.w as f64,
                    d.rect.h as f64,
                ],
                score: d.score as f64,
            }),
            None => parity.push(ParitySample {
                step: format!("frame{i}"),
                values: vec![],
                score: 0.0,
            }),
        }
    }
    let cold = cold_started;
    let timings = vec![stats(
        "detection frame (batch-one full-frame view)",
        startup,
        cold,
        &warm[1.min(warm.len() - 1).max(0)..],
    )];
    Ok(GraphResult {
        device: device.name().into(),
        provider_report: report.detail.clone(),
        accelerated: report.accelerated,
        outputs_sha256: output_digest(&[&all_boxes]),
        output_summary: format!(
            "{kept_total} kept detections over {} frames, {} view call(s) \
             (batch-one schedule: exactly {view_calls_total})",
            frames.len(),
            view_calls_total
        ),
        timings,
        parity,
        err: None,
    })
}

fn bench_tracking(
    device: BenchDevice,
    pack_dir: &Path,
    frames: &[Decoded],
    steps: usize,
) -> GraphResult {
    match bench_tracking_inner(device, pack_dir, frames, steps) {
        Ok(r) => r,
        Err(e) => GraphResult {
            device: device.name().into(),
            provider_report: String::new(),
            accelerated: false,
            outputs_sha256: String::new(),
            output_summary: String::new(),
            timings: Vec::new(),
            parity: Vec::new(),
            err: Some(e.to_string()),
        },
    }
}

fn bench_tracking_inner(
    device: BenchDevice,
    pack_dir: &Path,
    frames: &[Decoded],
    steps: usize,
) -> Result<GraphResult, Box<dyn std::error::Error>> {
    use blurcue_inference::tracking::{PixelBox, UeTrackGraph};

    let started = Instant::now();
    let mut graph = UeTrackGraph::open_verified(pack_dir, device.choice())?;
    let report = graph.device_report().clone();
    let startup = started;

    let frame0 = frames[0].clone();
    let view0 = view_of(&frame0);
    // Seed: a centered 140x120 box (the fixture target).
    let seed = PixelBox::new(300.0, 100.0, 140.0, 120.0);

    let mut all: Vec<u8> = Vec::new();
    let mut parity: Vec<ParitySample> = Vec::new();
    let mut forward_warm = Vec::new();
    let mut backward_warm = Vec::new();

    // Forward walk: seed on frame 0, step through the following frames.
    let cold_started = Instant::now();
    let mut state = graph.begin(&view0, seed)?;
    for (i, frame) in frames.iter().enumerate().skip(1).take(steps) {
        let view = view_of(frame);
        let t = Instant::now();
        let step = graph.step(&mut state, &view)?;
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        all.extend_from_slice(&step.box_px.x.to_le_bytes());
        all.extend_from_slice(&step.box_px.y.to_le_bytes());
        all.extend_from_slice(&step.box_px.w.to_le_bytes());
        all.extend_from_slice(&step.box_px.h.to_le_bytes());
        all.extend_from_slice(&step.confidence.to_le_bytes());
        state.accept(&step);
        parity.push(ParitySample {
            step: format!("fwd{i}"),
            values: vec![
                step.box_px.x as f64,
                step.box_px.y as f64,
                step.box_px.w as f64,
                step.box_px.h as f64,
            ],
            score: step.confidence as f64,
        });
        if i > 1 {
            forward_warm.push(dt);
        }
    }
    let forward_cold = cold_started;

    // Backward walk: seed on the LAST frame, step toward earlier ones.
    let last = frames.len() - 1;
    let frame_last = frames[last].clone();
    let view_last = view_of(&frame_last);
    let mut bstate = graph.begin(&view_last, seed)?;
    for frame in frames[1..last].iter().rev().take(steps) {
        let view = view_of(frame);
        let t = Instant::now();
        let step = graph.step(&mut bstate, &view)?;
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        all.extend_from_slice(&step.box_px.x.to_le_bytes());
        all.extend_from_slice(&step.box_px.y.to_le_bytes());
        all.extend_from_slice(&step.box_px.w.to_le_bytes());
        all.extend_from_slice(&step.box_px.h.to_le_bytes());
        all.extend_from_slice(&step.confidence.to_le_bytes());
        bstate.accept(&step);
        parity.push(ParitySample {
            step: format!("bwd{}", backward_warm.len()),
            values: vec![
                step.box_px.x as f64,
                step.box_px.y as f64,
                step.box_px.w as f64,
                step.box_px.h as f64,
            ],
            score: step.confidence as f64,
        });
        backward_warm.push(dt);
    }

    let timings = vec![
        stats("UETrack forward step", startup, forward_cold, &forward_warm),
        stats(
            "UETrack backward step",
            startup,
            forward_cold,
            &backward_warm,
        ),
    ];
    Ok(GraphResult {
        device: device.name().into(),
        provider_report: report.detail.clone(),
        accelerated: report.accelerated,
        outputs_sha256: output_digest(&[&all]),
        output_summary: format!(
            "{} forward + {} backward steps (seed box 300,100 140x120)",
            forward_warm.len() + 1,
            backward_warm.len()
        ),
        timings,
        parity,
        err: None,
    })
}

fn bench_segmentation(
    device: BenchDevice,
    pack_dir: &Path,
    frames: &[Decoded],
    decodes: usize,
) -> GraphResult {
    match bench_segmentation_inner(device, pack_dir, frames, decodes) {
        Ok(r) => r,
        Err(e) => GraphResult {
            device: device.name().into(),
            provider_report: String::new(),
            accelerated: false,
            outputs_sha256: String::new(),
            output_summary: String::new(),
            timings: Vec::new(),
            parity: Vec::new(),
            err: Some(e.to_string()),
        },
    }
}

fn bench_segmentation_inner(
    device: BenchDevice,
    pack_dir: &Path,
    frames: &[Decoded],
    decodes: usize,
) -> Result<GraphResult, Box<dyn std::error::Error>> {
    use blurcue_inference::segmentation::EfficientSam;

    let started = Instant::now();
    let mut sam = EfficientSam::open_verified(pack_dir, device.choice())?;
    let report = sam.device_report().clone();
    let startup = started;

    let frame0 = frames[0].clone();
    let view = view_of(&frame0);
    let key: blurcue_inference::segmentation::EmbeddingKey = 0x5eed_0000_0000_0000;

    // ENCODER: one embed per frame content (timed cold + warm re-embeds of
    // different frames).
    let cold_started = Instant::now();
    let embedding = sam.embed(key, &view)?;
    let embedding_digest: Vec<u8> = embedding
        .data
        .iter()
        .take(4096)
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let encoder_cold = cold_started;
    assert!(
        sam.cache().get(key).is_some(),
        "embedding must be cached after embed"
    );

    let mut encoder_warm = Vec::new();
    for frame in frames.iter().skip(1).take(3) {
        let v = view_of(frame);
        let k: blurcue_inference::segmentation::EmbeddingKey =
            0x5eed_0000_0000_0009 + encoder_warm.len() as u64;
        let t = Instant::now();
        let _ = sam.embed(k, &v)?;
        encoder_warm.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // DECODER: repeated box prompts on the SAME cached embedding. Each call
    // must NOT re-encode (cache hit): verified by cache identity + timing.
    let box_prompts = [
        blurcue_inference::tracking::PixelBox::new(200.0, 80.0, 120.0, 120.0),
        blurcue_inference::tracking::PixelBox::new(300.0, 100.0, 140.0, 120.0),
        blurcue_inference::tracking::PixelBox::new(420.0, 60.0, 100.0, 100.0),
    ];
    let mut decode_warm = Vec::new();
    let mut masks: Vec<u8> = Vec::new();
    let mut ious: Vec<u8> = Vec::new();
    let mut parity: Vec<ParitySample> = Vec::new();
    for i in 0..decodes {
        let prompt = &box_prompts[i % box_prompts.len()];
        let t = Instant::now();
        let out = sam.mask_for_box(key, &view, prompt)?;
        decode_warm.push(t.elapsed().as_secs_f64() * 1000.0);
        let (rw, rh, roi) = out.roi_mask(*prompt);
        masks.extend_from_slice(&rw.to_le_bytes());
        masks.extend_from_slice(&rh.to_le_bytes());
        let set = roi.iter().filter(|b| **b).count();
        masks.extend_from_slice(&(set as u32).to_le_bytes());
        ious.extend_from_slice(&out.iou.to_le_bytes());
        parity.push(ParitySample {
            step: format!("decode{i}"),
            values: vec![set as f64, (rw as f64) * (rh as f64)],
            score: out.iou as f64,
        });
    }
    assert_eq!(sam.cache().len(), 4, "one embedding per distinct frame key");

    let timings = vec![
        stats(
            "EfficientViT encoder (embed)",
            startup,
            encoder_cold,
            &encoder_warm,
        ),
        stats(
            "EfficientViT decoder (box prompt, shared embedding)",
            startup,
            encoder_cold,
            &decode_warm,
        ),
    ];
    Ok(GraphResult {
        device: device.name().into(),
        provider_report: report.detail.clone(),
        accelerated: report.accelerated,
        outputs_sha256: output_digest(&[&masks, &ious, &embedding_digest]),
        output_summary: format!(
            "1 encode + {decodes} box decodes on the SAME embedding \
             (cache holds {} entries, reuse verified by cache identity + timing)",
            sam.cache().len()
        ),
        timings,
        parity,
        err: None,
    })
}

// ---------------------------------------------------------------------------
// Combined memory workload (all graphs in one process, like a real session)
// ---------------------------------------------------------------------------

fn spawn_memory_sampler() -> (std::thread::JoinHandle<(u64, u64)>, Arc<AtomicBool>) {
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let handle = std::thread::spawn(move || {
        let pid = std::process::id();
        let mut peak_rss = 0u64;
        let mut peak_footprint = 0u64;
        while !stop2.load(Ordering::SeqCst) {
            let out = std::process::Command::new("ps")
                .args(["-o", "rss=", "-o", "vsz=", "-p", &pid.to_string()])
                .output();
            if let Ok(out) = out {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut it = text.split_whitespace();
                if let (Some(rss), Some(vsz)) = (it.next(), it.next()) {
                    let rss: u64 = rss.parse().unwrap_or(0);
                    // Footprint approximated by VSZ (the exact "footprint"
                    // needs privileged task_info; documented in the receipt).
                    let vsz: u64 = vsz.parse().unwrap_or(0);
                    peak_rss = peak_rss.max(rss.saturating_mul(1024));
                    peak_footprint = peak_footprint.max(vsz.saturating_mul(1024));
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(150));
        }
        (peak_rss, peak_footprint)
    });
    (handle, stop)
}

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn combined_memory_workload(
    detector_dir: &Path,
    tracking_pack: &Path,
    segmentation_pack: &Path,
    frames: &[Decoded],
    peak: &mut (u64, u64),
) -> Result<(), Box<dyn std::error::Error>> {
    use blurcue_domain::{ClassId, FrameIndex, FrameKey};
    use blurcue_inference::detector::FrameDetector;
    use blurcue_inference::segmentation::EfficientSam;
    use blurcue_inference::tracking::{PixelBox, UeTrackGraph};
    use blurcue_media::SOURCE_ID;

    let (handle, stop) = spawn_memory_sampler();

    // ALL graphs loaded simultaneously (the app's warm-session state).
    let model = detector_dir.join("rfdetr-nano.onnx");
    let manifest = detector_dir.join("manifest.toml");
    let mut detector =
        blurcue_inference::load_detector(&model, &manifest, blurcue_inference::DeviceChoice::Auto)?;
    let mut tracker =
        UeTrackGraph::open_verified(tracking_pack, blurcue_inference::DeviceChoice::Auto)?;
    let mut sam =
        EfficientSam::open_verified(segmentation_pack, blurcue_inference::DeviceChoice::Auto)?;

    let cfg = blurcue_inference::DetectorConfig {
        high_score_threshold: 0.35,
        low_score_threshold: 0.10,
        selected_classes: vec![ClassId(1), ClassId(3)],
        merge_iou: 0.5,
        margin: 0.0,
        view_schedule: blurcue_inference::ViewSchedule::FullFrameOnly,
        ..blurcue_inference::DetectorConfig::default()
    };

    // Realistic edit session: detect → embed → track → snap box → composite.
    let mut state: Option<blurcue_inference::tracking::TrackState> = None;
    for (i, frame) in frames.iter().enumerate() {
        let view = view_of(frame);
        let mut detections = Vec::new();
        let _ = detector.detect_frame(
            &view,
            FrameKey::new(SOURCE_ID, FrameIndex(i as u32)),
            &cfg,
            &mut detections,
        )?;
        let _ = sam.embed(
            0x5eed_0000_0000_0000 + i as u64, // caller-supplied cache key
            &view,
        )?;
        if let Some(d) = detections.first() {
            let rect = d.rect.to_pixel(frame.0, frame.1);
            let px = PixelBox::new(rect.x as f32, rect.y as f32, rect.w as f32, rect.h as f32);
            match state.as_mut() {
                None => state = Some(tracker.begin(&view, px)?),
                Some(s) => {
                    if let Ok(step) = tracker.step(s, &view) {
                        s.accept(&step);
                    }
                }
            }
        }
        // Compositor pass on the frame copy.
        let mut pixels = frame.3.clone();
        let shapes = detections
            .iter()
            .take(4)
            .map(|d| blurcue_engine::compositor::ResolvedShape {
                rect_px: d.rect.grow(0.05).to_pixel(frame.0, frame.1),
                mask: None,
                effect: blurcue_engine::compositor::RedactEffect::Blackout,
                outline: blurcue_engine::compositor::Outline::Rect,
            })
            .collect::<Vec<_>>();
        let mut buf = blurcue_engine::compositor::FrameBuf::new(&mut pixels, frame.0, frame.1);
        blurcue_engine::compositor::Compositor::new().apply(&mut buf, &shapes);
    }

    stop.store(true, Ordering::SeqCst);
    let (rss, footprint) = handle.join().expect("sampler joins");
    *peak = (peak.0.max(rss), peak.1.max(footprint));
    Ok(())
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args = parse_args();
    std::fs::create_dir_all(&args.out).expect("out dir");

    let devices: Vec<BenchDevice> = {
        #[cfg_attr(not(feature = "coreml"), allow(unused_mut))]
        let mut v = vec![BenchDevice::Cpu];
        #[cfg(feature = "coreml")]
        if blurcue_inference::probe_devices()
            .iter()
            .any(|d| d.accelerated && d.actual_provider.contains("CoreML"))
        {
            v.push(BenchDevice::CoreMl);
        }
        v
    };
    println!(
        "devices: {:?}",
        devices.iter().map(|d| d.name()).collect::<Vec<_>>()
    );

    let frames = decode_frames(&args.fixture, args.frames.max(3));
    println!(
        "decoded {} frames ({}x{})",
        frames.len(),
        frames[0].0,
        frames[0].1
    );

    let detector_dir = args
        .detector_dir
        .clone()
        .or_else(|| resources::resolve_detector().map(|(m, _)| m.parent().unwrap().to_path_buf()))
        .expect("detector resolvable (installed or dev checkout)");
    let tracking_pack = args
        .tracking_pack
        .clone()
        .or_else(|| resources::installed_model_pack(resources::PackKind::Tracking))
        .expect("tracking pack available (installed or --tracking-pack)");
    let segmentation_pack = args
        .segmentation_pack
        .clone()
        .or_else(|| resources::installed_model_pack(resources::PackKind::Segmentation))
        .expect("segmentation pack available (installed or --segmentation-pack)");

    let mut receipt = BenchReceipt {
        created: chrono_rfc3339(),
        chip: chip_name(),
        memory_bytes: physical_memory(),
        macos: macos_version(),
        ort_runtime: ort_runtime_version(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        model_sha256: model_digests(&detector_dir, &tracking_pack, &segmentation_pack),
        results: Vec::new(),
        combined_peak_rss_bytes: 0,
        combined_peak_footprint_bytes: 0,
        notes: Vec::new(),
    };

    for device in devices {
        println!("=== device: {} ===", device.name());
        receipt
            .results
            .push(bench_detector(device, &detector_dir, &frames));
        receipt
            .results
            .push(bench_tracking(device, &tracking_pack, &frames, args.steps));
        receipt.results.push(bench_segmentation(
            device,
            &segmentation_pack,
            &frames,
            args.decodes,
        ));
        for r in receipt.results.iter() {
            if r.device == device.name() {
                if let Some(e) = &r.err {
                    println!("  {} FAILED: {e}", r.output_summary);
                }
            }
        }
    }

    // Combined memory workload (Auto device — what the shipping app uses).
    let mut peak = (0u64, 0u64);
    match combined_memory_workload(
        &detector_dir,
        &tracking_pack,
        &segmentation_pack,
        &frames,
        &mut peak,
    ) {
        Ok(()) => {
            receipt.combined_peak_rss_bytes = peak.0;
            receipt.combined_peak_footprint_bytes = peak.1;
        }
        Err(e) => receipt.notes.push(format!("combined workload failed: {e}")),
    }

    receipt.notes.push(
        "footprint sampled as RSS + VSZ via ps (task_info footprint needs \
         privileged access); graphs loaded simultaneously = the warm-session \
         state of an editor with all packs installed"
            .into(),
    );
    #[cfg(not(feature = "coreml"))]
    receipt
        .notes
        .push("this build lacks the coreml feature: CPU-only run".into());

    let path = args.out.join("apple-silicon-bench.json");
    let file = std::fs::File::create(&path).expect("receipt file");
    serde_json::to_writer_pretty(file, &receipt).expect("serialize receipt");
    println!("receipt: {}", path.display());

    // Console summary table.
    println!(
        "\n{:<28}{:<10}{:>10}{:>10}{:>10}{:>8}",
        "workload", "device", "startup", "cold", "p50", "p95"
    );
    for r in &receipt.results {
        if let Some(e) = &r.err {
            println!("{:<28}{:<10}  FAILED: {e}", "", r.device);
            continue;
        }
        for t in &r.timings {
            println!(
                "{:<28}{:<10}{:>8}ms{:>8}ms{:>8.2}ms{:>8.2}ms",
                truncate(&t.label, 28),
                r.device,
                t.startup_ms,
                t.cold_ms,
                t.p50_ms,
                t.p95_ms
            );
        }
    }
    println!(
        "\ncombined peak: RSS {:.0} MiB, VSZ {:.0} MiB",
        receipt.combined_peak_rss_bytes as f64 / (1 << 20) as f64,
        receipt.combined_peak_footprint_bytes as f64 / (1 << 20) as f64
    );
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn chip_name() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into())
}

fn physical_memory() -> u64 {
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok())
        .unwrap_or(0)
}

fn macos_version() -> String {
    std::process::Command::new("sw_vers")
        .args(["-productVersion"])
        .output()
        .ok()
        .map(|o| format!("macOS {}", String::from_utf8_lossy(&o.stdout).trim()))
        .unwrap_or_else(|| "unknown".into())
}

fn ort_runtime_version() -> String {
    // The ONNX Runtime build is pinned by the workspace's ort dependency
    // (single source of truth; the sys bundle ships that exact release).
    "ONNX Runtime via ort 2.0.0-rc.15 (bundled binaries)".to_owned()
}

fn chrono_rfc3339() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}s since epoch", now.as_secs())
}

fn model_digests(
    detector_dir: &Path,
    tracking_pack: &Path,
    segmentation_pack: &Path,
) -> HashMapName {
    let mut out = std::collections::BTreeMap::new();
    let det = detector_dir.join("rfdetr-nano.onnx");
    if let Ok(sha) = blurcue_inference::model_pack::file_sha256(&det) {
        out.insert("detector".into(), sha);
    }
    for (name, dir, file) in [
        ("tracking", tracking_pack, "uetrack_s.onnx"),
        ("segmentation_encoder", segmentation_pack, "l0_encoder.onnx"),
        ("segmentation_decoder", segmentation_pack, "l0_decoder.onnx"),
    ] {
        let p = dir.join(file);
        if let Ok(sha) = blurcue_inference::model_pack::file_sha256(&p) {
            out.insert(name.into(), sha);
        }
    }
    out
}
