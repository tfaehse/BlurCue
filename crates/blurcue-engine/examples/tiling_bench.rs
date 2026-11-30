//! Dev tooling (not the product inference path): tiling-efficiency bench for
//! the REAL detector on a REAL video. Decodes frames with the production
//! reader and times `detect_frame` under the FullFrameOnly and Auto(tiled)
//! schedules against the assembled RF-DETR Nano ONNX pack — answering "is
//! the tiled slowdown just ×tiles?" with measured numbers (ms/frame,
//! views/frame, decode ms/frame, detections kept, per mode).
//!
//! Build (bin targets link the macOS compiler runtime that ORT's CoreML
//! host code needs — examples/tests do not):
//!   MACOSX_DEPLOYMENT_TARGET=26.0 cargo build --release -p blurcue-engine --bin tiling_bench
//! Run:
//!   target/release/tiling_bench /path/to/video.mp4 [frames] [tile_px] [overlap] [min_dim]

use blurcue_domain::{FrameIndex, FrameKey, SourceId};
use blurcue_inference::detector::{DetectorConfig, FrameDetector};
use blurcue_inference::{DeviceChoice, PixelView, ViewSchedule};
use blurcue_media::SourceReader;
use std::time::Instant;

fn key(i: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(i))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(video) = args.next() else {
        eprintln!(
            "usage: tiling_bench <video.mp4> [frames=45] [tile_px=640] [overlap=0.15] [min_dim=1280]"
        );
        std::process::exit(2);
    };
    let frames_want: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(45);
    let tile_px: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(640);
    let overlap: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(0.15);
    let min_dim: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(1280);

    let Some((model, manifest)) = blurcue_engine::resources::resolve_detector() else {
        eprintln!("no detector pack resolved (assemble models/detection first)");
        std::process::exit(1);
    };

    let mut reader = SourceReader::open(std::path::Path::new(&video)).expect("open video");
    let probe = reader.probe().clone();
    let v = probe.video.clone().expect("video stream");

    let auto_cfg = DetectorConfig {
        view_schedule: ViewSchedule::Auto {
            tile_size_px: tile_px,
            tile_overlap: overlap,
            min_full_frame_dim: min_dim,
        },
        ..DetectorConfig::default()
    };
    let full_cfg = DetectorConfig {
        view_schedule: ViewSchedule::FullFrameOnly,
        ..DetectorConfig::default()
    };

    // The planned views for THIS video with the shipping schedule.
    let schedule = blurcue_inference::detector::tiles::plan_views(
        v.coded_width,
        v.coded_height,
        &auto_cfg.view_schedule,
    );
    println!(
        "video: {}x{} · duration {:.1}s · {frames_want} sampled frames",
        v.coded_width, v.coded_height, probe.fingerprint.duration_seconds
    );
    println!(
        "auto plan (tile {tile_px}px, overlap {overlap}, min dim {min_dim}): {} views/frame = 1 full frame + {} tiles",
        schedule.len(),
        schedule.len() - 1
    );

    let mut detector =
        blurcue_inference::load_detector(&model, &manifest, DeviceChoice::Auto).expect("detector");

    // Decode once (decode cost is identical in both modes; measured
    // separately and the pixels reused).
    let t0 = Instant::now();
    let decoded: Vec<(Vec<u8>, u32, u32)> = (0..frames_want)
        .filter_map(|_| match reader.next_video().expect("decode") {
            Some(f) => Some((
                f.pixels.as_slice().to_vec(),
                f.pixels.width(),
                f.pixels.height(),
            )),
            None => None,
        })
        .collect();
    let decode_ms = t0.elapsed().as_secs_f64() * 1000.0 / decoded.len().max(1) as f64;
    let frames = decoded.len() as u32;
    assert!(frames > 0, "video yielded no frames");
    let (w, h) = (decoded[0].1, decoded[0].2);
    println!("decoded {frames} frames of {w}x{h} — decode {decode_ms:.1} ms/frame");

    let mut run_mode = |name: &str, cfg: &DetectorConfig| {
        // Warm-up (session, allocator, caches): excluded from timing.
        for (px, fw, fh) in decoded.iter().take(3) {
            let view = PixelView::new(px, *fw, *fh, *fw * 3);
            let mut out = Vec::new();
            detector
                .detect_frame(&view, key(0), cfg, &mut out)
                .expect("warm-up");
        }
        let mut views_total = 0u64;
        let mut kept_total = 0u64;
        let mut raw_total = 0u64;
        let mut ms_total = 0.0f64;
        let mut ms_max = 0.0f64;
        for (i, (px, fw, fh)) in decoded.iter().enumerate() {
            let view = PixelView::new(px, *fw, *fh, *fw * 3);
            let mut out = Vec::new();
            let t = Instant::now();
            let trace = detector
                .detect_frame(&view, key(i as u32), cfg, &mut out)
                .expect("detect");
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            ms_total += ms;
            ms_max = ms_max.max(ms);
            views_total += trace.view_calls;
            kept_total += trace.kept_after_merge;
            raw_total += trace.raw_detections;
        }
        let n = decoded.len() as f64;
        println!(
            "{name}: {:.1} ms/frame (max {:.0}) · {} views/frame · {:.0} raw candidates/frame · {:.1} kept/frame",
            ms_total / n,
            ms_max,
            views_total / frames as u64,
            raw_total as f64 / n,
            kept_total as f64 / n,
        );
        ms_total
    };

    println!("--- detection only (decode excluded), {frames} frames ---");
    let auto_ms = run_mode("tiled (auto)", &auto_cfg);
    let full_ms = run_mode("full frame", &full_cfg);

    println!("--- totals over {frames} frames of {w}x{h} ---");
    println!("decode: {decode_ms:.1} ms/frame (identical in both modes)");
    let full_total = full_ms + decode_ms * frames as f64;
    let auto_total = auto_ms + decode_ms * frames as f64;
    println!(
        "full-frame pass ≈ {:.1}s · tiled pass ≈ {:.1}s → tiled/full-frame = {:.1}× overall",
        full_total / 1000.0,
        auto_total / 1000.0,
        auto_total / full_total,
    );
    println!(
        "detector-only ratio: {:.1}× ({} scheduled views vs 1 per frame)",
        auto_ms / full_ms.max(0.001),
        schedule.len()
    );
}
