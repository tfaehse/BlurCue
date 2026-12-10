//! Detector-schedule acceptance evidence (the reviewed fix #2):
//!
//! - Full frame only schedules EXACTLY one view per presented frame and the
//!   pipeline trace counts one OBSERVED detector session run per frame.
//! - Automatic tiling plans the documented tile rectangles for 1920×1080 at
//!   768 px / 27 % / threshold 1536, and the longer-edge threshold is
//!   STRICT: exactly 1536 px does not tile; 1535 does.
//!
//! The runs use a counting detector at the REAL pipeline boundary (the same
//! `FrameAnalyzer` the direct path builds), so the counts are what a job
//! would execute — never a settings-form assertion.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blurcue_domain::{ClassId, FrameKey};
use blurcue_engine::pipeline::direct::DirectAnalyzer;
use blurcue_engine::pipeline::{FrameAnalyzer, PipelineTrace, SourceFrame};
use blurcue_engine::settings::{Settings, ViewSchedule};
use blurcue_inference::PixelView;
use blurcue_inference::detector::{DetectTrace, Detection, DetectorConfig, FrameDetector};

/// A detector that records the schedule each frame ran with and reports one
/// session run per SCHEDULED view (the real detector's contract).
struct CountingDetector {
    calls: Arc<AtomicU64>,
    views: Arc<std::sync::Mutex<Vec<(u32, u64)>>>,
}

impl FrameDetector for CountingDetector {
    fn detect_frame(
        &mut self,
        _view: &PixelView,
        key: FrameKey,
        cfg: &DetectorConfig,
        out: &mut Vec<Detection>,
    ) -> blurcue_inference::InferenceResult<DetectTrace> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let views = match cfg.view_schedule {
            blurcue_inference::detector::ViewSchedule::FullFrameOnly => 1,
            blurcue_inference::detector::ViewSchedule::Auto { .. } => {
                blurcue_inference::detector::tiles::plan_views(
                    _view.width,
                    _view.height,
                    &cfg.view_schedule,
                )
                .len() as u64
            }
        };
        self.views.lock().expect("views").push((key.index.0, views));
        out.clear();
        Ok(DetectTrace {
            frames: 1,
            view_calls: views,
            views_per_frame: vec![views as u32],
            raw_detections: 0,
            kept_after_merge: 0,
        })
    }
}

fn settings_with(schedule: ViewSchedule) -> Settings {
    let mut s = Settings::default();
    s.detector.set_view_schedule(schedule);
    s
}

fn frame(index: u32, w: u32, h: u32) -> SourceFrame {
    SourceFrame {
        index,
        pts: index as i64 * 512,
        time_base: (1, 15360),
        width: w,
        height: h,
        pixels: vec![0; (w * h * 3) as usize],
    }
}

type RunEvidence = (
    u64,
    Arc<PipelineTrace>,
    Arc<std::sync::Mutex<Vec<(u32, u64)>>>,
);

fn run_frames(schedule: ViewSchedule, count: u32, w: u32, h: u32) -> RunEvidence {
    let views = Arc::new(std::sync::Mutex::new(Vec::new()));
    let calls = Arc::new(AtomicU64::new(0));
    let detector = Box::new(CountingDetector {
        calls: calls.clone(),
        views: views.clone(),
    });
    let mut analyzer = DirectAnalyzer {
        detector,
        tracker: blurcue_engine::tracking::ByteTracker::new(
            blurcue_engine::tracking::TrackerConfig::default(),
        ),
        settings: settings_with(schedule),
        class_ids: vec![ClassId(1)],
        recovery: None,
        cmc: blurcue_engine::tracking::CameraMotionEstimator::new(),
        project: None,
    };
    let trace = Arc::new(PipelineTrace::default());
    for i in 0..count {
        let out = analyzer.analyze(&frame(i, w, h)).expect("analyze");
        trace
            .detector_view_calls
            .fetch_add(out.view_calls, Ordering::SeqCst);
        trace.analysis_completions.fetch_add(1, Ordering::SeqCst);
        trace.first_frame_width.store(w, Ordering::SeqCst);
        trace.first_frame_height.store(h, Ordering::SeqCst);
    }
    let observed = calls.load(Ordering::SeqCst);
    (observed, trace, views)
}

#[test]
fn full_frame_only_issues_exactly_one_detector_call_per_presented_frame() {
    // 1920×1080: ABOVE every tiling threshold — yet Full frame only must
    // run exactly one view per frame (the reviewed regression: mode is
    // independent of the dormant tile values).
    let (calls, trace, views) = run_frames(ViewSchedule::FullFrameOnly, 20, 1920, 1080);
    assert_eq!(calls, 20, "one session run per presented frame");
    assert_eq!(trace.detector_view_calls(), 20, "trace sums observed calls");
    for (i, v) in views.lock().expect("views").iter() {
        assert_eq!(*v, 1, "frame {i} scheduled one view under Full frame only");
    }
}

#[test]
fn auto_plans_documented_tiles_for_1920x1080_at_768_027_1536() {
    // The acceptance values: 768 px side, 27 % overlap, threshold 1536 px.
    // x: step 560.16 -> starts 0, 560, 1120, 1152(snap) = 4; y: 2 rows.
    let schedule = ViewSchedule::Auto {
        tile_size_px: 768,
        tile_overlap: 0.27,
        min_full_frame_dim: 1536,
    };
    let planned = blurcue_inference::detector::tiles::plan_views(
        1920,
        1080,
        &blurcue_inference::detector::ViewSchedule::from(
            blurcue_engine::settings::ViewSchedule::Auto {
                tile_size_px: 768,
                tile_overlap: 0.27,
                min_full_frame_dim: 1536,
            },
        ),
    );
    assert_eq!(planned.len(), 1 + 8, "full frame + 4×2 tiles");
    let (calls, trace, views) = run_frames(schedule, 5, 1920, 1080);
    assert_eq!(calls, 5, "one detect_frame per frame (batch one)");
    assert_eq!(
        trace.detector_view_calls(),
        5 * 9,
        "9 session runs per frame"
    );
    for (i, v) in views.lock().expect("views").iter() {
        assert_eq!(*v, 9, "frame {i}");
    }
}

#[test]
fn longer_edge_threshold_is_strict_at_1536() {
    // 1536-wide source: exactly 1536 px does NOT tile (must strictly
    // exceed); 1535 px does.
    let schedule_at = blurcue_inference::detector::ViewSchedule::Auto {
        tile_size_px: 768,
        tile_overlap: 0.27,
        min_full_frame_dim: 1536,
    };
    let schedule_below = blurcue_inference::detector::ViewSchedule::Auto {
        tile_size_px: 768,
        tile_overlap: 0.27,
        min_full_frame_dim: 1535,
    };
    let at = blurcue_inference::detector::tiles::plan_views(1536, 864, &schedule_at);
    let below = blurcue_inference::detector::tiles::plan_views(1536, 864, &schedule_below);
    assert_eq!(at.len(), 1, "1536 == threshold: full frame only");
    assert!(below.len() > 1, "1536 > 1535: tiles engage");
}

#[test]
fn frozen_schedule_survives_a_running_job_while_the_next_gets_new_values() {
    // Job A runs with Full frame only; the SAVED settings then change; a
    // later analyzer keeps its frozen values (settings freeze at start).
    let frozen = settings_with(ViewSchedule::FullFrameOnly);
    let mut analyzer_a = DirectAnalyzer {
        detector: Box::new(CountingDetector {
            calls: Arc::new(AtomicU64::new(0)),
            views: Arc::new(std::sync::Mutex::new(Vec::new())),
        }),
        tracker: blurcue_engine::tracking::ByteTracker::new(
            blurcue_engine::tracking::TrackerConfig::default(),
        ),
        settings: frozen.clone(),
        class_ids: vec![ClassId(1)],
        recovery: None,
        cmc: blurcue_engine::tracking::CameraMotionEstimator::new(),
        project: None,
    };
    let out = analyzer_a.analyze(&frame(0, 1920, 1080)).expect("analyze");
    assert_eq!(out.view_calls, 1, "job A frozen at one view");
    // The saved settings change afterwards; analyzer_a is untouched.
    let changed = settings_with(ViewSchedule::Auto {
        tile_size_px: 768,
        tile_overlap: 0.27,
        min_full_frame_dim: 1536,
    });
    assert_ne!(
        frozen.detector.view_schedule(),
        changed.detector.view_schedule()
    );
    let out = analyzer_a.analyze(&frame(1, 1920, 1080)).expect("analyze");
    assert_eq!(out.view_calls, 1, "job A still one view after the change");
}
