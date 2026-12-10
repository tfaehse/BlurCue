//! Box-only RF-DETR detector: view scheduling, batch-one ONNX execution,
//! decoding, cross-view merging and margin application.
//!
//! Every scheduled view (the full frame or one tile) is a SEPARATE batch-one
//! session run; results are mapped into frame-normalized coordinates, merged
//! per class, and returned with both the raw (tracking) and margin-grown
//! (rendering) rectangles. Low scores are retained so the engine's ByteTrack
//! can use them as its second-stage association pool.

pub mod onnx;
pub mod postprocess;
pub mod preprocess;
pub mod tiles;

pub use onnx::{BatchProbeResult, RfDetrOnnx, load_detector};

use crate::{InferenceResult, PixelView};
use blurcue_domain::{ClassId, FrameKey, NormalizedRect};

/// One scheduled detection region of a frame, in normalized frame coordinates.
///
/// Returned by [`tiles::plan_views`]; consumed by preprocessing and by the
/// per-view inversion transform.
pub use tiles::ViewRect;

/// How the detector schedules views for one frame.
#[derive(Clone, Debug, PartialEq)]
pub enum ViewSchedule {
    /// Exactly one full-frame view per frame.
    FullFrameOnly,
    /// Full-frame view plus overlapping tiles when the frame is large.
    Auto {
        /// Tile edge length in display pixels.
        tile_size_px: u32,
        /// Fraction of the tile shared with the next tile on each axis (0..1).
        tile_overlap: f32,
        /// Frames whose larger dimension does not exceed this value are
        /// analyzed with the full-frame view only.
        min_full_frame_dim: u32,
    },
}

impl Default for ViewSchedule {
    fn default() -> Self {
        // Canonical shipping defaults (config/desktop.toml [detector]).
        ViewSchedule::Auto {
            tile_size_px: 1080,
            tile_overlap: 0.15,
            min_full_frame_dim: 1280,
        }
    }
}

/// Detector behavior for one analysis pass.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectorConfig {
    /// ByteTrack high-score association threshold. Detections at or above
    /// this score may spawn new tracks.
    pub high_score_threshold: f32,
    /// Lowest score still reported to the engine; the low-score pool is used
    /// only for association with already-tracked objects.
    pub low_score_threshold: f32,
    /// Optional per-class low-score overrides `(class_id, threshold)`. Classes
    /// not listed fall back to `low_score_threshold`.
    pub class_low_thresholds: Vec<(ClassId, f32)>,
    /// Classes to report (by detector channel id). Others are dropped.
    pub selected_classes: Vec<ClassId>,
    /// Per-class IoU threshold at which duplicate detections from different
    /// views are fused (Weighted Boxes Fusion).
    pub merge_iou: f32,
    /// Proportional box margin grown onto each output rect after merging.
    /// The raw (tracking) rect is unaffected.
    pub margin: f32,
    /// View scheduling policy.
    pub view_schedule: ViewSchedule,
    /// When true, schedule bounded centered square ROI zoom crops around
    /// low-confidence detections and `roi_hints` (small active tracks) to
    /// recover and tighten distant faces/plates.
    pub roi_zoom_refine: bool,
    /// Optional normalized rects (e.g. predicted positions of small active
    /// tracks from ByteTrack) that should be considered for ROI zoom crops.
    pub roi_hints: Vec<NormalizedRect>,
    /// Maximum number of views per batched GPU inference call (`>= 1`).
    /// Larger view counts are split into chunks of at most this size to bound
    /// peak VRAM usage.
    pub max_batch_size: usize,
}

impl DetectorConfig {
    /// Effective low-score threshold for `class`.
    pub fn low_threshold_for(&self, class: ClassId) -> f32 {
        self.class_low_thresholds
            .iter()
            .find(|(c, _)| *c == class)
            .map(|(_, t)| *t)
            .unwrap_or(self.low_score_threshold)
    }
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            high_score_threshold: 0.35,
            low_score_threshold: 0.10,
            class_low_thresholds: Vec::new(),
            selected_classes: vec![ClassId(1), ClassId(3)], // face, plate
            merge_iou: 0.5,
            margin: 0.0,
            view_schedule: ViewSchedule::default(),
            roi_zoom_refine: false,
            roi_hints: Vec::new(),
            max_batch_size: 8,
        }
    }
}

/// One detection in frame display space.
///
/// `rect` is the margin-grown rect used for rendering; `raw_rect` is the
/// detector's un-grown geometry and is what the engine feeds to ByteTrack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// Margin-grown output rect (rendering). Equal to `raw_rect` grown by the
    /// configured margin, clamped to the unit square.
    pub rect: NormalizedRect,
    /// Pre-margin geometry (tracking).
    pub raw_rect: NormalizedRect,
    pub class: ClassId,
    pub score: f32,
}

/// Per-frame detector execution trace (proves batch-one, per-view calls).
///
/// `detect_frame` returns one trace for the single frame it processed;
/// callers aggregate across frames by summing `frames`, `view_calls`,
/// `raw_detections` and `kept_after_merge` and concatenating
/// `views_per_frame`. Batch size is fixed at one: `view_calls` equals the
/// number of scheduled views, i.e. one session run per view.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DetectTrace {
    /// Frames processed (always 1 per `detect_frame` call).
    pub frames: u64,
    /// Session runs issued (one batch-one run per scheduled view).
    pub view_calls: u64,
    /// Per-frame scheduled view counts; this call contributes one entry.
    pub views_per_frame: Vec<u32>,
    /// Detections decoded across all views before merging/filtering.
    pub raw_detections: u64,
    /// Detections reported after threshold, class selection and merge.
    pub kept_after_merge: u64,
}

/// A batch-one, per-frame box detector.
pub trait FrameDetector: Send {
    /// Detect on ONE frame. Each scheduled view (full frame or tile) is a
    /// separate batch-one session run. Duplicate detections across views are
    /// merged with per-class NMS at the configured `merge_iou`, results are
    /// mapped to frame-normalized coordinates, and low scores are retained
    /// (the engine's ByteTrack needs the low-score pool).
    ///
    /// On success `out` is cleared and filled with this frame's detections.
    fn detect_frame(
        &mut self,
        view: &PixelView,
        key: FrameKey,
        cfg: &DetectorConfig,
        out: &mut Vec<Detection>,
    ) -> InferenceResult<DetectTrace>;

    /// True when this detector can efficiently batch multiple independent
    /// frames into a single GPU inference call (requires dynamic batch axis +
    /// GPU EP and `max_batch_size > 1`).
    fn can_batch_frames(&self, _max_batch_size: usize) -> bool {
        false
    }

    /// Detect on a contiguous batch of frames, returning one `(detections, trace)`
    /// pair per input frame in order. Default loops [`Self::detect_frame`].
    fn detect_frames_batch(
        &mut self,
        frames: &[(&PixelView<'_>, FrameKey)],
        cfg: &DetectorConfig,
    ) -> InferenceResult<Vec<(Vec<Detection>, DetectTrace)>> {
        let mut results = Vec::with_capacity(frames.len());
        for &(view, key) in frames {
            let mut dets = Vec::new();
            let trace = self.detect_frame(view, key, cfg, &mut dets)?;
            results.push((dets, trace));
        }
        Ok(results)
    }
}
