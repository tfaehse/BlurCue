//! UETrack-S visual tracking: recovery of unmatched tracks and
//! user-directed propagation, on the same ONNX path as the detector.
//!
//! The graph captures exactly one tracker step (see
//! `tools/model-export/export_uetrack_onnx.py`); crops, normalization, inverse geometry and
//! frame clipping run here with upstream-exact arithmetic. Matched automatic
//! tracks incur zero visual-tracker inference — the tracker is only opened
//! for an existing ID that association missed, or by explicit user
//! propagation, and a weak prediction must never silently move redaction to
//! a different object (the engine's recovery policy owns acceptance).

pub mod onnx;
pub mod preprocess;

pub use onnx::{
    TRACKING_GRAPH_REVISION, TrackState, TrackerStep, TrackerVariant, UeTrackGraph,
    validate_tracking_manifest,
};
pub use preprocess::{
    PixelBox, SCORE_MAP_SIZE, SEARCH_FACTOR, SEARCH_SIZE, STRIDE, TEMPLATE_FACTOR, TEMPLATE_SIZE,
};

use std::path::Path;

use crate::device::DeviceChoice;
use crate::{InferenceResult, PixelView};

/// The visual-recovery/propagation surface the engine consumes. Kept as a
/// trait so tests can inject synthetic trackers and the engine never
/// depends on the ONNX session type.
pub trait VisualTracker: Send {
    /// Seed per-track visual state from an accepted box.
    fn begin(&mut self, view: &PixelView, box_px: PixelBox) -> InferenceResult<TrackState>;
    /// Advance one step on this frame.
    fn step(&mut self, state: &mut TrackState, view: &PixelView) -> InferenceResult<TrackerStep>;
}

impl VisualTracker for UeTrackGraph {
    fn begin(&mut self, view: &PixelView, box_px: PixelBox) -> InferenceResult<TrackState> {
        UeTrackGraph::begin(self, view, box_px)
    }

    fn step(&mut self, state: &mut TrackState, view: &PixelView) -> InferenceResult<TrackerStep> {
        UeTrackGraph::step(self, state, view)
    }
}

/// Open the verified tracking pack from a user-dir pack directory.
pub fn open_verified(pack_dir: &Path, device: DeviceChoice) -> InferenceResult<UeTrackGraph> {
    UeTrackGraph::open_verified(pack_dir, device)
}
