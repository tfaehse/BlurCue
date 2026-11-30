//! Manual edit commands.
//!
//! Edits are atomic commands applied to the project document. The project
//! crate owns ID allocation, undo/redo (via inverse commands) and stale-edit
//! detection; this module only defines the commands themselves.

use crate::frame::{FrameIndex, FrameKey};
use crate::geometry::{NormalizedRect, RoiMask};
use crate::track::{ClassId, ObservationOrigin, TrackId};
use serde::{Deserialize, Serialize};

/// Inclusive frame-index span.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameSpan {
    pub from: FrameIndex,
    pub to: FrameIndex,
}

impl FrameSpan {
    pub const fn new(from: FrameIndex, to: FrameIndex) -> Self {
        Self { from, to }
    }

    pub fn contains(&self, index: FrameIndex) -> bool {
        index >= self.from && index <= self.to
    }

    pub fn len(&self) -> u32 {
        self.to.0.saturating_sub(self.from.0) + 1
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn overlaps(&self, other: &FrameSpan) -> bool {
        self.from <= other.to && other.from <= self.to
    }
}

/// One atomic edit command. Every variant must be invertible; the project
/// document computes and stores the inverse at commit time so undo/redo are
/// exact and survive reopening.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EditCommand {
    /// Create a new manual track with one anchor observation.
    CreateManualTrack {
        frame: FrameKey,
        class: ClassId,
        rect: NormalizedRect,
    },
    /// Move/resize an existing observation.
    SetObservationRect {
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    },
    /// Add an anchor observation on an existing track (fill a gap).
    AddObservation {
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
        /// Explicit origin (Manual for user anchors, Propagation for
        /// tracker-driven propagation, ManualAdjust for derived geometry).
        origin: ObservationOrigin,
    },
    /// Remove an observation from one frame.
    DeleteObservation { track: TrackId, frame: FrameKey },
    /// Accept a SAM (or manually drawn) mask for one frame; the observation
    /// keeps its box as the fallback geometry.
    AcceptMask {
        track: TrackId,
        frame: FrameKey,
        mask: RoiMask,
    },
    /// Drop the accepted mask and render the box again.
    RevertMaskToBox { track: TrackId, frame: FrameKey },
    /// Split a track at a frame: observations at and after `at` move to a new
    /// track allocated by the document.
    SplitTrack { track: TrackId, at: FrameIndex },
    /// Merge `source` into `target`: moves all non-overlapping observations,
    /// suppressions and review gaps from `source` to `target`, clears any
    /// ended status on `target` when `source` extends past it, and deletes
    /// `source`. Fully undoable.
    MergeTracks { target: TrackId, source: TrackId },
    /// Remove a track and all of its observations and masks.
    DeleteTrack { track: TrackId },
    /// Trim observations outside the optional new bounds.
    TrimTrack {
        track: TrackId,
        from: Option<FrameIndex>,
        to: Option<FrameIndex>,
    },
    /// Suppress redaction for a span of an existing track (false positive).
    SuppressSpan { track: TrackId, span: FrameSpan },
    /// Remove an explicit suppression.
    RemoveSuppression { suppression: u64 },
    /// Copy the anchor frame's geometry across the span, honoring anchors,
    /// track ends and span limits. Backward propagation is an explicit edit.
    PropagateGeometry {
        track: TrackId,
        anchor: FrameKey,
        span: FrameSpan,
    },
    /// Linearly interpolate an object's box between two manual anchors
    /// (inclusive), writing every frame in between as one undoable edit.
    /// Requires both anchors on the same track with `from` before `to`.
    InterpolateGeometry {
        track: TrackId,
        from: FrameKey,
        to: FrameKey,
    },
    /// Bounded interpolation for ONE review gap: the anchors `from`/`to`
    /// shape the geometry exactly like [`EditCommand::InterpolateGeometry`],
    /// but only ELIGIBLE frames INSIDE `span` are written (the review
    /// interval itself). Manual, anchored, masked and suppressed rows in
    /// the span are preserved; nothing outside the span is touched. The
    /// general command keeps its whole-range behavior.
    InterpolateGeometryInSpan {
        track: TrackId,
        from: FrameKey,
        to: FrameKey,
        span: FrameSpan,
    },
    /// Confirm a derived box as a human-confirmed track seed: the explicit
    /// "track from this box" action. The row's geometry is unchanged; its
    /// origin becomes a human anchor so tracker recompute treats it as a
    /// protected boundary.
    ConfirmTrackSeed { track: TrackId, frame: FrameKey },
    /// Commit tracker-driven recomputed boxes as ONE undoable patch. Only
    /// eligible derived rows inside the walk are replaced (never anchors,
    /// never rows carrying accepted masks); missing frames gain derived
    /// observations. The document materializes the exact write set and the
    /// per-seed extent, so undo/redo restores geometry, origins, scores and
    /// the recorded extent coherently.
    ApplyTrackingPatch {
        track: TrackId,
        /// The anchor frame this recompute seeded from.
        seed: FrameKey,
        /// Tracker-accepted boxes in walk order, nearest to the seed first:
        /// (presentation frame, box, tracker confidence).
        boxes: Vec<TrackingPatchBox>,
    },
    /// Rename a track.
    SetTrackLabel { track: TrackId, label: String },
    /// Change the class of a track (manual tracks need no detector class).
    SetTrackClass { track: TrackId, class: ClassId },
}

/// One tracker-accepted box inside [`EditCommand::ApplyTrackingPatch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackingPatchBox {
    pub frame: FrameIndex,
    pub rect: NormalizedRect,
    /// UETrack-S center-head confidence at acceptance.
    pub confidence: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameIndex, SourceId};

    #[test]
    fn span_math() {
        let s = FrameSpan::new(FrameIndex(3), FrameIndex(7));
        assert_eq!(s.len(), 5);
        assert!(s.contains(FrameIndex(3)));
        assert!(s.contains(FrameIndex(7)));
        assert!(!s.contains(FrameIndex(8)));
        assert!(s.overlaps(&FrameSpan::new(FrameIndex(7), FrameIndex(9))));
        assert!(!s.overlaps(&FrameSpan::new(FrameIndex(8), FrameIndex(9))));
    }

    #[test]
    fn interpolate_command_roundtrip() {
        let cmd = EditCommand::InterpolateGeometry {
            track: crate::track::TrackId(3),
            from: FrameKey::new(SourceId(1), FrameIndex(10)),
            to: FrameKey::new(SourceId(1), FrameIndex(24)),
        };
        let json = serde_json::to_string(&cmd).unwrap();
        let back: EditCommand = serde_json::from_str(&json).unwrap();
        assert_eq!(cmd, back);
    }

    #[test]
    fn commands_roundtrip_json() {
        let cmd = EditCommand::CreateManualTrack {
            frame: FrameKey::new(SourceId(1), FrameIndex(10)),
            class: ClassId(1),
            rect: NormalizedRect::new(0.1, 0.2, 0.3, 0.4).unwrap(),
        };
        let json = serde_json::to_string(&cmd).unwrap();
        let back: EditCommand = serde_json::from_str(&json).unwrap();
        assert_eq!(cmd, back);
    }
}
