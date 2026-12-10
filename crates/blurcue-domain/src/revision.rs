//! Revisions, document identity, suppressions and stale spans.

use crate::frame::FrameIndex;
use crate::track::TrackId;
use serde::{Deserialize, Serialize};

/// Monotonic revision counter of a project document. Revision 0 is the empty
/// document; every committed edit (including undo/redo as inverse/re-applied
/// commands) increments the counter. Reviewed exports pin the revision they
/// submitted with; concurrent edits afterwards produce higher revisions and
/// never affect a pinned export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RevisionId(pub u64);

/// Identity of one project document (stable across Save As copies).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DocumentId(pub String);

/// An explicit user decision to not redact a track over a span. Suppressions
/// survive reanalysis: a new analysis generation must never resurrect
/// redaction over a suppressed interval.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Suppression {
    pub id: u64,
    pub track: TrackId,
    pub from: FrameIndex,
    pub to: FrameIndex,
}

/// A contiguous span of derived frames whose committed coverage predates the
/// seed edit they depend on. Written in the same atomic edit that moved the
/// seed; cleared only by the recompute that replaces the rows (or by undo of
/// the edit). A reviewed export refuses these ranges instead of silently
/// rendering stale redaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleSpan {
    pub track: TrackId,
    pub from: FrameIndex,
    pub to: FrameIndex,
}

/// What one committed change touched, so a read model can re-read only
/// that. Derived from the stored command (forward and inverse), so undo and
/// redo report exactly what they rewrote. Conservative: a listed track may
/// turn out unchanged, but an unlisted track never changed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditFootprint {
    /// Tracks whose observations, masks, suppressions or track row may have
    /// changed (ascending, no duplicates). Created and deleted tracks are
    /// included.
    pub tracks: Vec<TrackId>,
    /// The track list changed: a track was created, deleted or restored, or
    /// a track row's class, label or status changed.
    pub track_rows: bool,
    /// A suppression was created, removed, restored or moved.
    pub suppressions: bool,
    /// Observation rows that carry (or could carry) the stale-coverage flag
    /// were written, deleted or moved: the stale spans may differ.
    pub stale: bool,
}

impl EditFootprint {
    /// Nothing was touched.
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty() && !self.track_rows && !self.suppressions && !self.stale
    }

    /// Whether `track` may have changed.
    pub fn touches(&self, track: TrackId) -> bool {
        self.tracks.binary_search(&track).is_ok()
    }

    /// Union of two footprints (several edits applied in a row).
    pub fn merge(&mut self, other: &EditFootprint) {
        self.tracks.extend_from_slice(&other.tracks);
        self.tracks.sort_unstable();
        self.tracks.dedup();
        self.track_rows |= other.track_rows;
        self.suppressions |= other.suppressions;
        self.stale |= other.stale;
    }
}
