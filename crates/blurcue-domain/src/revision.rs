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
