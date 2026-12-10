//! Shared domain types for BlurCue Desktop.
//!
//! This crate is deliberately dependency-light: no SQLite, no UI, no inference,
//! no codec types. Every other workspace crate builds on these definitions and
//! every public signature that crosses crate boundaries uses them.

pub mod edit;
pub mod frame;
pub mod geometry;
pub mod retrack;
pub mod revision;
pub mod track;

pub use edit::{EditCommand, FrameSpan, TrackingPatchBox};
pub use frame::{FrameIndex, FrameInfo, FrameKey, MediaTime, Orientation, Rational, SourceId};
pub use geometry::{DisplayTransform, NormalizedRect, PixelRect, RoiMask};
pub use retrack::{RetrackRow, eligible_retrack_frames};
pub use revision::{DocumentId, EditFootprint, RevisionId, StaleSpan, Suppression};
pub use track::{
    ClassId, ClassMap, MaskId, Observation, ObservationAnchor, ObservationOrigin, Track,
    TrackEndReason, TrackId, TrackOrigin, TrackStatus,
};

/// Errors shared across the workspace.
#[derive(Debug, thiserror::Error)]
pub enum DomainError {
    #[error("invalid rectangle: {0}")]
    InvalidRect(String),
    #[error("invalid mask: {0}")]
    InvalidMask(String),
    #[error("unknown class id {0}")]
    UnknownClass(u8),
    #[error("stale edit: expected base revision {expected}, head is {head}")]
    StaleEdit { expected: u64, head: u64 },
    #[error("unknown track {0}")]
    UnknownTrack(u64),
    #[error("unknown frame {source_id:?}/{index}")]
    UnknownFrame { source_id: u32, index: u32 },
}

pub type DomainResult<T> = Result<T, DomainError>;
