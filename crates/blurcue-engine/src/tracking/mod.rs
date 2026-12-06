//! Tracking: ByteTrack policy, deterministic association, motion, recovery,
//! joint same-class claim resolution.

pub mod association;
pub mod bytetrack;
pub mod claims;
pub mod cmc;
pub mod motion;
pub mod recovery;

pub use bytetrack::{
    ByteTracker, EndReason, MatchSource, ReliableAnchor, TrackEnd, TrackSpawn, TrackState,
    TrackUpdate, TrackedDetection, TrackerConfig, TrackerTick,
};
pub use claims::{ClaimResolution, resolve_same_class_claims};
pub use cmc::CameraMotionEstimator;
pub use motion::MotionModel;
pub use recovery::{
    Eligibility, RecoveryContext, RecoveryDecision, RecoveryPolicy, RecoveryResult, clamp_prompt,
    eligibility, evaluate, recovery_prompt_box, reverse_span_limit,
};
