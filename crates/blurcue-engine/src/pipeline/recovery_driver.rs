//! Tracker-driven recovery driver: per-track UETrack-S state on top of one
//! shared verified graph session.
//!
//! Design per the pipeline contract:
//! - The template crop for a track is extracted from the frame where the
//!   track's anchor is accepted (zero inference — just a crop).
//! - Matched frames incur NO visual-tracker inference; when association
//!   misses, each missed frame costs exactly one tracker step.
//! - Implausible or low-confidence steps are rejected by the recovery
//!   policy; the rolling box is rewound to the last accepted position so a
//!   weak prediction can never silently move redaction to another object.

use std::collections::HashMap;

use blurcue_domain::{ClassId, FrameIndex, NormalizedRect};
use blurcue_inference::PixelView;
use blurcue_inference::tracking::{PixelBox, TrackState, UeTrackGraph};

use crate::tracking::{
    Eligibility, RecoveryContext, RecoveryDecision, RecoveryPolicy, RecoveryResult, eligibility,
    evaluate,
};

/// Outcome of one recovery attempt on one frame.
pub enum RecoveryOutcome {
    /// Accepted: the track was reacquired on this frame.
    Accepted {
        rect: NormalizedRect,
        confidence: f32,
    },
    /// Rejected: the gap stays open for review.
    Rejected { reason: String },
    /// Not applicable this frame (ineligible, error, or already retired).
    Ineligible { reason: String },
    /// The bounded recovery window expired: the ID retires.
    WindowExpired,
    /// Consecutive failed attempts reached `max_failed_attempts`: the ID retires.
    TooManyFailures,
}

/// Per-track driver state.
struct TrackRecovery {
    state: TrackState,
    /// Normalized↔pixel conversion context captured at seed time.
    frame_w: u32,
    frame_h: u32,
    failed_attempts: u32,
    last_accepted_px: PixelBox,
    /// The frame of the last geometry this driver accepted — either a
    /// detector/human anchor refresh (via `seed`) or one of its own
    /// accepted recovery steps.
    last_accepted_frame: FrameIndex,
    /// Frame & pixel area when the UETrack template was last extracted.
    template_frame: FrameIndex,
    template_area_px: f32,
    /// Proposed step awaiting post-claim-resolution commit or rejection.
    pending_step: Option<(FrameIndex, blurcue_inference::TrackerStep)>,
}

/// Owns the shared graph and per-track visual states.
pub struct TrackRecoveryDriver {
    graph: UeTrackGraph,
    tracks: HashMap<u64, TrackRecovery>,
    policy: RecoveryPolicy,
}

impl TrackRecoveryDriver {
    pub fn open(graph: UeTrackGraph, policy: RecoveryPolicy) -> Self {
        Self {
            graph,
            tracks: HashMap::new(),
            policy,
        }
    }

    /// The device report of the underlying session (requested vs actual).
    pub fn device_report(&self) -> &blurcue_inference::DeviceReport {
        self.graph.device_report()
    }

    /// Verified digest of the loaded tracking graph.
    pub fn model_sha256(&self) -> &str {
        self.graph.model_sha256()
    }

    pub fn policy(&self) -> &RecoveryPolicy {
        &self.policy
    }

    /// Seed (or refresh the rolling box of) the visual state for a track
    /// whose anchor was just accepted on this frame. Cheap: one crop, zero
    /// inference. Called only for confirmed, eligible tracks.
    pub fn seed(
        &mut self,
        session_track: u64,
        anchor_frame: FrameIndex,
        anchor_rect: NormalizedRect,
        anchor_score: f32,
        view: &PixelView,
    ) {
        if anchor_score < self.policy.min_anchor_score {
            return;
        }
        let box_px = normalized_to_pixel(&anchor_rect, view.width, view.height);
        let box_area_px = (box_px.w * box_px.h).max(1.0);
        match self.tracks.get_mut(&session_track) {
            Some(existing) => {
                if anchor_frame > existing.last_accepted_frame {
                    existing.last_accepted_px = box_px;
                    existing.last_accepted_frame = anchor_frame;
                    // Refresh the visual template when a high-confidence
                    // detector hit shows the object significantly clearer
                    // (grew >= 1.5x) or after 30 frames of appearance change.
                    let grew_clearer = box_area_px >= existing.template_area_px * 1.5;
                    let aged = anchor_frame.0.saturating_sub(existing.template_frame.0) >= 30;
                    if anchor_score >= 0.55 && (grew_clearer || aged) {
                        if let Ok(fresh) = self.graph.begin(view, box_px) {
                            existing.state = fresh;
                            existing.template_frame = anchor_frame;
                            existing.template_area_px = box_area_px;
                        } else {
                            existing.state.reset_to(box_px);
                        }
                    } else {
                        existing.state.reset_to(box_px);
                    }
                }
            }
            None => match self.graph.begin(view, box_px) {
                Ok(state) => {
                    self.tracks.insert(
                        session_track,
                        TrackRecovery {
                            state,
                            frame_w: view.width,
                            frame_h: view.height,
                            failed_attempts: 0,
                            last_accepted_px: box_px,
                            last_accepted_frame: anchor_frame,
                            template_frame: anchor_frame,
                            template_area_px: box_area_px,
                            pending_step: None,
                        },
                    );
                }
                Err(e) => {
                    log::debug!("recovery seed failed for track {session_track}: {e}");
                }
            },
        }
    }

    /// Commit a recovery proposal that survived same-class claim resolution:
    /// resets the consecutive-failure counter and advances the visual state.
    pub fn commit_recovery(&mut self, session_track: u64) {
        if let Some(track) = self.tracks.get_mut(&session_track) {
            if let Some((frame, step)) = track.pending_step.take() {
                track.failed_attempts = 0;
                track.last_accepted_px = step.box_px;
                track.last_accepted_frame = frame;
                track.state.accept(&step);
            }
        }
    }

    /// Count a claim-resolution drop as a failed attempt: a recovery
    /// proposal that collided with a detection-backed owner must not retry
    /// indefinitely — rewind the rolling state and increment the failure count.
    pub fn bump_failure(&mut self, session_track: u64) {
        if let Some(track) = self.tracks.get_mut(&session_track) {
            track.pending_step = None;
            track.state.reset_to(track.last_accepted_px);
            track.failed_attempts += 1;
        }
    }

    /// Consecutive failed attempts currently recorded for a track.
    pub fn failed_attempts(&self, session_track: u64) -> u32 {
        self.tracks
            .get(&session_track)
            .map(|t| t.failed_attempts)
            .unwrap_or(0)
    }

    /// Forget a track (ended, suppressed, or merged).
    pub fn forget(&mut self, session_track: u64) {
        self.tracks.remove(&session_track);
    }

    /// Attempt recovery for one missed track on this frame.
    #[allow(clippy::too_many_arguments)]
    pub fn recover(
        &mut self,
        session_track: u64,
        ctx: &RecoveryContext,
        view: &PixelView,
        class: ClassId,
    ) -> RecoveryOutcome {
        let policy = self.policy.clone();
        // The caller's context carries a placeholder failure counter (the
        // authoritative one lives here, per track); merge it in so the
        // bounded consecutive-failure rule actually applies.
        let mut ctx = ctx.clone();
        ctx.consecutive_failed_attempts = self
            .tracks
            .get(&session_track)
            .map(|t| t.failed_attempts)
            .unwrap_or(0);
        match eligibility(&ctx, &policy) {
            Eligibility::Eligible => {}
            Eligibility::GapTooLong => return RecoveryOutcome::WindowExpired,
            Eligibility::Disabled => {
                return RecoveryOutcome::Ineligible {
                    reason: "recovery disabled".into(),
                };
            }
            Eligibility::AnchorTooWeak => {
                return RecoveryOutcome::Ineligible {
                    reason: "anchor too weak".into(),
                };
            }
            Eligibility::TooManyFailures => return RecoveryOutcome::TooManyFailures,
            Eligibility::NoAnchor => {
                return RecoveryOutcome::Ineligible {
                    reason: "no anchor".into(),
                };
            }
        }
        let Some(track) = self.tracks.get_mut(&session_track) else {
            return RecoveryOutcome::Ineligible {
                reason: "no visual state (seeded after gap start?)".into(),
            };
        };

        // Advance the rolling box toward the uninflated motion prediction
        // before stepping so `sample_target` preserves the object's true scale
        // (multiplying an already-inflated box by SEARCH_FACTOR dilutes small
        // targets inside the crop).
        let prompt_px = normalized_to_pixel(&ctx.predicted_rect, track.frame_w, track.frame_h);
        track.state.reset_to(prompt_px);

        match self.graph.step(&mut track.state, view) {
            Ok(step) => {
                let candidate = pixel_to_normalized(&step.box_px, view.width, view.height);
                let result = RecoveryResult {
                    candidate_rect: candidate,
                    confidence: step.confidence,
                };
                match evaluate(&ctx, &result, &policy) {
                    RecoveryDecision::Accept => {
                        // Hold step pending claim resolution so a collision drop
                        // does not reset `failed_attempts` or advance visual state.
                        let confidence = step.confidence;
                        track.pending_step = Some((ctx.current_frame, step));
                        RecoveryOutcome::Accepted {
                            rect: candidate,
                            confidence,
                        }
                    }
                    RecoveryDecision::Reject(reason) => {
                        track.failed_attempts += 1;
                        // Rewind the rolling box: a weak prediction must not
                        // drag the next search crop away from the object.
                        track.state.reset_to(track.last_accepted_px);
                        let _ = class;
                        RecoveryOutcome::Rejected { reason }
                    }
                }
            }
            Err(e) => {
                track.failed_attempts += 1;
                track.state.reset_to(track.last_accepted_px);
                RecoveryOutcome::Rejected {
                    reason: format!("tracker step failed: {e}"),
                }
            }
        }
    }
}

fn normalized_to_pixel(r: &NormalizedRect, width: u32, height: u32) -> PixelBox {
    PixelBox::new(
        r.x * width as f32,
        r.y * height as f32,
        r.w * width as f32,
        r.h * height as f32,
    )
}

fn pixel_to_normalized(b: &PixelBox, width: u32, height: u32) -> NormalizedRect {
    NormalizedRect::new(
        b.x / width as f32,
        b.y / height as f32,
        b.w / width as f32,
        b.h / height as f32,
    )
    .expect("normalized rect from in-frame pixel box")
}
