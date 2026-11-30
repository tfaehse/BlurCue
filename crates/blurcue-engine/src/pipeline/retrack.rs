//! Tracker-driven tracking actions and span retracks.
//!
//! One walk = seed the verified UETrack-S state from an accepted box on the
//! displayed frame, then step one frame at a time in the requested
//! direction, gating every step against the LAST ACCEPTED box (confidence,
//! area change, prediction IoU). Walks stop at protected keyframes,
//! suppressions, user-defined track ends, media boundaries, the bounded
//! request extent, or the first implausible step — and the precise stop
//! frame + reason come back for review.
//!
//! Walks never write to the document. The accepted boxes return in walk
//! order and the caller commits them as one revision-checked
//! [`EditCommand::ApplyTrackingPatch`]; eligibility is re-verified at
//! materialization, so a stale walk can never overwrite a newer edit.
//!
//! Frame counting is symmetric: N requested frames covers seed+1..seed+N
//! (forward) or seed-1..seed-N (backward, clamped at frame zero — frame 0
//! counts as one of the N).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blurcue_domain::retrack::eligible_retrack_frames;
use blurcue_domain::{
    ClassId, FrameIndex, NormalizedRect, ObservationAnchor, ObservationOrigin, RetrackRow,
    SourceId, TrackId,
};
use blurcue_inference::tracking::{PixelBox, VisualTracker};
use blurcue_inference::{DeviceChoice, PixelView};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::tracking::{
    RecoveryContext, RecoveryDecision, RecoveryPolicy, RecoveryResult, evaluate,
};

/// Direction and bounded extent of one walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkDirection {
    Forward { max_frames: u32 },
    Backward { max_frames: u32 },
}

impl WalkDirection {
    pub const fn max_frames(self) -> u32 {
        match self {
            WalkDirection::Forward { max_frames } | WalkDirection::Backward { max_frames } => {
                max_frames
            }
        }
    }

    pub const fn is_forward(self) -> bool {
        matches!(self, WalkDirection::Forward { .. })
    }
}

/// Static track state a walk is bounded by (snapshot at submission; a
/// concurrent edit invalidates the whole job via the patch revision check).
#[derive(Clone, Debug)]
pub struct TrackSnapshot {
    pub track: TrackId,
    pub source: SourceId,
    pub class: ClassId,
    /// Every observation of the track: presentation frame -> row info.
    pub observations: BTreeMap<u32, ObservationInfo>,
    /// Suppressed spans (inclusive) of this track.
    pub suppressions: Vec<(u32, u32)>,
    /// User-defined end frame when the track ended.
    pub end_frame: Option<u32>,
    /// OTHER tracks' boxes per presentation frame — the until-loss merge
    /// check (a walk that drifts onto another track's object stops and
    /// says so instead of silently switching identity).
    pub others: BTreeMap<u32, Vec<OtherTrackBox>>,
}

/// One OTHER track's box on a frame. `anchored` marks independently
/// supported evidence (detector/human anchor on that row): a walk must not
/// approach such a box even at low IoU — tiny adjacent boxes (a plate plus
/// its shadow strip) sit far below the merge IoU while still claiming the
/// same object's pixels.
#[derive(Clone, Copy, Debug)]
pub struct OtherTrackBox {
    pub track: TrackId,
    pub class: ClassId,
    pub rect: NormalizedRect,
    pub anchored: bool,
}

#[derive(Clone, Debug)]
pub struct ObservationInfo {
    pub rect: NormalizedRect,
    pub origin: ObservationOrigin,
    pub anchor: Option<ObservationAnchor>,
    /// The row carries an accepted pixel mask: the auto retrack never walks
    /// into it (a recompute would orphan the mask's pixel space), matching
    /// the one shared eligibility rule (blurcue_domain::retrack).
    pub masked: bool,
}

impl TrackSnapshot {
    /// A protected keyframe: a human or qualifying detector anchor.
    pub fn is_protected(&self, frame: u32) -> bool {
        self.observations
            .get(&frame)
            .is_some_and(|o| o.anchor.is_some())
    }

    /// A row carrying an accepted pixel mask: a shared-rule boundary (the
    /// walk stops before it; a recompute there would orphan the mask).
    pub fn is_masked(&self, frame: u32) -> bool {
        self.observations.get(&frame).is_some_and(|o| o.masked)
    }

    /// Inside an explicit suppression span (the walk must not enter).
    pub fn is_suppressed(&self, frame: u32) -> bool {
        self.suppressions
            .iter()
            .any(|(from, to)| frame >= *from && frame <= *to)
    }

    /// The accepted box on `frame` (the walk seed).
    pub fn rect_at(&self, frame: u32) -> Option<NormalizedRect> {
        self.observations.get(&frame).map(|o| o.rect)
    }

    /// The strongest overlap of `rect` with a DIFFERENT track's box on
    /// `frame`, above `threshold` (until-loss merge check). Independently
    /// supported (anchored) same-class boxes also stop the walk at LOW
    /// overlap: adjacent tiny boxes (a plate and its shadow strip) sit far
    /// below the merge IoU while plausibly claiming the same object — and
    /// a detection-backed owner always wins the pixels.
    pub fn merge_candidate(
        &self,
        frame: u32,
        rect: &NormalizedRect,
        threshold: f32,
    ) -> Option<(TrackId, f32)> {
        self.others
            .get(&frame)?
            .iter()
            .map(|other| {
                let iou = rect.iou(&other.rect);
                let claimed = other.anchored
                    && other.class == self.class
                    && (iou >= ANCHORED_CLAIM_MIN_IOU
                        || center_distance(rect, &other.rect)
                            <= ANCHORED_CLAIM_CENTER_SIZES
                                * rect
                                    .w
                                    .max(rect.h)
                                    .max(other.rect.w.max(other.rect.h))
                                    .max(1e-4));
                (other.track, claimed, iou)
            })
            .filter(|(_, claimed, iou)| *claimed || *iou > threshold)
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(track, _, iou)| (track, iou))
    }
}

/// Center-to-center distance between two normalized boxes.
fn center_distance(a: &NormalizedRect, b: &NormalizedRect) -> f32 {
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
}

/// Minimum IoU at which an anchored same-class other box claims the pixels.
pub const ANCHORED_CLAIM_MIN_IOU: f32 = 0.1;
/// Center proximity (in box sizes) at which an anchored same-class other
/// box claims the pixels even at zero IoU.
pub const ANCHORED_CLAIM_CENTER_SIZES: f32 = 1.5;

/// Recompute bounds for a seed edit: the span between the nearest protected
/// keyframes (exclusive on both sides). Only these frames are eligible for
/// recompute; anchors 10 and 20 with a seed at 15 leave exactly 11..=19.
pub fn recompute_span(snapshot: &TrackSnapshot, seed: FrameIndex) -> (u32, u32) {
    let prev = snapshot
        .observations
        .keys()
        .rev()
        .find(|f| **f < seed.0 && (snapshot.is_protected(**f) || snapshot.is_masked(**f)))
        .map(|f| f + 1)
        .unwrap_or(0);
    let next = snapshot
        .observations
        .keys()
        .find(|f| **f > seed.0 && (snapshot.is_protected(**f) || snapshot.is_masked(**f)))
        .map(|f| f.saturating_sub(1))
        .unwrap_or(u32::MAX);
    (prev, next)
}

/// Frames an AUTOMATIC span retrack may walk, per direction: `(forward,
/// backward)` counted from the seed. Unlike an explicit user walk, the
/// retrack never extends into unseen video — each side is capped by the
/// tracked extent (the farthest EXISTING row within the protected span).
/// Tracked 0..=10 with a seed edit at 6 walks at most 4 frames forward
/// (7..=10) and 5 backward (1..=5); frame 11 is untouched. A side without
/// existing rows walks zero frames (a standalone box waits for an explicit
/// direction before extending into unseen video).
pub fn span_retrack_frames(snapshot: &TrackSnapshot, seed: FrameIndex) -> (u32, u32) {
    // The ONE shared eligibility rule (blurcue_domain::retrack): contiguous
    // EXISTING derived rows outward from the seed, stopping before gaps,
    // protected anchors, manual rows, accepted masks, suppressions and the
    // track end. The automatic retrack never extends into unseen video —
    // explicit user walks keep doing that.
    let rows: Vec<RetrackRow> = snapshot
        .observations
        .iter()
        .map(|(f, o)| RetrackRow {
            frame: *f,
            protected: o.anchor.is_some(),
            manual: o.origin.is_manual(),
            masked: o.masked,
            suppressed: snapshot.is_suppressed(*f),
        })
        .collect();
    let (forward, backward) = eligible_retrack_frames(&rows, seed.0);
    let reach = |v: &[u32]| v.last().map(|f| f.abs_diff(seed.0)).unwrap_or(0);
    (reach(&forward), reach(&backward))
}

/// One walk request.
#[derive(Clone, Debug)]
pub struct WalkPlan {
    pub source: PathBuf,
    pub track: TrackId,
    pub source_id: SourceId,
    /// The displayed frame the action starts from (must carry a box).
    pub seed_frame: FrameIndex,
    pub seed_rect: NormalizedRect,
    pub direction: WalkDirection,
    /// Track state at submission (protection, suppressions, end).
    pub snapshot: TrackSnapshot,
    pub policy: RecoveryPolicy,
    pub device: DeviceChoice,
    /// Stop the walk when the accepted box's larger side falls below this
    /// many source pixels (automatic backfill: a box too small to redact
    /// meaningfully marks the true visibility onset instead of following
    /// sub-pixel texture). None = no size floor (manual walks).
    pub min_accept_side_px: Option<f32>,
    /// Optional preloaded presentation timestamps so random seeks jump to the
    /// exact frame PTS without scanning from frame 0.
    pub presentation_times: Vec<blurcue_domain::MediaTime>,
}

/// Why a walk stopped (the precise reason surfaced for review).
#[derive(Clone, Debug, PartialEq)]
pub enum WalkStop {
    /// Walked the whole requested extent.
    SpanLimit,
    /// Presentation frames exhausted.
    MediaBoundary,
    /// The plausibility policy rejected a step.
    Rejected {
        frame: FrameIndex,
        reason: String,
    },
    /// The next frame is a protected keyframe.
    ProtectedKeyframe {
        frame: FrameIndex,
    },
    /// The next frame sits inside a suppression span.
    Suppression {
        frame: FrameIndex,
    },
    /// The next frame is beyond the track's user-defined end.
    TrackEnd {
        frame: FrameIndex,
    },
    /// The next row carries an accepted pixel mask (shared-rule boundary).
    MaskedRow {
        frame: FrameIndex,
    },
    /// The tracked box collapsed against the frame edge: the object left
    /// the view (until-loss stop; the last mostly-visible box is kept).
    OutOfView {
        frame: FrameIndex,
    },
    /// The tracked box overlaps a DIFFERENT track's box above the policy
    /// threshold — the walk refuses to merge identities.
    MergedWithTrack {
        frame: FrameIndex,
        track: TrackId,
        iou: f32,
    },
    /// The accepted box shrank below the walk's minimum useful size (an
    /// automatic backfill's floor): smaller boxes carry no redaction value
    /// and tracking sub-pixel texture invites drift onto context.
    TooSmall {
        frame: FrameIndex,
    },
    Cancelled,
    /// No eligible frames existed (e.g. the seed abuts another keyframe).
    NoFrames,
}

/// Result of one walk (reported to the editor; the caller commits).
#[derive(Clone, Debug)]
pub struct WalkReceipt {
    pub track: TrackId,
    pub seed: FrameIndex,
    pub forward: bool,
    pub requested_frames: u32,
    pub walked_frames: u32,
    /// Accepted boxes in walk order (nearest the seed first).
    pub accepted: Vec<blurcue_domain::TrackingPatchBox>,
    pub last_frame: Option<FrameIndex>,
    pub stop: WalkStop,
    pub last_confidence: Option<f32>,
    /// Wall-clock cost of the tracker steps (inference only, excludes
    /// decode and session setup).
    pub inference_ms: u64,
    /// End-to-end walk cost including decode and seeding.
    pub total_ms: u64,
}

impl WalkReceipt {
    /// Short human-readable stop reason for the UI.
    pub fn stop_reason_text(&self) -> String {
        match &self.stop {
            WalkStop::SpanLimit => format!(
                "tracked {} frame(s) — requested extent reached",
                self.walked_frames
            ),
            WalkStop::MediaBoundary => {
                format!("tracked {} frame(s) — end of video", self.walked_frames)
            }
            WalkStop::Rejected { frame, reason } => format!(
                "stopped at frame {} after {} frame(s): {}",
                frame.0, self.walked_frames, reason
            ),
            WalkStop::ProtectedKeyframe { frame } => format!(
                "tracked {} frame(s) — protected keyframe at {} kept",
                self.walked_frames, frame.0
            ),
            WalkStop::Suppression { frame } => format!(
                "tracked {} frame(s) — suppressed span starts at {}",
                self.walked_frames, frame.0
            ),
            WalkStop::TrackEnd { frame } => format!(
                "tracked {} frame(s) — track ends at {}",
                self.walked_frames, frame.0
            ),
            WalkStop::MaskedRow { frame } => format!(
                "tracked {} frame(s) — accepted mask at {} kept",
                self.walked_frames, frame.0
            ),
            WalkStop::OutOfView { frame } => format!(
                "tracked {} frame(s) — the box left the view at {}",
                self.walked_frames, frame.0
            ),
            WalkStop::MergedWithTrack { frame, track, iou } => format!(
                "tracked {} frame(s) — merged with track {} at {} (IoU {iou:.2})",
                self.walked_frames, track.0, frame.0
            ),
            WalkStop::TooSmall { frame } => format!(
                "tracked {} frame(s) — the box fell below the useful-size floor at {}",
                self.walked_frames, frame.0
            ),
            WalkStop::Cancelled => "cancelled".into(),
            WalkStop::NoFrames => "nothing to track (no eligible frames)".into(),
        }
    }
}

/// Run one tracker-driven walk. Generic over the visual tracker so
/// deterministic tests can inject synthetic trackers; production passes the
/// verified UETrack-S session held by a warm worker.
pub fn run_tracking_walk<T: VisualTracker>(
    plan: &WalkPlan,
    tracker: &mut T,
    cancel: crate::pipeline::CancelFlag,
    progress: Option<Arc<AtomicU64>>,
) -> Result<WalkReceipt, EngineError> {
    let mut reader = SourceReader::open(&plan.source)?;
    if !plan.presentation_times.is_empty() {
        let _ = reader.preload_presentation_index(&plan.presentation_times);
    }
    run_tracking_walk_with_reader(plan, &mut reader, tracker, cancel, progress)
}

/// Run one tracker-driven walk using an already-opened (and optionally
/// pre-indexed) `SourceReader`.
pub(crate) fn run_tracking_walk_with_reader<T: VisualTracker>(
    plan: &WalkPlan,
    reader: &mut SourceReader,
    tracker: &mut T,
    cancel: crate::pipeline::CancelFlag,
    progress: Option<Arc<AtomicU64>>,
) -> Result<WalkReceipt, EngineError> {
    let started = std::time::Instant::now();
    let probe = reader.probe().clone();
    let v = probe.video.as_ref().ok_or_else(|| {
        EngineError::Media(blurcue_media::MediaError::UnsupportedInput(
            "no video stream".into(),
        ))
    })?;
    let width = v.display_width;
    let height = v.display_height;

    // Decode the seed frame and extract the template (zero inference).
    reader.seek_presentation(plan.seed_frame)?;
    let seed_data = reader.next_video()?.ok_or_else(|| {
        EngineError::Media(blurcue_media::MediaError::UnsupportedInput(
            "seed frame missing".into(),
        ))
    })?;
    if seed_data.index != plan.seed_frame {
        return Err(EngineError::Media(
            blurcue_media::MediaError::UnsupportedInput(
                "seek did not land on the seed frame".into(),
            ),
        ));
    }
    let seed_px = to_px(&plan.seed_rect, width, height);
    let seed_view = PixelView::new(
        seed_data.pixels.as_slice(),
        seed_data.pixels.width(),
        seed_data.pixels.height(),
        seed_data.pixels.width() * 3,
    );
    let mut state = tracker
        .begin(&seed_view, seed_px)
        .map_err(EngineError::from)?;

    // The requested extent (symmetric, includes frame zero on backward
    // walks) intersected with what this walk may still propose.
    let requested = plan.direction.max_frames();
    let last_requested = match plan.direction {
        WalkDirection::Forward { .. } => plan.seed_frame.0.saturating_add(requested),
        WalkDirection::Backward { .. } => plan.seed_frame.0.saturating_sub(requested),
    };
    let next_of = |f: u32| -> Option<u32> {
        if plan.direction.is_forward() {
            Some(f + 1)
        } else {
            f.checked_sub(1)
        }
    };

    let mut accepted = Vec::new();
    let mut walked: u32 = 0;
    let mut inference_ms: u64 = 0;
    let mut last_confidence: Option<f32> = None;
    // Motion comparison is against the LAST ACCEPTED box, not the seed.
    let mut last_accepted = plan.seed_rect;
    // Constant-velocity motion prediction for the walk: each step's
    // plausibility gate and the visual tracker's search crop consume the
    // prediction for the CURRENT frame (not the stale last-known box), so
    // fast movers stay inside the crop and the gates stay honest.
    let mut motion = crate::tracking::MotionModel::from_rect(&plan.seed_rect);
    let mut bwd_cache = BackwardFrameCache::new(last_requested);
    #[allow(unused_assignments)]
    let mut stop = WalkStop::NoFrames;

    let mut next = match next_of(plan.seed_frame.0) {
        Some(f) => f,
        None => {
            return Ok(finish(
                plan,
                started,
                walked,
                accepted,
                last_confidence,
                inference_ms,
                WalkStop::NoFrames,
            ));
        }
    };

    loop {
        if cancel.is_cancelled() {
            stop = WalkStop::Cancelled;
            break;
        }

        // 1. Request extent (symmetric count).
        if plan.direction.is_forward() {
            if next > last_requested {
                stop = WalkStop::SpanLimit;
                break;
            }
        } else if next < last_requested {
            stop = WalkStop::SpanLimit;
            break;
        }

        // 2. Protected boundaries in priority order.
        let snap = &plan.snapshot;
        if snap.is_protected(next) {
            stop = WalkStop::ProtectedKeyframe {
                frame: FrameIndex(next),
            };
            break;
        }
        if snap.is_masked(next) {
            stop = WalkStop::MaskedRow {
                frame: FrameIndex(next),
            };
            break;
        }
        if snap.is_suppressed(next) {
            stop = WalkStop::Suppression {
                frame: FrameIndex(next),
            };
            break;
        }
        if snap.end_frame.is_some_and(|end| next > end) {
            stop = WalkStop::TrackEnd {
                frame: FrameIndex(next),
            };
            break;
        }

        // 3. Decode this frame (forward decodes sequentially from the seed;
        //    backward walks decode in GOP-friendly forward chunks and serve
        //    frames in reverse without seeking per frame).
        let step_started = std::time::Instant::now();
        let frame = if plan.direction.is_forward() {
            match decode_exact(reader, next, true) {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => {
                    stop = WalkStop::MediaBoundary;
                    break;
                }
            }
        } else {
            match bwd_cache.take(reader, next) {
                Ok(Some(f)) => f,
                Ok(None) | Err(_) => {
                    stop = WalkStop::MediaBoundary;
                    break;
                }
            }
        };
        if frame.index != FrameIndex(next) {
            stop = WalkStop::MediaBoundary;
            break;
        }
        let view = PixelView::new(
            frame.pixels.as_slice(),
            frame.pixels.width(),
            frame.pixels.height(),
            frame.pixels.width() * 3,
        );

        let ctx = RecoveryContext {
            session_track: plan.track.0,
            anchor_frame: plan.seed_frame,
            anchor_rect: last_accepted,
            anchor_score: 1.0, // user anchors are fully trusted
            // Real motion prediction for THIS step (per-step scale checks
            // stay anchored on the last accepted box via anchor_rect).
            predicted_rect: {
                motion.predict();
                motion.predicted_rect()
            },
            current_frame: FrameIndex(next),
            consecutive_failed_attempts: 0,
        };
        let step = match tracker.step(&mut state, &view) {
            Ok(s) => s,
            Err(e) => {
                stop = WalkStop::Rejected {
                    frame: FrameIndex(next),
                    reason: format!("tracker step failed: {e}"),
                };
                break;
            }
        };
        walked += 1;
        inference_ms += step_started.elapsed().as_millis() as u64;
        if let Some(p) = &progress {
            p.store(walked as u64, Ordering::SeqCst);
        }

        let candidate = match NormalizedRect::new(
            step.box_px.x / width as f32,
            step.box_px.y / height as f32,
            step.box_px.w / width as f32,
            step.box_px.h / height as f32,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Err(EngineError::Config(format!(
                    "walk produced invalid rect: {e}"
                )));
            }
        };
        // Until-loss semantics, applied to EVERY walk (bounded or
        // until-loss), BEFORE the generic plausibility gates so the reason
        // is the informative one: a step landing on another track's box is
        // an identity merge waiting to happen, and a step whose box
        // collapsed against the frame edge means the object left the view.
        // Both stop BEFORE accepting the step — the last sound box is kept.
        if let Some((other, iou)) =
            snap.merge_candidate(next, &candidate, plan.policy.max_cross_iou)
        {
            state.reset_to(to_px(&last_accepted, width, height));
            stop = WalkStop::MergedWithTrack {
                frame: FrameIndex(next),
                track: other,
                iou,
            };
            break;
        }
        if view_exit_fraction(&step.box_px, &last_accepted, width, height)
            < plan.policy.min_visible_fraction
        {
            state.reset_to(to_px(&last_accepted, width, height));
            stop = WalkStop::OutOfView {
                frame: FrameIndex(next),
            };
            break;
        }
        if let Some(min_side) = plan.min_accept_side_px {
            let side_px = candidate.w.max(candidate.h) * width.max(height) as f32;
            if side_px < min_side {
                state.reset_to(to_px(&last_accepted, width, height));
                stop = WalkStop::TooSmall {
                    frame: FrameIndex(next),
                };
                break;
            }
        }
        let result = RecoveryResult {
            candidate_rect: candidate,
            confidence: step.confidence,
        };
        // The first step has no velocity estimate. A strong local match
        // can move clear of a small seed before the second frame.
        let mut policy = plan.policy.clone();
        if walked == 1 && last_accepted.w.max(last_accepted.h) <= 0.05 && step.confidence >= 0.5 {
            let (x, y) = last_accepted.center();
            let (u, v) = candidate.center();
            if ((u - x) / last_accepted.w).hypot((v - y) / last_accepted.h) <= 3.0 {
                policy.min_prediction_iou = 0.0;
            }
        }
        match evaluate(&ctx, &result, &policy) {
            RecoveryDecision::Accept => {
                state.accept(&step);
                motion.update(&candidate);
                last_accepted = candidate;
                last_confidence = Some(step.confidence);
                accepted.push(blurcue_domain::TrackingPatchBox {
                    frame: FrameIndex(next),
                    rect: candidate,
                    confidence: step.confidence,
                });
            }
            RecoveryDecision::Reject(reason) => {
                // Rewind the rolling box: a weak prediction must not drag
                // the next search crop away from the object.
                state.reset_to(to_px(&last_accepted, width, height));
                stop = WalkStop::Rejected {
                    frame: FrameIndex(next),
                    reason,
                };
                break;
            }
        }

        match next_of(next) {
            Some(f) => next = f,
            None => {
                // The presentation floor (frame zero) ended the walk before
                // the requested extent did.
                stop = WalkStop::MediaBoundary;
                break;
            }
        }
    }

    Ok(finish(
        plan,
        started,
        walked,
        accepted,
        last_confidence,
        inference_ms,
        stop,
    ))
}

/// Visible fraction of the tracked box relative to the last accepted one.
/// The tracker's box is clipped to the view, so the object leaving the
/// view shows up as collapse AT the frame edge; away from the edge a
/// shrink is genuine scale change, not an exit.
fn view_exit_fraction(
    box_px: &blurcue_inference::tracking::PixelBox,
    last_accepted: &NormalizedRect,
    width: u32,
    height: u32,
) -> f32 {
    let at_edge = box_px.x <= 0.5
        || box_px.y <= 0.5
        || box_px.x + box_px.w >= width as f32 - 0.5
        || box_px.y + box_px.h >= height as f32 - 0.5;
    if !at_edge {
        return 1.0;
    }
    let last_area =
        (last_accepted.w * width as f32).max(1e-6) * (last_accepted.h * height as f32).max(1e-6);
    (box_px.w.max(0.0) * box_px.h.max(0.0)) / last_area
}

#[allow(clippy::too_many_arguments)]
fn finish(
    plan: &WalkPlan,
    started: std::time::Instant,
    walked: u32,
    accepted: Vec<blurcue_domain::TrackingPatchBox>,
    last_confidence: Option<f32>,
    inference_ms: u64,
    stop: WalkStop,
) -> WalkReceipt {
    WalkReceipt {
        track: plan.track,
        seed: plan.seed_frame,
        forward: plan.direction.is_forward(),
        requested_frames: plan.direction.max_frames(),
        walked_frames: walked,
        accepted,
        last_frame: None,
        stop,
        last_confidence,
        inference_ms,
        total_ms: started.elapsed().as_millis() as u64,
    }
    .with_last_frame()
}

impl WalkReceipt {
    fn with_last_frame(mut self) -> Self {
        self.last_frame = self.accepted.last().map(|b| b.frame);
        self
    }
}

fn to_px(r: &NormalizedRect, width: u32, height: u32) -> PixelBox {
    PixelBox::new(
        r.x * width as f32,
        r.y * height as f32,
        r.w * width as f32,
        r.h * height as f32,
    )
    .clipped_to(width, height)
}

/// Chunked reverse frame cache for backward walks: instead of calling
/// `seek_presentation` on every single backward frame (which forces FFmpeg to
/// re-decode from the preceding keyframe O(N × GOP) times), we seek ONCE to
/// `max(min_frame, target - CHUNK + 1)`, decode forward sequentially up to
/// `target`, and serve the buffered chunk in reverse in O(1).
struct BackwardFrameCache {
    min_frame: u32,
    frames: BTreeMap<u32, blurcue_media::DecodedVideoFrame>,
}

impl BackwardFrameCache {
    const CHUNK_FRAMES: u32 = 32;

    fn new(min_frame: u32) -> Self {
        Self {
            min_frame,
            frames: BTreeMap::new(),
        }
    }

    fn take(
        &mut self,
        reader: &mut SourceReader,
        target: u32,
    ) -> Result<Option<blurcue_media::DecodedVideoFrame>, blurcue_media::MediaError> {
        if let Some(frame) = self.frames.remove(&target) {
            return Ok(Some(frame));
        }
        self.frames.clear();
        let start = target
            .saturating_sub(Self::CHUNK_FRAMES - 1)
            .max(self.min_frame);
        reader.seek_presentation(FrameIndex(start))?;
        let mut wanted = None;
        while let Some(frame) = reader.next_video()? {
            let idx = frame.index.0;
            if idx == target {
                wanted = Some(frame);
                break;
            }
            if idx > target {
                break;
            }
            if idx >= start {
                self.frames.insert(idx, frame);
            }
        }
        Ok(wanted)
    }
}

/// Decode exactly the presentation frame `index`. Forward walks decode
/// sequentially (the common case after seeding); any mismatch seeks.
fn decode_exact(
    reader: &mut SourceReader,
    index: u32,
    sequential: bool,
) -> Result<Option<blurcue_media::DecodedVideoFrame>, blurcue_media::MediaError> {
    if sequential {
        if let Some(frame) = reader.next_video()? {
            if frame.index == FrameIndex(index) {
                return Ok(Some(frame));
            }
        }
    }
    reader.seek_presentation(FrameIndex(index))?;
    reader.next_video()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(frames: &[(u32, bool)]) -> TrackSnapshot {
        let mut observations = BTreeMap::new();
        for &(f, anchor) in frames {
            observations.insert(
                f,
                ObservationInfo {
                    rect: NormalizedRect::new(0.1, 0.1, 0.2, 0.2).unwrap(),
                    origin: if anchor {
                        ObservationOrigin::Manual
                    } else {
                        ObservationOrigin::Propagation
                    },
                    anchor: anchor.then_some(ObservationAnchor::Human),
                    masked: false,
                },
            );
        }
        TrackSnapshot {
            track: TrackId(1),
            source: SourceId(1),
            class: ClassId(1),
            observations,
            suppressions: vec![],
            end_frame: None,
            others: BTreeMap::new(),
        }
    }

    #[test]
    fn anchored_same_class_neighbor_stops_the_walk() {
        // The Fiat-plate residual: a backfill prefix box adjacent to a
        // detection-anchored same-class plate (IoU ~0.2, center within one
        // box size) must stop — the detection owns the pixels. The same
        // geometry without an anchor (a derived row) does not stop, and a
        // cross-class anchored box (a face over a plate) never stops.
        let plate = NormalizedRect::new(0.644, 0.546, 0.029, 0.018).unwrap();
        let adjacent = NormalizedRect::new(0.618, 0.547, 0.013, 0.027).unwrap();
        let others = BTreeMap::from([(
            450u32,
            vec![OtherTrackBox {
                track: TrackId(43),
                class: ClassId(3),
                rect: plate,
                anchored: true,
            }],
        )]);
        let snap = TrackSnapshot {
            track: TrackId(53),
            source: SourceId(1),
            class: ClassId(3),
            observations: BTreeMap::new(),
            suppressions: vec![],
            end_frame: None,
            others,
        };
        assert!(
            snap.merge_candidate(450, &adjacent, 0.7).is_some(),
            "anchored same-class neighbor must claim the pixels"
        );
        // Derived (non-anchored) neighbor: only the plain IoU rule applies.
        let derived = BTreeMap::from([(
            450u32,
            vec![OtherTrackBox {
                track: TrackId(43),
                class: ClassId(3),
                rect: plate,
                anchored: false,
            }],
        )]);
        let snap = TrackSnapshot {
            others: derived,
            ..snap
        };
        assert!(snap.merge_candidate(450, &adjacent, 0.7).is_none());
        // Cross-class anchored (a face box over the plate region): never.
        let cross = BTreeMap::from([(
            450u32,
            vec![OtherTrackBox {
                track: TrackId(7),
                class: ClassId(1),
                rect: plate,
                anchored: true,
            }],
        )]);
        let snap = TrackSnapshot {
            others: cross,
            ..snap
        };
        assert!(snap.merge_candidate(450, &adjacent, 0.7).is_none());
    }

    #[test]
    fn recompute_span_bounded_by_protected_keyframes() {
        // Anchors at 10 and 20; derived rows in between.
        let snap = snapshot(&[
            (10, true),
            (11, false),
            (12, false),
            (13, false),
            (14, false),
            (15, false),
            (16, false),
            (17, false),
            (18, false),
            (19, false),
            (20, true),
        ]);
        // Edit at 15: eligible window is 11..=19.
        assert_eq!(recompute_span(&snap, FrameIndex(15)), (11, 19));
        // Edit at 12: same window (10 protects below, 20 above).
        assert_eq!(recompute_span(&snap, FrameIndex(12)), (11, 19));
        // Edit at the anchor 10: 0..=9 below it, 19 above.
        assert_eq!(recompute_span(&snap, FrameIndex(10)), (0, 19));
        // Edit at the anchor 20: 11 below it, open above.
        assert_eq!(recompute_span(&snap, FrameIndex(20)), (11, u32::MAX));
    }

    #[test]
    fn recompute_span_without_neighbors_reaches_media_bounds() {
        let snap = snapshot(&[(15, false)]);
        assert_eq!(recompute_span(&snap, FrameIndex(15)), (0, u32::MAX));
    }

    #[test]
    fn recompute_span_abutting_anchors_has_zero_width() {
        let snap = snapshot(&[(5, true), (6, true)]);
        // A seed at 5 is bounded by nothing below (0) and by 6 above.
        assert_eq!(recompute_span(&snap, FrameIndex(5)), (0, 5));
    }

    #[test]
    fn span_retrack_respects_the_tracked_extent() {
        // Draw at 0, track forwards through 10, edit the derived frame 6:
        // only EXISTING dependent frames are recomputable — 1..=5 below,
        // 7..=10 above — and frame 11 (unseen video) is never touched.
        let snap = snapshot(&[
            (0, true),
            (1, false),
            (2, false),
            (3, false),
            (4, false),
            (5, false),
            (6, false),
            (7, false),
            (8, false),
            (9, false),
            (10, false),
        ]);
        assert_eq!(span_retrack_frames(&snap, FrameIndex(6)), (4, 5));
    }

    #[test]
    fn span_retrack_between_anchors_updates_only_intervening_rows() {
        // Anchors at 10 and 20 with derived rows between: an edit at 15 may
        // update exactly 11..=14 and 16..=19.
        let snap = snapshot(&[
            (10, true),
            (11, false),
            (12, false),
            (13, false),
            (14, false),
            (15, false),
            (16, false),
            (17, false),
            (18, false),
            (19, false),
            (20, true),
        ]);
        assert_eq!(span_retrack_frames(&snap, FrameIndex(15)), (4, 4));
        // Editing the anchor 10 itself: 11..=19 above, nothing below.
        assert_eq!(span_retrack_frames(&snap, FrameIndex(10)), (9, 0));
    }

    #[test]
    fn span_retrack_of_a_standalone_box_walks_nothing() {
        // A freshly drawn box waits for an explicit direction before
        // extending into unseen video: zero eligible frames on both sides.
        let snap = snapshot(&[(0, true)]);
        assert_eq!(span_retrack_frames(&snap, FrameIndex(0)), (0, 0));
    }

    #[test]
    fn span_retrack_abutting_anchors_walks_nothing() {
        let snap = snapshot(&[(5, true), (6, true)]);
        assert_eq!(span_retrack_frames(&snap, FrameIndex(5)), (0, 0));
        assert_eq!(span_retrack_frames(&snap, FrameIndex(6)), (0, 0));
    }

    #[test]
    fn suppression_and_protection_shaped_by_snapshot() {
        let mut snap = snapshot(&[(10, true), (20, true)]);
        snap.suppressions = vec![(14, 16)];
        assert!(snap.is_suppressed(15));
        assert!(!snap.is_suppressed(13));
        assert!(snap.is_protected(10));
        assert!(!snap.is_protected(15));
        assert!(snap.rect_at(20).is_some());
    }

    #[test]
    fn direction_frames_counted_symmetrically() {
        let fwd = WalkDirection::Forward { max_frames: 7 };
        let bwd = WalkDirection::Backward { max_frames: 7 };
        assert_eq!(fwd.max_frames(), 7);
        assert_eq!(bwd.max_frames(), 7);
        assert!(fwd.is_forward());
        assert!(!bwd.is_forward());
    }
}
