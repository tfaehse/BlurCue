//! Bounded UETrack-S recovery policy.
//!
//! Recovery is attempted for an established eligible track after both
//! association passes miss. The policy decides WHEN to attempt (eligibility)
//! and WHETHER to accept a tracker step (plausibility checks). Ordinary,
//! confidently matched boxes incur zero visual-tracker calls — instrumented
//! by the engine through recovery review markers. A weak or implausible prediction
//! must never silently move redaction onto a different object.

use blurcue_domain::{FrameIndex, NormalizedRect};

/// Policy knobs; thresholds are calibrated against labeled clips (G5) and
/// frozen before tuning. Defaults are conservative: a rejected step always
/// surfaces the gap for review rather than guessing.
#[derive(Clone, Debug)]
pub struct RecoveryPolicy {
    pub enabled: bool,
    /// Bounded gap duration: attempts allowed up to this many missed frames.
    pub max_gap_frames: u32,
    /// The anchor must have been confirmed at this score or better.
    pub min_anchor_score: f32,
    /// Minimum tracker confidence to accept a step.
    pub min_confidence: f32,
    /// Area change tolerance between anchor and candidate (fraction).
    pub max_area_change: f32,
    /// Minimum IoU between the candidate box and the motion-predicted box.
    pub min_prediction_iou: f32,
    /// Consecutive failed attempts after which the ID retires.
    pub max_failed_attempts: u32,
    /// "Until loss" walks stop when the tracked box collapses below this
    /// fraction of the last accepted area while touching the frame edge —
    /// the object left the view. Only the tracker's VIEW-CLIPPED box is
    /// observable, so collapse plus edge contact is the honest signal.
    pub min_visible_fraction: f32,
    /// "Until loss" walks stop when the tracked box overlaps a DIFFERENT
    /// track's box above this IoU — the tracker is about to merge into the
    /// other object (ID-switch risk). The stop is surfaced, never silent.
    pub max_cross_iou: f32,
}

impl Default for RecoveryPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            max_gap_frames: 45,
            min_anchor_score: 0.35,
            // UETrack-S center-head scores: measured 0.13 on textured
            // synthetic noise, typically much higher on real faces/plates.
            min_confidence: 0.10,
            max_area_change: 0.6,
            min_prediction_iou: 0.15,
            max_failed_attempts: 2,
            min_visible_fraction: 0.35,
            max_cross_iou: 0.7,
        }
    }
}

impl RecoveryPolicy {
    pub fn from_settings(settings: &crate::settings::RecoverySettings) -> Self {
        Self {
            enabled: settings.enabled,
            max_gap_frames: settings.max_recovery_gap_frames,
            min_confidence: settings.min_confidence,
            max_failed_attempts: settings.max_failed_attempts,
            min_visible_fraction: settings.min_visible_fraction,
            max_cross_iou: settings.max_cross_iou,
            ..Default::default()
        }
    }
}

/// The motion/size context recovery needs from the tracker.
#[derive(Clone, Debug)]
pub struct RecoveryContext {
    pub session_track: u64,
    pub anchor_frame: FrameIndex,
    pub anchor_rect: NormalizedRect,
    pub anchor_score: f32,
    pub predicted_rect: NormalizedRect,
    pub current_frame: FrameIndex,
    pub consecutive_failed_attempts: u32,
}

/// Why a track was (or was not) eligible for recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eligibility {
    Eligible,
    Disabled,
    AnchorTooWeak,
    GapTooLong,
    TooManyFailures,
    NoAnchor,
}

/// Decide whether to attempt tracker recovery for one track on one frame.
pub fn eligibility(ctx: &RecoveryContext, policy: &RecoveryPolicy) -> Eligibility {
    if !policy.enabled {
        return Eligibility::Disabled;
    }
    let gap = ctx.current_frame.0.saturating_sub(ctx.anchor_frame.0);
    if gap == 0 {
        // Track matched this frame; no visual-tracker calls (zero calls on
        // ordinary frames — enforced by the caller's pipeline structure).
        return Eligibility::NoAnchor;
    }
    if ctx.anchor_rect.w <= 0.0 || ctx.anchor_rect.h <= 0.0 {
        return Eligibility::NoAnchor;
    }
    if ctx.anchor_score < policy.min_anchor_score {
        return Eligibility::AnchorTooWeak;
    }
    if gap > policy.max_gap_frames {
        return Eligibility::GapTooLong;
    }
    if ctx.consecutive_failed_attempts >= policy.max_failed_attempts {
        return Eligibility::TooManyFailures;
    }
    Eligibility::Eligible
}

/// The box the tracker searches around for recovery: the motion-predicted
/// box (motion model output, not a guess) grown by a base margin, widened
/// further the longer the track has been unconfirmed — prediction
/// uncertainty grows with the gap — and capped so a long gap can never
/// grow the search past a quarter of the frame.
pub fn recovery_prompt_box(predicted: &NormalizedRect, gap_frames: u32) -> NormalizedRect {
    let widening = (gap_frames as f32 * 0.01).min(0.15);
    predicted.grow(0.10 + widening)
}

/// Hard cap on the recovery prompt's larger side (fraction of the frame).
/// A prompt beyond this size stops being a targeted search.
pub const RECOVERY_PROMPT_MAX_SIDE: f32 = 0.35;

/// Clamp a prompt to [`RECOVERY_PROMPT_MAX_SIDE`] on each axis, keeping the
/// center fixed.
pub fn clamp_prompt(prompt: &NormalizedRect) -> NormalizedRect {
    let mut p = *prompt;
    if p.w > RECOVERY_PROMPT_MAX_SIDE {
        let cx = p.x + 0.5 * p.w;
        p.w = RECOVERY_PROMPT_MAX_SIDE;
        p.x = cx - 0.5 * p.w;
    }
    if p.h > RECOVERY_PROMPT_MAX_SIDE {
        let cy = p.y + 0.5 * p.h;
        p.h = RECOVERY_PROMPT_MAX_SIDE;
        p.y = cy - 0.5 * p.h;
    }
    p
}

/// Evaluate a tracker recovery step against the predeclared plausibility
/// gates. Returns Ok(accepted rect) or Err(reason). A failed step must never
/// erase a valid box: on rejection the caller keeps the prior accepted
/// observation and counts the attempt.
pub struct RecoveryResult {
    pub candidate_rect: NormalizedRect,
    pub confidence: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RecoveryDecision {
    Accept,
    Reject(String),
}

pub fn evaluate(
    ctx: &RecoveryContext,
    result: &RecoveryResult,
    policy: &RecoveryPolicy,
) -> RecoveryDecision {
    if !result.confidence.is_finite() {
        return RecoveryDecision::Reject("non-finite tracker confidence".into());
    }
    if result.confidence < policy.min_confidence {
        return RecoveryDecision::Reject(format!(
            "confidence {:.3} below {:.3}",
            result.confidence, policy.min_confidence
        ));
    }
    if result.candidate_rect.w <= 0.0 || result.candidate_rect.h <= 0.0 {
        return RecoveryDecision::Reject("empty candidate box".into());
    }
    let area_ratio = result.candidate_rect.area() / ctx.anchor_rect.area().max(1e-6);
    if !area_ratio.is_finite() {
        return RecoveryDecision::Reject("degenerate area ratio".into());
    }
    let min_ratio = (1.0 - policy.max_area_change).max(0.1);
    let max_ratio = 1.0 + policy.max_area_change * 2.0;
    if !(min_ratio..=max_ratio).contains(&area_ratio) {
        return RecoveryDecision::Reject(format!("area ratio {area_ratio:.3} outside tolerance"));
    }
    let iou = result.candidate_rect.iou(&ctx.predicted_rect);
    if iou < policy.min_prediction_iou {
        // Small-box center-distance fallback (matching ByteTrack's small-object
        // rule): tiny fast-moving faces/plates can have 0 IoU from 1-frame
        // velocity error while still being right on target.
        let max_dim = ctx
            .predicted_rect
            .w
            .max(ctx.predicted_rect.h)
            .max(result.candidate_rect.w.max(result.candidate_rect.h));
        let small_box_ok = if max_dim <= 0.04 && max_dim > 0.0 {
            let (pcx, pcy) = ctx.predicted_rect.center();
            let (ccx, ccy) = result.candidate_rect.center();
            let dist = ((pcx - ccx).powi(2) + (pcy - ccy).powi(2)).sqrt();
            dist <= 2.5 * max_dim
        } else {
            false
        };
        if !small_box_ok {
            return RecoveryDecision::Reject(format!(
                "IoU vs motion prediction {iou:.3} below {:.3}",
                policy.min_prediction_iou
            ));
        }
    }
    RecoveryDecision::Accept
}

/// Bounded reverse processing span for user-directed backward propagation.
pub fn reverse_span_limit(anchor: FrameIndex, requested: u32, earliest: FrameIndex) -> FrameIndex {
    let target = anchor.0.saturating_sub(requested);
    FrameIndex(target.max(earliest.0))
}

/// The default forward/reverse propagation span (frames per direction) for
/// tracker-driven propagation; the editor dialog can override per request.
pub const PROPAGATION_MAX_SPAN: u32 = 300;

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(gap: u32) -> RecoveryContext {
        RecoveryContext {
            session_track: 7,
            anchor_frame: FrameIndex(10),
            anchor_rect: NormalizedRect::new(0.4, 0.4, 0.2, 0.2).unwrap(),
            anchor_score: 0.8,
            predicted_rect: NormalizedRect::new(0.42, 0.4, 0.2, 0.2).unwrap(),
            current_frame: FrameIndex(10 + gap),
            consecutive_failed_attempts: 0,
        }
    }

    fn result() -> RecoveryResult {
        RecoveryResult {
            candidate_rect: NormalizedRect::new(0.41, 0.39, 0.21, 0.22).unwrap(),
            confidence: 0.5,
        }
    }

    #[test]
    fn eligible_within_bounds() {
        assert_eq!(
            eligibility(&ctx(5), &RecoveryPolicy::default()),
            Eligibility::Eligible
        );
    }

    #[test]
    fn disabled_policy_never_recovers() {
        let p = RecoveryPolicy {
            enabled: false,
            ..Default::default()
        };
        assert_eq!(eligibility(&ctx(5), &p), Eligibility::Disabled);
    }

    #[test]
    fn gap_bound_is_enforced() {
        let p = RecoveryPolicy::default();
        assert_eq!(
            eligibility(&ctx(p.max_gap_frames), &p),
            Eligibility::Eligible
        );
        assert_eq!(
            eligibility(&ctx(p.max_gap_frames + 1), &p),
            Eligibility::GapTooLong
        );
    }

    #[test]
    fn weak_anchor_rejected() {
        let mut c = ctx(5);
        c.anchor_score = 0.2;
        assert_eq!(
            eligibility(&c, &RecoveryPolicy::default()),
            Eligibility::AnchorTooWeak
        );
    }

    #[test]
    fn failure_cap_triggers() {
        let mut c = ctx(5);
        c.consecutive_failed_attempts = 2;
        assert_eq!(
            eligibility(&c, &RecoveryPolicy::default()),
            Eligibility::TooManyFailures
        );
    }

    #[test]
    fn low_confidence_rejected() {
        let c = ctx(5);
        let mut r = result();
        r.confidence = 0.05;
        assert!(matches!(
            evaluate(&c, &r, &RecoveryPolicy::default()),
            RecoveryDecision::Reject(_)
        ));
    }

    #[test]
    fn non_finite_confidence_rejected() {
        let c = ctx(5);
        let mut r = result();
        r.confidence = f32::NAN;
        assert!(matches!(
            evaluate(&c, &r, &RecoveryPolicy::default()),
            RecoveryDecision::Reject(_)
        ));
    }

    #[test]
    fn plausible_result_accepted() {
        let c = ctx(5);
        assert_eq!(
            evaluate(&c, &result(), &RecoveryPolicy::default()),
            RecoveryDecision::Accept
        );
    }

    #[test]
    fn wrong_object_rejected_by_area() {
        let c = ctx(5);
        let r = RecoveryResult {
            candidate_rect: NormalizedRect::new(0.42, 0.4, 0.6, 0.6).unwrap(),
            confidence: 0.5,
        };
        assert!(matches!(
            evaluate(&c, &r, &RecoveryPolicy::default()),
            RecoveryDecision::Reject(_)
        ));
    }

    #[test]
    fn distant_object_rejected_by_prediction_iou() {
        let c = ctx(5);
        let r = RecoveryResult {
            candidate_rect: NormalizedRect::new(0.9, 0.9, 0.2, 0.2).unwrap(),
            confidence: 0.9,
        };
        assert!(matches!(
            evaluate(&c, &r, &RecoveryPolicy::default()),
            RecoveryDecision::Reject(_)
        ));
    }

    #[test]
    fn reverse_span_is_bounded() {
        let anchor = FrameIndex(100);
        let limit = reverse_span_limit(anchor, 50, FrameIndex(0));
        assert_eq!(limit, FrameIndex(50));
        let clamped = reverse_span_limit(anchor, 500, FrameIndex(90));
        assert_eq!(clamped, FrameIndex(90));
    }
}
