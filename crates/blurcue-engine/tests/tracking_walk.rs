//! Deterministic tracking-walk tests: a scripted VisualTracker against the
//! real fixture clip, exercising the walk contract the editor actions
//! depend on — symmetric frame counting (a one-frame request walks exactly
//! one frame, frame zero included on backward walks), stopping at protected
//! keyframes, suppressions, track ends, media boundaries and the first
//! implausible step, with the precise stop reason on the receipt.
//!
//! No model packs required: the tracker is synthetic and injectable, the
//! media is the committed fixture clip (90 frames, 640x360).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blurcue_domain::{
    ClassId, FrameIndex, NormalizedRect, ObservationAnchor, ObservationOrigin, SourceId, TrackId,
};
use blurcue_engine::pipeline::CancelFlag;
use blurcue_engine::pipeline::retrack::{
    ObservationInfo, OtherTrackBox, TrackSnapshot, WalkDirection, WalkPlan, WalkStop,
    recompute_span, run_tracking_walk,
};
use blurcue_inference::PixelView;
use blurcue_inference::tracking::{PixelBox, TrackState, TrackerStep, VisualTracker};
use blurcue_inference::{InferenceError, InferenceResult};

fn clip() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.exists(), "fixture missing: {}", p.display());
    p
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).unwrap()
}

/// A scripted tracker: every step moves the box right by `dx_px` (frame
/// pixels) at confidence 0.9, with per-step overrides for failure and
/// low-confidence cases. Step counting is local (the real session's
/// `frames_since_seed` advances only inside `UeTrackGraph::step`).
struct ScriptedTracker {
    dx_px: f32,
    base_confidence: f32,
    step_no: u32,
    /// Steps (1-based, walk-relative) that hard-fail the graph call.
    fail_at: Vec<u32>,
    /// Confidence override per step.
    confidence_at: BTreeMap<u32, f32>,
}

impl ScriptedTracker {
    fn drift(dx_px: f32) -> Self {
        Self {
            dx_px,
            base_confidence: 0.9,
            step_no: 0,
            fail_at: vec![],
            confidence_at: BTreeMap::new(),
        }
    }
}

impl VisualTracker for ScriptedTracker {
    fn begin(&mut self, _view: &PixelView, box_px: PixelBox) -> InferenceResult<TrackState> {
        self.step_no = 0;
        Ok(TrackState::from_seed_box(box_px))
    }

    fn step(&mut self, state: &mut TrackState, view: &PixelView) -> InferenceResult<TrackerStep> {
        self.step_no += 1;
        if self.fail_at.contains(&self.step_no) {
            return Err(InferenceError::Tracking("scripted failure".into()));
        }
        let confidence = self
            .confidence_at
            .get(&self.step_no)
            .copied()
            .unwrap_or(self.base_confidence);
        let seed = state.seed_box();
        let box_px = PixelBox::new(
            seed.x + (self.step_no as f32) * self.dx_px,
            seed.y,
            seed.w,
            seed.h,
        )
        .clipped_to(view.width, view.height);
        Ok(TrackerStep { box_px, confidence })
    }
}

fn snapshot(frames: &[(u32, bool)]) -> TrackSnapshot {
    let mut observations = BTreeMap::new();
    for &(f, anchor) in frames {
        observations.insert(
            f,
            ObservationInfo {
                rect: rect(0.4, 0.4, 0.2, 0.2),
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

fn make_plan(seed: u32, direction: WalkDirection, snap: TrackSnapshot) -> WalkPlan {
    WalkPlan {
        source: clip(),
        track: TrackId(1),
        source_id: SourceId(1),
        seed_frame: FrameIndex(seed),
        seed_rect: rect(0.4, 0.4, 0.2, 0.2),
        direction,
        snapshot: snap,
        policy: blurcue_engine::tracking::RecoveryPolicy::default(),
        device: blurcue_inference::DeviceChoice::Cpu,
        min_accept_side_px: None,
        presentation_times: Vec::new(),
    }
}

#[test]
fn one_frame_forward_request_walks_exactly_one_frame() {
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 1 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(
        receipt.walked_frames, 1,
        "a 1-frame forward request walks exactly 1 frame (zero before the fix)"
    );
    assert_eq!(receipt.accepted.len(), 1);
    assert_eq!(receipt.accepted[0].frame, FrameIndex(11));
    assert_eq!(receipt.stop, WalkStop::SpanLimit);
}

#[test]
fn one_frame_backward_request_walks_exactly_one_frame() {
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Backward { max_frames: 1 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 1);
    assert_eq!(receipt.accepted[0].frame, FrameIndex(9));
    assert_eq!(receipt.stop, WalkStop::SpanLimit);
}

#[test]
fn backward_walk_counts_frame_zero() {
    // Seed at 2, request 10 backward frames: frames 1 and 0 exist; frame 0
    // counts as one of the requested; the walk ends at the media boundary
    // — not before frame 0.
    let snap = snapshot(&[(2, true)]);
    let plan = make_plan(2, WalkDirection::Backward { max_frames: 10 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 2, "frames 1 and 0 walked");
    assert!(
        receipt.accepted.iter().any(|b| b.frame == FrameIndex(0)),
        "frame zero included"
    );
    assert_eq!(receipt.stop, WalkStop::MediaBoundary);
}

#[test]
fn forward_walk_respects_media_boundary() {
    // 90-frame clip; seed near the end with a huge request.
    let snap = snapshot(&[(85, true)]);
    let plan = make_plan(85, WalkDirection::Forward { max_frames: 300 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.accepted.last().map(|b| b.frame.0), Some(89));
    assert_eq!(receipt.stop, WalkStop::MediaBoundary);
}

#[test]
fn walk_stops_at_protected_keyframe_with_reason() {
    // Anchors at 10, 15 and 20 (the deterministic span scenario).
    let snap = snapshot(&[(10, true), (15, true), (20, true)]);
    let plan = make_plan(15, WalkDirection::Forward { max_frames: 50 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 4, "frames 16..19 only");
    assert_eq!(receipt.accepted.last().map(|b| b.frame.0), Some(19));
    assert_eq!(
        receipt.stop,
        WalkStop::ProtectedKeyframe {
            frame: FrameIndex(20)
        }
    );
    assert!(
        receipt
            .stop_reason_text()
            .contains("protected keyframe at 20")
    );

    // Backward side: 14..11 only.
    let plan = make_plan(
        15,
        WalkDirection::Backward { max_frames: 50 },
        snapshot(&[(10, true), (15, true), (20, true)]),
    );
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 4);
    assert_eq!(
        receipt.stop,
        WalkStop::ProtectedKeyframe {
            frame: FrameIndex(10)
        }
    );
}

#[test]
fn walk_stops_at_suppression() {
    let mut snap = snapshot(&[(10, true)]);
    snap.suppressions = vec![(13, 20)];
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 30 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 2, "frames 11, 12");
    assert_eq!(
        receipt.stop,
        WalkStop::Suppression {
            frame: FrameIndex(13)
        }
    );
}

#[test]
fn walk_stops_at_user_defined_track_end() {
    let mut snap = snapshot(&[(10, true)]);
    snap.end_frame = Some(14);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 30 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 4, "frames 11..14");
    assert_eq!(
        receipt.stop,
        WalkStop::TrackEnd {
            frame: FrameIndex(15)
        }
    );
}

#[test]
fn walk_stops_at_first_implausible_step() {
    // Confidence collapses at the 4th step: frames 11-13 accepted, 14
    // rejected, walk stops with the policy reason.
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 30 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    tracker.confidence_at.insert(4, 0.01);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 4);
    assert_eq!(receipt.accepted.len(), 3);
    assert_eq!(
        receipt.stop,
        WalkStop::Rejected {
            frame: FrameIndex(14),
            reason: "confidence 0.010 below 0.100".into()
        }
    );
    assert!(receipt.stop_reason_text().contains("stopped at frame 14"));
}

#[test]
fn walk_stops_when_the_object_leaves_the_view() {
    // The scripted tracker compounds its drift from the last accepted box;
    // at 18 px/step the 128-px-wide seed box reaches the right edge of the
    // 640-wide fixture at frame 15 (still 89% visible — accepted) and is
    // clipped to almost nothing at frame 16. The walk stops BEFORE
    // accepting that step and says the object left the view instead of
    // reporting a generic area/motion rejection.
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 30 }, snap);
    let mut tracker = ScriptedTracker::drift(18.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.accepted.len(), 5, "frames 11-15 accepted");
    assert_eq!(
        receipt.stop,
        WalkStop::OutOfView {
            frame: FrameIndex(16)
        }
    );
    assert!(
        receipt.stop_reason_text().contains("left the view at 16"),
        "{}",
        receipt.stop_reason_text()
    );
}

#[test]
fn walk_refuses_to_merge_into_another_track() {
    // Track 2's box sits exactly on the walked box from frame 12 on: the
    // walk stops there (IoU above the policy gate) instead of silently
    // switching identity, and names the other track.
    let mut snap = snapshot(&[(10, true)]);
    snap.others.insert(
        12,
        vec![OtherTrackBox {
            track: TrackId(2),
            class: ClassId(1),
            rect: NormalizedRect::new(0.40, 0.40, 0.20, 0.20).unwrap(),
            anchored: false,
        }],
    );
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 30 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    eprintln!(
        "DEBUG stop={:?} accepted={}",
        receipt.stop,
        receipt.accepted.len()
    );
    assert_eq!(receipt.accepted.len(), 1, "frame 11 accepted only");
    let (merged_track, iou) = match &receipt.stop {
        WalkStop::MergedWithTrack { track, iou, .. } => (*track, *iou),
        other => panic!("expected a merge stop, got {other:?}"),
    };
    assert_eq!(merged_track, TrackId(2));
    assert!(iou > 0.7, "IoU {iou:.3}");
    assert!(
        receipt
            .stop_reason_text()
            .contains("merged with track 2 at 12")
    );
}

#[test]
fn walk_ignores_other_track_boxes_below_the_merge_gate() {
    // Track 2's box only grazes the walked box (low IoU): the walk
    // continues — crossing tracks are normal, merges are not.
    let mut snap = snapshot(&[(10, true)]);
    snap.others.insert(
        12,
        vec![OtherTrackBox {
            track: TrackId(2),
            class: ClassId(1),
            rect: NormalizedRect::new(0.75, 0.05, 0.2, 0.2).unwrap(),
            anchored: false,
        }],
    );
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 5 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.stop, WalkStop::SpanLimit);
    assert_eq!(receipt.accepted.len(), 5);
}

#[test]
fn repeated_walks_from_the_same_seed_are_deterministic() {
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 5 }, snap);
    let mut tracker = ScriptedTracker::drift(2.0);
    let a = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk a");
    let mut tracker = ScriptedTracker::drift(2.0);
    let b = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk b");
    assert_eq!(a.accepted, b.accepted, "repeated runs agree");
    assert_eq!(a.accepted[2].frame.0, 13);
}

#[test]
fn cancelled_walk_publishes_cancelled_not_success() {
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 30 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let cancel = CancelFlag::new();
    cancel.cancel();
    let receipt =
        run_tracking_walk(&plan, &mut tracker, cancel, None).expect("walk returns a receipt");
    assert_eq!(receipt.stop, WalkStop::Cancelled);
    assert!(receipt.accepted.is_empty(), "no boxes published");
    assert_eq!(receipt.walked_frames, 0);
}

#[test]
fn adjacent_anchors_have_zero_eligible_frames() {
    let snap = snapshot(&[(10, true), (11, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 5 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let receipt = run_tracking_walk(&plan, &mut tracker, CancelFlag::new(), None).expect("walk");
    assert_eq!(receipt.walked_frames, 0);
    assert_eq!(
        receipt.stop,
        WalkStop::ProtectedKeyframe {
            frame: FrameIndex(11)
        }
    );
    assert!(receipt.accepted.is_empty());
}

#[test]
fn progress_counter_ticks_per_frame() {
    let snap = snapshot(&[(10, true)]);
    let plan = make_plan(10, WalkDirection::Forward { max_frames: 5 }, snap);
    let mut tracker = ScriptedTracker::drift(1.0);
    let progress = Arc::new(AtomicU64::new(0));
    let receipt = run_tracking_walk(
        &plan,
        &mut tracker,
        CancelFlag::new(),
        Some(progress.clone()),
    )
    .expect("walk");
    assert_eq!(progress.load(Ordering::SeqCst), 5);
    assert_eq!(receipt.walked_frames, 5);
}

#[test]
fn recompute_span_matches_walk_eligibility() {
    // The span helper and the walk agree: anchors 10/20, seed 15 -> 11..=19.
    let snap = snapshot(&[(10, true), (15, false), (20, true)]);
    assert_eq!(recompute_span(&snap, FrameIndex(15)), (11, 19));
}
