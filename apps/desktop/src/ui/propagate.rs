//! Propagate dialog (the named secondary actions): starts from the selected
//! track's anchor and offers direction (Forward / Backward), extent (end
//! frame or next manual anchor) and mode — Hold box or Interpolate between
//! two manual anchors. The primary visual-tracker actions are the
//! inspector's Track forwards/backwards buttons (UETrack-S, pack-gated);
//! the dialog's Tracker mode reaches the same walk.
//!
//! Apply-on-confirm with a clear summary line; the apply is ONE undoable
//! engine edit command (no pixel preview is faked). All span/count math is
//! pure and unit tested; the engine honors manual anchors and track ends,
//! and the written count mirrors that walk exactly.

use super::kit;
use super::tokens::{self, Palette};
use blurcue_domain::{EditCommand, FrameIndex, FrameSpan, TrackId};

use blurcue_engine::runtime::frame_key_at;

// ---------------------------------------------------------------------------
// Dialog state (owned by the app between frames)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PropagateDirection {
    #[default]
    Forward,
    Backward,
}

impl PropagateDirection {
    pub const fn label(self) -> &'static str {
        match self {
            PropagateDirection::Forward => "Forward",
            PropagateDirection::Backward => "Backward",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropagateExtent {
    /// Copy/interpolate up to this frame number.
    EndFrame(u32),
    /// Stop at the next manual anchor in the direction.
    NextAnchor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PropagateMode {
    #[default]
    /// Hold box: copy the anchor rect across the span.
    HoldBox,
    /// Interpolate between the anchor and a second manual anchor.
    Interpolate,
    /// Tracker (UETrack-S): requires the tracking pack.
    Tracker,
}

impl PropagateMode {
    pub const fn label(self) -> &'static str {
        match self {
            PropagateMode::HoldBox => "Hold box",
            PropagateMode::Interpolate => "Interpolate",
            PropagateMode::Tracker => "Visual tracker",
        }
    }
}

/// Dialog state owned by the app; reset on open.
#[derive(Clone, Debug, PartialEq)]
pub struct PropagateDialogState {
    pub open: bool,
    pub direction: PropagateDirection,
    /// End-frame extent (default: the track's last geometry frame).
    pub extent_end: u32,
    /// Whether the extent is "Next anchor" instead of the end frame.
    pub use_next_anchor: bool,
    pub mode: PropagateMode,
    /// Why Apply is unavailable (plan builder rejection), if any.
    pub error: Option<String>,
}

impl Default for PropagateDialogState {
    fn default() -> Self {
        Self {
            open: false,
            direction: PropagateDirection::Forward,
            extent_end: 0,
            use_next_anchor: false,
            mode: PropagateMode::HoldBox,
            error: None,
        }
    }
}

impl PropagateDialogState {
    fn extent(&self) -> PropagateExtent {
        if self.use_next_anchor {
            PropagateExtent::NextAnchor
        } else {
            PropagateExtent::EndFrame(self.extent_end)
        }
    }
}

// ---------------------------------------------------------------------------
// Pure span/count math (mirrors the engine's honoring rules)
// ---------------------------------------------------------------------------

/// The nearest manual anchor strictly after/below `anchor` in the direction.
/// Anchors must be sorted.
pub fn next_anchor(manual_anchors: &[u32], anchor: u32, dir: PropagateDirection) -> Option<u32> {
    match dir {
        PropagateDirection::Forward => manual_anchors.iter().copied().filter(|&a| a > anchor).min(),
        PropagateDirection::Backward => {
            manual_anchors.iter().copied().filter(|&a| a < anchor).max()
        }
    }
}

/// The affected span for hold-box propagation from `anchor` to `extent`.
pub fn hold_span(
    anchor: u32,
    extent: PropagateExtent,
    dir: PropagateDirection,
    frame_count: u32,
) -> FrameSpan {
    let last = frame_count.saturating_sub(1);
    match (dir, extent) {
        (PropagateDirection::Forward, PropagateExtent::EndFrame(n)) => {
            let to = n.min(last).max(anchor);
            FrameSpan::new(FrameIndex(anchor), FrameIndex(to))
        }
        (PropagateDirection::Forward, PropagateExtent::NextAnchor) => {
            FrameSpan::new(FrameIndex(anchor), FrameIndex(anchor))
        }
        (PropagateDirection::Backward, PropagateExtent::EndFrame(n)) => {
            let from = n.min(anchor);
            FrameSpan::new(FrameIndex(from), FrameIndex(anchor))
        }
        (PropagateDirection::Backward, PropagateExtent::NextAnchor) => {
            FrameSpan::new(FrameIndex(anchor), FrameIndex(anchor))
        }
    }
}

/// Exact number of frames a hold-box propagation writes: the walk from the
/// anchor toward each end stops at the first manual anchor (never
/// overwritten) and beyond the track's end cap. `span` must contain `anchor`.
pub fn hold_written(
    anchor: u32,
    span: FrameSpan,
    manual_anchors: &[u32],
    track_end: Option<u32>,
) -> u32 {
    let cap = track_end.unwrap_or(u32::MAX);
    let mut count = 0u32;
    for i in (anchor + 1)..=span.to.0.min(cap) {
        if manual_anchors.contains(&i) {
            break;
        }
        count += 1;
    }
    for i in (span.from.0..anchor).rev() {
        if manual_anchors.contains(&i) {
            break;
        }
        count += 1;
    }
    count
}

/// Frames an interpolation writes: every frame strictly between the two
/// anchors except protected manual anchors.
pub fn interpolate_written(from: u32, to: u32, manual_anchors: &[u32]) -> u32 {
    if to <= from + 1 {
        return 0;
    }
    ((from + 1)..to)
        .filter(|i| !manual_anchors.contains(i))
        .count() as u32
}

// ---------------------------------------------------------------------------
// Plan builder (ONE undoable command per apply)
// ---------------------------------------------------------------------------

/// The single edit command plus its summary line for the toast/status.
#[derive(Clone, Debug, PartialEq)]
pub struct PropagatePlan {
    pub command: EditCommand,
    pub describe: &'static str,
    pub summary: String,
}

/// Everything the plan needs about the current track.
pub struct PropagateInputs<'a> {
    pub anchor: u32,
    /// Manual anchor frames of the track (any order), excluding none.
    pub manual_anchors: &'a [u32],
    /// The track's end cap (`Ended` tracks cap the propagation walk), if any.
    pub track_end: Option<u32>,
    pub frame_count: u32,
    pub tracker_available: bool,
    /// Whether the anchor observation is a manual box (interpolation anchors
    /// must be manual per the engine).
    pub anchor_is_manual: bool,
}

/// Build the edit command for the dialog's current choice. Err carries the
/// reason (surfaced in the dialog so Apply stays disabled with a message).
pub fn build_plan(
    track: TrackId,
    state: &PropagateDialogState,
    inputs: &PropagateInputs<'_>,
) -> Result<PropagatePlan, String> {
    match state.mode {
        PropagateMode::HoldBox => {
            let extent = match state.extent() {
                PropagateExtent::NextAnchor => {
                    let second = next_anchor(inputs.manual_anchors, inputs.anchor, state.direction)
                        .ok_or("There is no next manual anchor in that direction")?;
                    PropagateExtent::EndFrame(second)
                }
                other => other,
            };
            let span = hold_span(inputs.anchor, extent, state.direction, inputs.frame_count);
            let written =
                hold_written(inputs.anchor, span, inputs.manual_anchors, inputs.track_end);
            Ok(PropagatePlan {
                command: EditCommand::PropagateGeometry {
                    track,
                    anchor: frame_key_at(inputs.anchor),
                    span,
                },
                describe: "Box held",
                summary: format!(
                    "Hold box from frame {} to {}: {}",
                    span.from.0,
                    span.to.0,
                    crate::ui::export::count(written, "frame", "frames")
                ),
            })
        }
        PropagateMode::Interpolate => {
            if !inputs.anchor_is_manual {
                return Err(
                    "The box here was not drawn by hand. Interpolation needs two manual anchors"
                        .into(),
                );
            }
            let second = next_anchor(inputs.manual_anchors, inputs.anchor, state.direction)
                .ok_or("There is no second manual anchor in that direction")?;
            let (from, to) = (inputs.anchor.min(second), inputs.anchor.max(second));
            let written = interpolate_written(from, to, inputs.manual_anchors);
            Ok(PropagatePlan {
                command: EditCommand::InterpolateGeometry {
                    track,
                    from: frame_key_at(from),
                    to: frame_key_at(to),
                },
                describe: "Boxes interpolated",
                summary: format!(
                    "Interpolate between frame {} and frame {}: {}",
                    from,
                    to,
                    crate::ui::export::count(written, "frame", "frames")
                ),
            })
        }
        PropagateMode::Tracker => {
            // Handled by tracker_job_request + ApplyTracker (a job, not an
            // edit command); build_plan is not called for it by the dialog.
            Err("Tracking runs as a job, not as an edit".into())
        }
    }
}

/// Compute the tracker job parameters from the dialog state.
pub fn tracker_job_request(
    state: &PropagateDialogState,
    inputs: &PropagateInputs<'_>,
) -> Result<(bool, u32), String> {
    if !inputs.tracker_available {
        return Err("The tracking model pack is required (Settings, Models & device)".into());
    }
    let forward = state.direction == PropagateDirection::Forward;
    let max_frames = match state.extent() {
        PropagateExtent::NextAnchor => {
            let second = next_anchor(inputs.manual_anchors, inputs.anchor, state.direction)
                .ok_or("There is no next manual anchor in that direction")?;
            second.abs_diff(inputs.anchor).max(1)
        }
        PropagateExtent::EndFrame(f) => f.abs_diff(inputs.anchor).max(1),
    };
    Ok((forward, max_frames))
}

// ---------------------------------------------------------------------------
// Modal widget
// ---------------------------------------------------------------------------

/// Everything the dialog renders from the app (recomputed each frame).
pub struct PropagateContext<'a> {
    /// The selected track (the plan targets it).
    pub track: TrackId,
    /// Label of the selected track, e.g. "Plate #17".
    pub track_label: String,
    pub inputs: PropagateInputs<'a>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PropagateAction {
    Apply(PropagatePlan),
    /// Tracker propagation: a bridge job over a staged copy (no direct edit).
    ApplyTracker {
        track: TrackId,
        anchor: u32,
        forward: bool,
        max_frames: u32,
    },
    Close,
}

/// Draw the modal; returns the action (if any).
pub fn show_dialog(
    ctx: &egui::Context,
    state: &mut PropagateDialogState,
    cx: &PropagateContext<'_>,
) -> Option<PropagateAction> {
    let p = Palette::of(ctx);
    let mut action: Option<PropagateAction> = None;
    let mut open = state.open;
    egui::Window::new(format!("Hold box or interpolate: {}", cx.track_label))
        .open(&mut open)
        .resizable(false)
        .collapsible(false)
        .show(ctx, |ui| {
            // --- direction ---------------------------------------------------
            kit::section_label(ui, &p, "Direction");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = tokens::SPACE_L;
                for dir in [PropagateDirection::Forward, PropagateDirection::Backward] {
                    if ui.radio(state.direction == dir, dir.label()).clicked() {
                        state.direction = dir;
                    }
                }
            });

            // --- extent --------------------------------------------------------
            kit::section_label(ui, &p, "Extent");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                if ui.radio(!state.use_next_anchor, "Up to frame").clicked() {
                    state.use_next_anchor = false;
                }
                let mut end = state.extent_end;
                if ui
                    .add_enabled(
                        !state.use_next_anchor,
                        egui::DragValue::new(&mut end).range(0..=u32::MAX),
                    )
                    .changed()
                {
                    state.extent_end = end;
                }
                let has_next_anchor =
                    next_anchor(cx.inputs.manual_anchors, cx.inputs.anchor, state.direction);
                let mut next_anchor_radio = ui.add_enabled(
                    has_next_anchor.is_some(),
                    egui::RadioButton::new(state.use_next_anchor, "Up to the next anchor"),
                );
                if has_next_anchor.is_none() {
                    next_anchor_radio = next_anchor_radio
                        .on_disabled_hover_text("There is no manual anchor in that direction yet");
                }
                if next_anchor_radio.clicked() {
                    state.use_next_anchor = true;
                }
                if let Some(second) = has_next_anchor {
                    ui.label(tokens::mono_muted(format!("frame {second}"), &p));
                }
            });

            // --- mode ----------------------------------------------------------
            kit::section_label(ui, &p, "Mode");
            let second_in_dir =
                next_anchor(cx.inputs.manual_anchors, cx.inputs.anchor, state.direction);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = tokens::SPACE_L;
                if ui
                    .radio(
                        state.mode == PropagateMode::HoldBox,
                        PropagateMode::HoldBox.label(),
                    )
                    .clicked()
                {
                    state.mode = PropagateMode::HoldBox;
                }
                let interp_enabled = second_in_dir.is_some() && cx.inputs.anchor_is_manual;
                let mut interp = ui.add_enabled(
                    interp_enabled,
                    egui::RadioButton::new(
                        state.mode == PropagateMode::Interpolate,
                        PropagateMode::Interpolate.label(),
                    ),
                );
                if second_in_dir.is_none() {
                    interp = interp
                        .on_disabled_hover_text("There is no second manual anchor in that direction");
                } else if !cx.inputs.anchor_is_manual {
                    interp = interp.on_disabled_hover_text(
                        "The box here was not drawn by hand; interpolation needs two manual anchors",
                    );
                }
                if interp.clicked() {
                    state.mode = PropagateMode::Interpolate;
                }
                let mut tracker = ui.add_enabled(
                    cx.inputs.tracker_available,
                    egui::RadioButton::new(
                        state.mode == PropagateMode::Tracker,
                        PropagateMode::Tracker.label(),
                    ),
                );
                if !cx.inputs.tracker_available {
                    tracker = tracker.on_disabled_hover_text("The tracking model pack is required");
                }
                if tracker.clicked() {
                    state.mode = PropagateMode::Tracker;
                }
            });

            // --- apply-on-confirm summary (no pixel preview is faked) ------------
            ui.add_space(tokens::SPACE_L);
            ui.separator();
            let is_tracker_mode = state.mode == PropagateMode::Tracker;
            match if is_tracker_mode {
                tracker_job_request(state, &cx.inputs).map(|(forward, max_frames)| {
                    PropagatePlan {
                        command: EditCommand::DeleteTrack { track: cx.track }, // unused for jobs
                        describe: "Tracking started",
                        summary: format!(
                            "Track {} from frame {}, up to {}",
                            if forward { "forward" } else { "backward" },
                            cx.inputs.anchor,
                            crate::ui::export::count(max_frames, "frame", "frames")
                        ),
                    }
                })
            } else {
                build_plan(cx.track, state, &cx.inputs)
            } {
                Ok(plan) => {
                    kit::status(ui, plan.summary.clone(), p.ok);
                    ui.label(tokens::meta(
                        "Manual anchors are kept. You can undo afterwards.",
                        &p,
                    ));
                    ui.add_space(tokens::SPACE_S);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                        let apply = if is_tracker_mode {
                            kit::button(ui, "Start tracking")
                        } else {
                            kit::button(ui, "Apply")
                        };
                        if apply
                            .style(kit::ButtonStyle::Primary)
                            .ui(ui, &p)
                            .clicked()
                        {
                            if state.mode == PropagateMode::Tracker {
                                if let Ok((forward, max_frames)) =
                                    tracker_job_request(state, &cx.inputs)
                                {
                                    action = Some(PropagateAction::ApplyTracker {
                                        track: cx.track,
                                        anchor: cx.inputs.anchor,
                                        forward,
                                        max_frames,
                                    });
                                }
                            } else {
                                action = Some(PropagateAction::Apply(plan));
                            }
                        }
                        if kit::button(ui, "Cancel").ui(ui, &p).clicked() {
                            action = Some(PropagateAction::Close);
                        }
                    });
                }
                Err(reason) => {
                    kit::status(ui, reason, p.review);
                    ui.add_space(tokens::SPACE_S);
                    if kit::button(ui, "Cancel").ui(ui, &p).clicked() {
                        action = Some(PropagateAction::Close);
                    }
                }
            }
        });
    state.open = open;
    action
}

// ---------------------------------------------------------------------------
// Tests (pure state machine + span/count math)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs<'a>(
        anchor: u32,
        anchors: &'a [u32],
        _track_last: u32,
        frame_count: u32,
    ) -> PropagateInputs<'a> {
        PropagateInputs {
            anchor,
            manual_anchors: anchors,
            track_end: None,
            frame_count,
            tracker_available: false,
            anchor_is_manual: anchors.contains(&anchor),
        }
    }

    fn state_forward_end(end: u32) -> PropagateDialogState {
        PropagateDialogState {
            open: true,
            direction: PropagateDirection::Forward,
            error: None,
            extent_end: end,
            use_next_anchor: false,
            mode: PropagateMode::HoldBox,
        }
    }

    #[test]
    fn next_anchor_picks_nearest_in_direction() {
        let anchors = [10u32, 30, 70];
        assert_eq!(
            next_anchor(&anchors, 10, PropagateDirection::Forward),
            Some(30)
        );
        assert_eq!(
            next_anchor(&anchors, 10, PropagateDirection::Backward),
            None
        );
        assert_eq!(
            next_anchor(&anchors, 20, PropagateDirection::Backward),
            Some(10)
        );
        assert_eq!(next_anchor(&anchors, 70, PropagateDirection::Forward), None);
    }

    #[test]
    fn hold_span_forward_and_backward() {
        let fc = 600;
        // Forward to an end frame.
        assert_eq!(
            hold_span(
                10,
                PropagateExtent::EndFrame(20),
                PropagateDirection::Forward,
                fc
            ),
            FrameSpan::new(FrameIndex(10), FrameIndex(20))
        );
        // Forward end frame typed past the document clamps to the last frame.
        assert_eq!(
            hold_span(
                10,
                PropagateExtent::EndFrame(9999),
                PropagateDirection::Forward,
                fc
            ),
            FrameSpan::new(FrameIndex(10), FrameIndex(599))
        );
        // Backward to an end frame.
        assert_eq!(
            hold_span(
                30,
                PropagateExtent::EndFrame(10),
                PropagateDirection::Backward,
                fc
            ),
            FrameSpan::new(FrameIndex(10), FrameIndex(30))
        );
    }

    #[test]
    fn hold_written_stops_at_manual_anchors() {
        // The anchor itself is frame 10; a manual anchor at 20 caps the walk.
        let span = FrameSpan::new(FrameIndex(10), FrameIndex(30));
        assert_eq!(hold_written(10, span, &[20], None), 9, "11..=19 only");
        // No cap: everything except the anchor.
        assert_eq!(hold_written(10, span, &[], None), 20);
        // Track end caps the forward walk.
        assert_eq!(hold_written(10, span, &[], Some(15)), 5);
        // A manual anchor BELOW the anchor caps the backward walk.
        let span2 = FrameSpan::new(FrameIndex(5), FrameIndex(10));
        assert_eq!(hold_written(10, span2, &[7], None), 2, "8, 9 only");
    }

    #[test]
    fn interpolate_written_skips_protected_anchors() {
        // 10..=30 exclusive of both endpoints: 19 frames, minus the manual
        // anchor at 20.
        assert_eq!(interpolate_written(10, 30, &[20]), 18);
        assert_eq!(interpolate_written(10, 30, &[]), 19);
        assert_eq!(interpolate_written(10, 11, &[]), 0, "adjacent anchors");
        assert_eq!(interpolate_written(10, 10, &[]), 0);
    }

    #[test]
    fn build_plan_hold_box_forward() {
        let anchors = vec![10u32, 40];
        let st = state_forward_end(25);
        let plan =
            build_plan(TrackId(7), &st, &inputs(10, &anchors, 40, 600)).expect("hold box plan");
        assert_eq!(
            plan.command,
            EditCommand::PropagateGeometry {
                track: TrackId(7),
                anchor: frame_key_at(10),
                span: FrameSpan::new(FrameIndex(10), FrameIndex(25)),
            }
        );
        assert_eq!(plan.summary, "Hold box from frame 10 to 25: 15 frames");
        assert_eq!(plan.describe, "Box held");
    }

    #[test]
    fn build_plan_hold_box_next_anchor_extent() {
        let anchors = vec![10u32, 40];
        let mut st = state_forward_end(25);
        st.use_next_anchor = true;
        let plan = build_plan(TrackId(7), &st, &inputs(10, &anchors, 40, 600)).expect("plan");
        assert_eq!(
            plan.command,
            EditCommand::PropagateGeometry {
                track: TrackId(7),
                anchor: frame_key_at(10),
                span: FrameSpan::new(FrameIndex(10), FrameIndex(40)),
            }
        );
        // "Next anchor" without an anchor in the direction is rejected.
        let st_backward_no_anchor = {
            let mut s = st;
            s.direction = PropagateDirection::Backward;
            s
        };
        assert!(
            build_plan(
                TrackId(7),
                &st_backward_no_anchor,
                &inputs(10, &anchors, 40, 600)
            )
            .is_err()
        );
    }

    #[test]
    fn build_plan_interpolate_uses_ordered_anchors() {
        let anchors = vec![10u32, 40];
        let mut st = state_forward_end(25);
        st.mode = PropagateMode::Interpolate;
        // Forward: second anchor at 40; the command is (from=10, to=40).
        let plan = build_plan(TrackId(7), &st, &inputs(10, &anchors, 40, 600)).expect("plan");
        assert_eq!(
            plan.command,
            EditCommand::InterpolateGeometry {
                track: TrackId(7),
                from: frame_key_at(10),
                to: frame_key_at(40),
            }
        );
        assert!(
            plan.summary
                .contains("Interpolate between frame 10 and frame 40")
        );
        // Backward from 40: second anchor at 10; same ordered command.
        st.direction = PropagateDirection::Backward;
        let plan = build_plan(TrackId(7), &st, &inputs(40, &anchors, 40, 600)).expect("plan");
        assert_eq!(
            plan.command,
            EditCommand::InterpolateGeometry {
                track: TrackId(7),
                from: frame_key_at(10),
                to: frame_key_at(40),
            }
        );
    }

    #[test]
    fn build_plan_interpolate_needs_second_anchor() {
        let anchors = vec![10u32];
        let mut st = state_forward_end(25);
        st.mode = PropagateMode::Interpolate;
        let err = build_plan(TrackId(7), &st, &inputs(10, &anchors, 10, 600)).unwrap_err();
        assert!(err.contains("second manual anchor"));
    }

    #[test]
    fn tracker_plan_requires_pack() {
        let st = state_forward_end(25);
        let mut st_tracker = st;
        st_tracker.mode = PropagateMode::Tracker;
        let err = build_plan(TrackId(7), &st_tracker, &inputs(10, &[], 25, 600)).unwrap_err();
        assert!(err.contains("runs as a job"));
        // The job request path gates on the tracking pack.
        let without = tracker_job_request(&st_tracker, &inputs(10, &[], 25, 600));
        assert!(without.is_err());
        assert!(without.unwrap_err().contains("tracking model pack"));
        let mut with_pack = inputs(10, &[], 25, 600);
        with_pack.tracker_available = true;
        let (forward, max_frames) =
            tracker_job_request(&st_tracker, &with_pack).expect("job request");
        assert!(forward);
        assert_eq!(max_frames, 15);
    }
}
