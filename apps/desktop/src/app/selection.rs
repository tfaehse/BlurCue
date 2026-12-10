//! `Selection`: what the operator is focused on and how the editor is set
//! up — the selected/hidden tracks, canvas tool + overlay toggles, the
//! draw class, the post-analysis result screen and the widget states of the
//! canvas, dock and timeline.

use blurcue_domain::{ClassId, TrackId};
use blurcue_engine::runtime::UserSettings;

use crate::ui::canvas::CanvasState;
use crate::ui::dock::DockState;
use crate::ui::timeline::{TimelineState, TrackLane};

pub(super) struct Selection {
    pub(super) selected: Option<TrackId>,
    pub(super) hidden: Vec<TrackId>,
    pub(super) show_overlays: bool,
    /// Dense footage first: box labels for the selection + hover only, with
    /// an opt-in for labeling every annotated box (tool rail).
    pub(super) show_all_labels: bool,
    pub(super) draw_class: ClassId,
    /// Automatic box snapping after a draw (opt-out product default).
    pub(super) auto_snap: bool,
    /// The post-analysis FIRST SCREEN: while set, the dock shows the result
    /// panel (redacted preview + Export primary) and the rail carries the
    /// outcome status instead of the editing tools. Cleared by any
    /// selection or "Edit annotations".
    pub(super) result_mode: bool,
    /// The right dock (track list / review queue / selected-track details).
    pub(super) dock: DockState,
    pub(super) canvas: CanvasState,
    pub(super) timeline: TimelineState,
}

/// The dock a new session starts with: "until object loss" is the default
/// tracking mode.
fn default_dock() -> DockState {
    DockState {
        until_loss: true,
        ..DockState::default()
    }
}

impl Selection {
    /// Editor defaults from the saved settings (overlays-on-open, snap new
    /// boxes); face is the default draw class.
    pub(super) fn new(settings: &UserSettings) -> Self {
        Self {
            selected: None,
            hidden: Vec::new(),
            show_overlays: settings.engine.render.review_overlays_default,
            show_all_labels: false,
            draw_class: ClassId(1), // face
            auto_snap: settings.preferences.snap_new_boxes,
            result_mode: false,
            dock: default_dock(),
            canvas: CanvasState::default(),
            timeline: TimelineState::default(),
        }
    }

    /// Select `track` as the operator's focus at `frame`: leaves the result
    /// screen and syncs the dock's per-track defaults.
    pub(super) fn focus_track(&mut self, track: TrackId, frame: u32) {
        self.result_mode = false;
        self.selected = Some(track);
        self.dock.sync_defaults(frame);
    }

    /// Reveal the selected track's timeline lane: scroll the lane band so
    /// the row is visible (dock/canvas selection drives the timeline too).
    pub(super) fn reveal_selected_lane(&mut self, lanes: &[TrackLane]) {
        let Some(selected) = self.selected else {
            return;
        };
        // The timeline's own display order (objects on screen first) and
        // the row count that fit at its last paint.
        let order = &self.timeline.order;
        let row = if order.is_empty() {
            lanes.iter().position(|l| l.track_id == selected)
        } else {
            order.iter().position(|id| *id == selected)
        };
        let Some(row) = row else {
            return;
        };
        let visible_rows = self.timeline.visible_rows.max(1);
        if row < self.timeline.lane_scroll {
            self.timeline.lane_scroll = row;
        } else if row >= self.timeline.lane_scroll + visible_rows {
            self.timeline.lane_scroll = row + 1 - visible_rows;
        }
    }

    /// Document switch: nothing selected or hidden, fresh canvas view /
    /// timeline window / dock, no result screen; overlays and draw-snap
    /// re-seeded from the saved settings (the rail toggles remain the live
    /// overrides for the rest of the session).
    pub(super) fn reset_for_document(&mut self, saved: &UserSettings) {
        self.selected = None;
        self.hidden.clear();
        self.canvas.reset_view();
        self.timeline.view = None;
        self.timeline.thumbs.clear();
        self.dock = default_dock();
        self.result_mode = false;
        self.show_overlays = saved.engine.render.review_overlays_default;
        self.auto_snap = saved.preferences.snap_new_boxes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane(id: u64) -> TrackLane {
        TrackLane {
            track_id: TrackId(id),
            class_name: "face".to_owned(),
            origin: blurcue_domain::TrackOrigin::Manual,
            active: true,
            segments: Vec::new(),
        }
    }

    #[test]
    fn reveal_scrolls_the_lane_band_to_the_selected_row() {
        let mut s = Selection::new(&UserSettings::default());
        let lanes: Vec<TrackLane> = (1..=10).map(lane).collect();
        s.timeline.visible_rows = 3;
        s.selected = Some(TrackId(8)); // row 7
        s.reveal_selected_lane(&lanes);
        assert_eq!(s.timeline.lane_scroll, 5);
        s.selected = Some(TrackId(2)); // row 1
        s.reveal_selected_lane(&lanes);
        assert_eq!(s.timeline.lane_scroll, 1);
        // The timeline's own display order wins over the lane order.
        s.timeline.order = vec![TrackId(2), TrackId(1)];
        s.timeline.lane_scroll = 4;
        s.reveal_selected_lane(&lanes);
        assert_eq!(s.timeline.lane_scroll, 0);
        // An unknown track leaves the scroll alone.
        s.selected = Some(TrackId(99));
        s.reveal_selected_lane(&lanes);
        assert_eq!(s.timeline.lane_scroll, 0);
    }

    #[test]
    fn focus_track_leaves_the_result_screen() {
        let mut s = Selection::new(&UserSettings::default());
        s.result_mode = true;
        s.focus_track(TrackId(3), 12);
        assert!(!s.result_mode);
        assert_eq!(s.selected, Some(TrackId(3)));
    }
}
