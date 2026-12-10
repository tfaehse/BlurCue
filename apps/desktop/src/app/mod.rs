//! Application shell: menus, layout, state, autosave status, keyboard
//! shortcuts, async event draining and job bookkeeping.
//!
//! Responsibilities:
//! - open/save/reopen documents through the Bridge (engine session ops)
//! - edits via domain commands with the CURRENT head revision as expected
//!   base; on StaleEdit the state is refreshed and the conflict surfaced
//! - undo/redo (ctrl+z / ctrl+shift+z / ctrl+y)
//! - autosave status line (the project document writes transactionally on
//!   every committed edit; the status line shows the last-saved revision)
//! - async image + job events drained every frame; the UI never blocks on a
//!   job and stale preview results never paint (coalesced to latest tag)
//! - export dialogs, model settings, diagnostics

use std::time::Instant;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameSpan, NormalizedRect, Observation, TrackId,
};

use crate::ui::canvas::{self, CanvasAction, CanvasData, MaskSilhouette, Tool};
use crate::ui::dock::{DockAction, DockData};
use crate::ui::empty::{self, EmptyAction};
use crate::ui::export::{ExportContext, ExportDialogAction, ExportMode, ExportRequest};
use crate::ui::jobs::{self, JobRow, JobStripAction, JobsStripData};
use crate::ui::kit;
use crate::ui::models::{accept_image_reply, format_track_label, short_sha};
use crate::ui::propagate::{
    self, PropagateAction, PropagateContext, PropagateDialogState, PropagateInputs,
};
use crate::ui::timeline::{self, TimelineAction, TimelineData};
use crate::ui::tokens::{self, Palette};
use crate::ui::topbar::{self, SaveState, TopBarAction, TopBarData};
use crate::ui::transport::{TransportAction, TransportData, show as show_transport};
use blurcue_engine::runtime::{
    BridgeError, DirectExportUi, EditAck, ImageKind, JobEventUi, JobKindUi, JobOutcomeUi,
    ReviewedExportUi, UserSettings, frame_key_at,
};

mod dialog_state;
mod dialogs;
mod document;
mod input;
mod job_loop;
mod job_state;
mod panels;
mod playback;
mod selection;
mod tracking;

use dialog_state::{
    Dialogs, MaskPreviewState, OverlayPreviewState, OwnedDialog, TOAST_TTL, ToastKind,
};
use document::{DocumentView, Refreshed};
use job_state::{JobRecord, Jobs, LatencyLog};
use playback::Playback;
use selection::Selection;

/// The egui application. Talks to the engine only through `EngineRuntime`.
///
/// The state is split into owned sub-states, each with its own methods;
/// `BlurCueApp` holds the bridge and orchestrates them:
/// - `doc`: the read cache of the open document (`DocumentView::refresh`)
/// - `playback`: playhead, play clock, displayed-frame image pipeline
/// - `selection`: selection, editor toggles, canvas/dock/timeline widgets
/// - `jobs`: job rows + history, retrack spans, latency, model delivery
/// - `dialogs`: the owned-modal stack, dialog states, toast, autosave mark
pub struct BlurCueApp {
    bridge: blurcue_engine::runtime::EngineRuntime,
    /// Project to open on the first frame (CLI argument; None otherwise).
    pending_open: Option<std::path::PathBuf>,
    /// VIDEO to create a project from on the first frame (CLI/drop flow).
    pending_open_video: Option<std::path::PathBuf>,
    /// Focus commands sent at startup (bounded; every launch).
    startup_focus_frames: u32,
    /// Recently opened `.blurcue` project paths (newest first, persisted to
    /// `user_data_dir/recent.json`).
    recent_projects: Vec<std::path::PathBuf>,
    /// Cached mirror of the bridge settings (export defaults read this).
    model_settings: UserSettings,
    /// Cached engine capabilities (filesystem + ORT provider probe), refreshed
    /// on startup, settings save, pack import, and pack install instead of
    /// probing disk/FFI multiple times every 16 ms UI frame.
    cached_caps: blurcue_engine::runtime::CapabilitiesUi,

    doc: DocumentView,
    playback: Playback,
    selection: Selection,
    jobs: Jobs,
    dialogs: Dialogs,
}

impl BlurCueApp {
    /// App with a project opened on the first frame (the `<project.blurcue>`
    /// CLI argument: the same open path as the menu, including the
    /// fingerprint/relink check).
    pub fn with_startup_project(
        bridge: blurcue_engine::runtime::EngineRuntime,
        project: Option<std::path::PathBuf>,
    ) -> Self {
        let model_settings = bridge.settings();
        let mut app = Self {
            bridge,
            pending_open: project,
            pending_open_video: None,
            startup_focus_frames: 0,
            recent_projects: load_recent_projects(),
            // Overlays-on-open default from the saved settings (applied per
            // document in reset_view_state as well).
            selection: Selection::new(&model_settings),
            model_settings,
            cached_caps: blurcue_engine::runtime::CapabilitiesUi::unknown(),
            doc: DocumentView::default(),
            playback: Playback::default(),
            jobs: Jobs::default(),
            dialogs: Dialogs::default(),
        };
        app.refresh_capabilities();
        // Temp files of jobs a crashed or force-quit session left next to
        // recent projects.
        for project in &app.recent_projects {
            blurcue_engine::runtime::sweep_dir_of(project);
        }
        // Opening the demo/mock document eagerly gives an immediately usable
        // window when the bridge starts with a document already open.
        app.refresh();
        // A saved settings file that does not parse is shown, never
        // silently replaced (it stays on disk until the next Save).
        if let Some(err) = app.bridge.take_settings_load_error() {
            app.toast(
                format!("Saved settings could not be read; using defaults. {err}"),
                ToastKind::Error,
            );
        }
        app
    }

    /// Queue a VIDEO to open on the first frame (CLI positional argument;
    /// same path as the drop flow — creates the project next to the clip).
    pub fn set_pending_video(&mut self, video: std::path::PathBuf) {
        self.pending_open_video = Some(video);
    }

    // -----------------------------------------------------------------------
    // State refresh
    // -----------------------------------------------------------------------

    /// Re-read the document cache (`DocumentView::refresh`) and apply its
    /// consequences to the view: thumbnails, the frame request, the
    /// playhead clamp.
    fn refresh(&mut self) {
        match self.doc.refresh(&mut self.bridge) {
            Refreshed::Failed(e) => {
                // The previous view stays (never an empty project); the
                // next refresh re-reads everything.
                log::error!("reading the project failed: {e}");
                self.toast(
                    format!("Could not read the project: {e}. Showing the last loaded state"),
                    ToastKind::Error,
                );
            }
            Refreshed::Closed => {
                self.selection.timeline.thumbs.clear();
                self.playback.texture = None;
                self.playback.requested_image = None;
            }
            Refreshed::Loaded {
                revision_changed,
                frame_count,
            } => {
                // Playback is usable once the presentation index exists:
                // enable the lazy thumbnail strip (it paints nothing until
                // frames are known).
                if frame_count.unwrap_or(0) > 0 {
                    self.selection.timeline.thumbs.enabled = true;
                }
                // Geometry may have changed under the playhead: drop the
                // current texture request so the frame is re-fetched with
                // the new shapes — but only when the revision actually
                // moved. Growth-only refreshes (index scan) must not
                // re-decode the same frame every beat.
                if revision_changed {
                    self.playback.requested_image = None;
                }
                self.playback.clamp_to(self.doc.frame_count_u32());
            }
        }
    }

    /// Lightweight update for `IndexPoll::Grew`: refreshes timeline times and
    /// frame count without re-querying tracks/observations or clearing
    /// `requested_image` (avoids 60 FPS re-decode flicker while indexing).
    pub(super) fn refresh_index_only(&mut self) {
        let Some(count) = self.doc.refresh_index_only(&self.bridge) else {
            return;
        };
        self.selection.timeline.thumbs.enabled = count > 0;
        if count > 0 && self.playback.playhead as u64 >= count {
            self.playback.playhead = (count - 1) as u32;
            self.playback.requested_image = None;
        } else if self.playback.displayed_frame.is_none() {
            self.playback.requested_image = None;
        }
    }

    pub(super) fn refresh_capabilities(&mut self) {
        self.cached_caps = self.bridge.capabilities();
    }

    fn frame_count(&self) -> u64 {
        self.doc.frame_count()
    }

    fn frame_count_u32(&self) -> u32 {
        self.doc.frame_count_u32()
    }

    // -----------------------------------------------------------------------
    // Navigation (playback + selection driven by the document cache)
    // -----------------------------------------------------------------------

    fn set_playhead(&mut self, index: u32) {
        self.playback
            .set_playhead(index, self.doc.frame_count_u32());
    }

    fn step(&mut self, delta: i32) {
        self.playback.step(delta, self.doc.frame_count_u32());
    }

    fn toggle_play(&mut self) {
        self.playback.toggle_play(self.doc.frame_count_u32());
    }

    /// Reveal the selected track's timeline lane.
    fn reveal_selected_lane(&mut self) {
        self.selection.reveal_selected_lane(&self.doc.lanes);
    }

    /// Select `track`, seek to `frame` and reveal its lane.
    fn focus_track_at(&mut self, track: TrackId, frame: u32) {
        self.selection.focus_track(track, frame);
        self.set_playhead(frame);
        self.reveal_selected_lane();
    }

    /// Jump to the next/previous stale-coverage span (falling back to the
    /// next/previous track entrance when no stale spans exist).
    pub(super) fn jump_issue(&mut self, forward: bool) {
        match self.doc.issue_target(self.playback.playhead, forward) {
            Some((frame, track)) => self.focus_track_at(track, frame),
            None => self.toast("No objects or issues to jump to", ToastKind::Info),
        }
    }

    /// Jump to the previous/next protected keyframe. Scoped to the selected
    /// track when one is selected, otherwise across every track.
    fn jump_keyframe(&mut self, forward: bool) {
        match self
            .doc
            .keyframe_target(self.selection.selected, self.playback.playhead, forward)
        {
            Some(f) => {
                self.set_playhead(f);
            }
            None => {
                self.toast("No further keyframe", ToastKind::Info);
            }
        }
    }

    pub(super) fn record_recent_project(&mut self, path: &std::path::Path) {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.recent_projects.retain(|p| p != &canonical);
        self.recent_projects.insert(0, canonical);
        self.recent_projects.truncate(8);
        save_recent_projects(&self.recent_projects);
    }

    pub(super) fn clear_recent_projects(&mut self) {
        self.recent_projects.clear();
        save_recent_projects(&self.recent_projects);
    }

    // -----------------------------------------------------------------------
    // Edits (expected base = head read at issue time; StaleEdit -> refresh)
    // -----------------------------------------------------------------------

    /// Apply one edit; returns the ack on success (None on failure/conflict)
    /// so callers can react (e.g. the SAM snap flow needs the created track).
    fn commit_edit(&mut self, cmd: EditCommand, describe: &str) -> Option<EditAck> {
        let base = match self.bridge.head_revision() {
            Ok(r) => r,
            Err(e) => {
                self.toast(format!("Could not edit: {e}"), ToastKind::Error);
                return None;
            }
        };
        match self.bridge.apply_edit(cmd.clone(), base) {
            Ok(ack) => {
                self.dialogs.mark_saved();
                self.refresh();
                self.toast(describe.to_owned(), ToastKind::Info);
                self.after_commit(&cmd, &ack);
                Some(ack)
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                // Stale base: refresh state and surface the conflict.
                log::warn!("edit refused (stale): {describe} expected {expected}, head {head}");
                self.refresh();
                self.toast(
                    format!(
                        "The document changed while the edit was being applied (revision {expected} to {head}). The view is refreshed; try again"
                    ),
                    ToastKind::Warn,
                );
                None
            }
            Err(e) => {
                log::warn!("edit refused: {describe}: {e}");
                self.toast(format!("Could not apply: {e}"), ToastKind::Error);
                None
            }
        }
    }

    /// Bookkeeping after the ENGINE committed a job result (snap, walk,
    /// both-direction run): autosave mark, cache refresh, the edit toast.
    pub(super) fn after_engine_commit(&mut self, describe: &str) {
        self.dialogs.mark_saved();
        self.refresh();
        self.toast(describe.to_owned(), ToastKind::Info);
    }

    /// Post-commit follow-ups for THE one edit funnel. Every commit path —
    /// immediate canvas edits, edits deferred by a decode, the background
    /// snap result, the demo and the inspector — comes through here, so a
    /// committed drag or resize starts exactly one span retrack and a fresh
    /// draw gets its background snap, with no per-caller wiring to forget.
    fn after_commit(&mut self, cmd: &EditCommand, ack: &EditAck) {
        match cmd {
            EditCommand::CreateManualTrack { frame, rect, .. } => {
                let Some(track) = ack.created_tracks.first().copied() else {
                    return;
                };
                // The drawn track is the operator's focus: select it so the
                // dock details and tracking actions target the new box.
                self.selection.selected = Some(track);
                self.selection.dock.sync_defaults(frame.index.0);
                if self.selection.auto_snap {
                    self.start_box_snap(track, *frame, *rect);
                }
                // A new standalone box waits for a direction before extending
                // into unseen video: no automatic retrack on draw.
            }
            EditCommand::SetObservationRect { track, frame, rect } => {
                // The committed human keyframe change invalidates the derived
                // span around it: recompute the existing dependent rows up to
                // the neighboring protected keyframes and the tracked extent
                // (coalesced at drag release — once per committed edit).
                self.maybe_start_span_retrack(*track, frame.index, *rect);
            }
            _ => {}
        }
    }

    fn undo(&mut self) {
        let base = match self.bridge.head_revision() {
            Ok(r) => r,
            Err(e) => {
                self.toast(format!("Could not undo: {e}"), ToastKind::Error);
                return;
            }
        };
        match self.bridge.undo(base) {
            Ok(_) => {
                self.dialogs.mark_saved();
                self.refresh();
                self.toast("Undone".to_owned(), ToastKind::Info);
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                self.refresh();
                self.toast(
                    format!("Could not undo: the document moved from revision {expected} to {head}. The view is refreshed."),
                    ToastKind::Warn,
                );
            }
            Err(e) => self.toast(format!("Could not undo: {e}"), ToastKind::Warn),
        }
    }

    fn redo(&mut self) {
        let base = match self.bridge.head_revision() {
            Ok(r) => r,
            Err(e) => {
                self.toast(format!("Could not redo: {e}"), ToastKind::Error);
                return;
            }
        };
        match self.bridge.redo(base) {
            Ok(_) => {
                self.dialogs.mark_saved();
                self.refresh();
                self.toast("Redone".to_owned(), ToastKind::Info);
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                self.refresh();
                self.toast(
                    format!("Could not redo: the document moved from revision {expected} to {head}. The view is refreshed."),
                    ToastKind::Warn,
                );
            }
            Err(e) => self.toast(format!("Could not redo: {e}"), ToastKind::Warn),
        }
    }

    // -----------------------------------------------------------------------
    // Helpers (thin delegates across sub-states)
    // -----------------------------------------------------------------------

    /// Activity-strip label: finished/running jobs from ANOTHER project
    /// stay attributed to it (an export of A never masquerades as B's).
    fn job_display_label(&self, j: &JobRecord) -> String {
        j.display_label(self.doc.project_label().as_deref())
    }

    fn toast(&mut self, message: impl Into<String>, kind: ToastKind) {
        self.dialogs.show_toast(message, kind);
    }

    /// The frame edits bind to (the displayed pixels, never the playhead).
    pub(super) fn edit_frame(&self) -> blurcue_domain::FrameKey {
        self.playback.edit_frame()
    }

    /// The (frame, kind) the canvas should show.
    pub(super) fn desired_image(&self) -> Option<(blurcue_domain::FrameKey, ImageKind)> {
        self.playback.desired_image(self.doc.project.is_some())
    }

    /// Observations on the frame edits bind to (cached).
    fn observations_here(&mut self) -> &[Observation] {
        let frame = self.playback.edit_frame().index.0;
        self.doc.observations_at(&self.bridge, frame)
    }

    /// Mask-inspector payload for the selected track on the displayed frame.
    fn mask_inspector_payload(&mut self) -> Option<crate::ui::mask_inspector::MaskInspect> {
        let track = self.selection.selected?;
        let frame = self.playback.edit_frame().index.0;
        self.doc.mask_inspector_payload(&self.bridge, track, frame)
    }

    fn canvas_observations(&mut self) -> Vec<document::CanvasBox> {
        let frame = self.playback.edit_frame().index.0;
        self.doc.canvas_observations(
            &self.bridge,
            frame,
            &self.selection.hidden,
            self.selection.draw_class,
        )
    }

    /// Nearest observation frame of the track to the playhead (propagation
    /// anchor: exact hit preferred, else the closest below).
    fn nearest_anchor_frame(&self, track: TrackId) -> Option<u32> {
        self.doc
            .nearest_anchor_frame(&self.bridge, track, self.playback.playhead)
    }

    /// The track's last geometry frame (default end-frame extent for the
    /// propagate dialog): the ended cap or the newest observation.
    fn track_last_frame(&self, track: TrackId) -> u32 {
        self.doc.track_last_frame(track, self.playback.playhead)
    }
}

/// Show a finished export in the platform file manager (the receipt's
/// "Reveal file" action).
fn reveal_in_file_manager(path: &std::path::Path) {
    let result = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .spawn()
    } else if cfg!(target_os = "windows") {
        std::process::Command::new("explorer")
            .arg(format!("/select,{}", path.display()))
            .spawn()
    } else {
        // Linux: open the containing directory.
        let parent = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        std::process::Command::new("xdg-open").arg(parent).spawn()
    };
    if let Err(e) = result {
        log::warn!("reveal failed: {e}");
    }
}

/// The first dropped file path this frame (None when no drop happened).
fn dropped_file_path(ctx: &egui::Context) -> Option<std::path::PathBuf> {
    ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()))
}

impl eframe::App for BlurCueApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let frame_started = Instant::now();
        let drag_active = self.selection.canvas.is_dragging();
        // Startup open (CLI argument) before anything else draws. The window
        // also focuses itself for the first frames: a CLI launch must come
        // to the front even when the launching shell is not the front app.
        if self.startup_focus_frames < 10 {
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            self.startup_focus_frames += 1;
        }
        // Capture the document-side focus target BEFORE anything opens a
        // dialog this frame (the opener a later Escape restores to).
        self.dialogs.last_focus = ctx.memory(|mem| mem.focused());
        if let Some(path) = self.pending_open.take() {
            self.open_project_at(&path);
        }
        if let Some(video) = self.pending_open_video.take() {
            self.open_video_at(&video);
        }
        self.handle_close_request(ctx);
        self.handle_shortcuts(ctx);
        self.advance_playback();
        self.pump_jobs();
        // Background presentation index: the timeline grows while the scan
        // runs; completion persists the index into the project.
        match self.bridge.poll_index() {
            blurcue_engine::runtime::IndexPoll::Idle => {}
            blurcue_engine::runtime::IndexPoll::Grew => {
                self.refresh_index_only();
            }
            blurcue_engine::runtime::IndexPoll::Completed => {
                self.refresh();
                if self.playback.displayed_frame.is_none() {
                    self.playback.requested_image = None;
                }
            }
            blurcue_engine::runtime::IndexPoll::Repaired(explanation) => {
                // The stored timing disagreed with the source and was
                // rebuilt (edits untouched) — never a silent rewrite.
                self.refresh();
                self.playback.requested_image = None;
                self.toast(
                    format!("{explanation}. Displayed times now follow the source"),
                    ToastKind::Warn,
                );
            }
            blurcue_engine::runtime::IndexPoll::Failed(e) => {
                // Indexing errors are never silent: an unindexed project
                // cannot play, so the failure must be actionable.
                self.toast(format!("Frame indexing failed: {e}"), ToastKind::Error);
            }
        }
        // The bridge replaced the open document's content in place (staged
        // analysis publish): re-query everything and drop cached pixels even
        // though path and revision are unchanged.
        if self.bridge.take_document_reloaded() {
            self.playback.requested_image = None;
            self.playback.texture = None;
            self.refresh();
            self.toast(
                "Auto-annotate finished. The result is in this project",
                ToastKind::Info,
            );
        }
        self.pump_images(ctx);

        self.draw_menu(ctx);
        self.draw_topbar(ctx);
        // The ONE pinned job surface (Activity) sits under the top bar.
        self.draw_activity(ctx);
        self.draw_tool_rail(ctx);
        // Layout contract: the dock is FULL HEIGHT on the right (queue +
        // interval inspector stay reachable without scrolling at 1024×700);
        // the transport strip and timeline claim the FOOTAGE's bottom edge
        // only (the canvas column), so the timeline can never encroach on
        // the inspector — the dock's action buttons used to land inside the
        // timeline band where clicks selected lanes instead.
        self.draw_dock(ctx);
        // Bottom-up stacking: timeline sits at the window's bottom edge;
        // transport sits directly between the video canvas and the timeline.
        self.draw_timeline_panel(ctx);
        self.draw_transport_panel(ctx);
        self.draw_central(ctx);
        self.draw_propagate_dialog(ctx);
        self.draw_snap_dialog(ctx);
        self.draw_overlay_dialog(ctx);
        self.draw_export_dialog(ctx);
        self.handle_relink(ctx);
        self.handle_delivery(ctx);
        self.draw_settings_page(ctx);
        self.draw_diagnostics(ctx);
        self.draw_shortcuts_dialog(ctx);
        self.draw_quit_confirm(ctx);
        self.draw_toast(ctx);

        // Drag-feedback latency sample: the full frame cost while a box drag
        // is active (egui repaints on input, so this IS input→paint; the
        // p95 during a background retrack is the editor's UX gate).
        if drag_active {
            LatencyLog::push_bounded(
                &mut self.jobs.latency.drag_frame_ms,
                frame_started.elapsed().as_secs_f64() * 1000.0,
            );
        }

        // Keep animating at 60 FPS only during playback/decoding; throttle
        // background-job-only polling to 10 Hz to keep idle CPU low.
        if self.playback.playing || self.playback.decoding {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.jobs.any_running() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (unit tested)
// ---------------------------------------------------------------------------

/// Load the persisted list of recently opened `.blurcue` projects, dropping
/// any paths that no longer exist on disk.
fn load_recent_projects() -> Vec<std::path::PathBuf> {
    let path = blurcue_engine::resources::user_data_dir().join("recent.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(list) = serde_json::from_str::<Vec<std::path::PathBuf>>(&raw) else {
        return Vec::new();
    };
    list.into_iter().filter(|p| p.is_file()).take(8).collect()
}

fn save_recent_projects(recent: &[std::path::PathBuf]) {
    let dir = blurcue_engine::resources::user_data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("recent.json");
    if let Ok(json) = serde_json::to_string_pretty(recent) {
        let _ = std::fs::write(path, json);
    }
}

/// The Export dialog's default route: a completed analysis generation —
/// even with edit revision ZERO (no manual edits) — preselects "Use
/// current edits" so the operator exports exactly the result they just
/// reviewed; only a video with nothing stored defaults to the automatic
/// route. Both routes stay one explicit click away.
pub fn default_export_route(analysis_generation: u64) -> crate::ui::export::ExportMode {
    if analysis_generation > 0 {
        crate::ui::export::ExportMode::Reviewed
    } else {
        crate::ui::export::ExportMode::Direct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_route_defaults_to_the_reviewed_result_after_analysis() {
        use crate::ui::export::ExportMode;
        // A completed analysis generation preselects "Use current edits" —
        // even with edit revision zero (no manual edits) — so the operator
        // exports exactly what they just reviewed. A fresh video with
        // nothing stored defaults to the automatic route.
        assert_eq!(default_export_route(0), ExportMode::Direct);
        assert_eq!(default_export_route(1), ExportMode::Reviewed);
        assert_eq!(default_export_route(7), ExportMode::Reviewed);
    }
}
