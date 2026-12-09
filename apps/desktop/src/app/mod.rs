//! Application shell: menus, layout, state, autosave status, keyboard
//! shortcuts, async event draining and job bookkeeping.
//!
//! Responsibilities (plan 5-E, F05/F06/F07):
//! - open/save/reopen documents through the Bridge (engine session ops)
//! - edits via domain commands with the CURRENT head revision as expected
//!   base; on StaleEdit the state is refreshed and the conflict surfaced
//! - undo/redo (ctrl+z / ctrl+shift+z / ctrl+y)
//! - autosave status line (the project document writes transactionally on
//!   every committed edit; the status line shows the last-saved revision)
//! - async image + job events drained every frame; the UI never blocks on a
//!   job and stale preview results never paint (coalesced to latest tag)
//! - export dialogs, model settings, diagnostics

use std::collections::HashSet;
use std::time::Instant;

use blurcue_domain::{
    ClassId, ClassMap, EditCommand, FrameIndex, FrameSpan, MediaTime, NormalizedRect, Observation,
    RevisionId, Suppression, Track, TrackId,
};

use crate::ui::canvas::{self, CanvasAction, CanvasData, CanvasState, MaskSilhouette, Tool};
use crate::ui::dock::{DockAction, DockData, DockState};
use crate::ui::empty::{self, EmptyAction};
use crate::ui::export::{
    ExportContext, ExportDialogAction, ExportDialogState, ExportMode, ExportRequest,
};
use crate::ui::jobs::{self, JobRow, JobStripAction, JobsStripData};
use crate::ui::kit;
use crate::ui::models::{
    accept_image_reply, advance_index_by, build_lane_segments, format_track_label, short_sha,
    track_span,
};
use crate::ui::propagate::{
    self, PropagateAction, PropagateContext, PropagateDialogState, PropagateInputs,
};
use crate::ui::timeline::{self, TimelineAction, TimelineData, TimelineState, TrackLane};
use crate::ui::tokens::{self, Palette};
use crate::ui::topbar::{self, SaveState, TopBarAction, TopBarData};
use crate::ui::transport::{TransportAction, TransportData, show as show_transport};
use blurcue_engine::runtime::{
    BridgeError, DirectExportUi, EditAck, ImageKind, JobEventUi, JobKindUi, JobOutcomeUi,
    ProjectInfo, ReviewedExportUi, SettingsUi, frame_key_at,
};

mod dialogs;
mod input;
mod job_loop;
mod panels;
mod tracking;
struct PlayheadObsCache {
    playhead: u32,
    revision: Option<RevisionId>,
    document_id: Option<String>,
    observations: Vec<Observation>,
}

/// The egui application. Generic over the bridge so the mock and the real
/// engine adapter are interchangeable.
pub struct BlurCueApp {
    bridge: blurcue_engine::runtime::EngineRuntime,
    /// Project to open on the first frame (CLI argument; None otherwise).
    pending_open: Option<std::path::PathBuf>,
    /// VIDEO to create a project from on the first frame (CLI/drop flow).
    pending_open_video: Option<std::path::PathBuf>,
    /// Focus commands sent at startup (bounded; every launch).
    startup_focus_frames: u32,

    // ---- document cache (refreshed on revision change) ----------------------
    project: Option<ProjectInfo>,
    tracks: Vec<Track>,
    /// Stale-coverage ranges: derived frames whose committed geometry
    /// predates the seed edit they depend on (persisted — survives restart;
    /// a reviewed export refuses them until retrack or undo resolves them).
    stale: Vec<blurcue_domain::StaleSpan>,
    suppressions: Vec<Suppression>,
    times: Vec<MediaTime>,
    class_map: ClassMap,
    lanes: Vec<TrackLane>,
    spans: Vec<(TrackId, Option<(u32, u32)>)>,
    geometry_obs_count: u32,
    geometry_mask_count: u32,
    cached_revision: Option<RevisionId>,
    cached_playhead_obs: Option<PlayheadObsCache>,
    cached_mask_inspect: Option<(
        blurcue_domain::MaskId,
        crate::ui::mask_inspector::MaskInspect,
    )>,
    /// Published analysis generations for the open document (0 = Auto-
    /// annotate never ran). Distinguishes "analysis hasn't run" from
    /// "analysis finished with no flagged spans" and picks the export
    /// route default.
    analysis_generation: u64,

    // ---- playback / view ------------------------------------------------------
    playhead: u32,
    playing: bool,
    speed: f32,
    play_anchor: Option<PlayAnchor>,
    image_tag: u64,
    /// Separate request-tag counter for lazy timeline thumbnails (must not
    /// interleave with the display image tags).
    thumb_tag: u64,
    requested_image: Option<(blurcue_domain::FrameKey, ImageKind)>,
    /// The frame whose pixels are ACTUALLY displayed. Edits bind to this —
    /// never to the playhead, which can run ahead during a seek (the
    /// wrong-frame edit risk).
    displayed_frame: Option<blurcue_domain::FrameKey>,
    /// A canvas edit gesture completed while the frame was still decoding:
    /// held here with its target frame and applied when the requested pixels
    /// arrive; dropped only if the user navigated to a different frame.
    pending_canvas_edit: Option<(blurcue_domain::FrameKey, EditCommand, &'static str)>,
    texture: Option<egui::TextureHandle>,
    decoding: bool,
    /// Show composited redaction preview instead of the raw frame.
    preview_redaction: bool,
    /// True while the user is holding `\` to temporarily peek at the opposite
    /// preview mode (restored automatically on release or focus loss).
    peek_active: bool,

    // ---- selection / tools ------------------------------------------------------
    selected: Option<TrackId>,
    hidden: Vec<TrackId>,
    show_overlays: bool,
    /// Dense footage first: box labels for the selection + hover only, with
    /// an opt-in for labeling every annotated box (tool rail).
    show_all_labels: bool,
    draw_class: ClassId,
    /// The right dock (track list / review queue / selected-track details).
    dock: DockState,
    canvas: CanvasState,
    timeline: TimelineState,

    // ---- propagate dialog (plan 3, third action) ---------------------------------
    propagate: PropagateDialogState,
    /// Anchor frame the dialog was opened from (frozen at open time).
    propagate_anchor: Option<u32>,
    /// "Track both directions" (the approved interaction): both walks run
    /// from the same seed and base revision; their results are HELD until
    /// both legs settle and then applied as ONE undoable
    /// ApplyTrackingPatch. A leg that stops early (loss, boundary) or is
    /// cancelled still lets the other side commit.
    pending_both: Option<PendingBothWalks>,

    // ---- keyframe editor ------------------------------------------------------------
    /// Explicit refine-to-mask preview awaiting acceptance (None = none).
    mask_preview: Option<MaskPreviewState>,
    overlay_preview: Option<OverlayPreviewState>,
    /// Automatic box snapping after a draw (opt-out product default).
    auto_snap: bool,
    /// Spans being recomputed by background retracks, per track:
    /// (job id, inclusive range). Marked on the timeline; cleared when the
    /// patch lands, the job fails, or it is superseded.
    updating_spans: Vec<(TrackId, u64, (u32, u32))>,
    /// Keyframe marks per track (refreshed with the document cache): the
    /// timeline lane and prev/next navigation read these.
    keyframes: Vec<(TrackId, Vec<KeyframeMark>)>,
    /// Real interaction timings for the diagnostics readout.
    latency: LatencyLog,
    /// One-time explanation when a retrack could not start (no pack).
    explained_missing_tracker: bool,

    // ---- jobs / dialogs ----------------------------------------------------------
    /// Fingerprint-checked source relink decision (H-RELINK).
    relink: Option<crate::ui::relink::RelinkDialog>,
    /// Model delivery: combined download requests + deferred actions.
    delivery: crate::ui::model_delivery::DeliveryUi,
    /// Whether the Activity strip's "+N more" popup is expanded.
    activity_expanded: bool,
    /// Active (unfinished) jobs.
    jobs: Vec<JobRecord>,
    /// Finished job records (diagnostics history, newest last).
    job_history: Vec<JobRecord>,
    /// Every job id ever registered (bridge-started jobs are registered once).
    known_jobs: HashSet<u64>,
    export_dialog: ExportDialogState,
    show_diagnostics: bool,
    show_shortcuts: bool,
    /// The window was asked to close while jobs were running: the confirm
    /// dialog is up (`Some(running jobs)`).
    quit_confirm: Option<usize>,
    /// The user confirmed quitting: the next close request goes through.
    quit_confirmed: bool,
    /// Recently opened `.blurcue` project paths (newest first, persisted to
    /// `user_data_dir/recent.json`).
    recent_projects: Vec<std::path::PathBuf>,
    /// The post-analysis FIRST SCREEN: while set, the dock shows the result
    /// panel (redacted preview + Export primary) and the rail carries the
    /// outcome status instead of the editing tools. Cleared by any
    /// selection or "Edit annotations".
    result_mode: bool,
    /// The outcome of the last Auto-annotate job (the result panel's
    /// content; failure and cancellation stay distinct).
    analysis_result: Option<crate::ui::dock::ResultOutcome>,
    /// The ONE Settings page (draft + save/cancel; ⌘, from anywhere).
    settings_page: crate::ui::settings::SettingsPageState,
    /// In-flight background GPU batch-size probe receiver (Settings → Detection).
    batch_probe_rx:
        Option<std::sync::mpsc::Receiver<Result<blurcue_engine::runtime::BatchProbeUi, String>>>,
    /// The document-side focused widget last frame (a dialog opener's
    /// restore target; captured BEFORE the dialog takes focus).
    last_focus: Option<egui::Id>,
    /// Owned modal dialogs, oldest first. The TOP entry owns keyboard
    /// input: it alone consumes Escape, and on close it restores focus to
    /// the control that opened it. While any entry exists, document
    /// shortcuts (Space/Delete/arrows/P/T/…) are suppressed — no key ever
    /// leaks into the editor under a dialog.
    dialog_stack: Vec<(OwnedDialog, Option<egui::Id>)>,
    /// Cached mirror of the bridge settings (export defaults read this).
    model_settings: SettingsUi,
    /// Cached engine capabilities (filesystem + ORT provider probe), refreshed
    /// on startup, settings save, pack import, and pack install instead of
    /// probing disk/FFI multiple times every 16 ms UI frame.
    cached_caps: blurcue_engine::runtime::CapabilitiesUi,

    // ---- status --------------------------------------------------------------------
    autosave: Option<AutosaveMark>,
    toast: Option<Toast>,
}

/// Burned-in text suggestions awaiting the user's choice: each region can be
/// ticked off; Redact applies the ticked ones as one undoable edit.
struct OverlayPreviewState {
    regions: Vec<NormalizedRect>,
    chosen: Vec<bool>,
    document_id: String,
}

/// Refine-to-mask preview state: the probed candidate awaits the user's
/// explicit accept (one undoable AcceptMask) or discard (box stays).
struct MaskPreviewState {
    track: TrackId,
    frame: blurcue_domain::FrameKey,
    /// The box the mask refines (unchanged by acceptance).
    box_rect: NormalizedRect,
    candidate: blurcue_engine::pipeline::mask::MaskCandidate,
    /// Revision pin: acceptance re-verifies the SAME document at the SAME
    /// head revision the candidate was probed against, and that the box is
    /// still where it was — a move while the preview is open invalidates
    /// the candidate (its bitmap lives in the old pixel coordinates).
    document_id: String,
    base_revision: u64,
    /// The actual candidate silhouette as an RGBA texture (canvas overlay).
    overlay_texture: Option<egui::TextureHandle>,
}

// Keyframe markers reuse the timeline's types (the lane is their renderer).
use crate::ui::timeline::{KeyframeKind, KeyframeMark};

#[derive(Default)]
struct LatencyLog {
    /// Full UI frame durations while a canvas drag was active.
    drag_frame_ms: Vec<f64>,
    /// Snap completions: (inference ms, total ms).
    snap: Vec<(u64, u64)>,
    /// Walk completions: (inference ms, total ms).
    walk: Vec<(u64, u64)>,
    /// Edit commit → dependent-span patch applied (ms).
    edit_to_span: Vec<u64>,
    /// Edit commits awaiting their span patch (timestamp at commit).
    pending_edits: Vec<(TrackId, Instant)>,
}

impl LatencyLog {
    fn push_bounded(v: &mut Vec<f64>, x: f64) {
        v.push(x);
        if v.len() > 256 {
            v.remove(0);
        }
    }

    fn p50(v: &[f64]) -> Option<f64> {
        Self::percentile(v, 0.5)
    }

    fn p95(v: &[f64]) -> Option<f64> {
        Self::percentile(v, 0.95)
    }

    fn percentile(v: &[f64], p: f64) -> Option<f64> {
        if v.is_empty() {
            return None;
        }
        let mut sorted = v.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
        Some(sorted[idx.min(sorted.len() - 1)])
    }

    /// Reset everything (project switch).
    fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Held results of the two "Track both directions" legs until both settle.
struct PendingBothWalks {
    track: TrackId,
    seed: blurcue_domain::FrameIndex,
    fwd_job: u64,
    bwd_job: u64,
    fwd: Option<Vec<blurcue_domain::TrackingPatchBox>>,
    bwd: Option<Vec<blurcue_domain::TrackingPatchBox>>,
}

impl PendingBothWalks {
    /// Both legs reported (settled: result, empty, or cancelled).
    fn settled(&self) -> bool {
        self.fwd.is_some() && self.bwd.is_some()
    }

    /// One record per leg row in the strip: the aggregate covers both.
    fn involves(&self, job: u64) -> bool {
        self.fwd_job == job || self.bwd_job == job
    }
}

#[derive(Clone, Copy)]
struct PlayAnchor {
    started: Instant,
    index: u32,
}

struct AutosaveMark {
    /// When this session last committed (recency only — the displayed
    /// revision always comes from the OPEN document's saved head).
    at: Instant,
}

struct Toast {
    message: String,
    kind: ToastKind,
    at: Instant,
}

#[derive(Clone, Copy, PartialEq)]
enum ToastKind {
    Info,
    Warn,
    Error,
}

/// Job bookkeeping row (active jobs + diagnostics history).
#[derive(Clone)]
struct JobRecord {
    id: u64,
    kind: JobKindUi,
    label: String,
    completed: u64,
    total: Option<u64>,
    /// Named sub-stage for multi-phase jobs (e.g. "backfilling tracks");
    /// rendered inside the progress bar text.
    stage: Option<String>,
    started: Instant,
    finished: Option<JobOutcomeUi>,
    /// When the job reached its terminal outcome (the Activity strip
    /// auto-recedes a finished frame-index pass after a short dwell).
    finished_at: Option<Instant>,
    /// Output path when the finished job produced one (Activity strip's
    /// Reveal file).
    output: Option<std::path::PathBuf>,
    /// The project this job belongs to (display name captured at start).
    /// A job finishing after a document switch stays labeled with ITS
    /// project — the activity history never attributes it to the open one.
    project: Option<String>,
}

/// A modal dialog that can own keyboard input (see `dialog_stack`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OwnedDialog {
    Export,
    Settings,
    Propagate,
    MaskPreview,
    OverlayPreview,
    Relink,
    Diagnostics,
    Shortcuts,
}

const TOAST_TTL: f64 = 4.0;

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
            project: None,
            pending_open: project,
            pending_open_video: None,
            startup_focus_frames: 0,
            tracks: Vec::new(),
            stale: Vec::new(),
            suppressions: Vec::new(),
            times: Vec::new(),
            class_map: ClassMap::application(),
            lanes: Vec::new(),
            spans: Vec::new(),
            geometry_obs_count: 0,
            geometry_mask_count: 0,
            cached_playhead_obs: None,
            cached_revision: None,
            cached_mask_inspect: None,
            analysis_generation: 0,
            playhead: 0,
            playing: false,
            speed: 1.0,
            play_anchor: None,
            image_tag: 0,
            thumb_tag: 0,
            requested_image: None,
            displayed_frame: None,
            pending_canvas_edit: None,
            texture: None,
            decoding: false,
            preview_redaction: false,
            peek_active: false,
            selected: None,
            hidden: Vec::new(),
            // Overlays-on-open default from the saved settings (applied per
            // document in reset_view_state as well).
            show_overlays: model_settings.editor.show_review_overlays,
            show_all_labels: false,
            draw_class: ClassId(1), // face
            dock: DockState {
                // Until object loss is the default tracking mode.
                until_loss: true,
                ..DockState::default()
            },
            canvas: CanvasState::default(),
            timeline: TimelineState::default(),
            propagate: PropagateDialogState::default(),
            propagate_anchor: None,
            pending_both: None,
            mask_preview: None,
            overlay_preview: None,
            auto_snap: model_settings.editor.snap_new_boxes,
            updating_spans: Vec::new(),
            keyframes: Vec::new(),
            latency: LatencyLog::default(),
            explained_missing_tracker: false,
            activity_expanded: false,
            jobs: Vec::new(),
            job_history: Vec::new(),
            known_jobs: HashSet::new(),
            relink: None,
            delivery: crate::ui::model_delivery::DeliveryUi::default(),
            export_dialog: ExportDialogState::default(),
            show_diagnostics: false,
            show_shortcuts: false,
            quit_confirm: None,
            quit_confirmed: false,
            recent_projects: load_recent_projects(),
            result_mode: false,
            analysis_result: None,
            settings_page: crate::ui::settings::SettingsPageState::default(),
            batch_probe_rx: None,
            last_focus: None,
            dialog_stack: Vec::new(),
            model_settings,
            cached_caps: blurcue_engine::runtime::CapabilitiesUi::unknown(),
            autosave: None,
            toast: None,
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

    /// Re-query the document from the bridge (tracks, suppressions,
    /// presentation times) and rebuild derived view state.
    fn refresh(&mut self) {
        let Ok(rev) = self.bridge.head_revision() else {
            self.project = None;
            self.tracks.clear();
            self.lanes.clear();
            self.timeline.thumbs.clear();
            self.spans.clear();
            self.stale.clear();
            self.suppressions.clear();
            self.times.clear();
            self.cached_revision = None;
            self.texture = None;
            self.requested_image = None;
            return;
        };
        let project = self.bridge.project().cloned();
        let analysis_generation = self.bridge.analysis_generation().unwrap_or(0);
        // Frame count may grow while the background index runs or when
        // analysis ingests; re-read both times and count.
        let frame_count = self.bridge.frame_count().ok();
        let times = self.bridge.presentation_times().unwrap_or_default();
        let tracks = self.bridge.tracks().unwrap_or_default();
        let stale = self.bridge.stale_spans().unwrap_or_default();
        let suppressions = self.bridge.suppressions().unwrap_or_default();
        let class_map = self
            .bridge
            .class_map()
            .unwrap_or_else(|_| ClassMap::application());

        let revision_changed = self.cached_revision != Some(rev);
        let mut spans = Vec::with_capacity(tracks.len());
        let mut lanes = Vec::with_capacity(tracks.len());
        let mut keyframes = Vec::with_capacity(tracks.len());
        let mut obs_count = 0u32;
        let mut mask_count = 0u32;
        for t in &tracks {
            let obs = self.bridge.observations_for_track(t.id).unwrap_or_default();
            obs_count = obs_count.saturating_add(obs.len() as u32);
            mask_count =
                mask_count.saturating_add(obs.iter().filter(|o| o.mask.is_some()).count() as u32);
            spans.push((t.id, track_span(&obs)));
            lanes.push(TrackLane {
                track_id: t.id,
                class_name: class_map.name(t.class).unwrap_or("unknown").to_owned(),
                origin: t.origin,
                active: t.is_active(),
                segments: build_lane_segments(&obs),
            });
            let marks = obs
                .into_iter()
                .filter_map(|o| {
                    o.anchor.map(|a| KeyframeMark {
                        frame: o.frame.index.0,
                        kind: match a {
                            blurcue_domain::ObservationAnchor::Human => KeyframeKind::Human,
                            blurcue_domain::ObservationAnchor::Detector => KeyframeKind::Detector,
                        },
                    })
                })
                .collect::<Vec<_>>();
            keyframes.push((t.id, marks));
        }
        self.spans = spans;
        self.geometry_obs_count = obs_count;
        self.geometry_mask_count = mask_count;
        self.lanes = lanes;
        self.keyframes = keyframes;
        self.tracks = tracks;
        self.stale = stale;
        self.suppressions = suppressions;
        self.times = times;
        self.class_map = class_map;
        self.project = project;
        if let (Some(info), Some(count)) = (self.project.as_mut(), frame_count) {
            info.frame_count = count;
        }
        self.cached_revision = Some(rev);
        self.analysis_generation = analysis_generation;
        // Playback is usable once the presentation index exists: enable the
        // lazy thumbnail strip (it paints nothing until frames are known).
        if frame_count.unwrap_or(0) > 0 {
            self.timeline.thumbs.enabled = true;
        }
        // Geometry may have changed under the playhead: drop the current
        // texture request so the frame is re-fetched with the new shapes —
        // but only when the revision actually moved. Growth-only refreshes
        // (index scan) must not re-decode the same frame every beat.
        if revision_changed {
            self.requested_image = None;
            self.cached_playhead_obs = None;
        }
        if self.playhead >= self.frame_count_u32() {
            self.playhead = self.frame_count_u32().saturating_sub(1);
            self.play_anchor = None;
        }
    }

    fn frame_count(&self) -> u64 {
        self.project.as_ref().map(|p| p.frame_count).unwrap_or(0)
    }

    fn frame_count_u32(&self) -> u32 {
        self.frame_count().min(u32::MAX as u64) as u32
    }

    fn source_info(&self) -> Option<&blurcue_engine::runtime::SourceInfo> {
        self.project.as_ref().map(|p| &p.source)
    }

    fn media_time_at(&self, index: u32) -> Option<MediaTime> {
        self.times.get(index as usize).copied()
    }

    /// Reveal the selected track's timeline lane: scroll the lane band so
    /// the row is visible (dock/canvas selection drives the timeline too).
    fn reveal_selected_lane(&mut self) {
        let Some(selected) = self.selected else {
            return;
        };
        let Some(row) = self.lanes.iter().position(|l| l.track_id == selected) else {
            return;
        };
        // Visible rows: the timeline band height minus legend/ruler/strip,
        // over the lane pitch (LANE_H + LANE_GAP). Conservative estimate;
        // exact clipping happens per row at paint time.
        const LANE_PITCH: f32 = crate::ui::timeline::LANE_H + crate::ui::timeline::LANE_GAP;
        const CHROME_H: f32 = crate::ui::timeline::LEGEND_H
            + crate::ui::timeline::RULER_H
            + crate::ui::timeline::THUMB_STRIP_H;
        let band = 150.0 - CHROME_H;
        let visible_rows = ((band / LANE_PITCH).floor() as usize).max(1);
        if row < self.timeline.lane_scroll {
            self.timeline.lane_scroll = row;
        } else if row >= self.timeline.lane_scroll + visible_rows {
            self.timeline.lane_scroll = row + 1 - visible_rows;
        }
    }

    fn set_playhead(&mut self, index: u32) {
        let clamped = index.min(self.frame_count_u32().saturating_sub(1));
        if clamped != self.playhead {
            self.playhead = clamped;
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: clamped,
            });
        }
        self.requested_image = None;
    }

    fn step(&mut self, delta: i32) {
        let current = self.playhead as i64 + delta as i64;
        self.set_playhead(current.clamp(0, self.frame_count_u32() as i64 - 1) as u32);
    }

    /// Jump to the next/previous stale-coverage span (falling back to the
    /// next/previous track entrance when no stale spans exist).
    pub(super) fn jump_issue(&mut self, forward: bool) {
        if !self.stale.is_empty() {
            let mut entries: Vec<(u32, TrackId)> =
                self.stale.iter().map(|s| (s.from.0, s.track)).collect();
            entries.sort_by_key(|(f, t)| (*f, t.0));
            entries.dedup();
            let chosen = if forward {
                entries
                    .iter()
                    .copied()
                    .find(|(f, _)| *f > self.playhead)
                    .or_else(|| entries.first().copied())
            } else {
                entries
                    .iter()
                    .rev()
                    .copied()
                    .find(|(f, _)| *f < self.playhead)
                    .or_else(|| entries.last().copied())
            };
            if let Some((frame, track)) = chosen {
                self.result_mode = false;
                self.selected = Some(track);
                self.dock.sync_defaults(frame);
                self.set_playhead(frame);
                self.reveal_selected_lane();
                return;
            }
        }
        // Fallback: next/previous track entrance across all tracks.
        let mut entrances: Vec<(u32, TrackId)> = self
            .spans
            .iter()
            .filter_map(|(t, span)| span.map(|(lo, _)| (lo, *t)))
            .collect();
        entrances.sort_by_key(|(f, t)| (*f, t.0));
        let chosen = if forward {
            entrances
                .iter()
                .copied()
                .find(|(f, _)| *f > self.playhead)
                .or_else(|| entrances.first().copied())
        } else {
            entrances
                .iter()
                .rev()
                .copied()
                .find(|(f, _)| *f < self.playhead)
                .or_else(|| entrances.last().copied())
        };
        match chosen {
            Some((frame, track)) => {
                self.result_mode = false;
                self.selected = Some(track);
                self.dock.sync_defaults(frame);
                self.set_playhead(frame);
                self.reveal_selected_lane();
            }
            None => self.toast("No objects or issues to jump to", ToastKind::Info),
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

    /// Jump to the previous/next protected keyframe. Scoped to the selected
    /// track when one is selected, otherwise across every track.
    fn jump_keyframe(&mut self, forward: bool) {
        let mut frames: Vec<u32> = match self.selected {
            Some(track) => self
                .keyframes
                .iter()
                .find(|(t, _)| *t == track)
                .map(|(_, marks)| marks.iter().map(|m| m.frame).collect())
                .unwrap_or_default(),
            None => self
                .keyframes
                .iter()
                .flat_map(|(_, marks)| marks.iter().map(|m| m.frame))
                .collect(),
        };
        frames.sort_unstable();
        frames.dedup();
        let target = if forward {
            frames.iter().copied().find(|f| *f > self.playhead)
        } else {
            frames.iter().rev().copied().find(|f| *f < self.playhead)
        };
        match target {
            Some(f) => {
                self.set_playhead(f);
            }
            None => {
                self.toast("No further keyframe", ToastKind::Info);
            }
        }
    }

    fn toggle_play(&mut self) {
        self.playing = !self.playing;
        if self.playing {
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: self.playhead,
            });
            if self.playhead + 1 >= self.frame_count_u32() {
                self.set_playhead(0); // restart from the top at EOF
            }
        } else {
            self.play_anchor = None;
        }
    }

    // -----------------------------------------------------------------------
    // Edits (expected base = head read at issue time; StaleEdit -> refresh)
    // -----------------------------------------------------------------------

    /// Apply one edit; returns the ack on success (None on failure/conflict)
    /// so callers can react (e.g. the SAM snap flow needs the created track).
    /// Whether an async job result's pin still matches: the same document
    /// is open AND the head revision is exactly the base the job started
    /// from. Any edit, undo/redo, deletion or project switch in between
    /// makes the result stale — it is dropped, never applied.
    fn result_pin_matches(&self, document_id: &str, base_revision: u64) -> bool {
        let Some(project) = self.project.as_ref() else {
            return false;
        };
        project.document_id == document_id && project.head_revision.0 == base_revision
    }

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
                let EditAck { revision, .. } = ack.clone();
                let _ = revision;
                self.autosave = Some(AutosaveMark { at: Instant::now() });
                self.refresh();
                self.toast(describe.to_owned(), ToastKind::Info);
                self.after_commit(&cmd, &ack);
                Some(ack)
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                // G6: refresh state and surface the conflict.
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
                self.selected = Some(track);
                self.dock.sync_defaults(frame.index.0);
                if self.auto_snap {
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
                self.autosave = Some(AutosaveMark { at: Instant::now() });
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
                self.autosave = Some(AutosaveMark { at: Instant::now() });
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
    // Helpers
    // -----------------------------------------------------------------------

    /// Activity-strip label: finished/running jobs from ANOTHER project
    /// stay attributed to it (an export of A never masquerades as B's).
    fn job_display_label(&self, j: &JobRecord) -> String {
        match &j.project {
            Some(p) if self.project_label().as_deref() != Some(p.as_str()) => {
                format!("{} · {}", j.label, p)
            }
            _ => j.label.clone(),
        }
    }
    /// Display label of the currently open project (job history + receipts
    /// attribute finished work to THIS, captured at job start).
    fn project_label(&self) -> Option<String> {
        self.project.as_ref().map(|p| {
            p.path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| p.path.display().to_string())
        })
    }
    fn toast(&mut self, message: impl Into<String>, kind: ToastKind) {
        self.toast = Some(Toast {
            message: message.into(),
            kind,
            at: Instant::now(),
        });
    }

    pub(super) fn refresh_capabilities(&mut self) {
        self.cached_caps = self.bridge.capabilities();
    }

    /// Lightweight update for `IndexPoll::Grew`: refreshes timeline times and
    /// frame count without re-querying tracks/observations or clearing
    /// `requested_image` (avoids 60 FPS re-decode flicker while indexing).
    pub(super) fn refresh_index_only(&mut self) {
        let Some(project) = self.project.as_mut() else {
            return;
        };
        self.times = self.bridge.presentation_times().unwrap_or_default();
        let count = self
            .bridge
            .frame_count()
            .unwrap_or(self.times.len() as u64)
            .max(self.times.len() as u64);
        project.frame_count = count;
        self.timeline.thumbs.enabled = count > 0;
        if count > 0 && self.playhead as u64 >= count {
            self.playhead = (count - 1) as u32;
            self.requested_image = None;
        } else if self.displayed_frame.is_none() {
            self.requested_image = None;
        }
    }

    fn refresh_observations_cache(&mut self) {
        let frame_idx = self.edit_frame().index.0;
        let rev = self.cached_revision;
        let doc_id = self.project.as_ref().map(|p| p.document_id.as_str());
        let hit = self.cached_playhead_obs.as_ref().is_some_and(|c| {
            c.playhead == frame_idx && c.revision == rev && c.document_id.as_deref() == doc_id
        });
        if !hit {
            let obs = self
                .bridge
                .observations_at(frame_key_at(frame_idx))
                .unwrap_or_default();
            self.cached_playhead_obs = Some(PlayheadObsCache {
                playhead: frame_idx,
                revision: rev,
                document_id: doc_id.map(str::to_owned),
                observations: obs,
            });
        }
    }

    fn observations_here(&mut self) -> &[Observation] {
        self.refresh_observations_cache();
        self.cached_playhead_obs
            .as_ref()
            .map(|c| c.observations.as_slice())
            .unwrap_or(&[])
    }

    /// Mask-inspector payload for the selected track on the displayed frame:
    /// cached by immutable `MaskId` so holding a selection never queries SQLite
    /// on every UI frame.
    fn mask_inspector_payload(&mut self) -> Option<crate::ui::mask_inspector::MaskInspect> {
        let track = self.selected?;
        let (id, score) = {
            let o = self.observations_here().iter().find(|o| o.track == track)?;
            (o.mask?, o.score)
        };
        if let Some((cached_id, inspect)) = &self.cached_mask_inspect {
            if *cached_id == id {
                return Some(inspect.clone());
            }
        }
        let mask = self.bridge.mask(id).ok().flatten()?;
        let inspect = crate::ui::mask_inspector::MaskInspect {
            mask,
            quality: match score {
                Some(s) => crate::ui::mask_inspector::MaskQuality::Verified(s),
                None => crate::ui::mask_inspector::MaskQuality::Unknown,
            },
        };
        self.cached_mask_inspect = Some((id, inspect.clone()));
        Some(inspect)
    }

    fn canvas_observations(
        &mut self,
    ) -> Vec<(
        TrackId,
        ClassId,
        NormalizedRect,
        bool,
        blurcue_domain::ObservationOrigin,
    )> {
        self.refresh_observations_cache();
        let obs = self
            .cached_playhead_obs
            .as_ref()
            .map(|c| c.observations.as_slice())
            .unwrap_or(&[]);
        obs.iter()
            .filter(|o| !self.hidden.contains(&o.track))
            .map(|o| {
                let class = self
                    .tracks
                    .iter()
                    .find(|t| t.id == o.track)
                    .map(|t| t.class)
                    .unwrap_or(self.draw_class);
                (o.track, class, o.rect, o.mask.is_some(), o.origin)
            })
            .collect()
    }

    /// Nearest observation frame of the selected track to the playhead
    /// (propagation anchor: exact hit preferred, else the closest below).
    fn nearest_anchor_frame(&self, track: TrackId) -> Option<u32> {
        nearest_obs_frame(
            &self
                .bridge
                .observations_for_track(track)
                .unwrap_or_default(),
            self.playhead,
        )
    }

    /// Manual anchor frames of a track (derived from cached `self.keyframes`
    /// so opening the Propagate dialog never queries SQLite every UI frame).
    fn manual_anchor_frames(&self, track: TrackId) -> Vec<u32> {
        self.keyframes
            .iter()
            .find(|(t, _)| *t == track)
            .map(|(_, marks)| {
                marks
                    .iter()
                    .filter(|m| m.kind == KeyframeKind::Human)
                    .map(|m| m.frame)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The track's last geometry frame (default end-frame extent for the
    /// propagate dialog): the ended cap or the newest observation.
    fn track_last_frame(&self, track: TrackId) -> u32 {
        let end = self
            .tracks
            .iter()
            .find(|t| t.id == track)
            .and_then(|t| t.end_frame())
            .map(|f| f.0);
        let last_obs = self
            .bridge
            .observations_for_track(track)
            .unwrap_or_default()
            .iter()
            .map(|o| o.frame.index.0)
            .max();
        end.max(last_obs).unwrap_or(self.playhead)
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
        let drag_active = self.canvas.is_dragging();
        // Startup open (CLI argument) before anything else draws. The window
        // also focuses itself for the first frames: a CLI launch must come
        // to the front even when the launching shell is not the front app.
        if self.startup_focus_frames < 10 {
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            self.startup_focus_frames += 1;
        }
        // Capture the document-side focus target BEFORE anything opens a
        // dialog this frame (the opener a later Escape restores to).
        self.last_focus = ctx.memory(|mem| mem.focused());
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
                if self.displayed_frame.is_none() {
                    self.requested_image = None;
                }
            }
            blurcue_engine::runtime::IndexPoll::Repaired(explanation) => {
                // The stored timing disagreed with the source and was
                // rebuilt (edits untouched) — never a silent rewrite.
                self.refresh();
                self.requested_image = None;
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
            self.requested_image = None;
            self.texture = None;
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
                &mut self.latency.drag_frame_ms,
                frame_started.elapsed().as_secs_f64() * 1000.0,
            );
        }

        // Keep animating at 60 FPS only during playback/decoding; throttle
        // background-job-only polling to 10 Hz to keep idle CPU low.
        if self.playing || self.decoding {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.jobs.iter().any(|j| j.finished.is_none()) {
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

/// Merge the settled legs of "Track both directions" into ONE patch:
/// per-frame dedup (both walks report the seed frame) ordered by frame.
/// A cancelled/empty leg contributes nothing; the other side still lands.
pub fn combine_both_directions(
    backward: &[blurcue_domain::TrackingPatchBox],
    forward: &[blurcue_domain::TrackingPatchBox],
) -> Vec<blurcue_domain::TrackingPatchBox> {
    let mut merged: Vec<blurcue_domain::TrackingPatchBox> =
        Vec::with_capacity(backward.len() + forward.len());
    for b in backward.iter().chain(forward.iter()) {
        if merged.iter().any(|m| m.frame == b.frame) {
            continue;
        }
        merged.push(b.clone());
    }
    merged.sort_by_key(|b| b.frame.0);
    merged
}

/// Nearest observation frame to `target`: the exact frame, else the closest
/// observation below it, else the closest above.
pub fn nearest_obs_frame(observations: &[Observation], target: u32) -> Option<u32> {
    let mut below: Option<u32> = None;
    let mut above: Option<u32> = None;
    for o in observations {
        let i = o.frame.index.0;
        if i == target {
            return Some(i);
        }
        if i < target {
            below = Some(match below {
                Some(b) => b.max(i),
                None => i,
            });
        } else {
            above = Some(match above {
                Some(a) => a.min(i),
                None => i,
            });
        }
    }
    below.or(above)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_domain::{FrameKey, ObservationOrigin, SourceId};

    fn obs_at(i: u32) -> Observation {
        Observation {
            track: TrackId(1),
            frame: FrameKey::new(SourceId(1), FrameIndex(i)),
            rect: Default::default(),
            origin: ObservationOrigin::Detection,
            score: None,
            mask: None,
            generation: 1,
            revision: RevisionId(0),
            anchor: None,
            anchor_criterion: None,
            extent: None,
        }
    }

    fn patch_box(frame: u32) -> blurcue_domain::TrackingPatchBox {
        blurcue_domain::TrackingPatchBox {
            frame: FrameIndex(frame),
            rect: NormalizedRect::new(0.1, 0.1, 0.2, 0.2).expect("rect"),
            confidence: 0.9,
        }
    }

    #[test]
    fn both_directions_combine_orders_and_dedups_the_seed() {
        let bwd = vec![patch_box(9), patch_box(10)];
        let fwd = vec![patch_box(10), patch_box(11)];
        let merged = combine_both_directions(&bwd, &fwd);
        let frames: Vec<u32> = merged.iter().map(|b| b.frame.0).collect();
        assert_eq!(frames, vec![9, 10, 11], "ordered, seed frame once");
    }

    #[test]
    fn both_directions_cancelled_leg_contributes_nothing() {
        let fwd = vec![patch_box(10), patch_box(11)];
        let merged = combine_both_directions(&[], &fwd);
        assert_eq!(merged.len(), 2, "the other side still lands");
        assert!(combine_both_directions(&[], &[]).is_empty());
    }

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

    #[test]
    fn pending_both_settles_only_when_every_leg_reported() {
        let pending = PendingBothWalks {
            track: TrackId(1),
            seed: FrameIndex(10),
            fwd_job: 1,
            bwd_job: 2,
            fwd: None,
            bwd: None,
        };
        assert!(!pending.settled(), "no leg reported yet");
        let mut pending = pending;
        pending.fwd = Some(Vec::new()); // forward settled (empty/cancelled)
        assert!(!pending.settled());
        pending.bwd = Some(vec![patch_box(9)]);
        assert!(pending.settled(), "both legs reported");
        assert!(pending.involves(1) && pending.involves(2) && !pending.involves(3));
    }

    #[test]
    fn nearest_anchor_prefers_exact_then_below_then_above() {
        let obs = vec![obs_at(10), obs_at(20), obs_at(30)];
        assert_eq!(nearest_obs_frame(&obs, 20), Some(20));
        assert_eq!(nearest_obs_frame(&obs, 25), Some(20));
        assert_eq!(nearest_obs_frame(&obs, 5), Some(10));
        assert_eq!(nearest_obs_frame(&obs, 100), Some(30));
        assert_eq!(nearest_obs_frame(&[], 5), None);
    }
}
