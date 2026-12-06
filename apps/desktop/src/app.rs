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

use crate::bridge::{
    self, Bridge, BridgeError, DirectExportUi, EditAck, ImageKind, JobEventUi, JobKindUi,
    JobOutcomeUi, ProjectInfo, ReviewedExportUi, SettingsUi,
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

struct PlayheadObsCache {
    playhead: u32,
    revision: Option<RevisionId>,
    document_id: Option<String>,
    observations: Vec<Observation>,
}

/// The egui application. Generic over the bridge so the mock and the real
/// engine adapter are interchangeable.
pub struct BlurCueApp<B: Bridge> {
    bridge: B,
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
    /// held here and applied when the requested pixels arrive; dropped if
    /// the user navigated elsewhere meanwhile.
    pending_canvas_edit: Option<(EditCommand, &'static str)>,
    texture: Option<egui::TextureHandle>,
    decoding: bool,
    /// Show composited redaction preview instead of the raw frame.
    preview_redaction: bool,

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
    batch_probe_rx: Option<std::sync::mpsc::Receiver<Result<crate::bridge::BatchProbeUi, String>>>,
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

    // ---- status --------------------------------------------------------------------
    autosave: Option<AutosaveMark>,
    toast: Option<Toast>,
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
    Relink,
    Diagnostics,
}

const TOAST_TTL: f64 = 4.0;

impl<B: Bridge> BlurCueApp<B> {
    /// App with a project opened on the first frame (the `<project.blurcue>`
    /// CLI argument: the same open path as the menu, including the
    /// fingerprint/relink check).
    pub fn with_startup_project(bridge: B, project: Option<std::path::PathBuf>) -> Self {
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
            result_mode: false,
            analysis_result: None,
            settings_page: crate::ui::settings::SettingsPageState::default(),
            batch_probe_rx: None,
            last_focus: None,
            dialog_stack: Vec::new(),
            model_settings,
            autosave: None,
            toast: None,
        };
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

    fn source_info(&self) -> Option<&crate::bridge::SourceInfo> {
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
    // Async draining (images + jobs) — never blocks
    // -----------------------------------------------------------------------

    fn desired_image(&self) -> Option<(blurcue_domain::FrameKey, ImageKind)> {
        self.project.as_ref()?;
        // Fresh video-backed projects have an empty frame index until the
        // first analysis; the canvas still shows the video (the preview
        // session serves any presentation index from the source).
        let kind = if self.preview_redaction {
            ImageKind::Preview
        } else {
            ImageKind::Raw
        };
        Some((bridge::frame_key_at(self.playhead), kind))
    }

    /// The frame edits bind to: the pixels actually displayed. Never the
    /// playhead — it can run ahead while a seek decodes.
    fn edit_frame(&self) -> blurcue_domain::FrameKey {
        self.displayed_frame
            .unwrap_or_else(|| bridge::frame_key_at(self.playhead))
    }

    /// Apply a canvas edit; if the frame is still decoding, hold it until
    /// the requested pixels arrive (deferred-draw rule) instead of binding
    /// to a frame the user is no longer looking at. Returns the ack on
    /// immediate success (None when queued or failed).
    fn commit_canvas_edit(&mut self, cmd: EditCommand, describe: &'static str) -> Option<EditAck> {
        if self.decoding && self.requested_image.is_some() {
            self.pending_canvas_edit = Some((cmd, describe));
            self.toast(
                "The edit is queued until the frame is displayed",
                ToastKind::Info,
            );
            return None;
        }
        self.commit_edit(cmd, describe)
    }

    fn pump_images(&mut self, ctx: &egui::Context) {
        // Frame display needs a working image path (mock bridge or, once it
        // lands, the engine preview facade).
        if !self.bridge.images_available() {
            self.decoding = false;
            self.requested_image = None;
            return;
        }
        // Issue a request when the desired (frame, kind) changed.
        if let Some(desired) = self.desired_image() {
            if self.requested_image != Some(desired) {
                self.image_tag += 1;
                self.bridge
                    .request_image(desired.0, desired.1, self.image_tag);
                self.requested_image = Some(desired);
                self.decoding = true;
            }
        } else {
            self.requested_image = None;
        }
        // Drain replies; only a reply answering the LATEST tag, for the
        // CURRENT frame, from the CURRENT document, may paint. Composited
        // previews resolved at an older revision are stale after an edit and
        // dropped as well (raw frames are revision-independent).
        while let Some(reply) = self.bridge.poll_image() {
            // Thumbnail replies bypass the display stale-protection: they
            // are matched by slot, not by the display image tag.
            if let crate::bridge::ImageKind::Thumbnail { slot } = reply.kind {
                if reply.error.is_none() && !reply.pixels.is_empty() {
                    self.timeline.thumbs.provide(
                        slot,
                        crate::ui::thumbnails::ThumbPixels {
                            rgb: reply.pixels,
                            width: reply.width,
                            height: reply.height,
                        },
                    );
                } else {
                    self.timeline.thumbs.mark_unavailable(slot);
                }
                continue;
            }
            let latest = self.desired_image();
            let head = self.bridge.head_revision().map(|r| r.0).unwrap_or(0);
            let doc_id = self.project.as_ref().map(|p| p.document_id.clone());
            let ok = latest
                .map(|(key, kind)| {
                    accept_image_reply(self.image_tag, key, &reply)
                        && doc_id.as_deref() == Some(reply.document_id.as_str())
                        && (kind == ImageKind::Raw || reply.document_revision >= head)
                })
                .unwrap_or(false);
            if ok {
                self.decoding = false;
                if let Some(err) = reply.error {
                    self.texture = None;
                    self.toast(
                        format!("Frame {}: {err}", reply.key.index.0),
                        ToastKind::Warn,
                    );
                } else {
                    // The pixels on screen are now authoritative for edits.
                    self.displayed_frame = Some(reply.key);
                    self.apply_texture(ctx, &reply);
                }
            }
        }
        // A gesture that completed mid-seek applies now that the pixels it
        // was drawn against are displayed (and the playhead matches); a
        // navigation away from that frame drops it as stale.
        if let Some((cmd, describe)) = self.pending_canvas_edit.take() {
            if !self.decoding && self.displayed_frame == Some(bridge::frame_key_at(self.playhead)) {
                // commit_edit owns the post-commit follow-ups (snap, span
                // retrack) — the deferred edit follows the same path as an
                // immediate one.
                self.commit_edit(cmd, describe);
            } else if self.displayed_frame != Some(bridge::frame_key_at(self.playhead)) {
                self.toast(
                    "The edit was discarded because you moved to another frame",
                    ToastKind::Warn,
                );
            }
        }
        // Nothing pending anymore (e.g. project closed): clear decode state.
        if self.requested_image.is_none() {
            self.decoding = false;
        }
    }

    fn apply_texture(&mut self, ctx: &egui::Context, reply: &crate::bridge::ImageReply) {
        let image = egui::ColorImage::from_rgb(
            [reply.width as usize, reply.height as usize],
            &reply.pixels,
        );
        match &mut self.texture {
            Some(tex) => tex.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.texture =
                    Some(ctx.load_texture("source-frame", image, egui::TextureOptions::LINEAR));
            }
        }
        if let Some(info) = self.project.as_mut() {
            // Cache the actual decoded dimensions (display space).
            info.source.display_width = reply.width;
            info.source.display_height = reply.height;
        }
    }

    fn pump_jobs(&mut self) {
        // Jobs the bridge itself started (frame-index pass) register once so
        // their events drain through the same bookkeeping.
        for (id, kind, label) in self.bridge.bridge_started_jobs() {
            if self.known_jobs.insert(id) {
                self.jobs.push(JobRecord {
                    id,
                    kind,
                    label,
                    completed: 0,
                    total: None,
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
            }
        }
        let ids: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| j.finished.is_none())
            .map(|j| j.id)
            .collect();
        for id in ids {
            while let Some(event) = self.bridge.poll_job_event(id) {
                self.handle_job_event(id, event);
            }
        }
        // Move finished jobs to the bounded history (diagnostics view) —
        // except the MOST RECENT one, which stays in the strip with its
        // outcome (Reveal file / Retry) until dismissed or replaced.
        let mut finished: Vec<JobRecord> = self
            .jobs
            .iter()
            .filter(|j| j.finished.is_some())
            .cloned()
            .collect();
        if !finished.is_empty() {
            finished.sort_by_key(|j| j.id);
            let keep = finished.pop();
            self.jobs.retain(|j| j.finished.is_none());
            if let Some(j) = keep {
                self.jobs.push(j);
            }
            self.job_history.extend(finished);
            if self.job_history.len() > 20 {
                let excess = self.job_history.len() - 20;
                self.job_history.drain(0..excess);
            }
        }
        // A new active job clears a stale finished row (one surface; the new
        // foreground job takes it).
        if self.jobs.iter().any(|j| j.finished.is_none())
            && self.jobs.iter().any(|j| j.finished.is_some())
        {
            self.jobs.retain(|j| j.finished.is_none());
        }
        // Completed background indexing RECEDES: after a short dwell its
        // strip row moves to history on its own (the operator never has to
        // dismiss routine bookkeeping; failures stay until replaced).
        let receded: Vec<JobRecord> = self
            .jobs
            .iter()
            .filter(|j| {
                matches!(j.kind, JobKindUi::Indexing)
                    && matches!(j.finished, Some(JobOutcomeUi::Completed(_)))
                    && j.finished_at
                        .is_some_and(|t| t.elapsed().as_secs_f64() >= 4.0)
            })
            .cloned()
            .collect();
        if !receded.is_empty() {
            let ids: Vec<u64> = receded.iter().map(|j| j.id).collect();
            self.jobs.retain(|j| !ids.contains(&j.id));
            self.job_history.extend(receded);
            if self.job_history.len() > 20 {
                let excess = self.job_history.len() - 20;
                self.job_history.drain(0..excess);
            }
        }
    }

    fn handle_job_event(&mut self, id: u64, event: JobEventUi) {
        match event {
            JobEventUi::Progress {
                completed,
                total,
                stage,
                ..
            } => {
                if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                    job.completed = completed;
                    job.total = total;
                    job.stage = stage;
                }
                if self.export_dialog.running_job == Some(id) {
                    self.export_dialog.progress_completed = completed;
                    self.export_dialog.progress_total = total;
                }
            }
            // Bridge-internal staged-analysis handoff: consumed by the real
            // bridge's poll loop; the UI never sees it.
            JobEventUi::StagedReady { .. } => {}
            // Background box snap for a drawn keyframe: apply the tight
            // bounds as ONE undoable edit to the SAME human keyframe when
            // the pin still matches; an empty/failed snap keeps the drawn
            // box. A late snap after another edit is dropped.
            JobEventUi::SnapReady {
                job: _,
                document_id,
                base_revision,
                track,
                frame,
                tight,
                inference_ms,
                total_ms,
            } => {
                self.latency.snap.push((inference_ms, total_ms));
                let pinned = self.result_pin_matches(&document_id, base_revision);
                match (tight, pinned) {
                    (Some(rect), true) => {
                        self.commit_edit(
                            EditCommand::SetObservationRect { track, frame, rect },
                            "Box snapped",
                        );
                        self.toast(
                            format!(
                                "Box snapped to the detected object ({} ms). Undo restores your box",
                                total_ms
                            ),
                            ToastKind::Info,
                        );
                    }
                    (Some(_), false) => {
                        log::info!("late snap dropped (document moved)");
                    }
                    (None, _) => { /* failure reported by the Terminal event */ }
                }
            }
            // A tracking walk finished: commit the boxes as ONE
            // revision-checked patch when the pin matches; otherwise the
            // stale result is dropped (never resurrects a deleted track or
            // overwrites a newer edit).
            JobEventUi::WalkReady {
                job: _,
                document_id,
                base_revision,
                track,
                seed,
                boxes,
                stop_text,
                automatic,
                span,
                inference_ms,
                total_ms,
            } => {
                self.latency.walk.push((inference_ms, total_ms));
                self.updating_spans.retain(|(_, j, _)| *j != id);
                log::info!(
                    "[walk] receipt: {} box(es), stop '{}', inference {} ms, total {} ms",
                    boxes.len(),
                    stop_text.first().map(String::as_str).unwrap_or("?"),
                    inference_ms,
                    total_ms
                );
                // "Track both directions": HOLD this leg's result. Both legs
                // started from the same base revision and nothing commits in
                // between, so the pin stays valid until the combined patch.
                let held_by_both = self
                    .pending_both
                    .as_ref()
                    .map(|p| p.involves(id) && p.track == track)
                    .unwrap_or(false);
                if held_by_both {
                    if !self.result_pin_matches(&document_id, base_revision) {
                        // A newer edit invalidates BOTH legs: discard.
                        self.pending_both = None;
                        self.toast(
                            "The tracking result was not applied: the document changed while it ran",
                            ToastKind::Warn,
                        );
                        return;
                    }
                    if let Some(pending) = self.pending_both.as_mut() {
                        let leg = if pending.fwd_job == id {
                            &mut pending.fwd
                        } else {
                            &mut pending.bwd
                        };
                        *leg = Some(boxes.clone());
                    }
                    self.finish_track_both();
                    return;
                }
                if !self.result_pin_matches(&document_id, base_revision) {
                    log::warn!("[walk] dropped: pin no longer matches");
                    if !automatic {
                        self.toast(
                            "The tracking result was not applied: the document changed while it ran",
                            ToastKind::Warn,
                        );
                    }
                    return;
                }
                if boxes.is_empty() {
                    // A walk that confirmed nothing must never read as a
                    // success: "No frames changed" plus the ACTUAL stop
                    // reason. The seed frame was already a committed box,
                    // so there is no revision move to report either.
                    if !automatic {
                        let reason = stop_text
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "no eligible frames".to_string());
                        self.toast(format!("No frames changed: {reason}"), ToastKind::Info);
                    } else {
                        log::info!("span retrack wrote zero frames — {}", stop_text.join(" / "));
                    }
                    return;
                }
                let applied = self.commit_edit(
                    EditCommand::ApplyTrackingPatch { track, seed, boxes },
                    if automatic { "Span retracked" } else { "track" },
                );
                if applied.is_some() {
                    // Edit-to-updated-span latency (edit commit → patch).
                    let now = Instant::now();
                    self.latency.pending_edits.retain(|(t, at)| {
                        if *t == track {
                            self.latency
                                .edit_to_span
                                .push((now - *at).as_millis() as u64);
                            false
                        } else {
                            true
                        }
                    });
                    if automatic {
                        log::info!(
                            "span retrack applied: {}, {} ms inference",
                            stop_text.join(" / "),
                            inference_ms
                        );
                    } else {
                        for text in &stop_text {
                            self.toast(format!("Tracked: {text}"), ToastKind::Info);
                        }
                    }
                }
                let _ = span;
            }
            // Refine-to-mask probe: open the explicit preview; nothing is
            // applied until the user accepts.
            JobEventUi::MaskReady {
                job: _,
                document_id,
                base_revision,
                track,
                frame,
                candidate,
            } => {
                if !self.result_pin_matches(&document_id, base_revision) {
                    log::info!("late mask probe dropped (document moved)");
                    return;
                }
                let box_rect = self
                    .bridge
                    .observations_at(frame)
                    .ok()
                    .and_then(|rows| rows.into_iter().find(|o| o.track == track))
                    .map(|o| o.rect)
                    .unwrap_or_default();
                self.push_dialog(OwnedDialog::MaskPreview, self.ctx_focus());
                self.mask_preview = Some(MaskPreviewState {
                    track,
                    frame,
                    box_rect,
                    candidate,
                    document_id,
                    base_revision,
                    // The silhouette texture builds lazily on first paint
                    // (the job-drain path has no egui context).
                    overlay_texture: None,
                });
            }
            JobEventUi::Terminal { outcome, .. } => {
                let kind = self.jobs.iter().find(|j| j.id == id).map(|j| j.kind);
                if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                    job.finished = Some(outcome.clone());
                    job.finished_at = Some(Instant::now());
                }
                // "Track both directions" is ONE operation for its whole
                // lifecycle. Natural completion of a leg (Completed outcome;
                // its WalkReady already buffered or empty by rule) lets the
                // other side finish. But a CANCELLED or FAILED leg discards
                // the WHOLE operation — including a leg that already
                // finished: uncommitted results never land alone.
                if self
                    .pending_both
                    .as_ref()
                    .map(|p| p.involves(id))
                    .unwrap_or(false)
                {
                    match outcome {
                        JobOutcomeUi::Completed(_) => {
                            if let Some(pending) = self.pending_both.as_mut() {
                                let leg = if pending.fwd_job == id {
                                    &mut pending.fwd
                                } else {
                                    &mut pending.bwd
                                };
                                if leg.is_none() {
                                    *leg = Some(Vec::new());
                                }
                            }
                            self.finish_track_both();
                        }
                        JobOutcomeUi::Cancelled | JobOutcomeUi::Failed(_) => {
                            // Cancel the sibling leg too and drop every held
                            // result — the operator asked to stop, and a
                            // half-applied bidirectional result would be
                            // exactly the ambiguity the operation exists to
                            // avoid.
                            let other = self.pending_both.as_ref().map(|p| {
                                if p.fwd_job == id {
                                    p.bwd_job
                                } else {
                                    p.fwd_job
                                }
                            });
                            if let Some(other) = other {
                                self.bridge.cancel_job(other);
                                if let Some(rec) = self
                                    .jobs
                                    .iter_mut()
                                    .find(|j| j.id == other && j.finished.is_none())
                                {
                                    rec.finished = Some(JobOutcomeUi::Cancelled);
                                    rec.finished_at = Some(Instant::now());
                                }
                            }
                            self.pending_both = None;
                            self.toast("Tracking cancelled. Nothing was applied", ToastKind::Warn);
                        }
                    }
                }
                let was_analysis = kind == Some(JobKindUi::Analyze);
                // A snap job that failed keeps the drawn box (the drawn box
                // is the committed geometry; snap is an optimization).
                if kind == Some(JobKindUi::MaskRefine) {
                    self.updating_spans.retain(|(_, j, _)| *j != id);
                    if let JobOutcomeUi::Failed(msg) = &outcome {
                        // Snap/refine failures explain themselves: empty
                        // mask → the box is kept by rule.
                        if !msg.contains("empty mask") {
                            self.toast(
                                format!("The box was kept: snapping failed ({msg})"),
                                ToastKind::Warn,
                            );
                        } else {
                            self.toast("The mask was empty, so the box was kept", ToastKind::Info);
                        }
                    }
                }
                if kind == Some(JobKindUi::Propagation)
                    && !matches!(outcome, JobOutcomeUi::Completed(_))
                {
                    // A cancelled or failed span retrack must never silently
                    // leave stale coverage: the dependent rows stay flagged
                    // stale in the document (persisted), the timeline keeps
                    // them hatched, and a reviewed export refuses the exact
                    // range until a retrack lands or the edit is undone.
                    let range =
                        self.updating_spans.iter().find(|(_, j, _)| *j == id).map(
                            |(t, _, (lo, hi))| format!("Object #{}, frames {}–{}", t.0, lo, hi),
                        );
                    self.updating_spans.retain(|(_, j, _)| *j != id);
                    if let JobOutcomeUi::Cancelled = outcome {
                        if let Some(range) = range {
                            self.toast(
                                format!("Retrack cancelled. {range} stays flagged"),
                                ToastKind::Warn,
                            );
                        }
                    }
                }
                if self.export_dialog.running_job == Some(id) {
                    self.export_dialog.running_job = None;
                    match &outcome {
                        JobOutcomeUi::Completed(receipt) => {
                            // The Activity strip's Reveal file uses the real
                            // output path from the receipt.
                            if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                                job.output = receipt.outputs.first().map(|p| p.to_path_buf());
                            }
                            self.export_dialog.receipt = Some(receipt.clone());
                        }
                        JobOutcomeUi::Cancelled => {
                            self.export_dialog.error =
                                Some("cancelled — partial output discarded".into());
                        }
                        JobOutcomeUi::Failed(msg) => {
                            self.export_dialog.error = Some(msg.clone());
                        }
                    }
                } else if kind == Some(JobKindUi::Indexing) {
                    // The frame-index pass reports through the same jobs
                    // system; a clean completion RECEDES into the Activity
                    // strip (no toast — the plan calls this out). Failures
                    // and repairs still speak, via poll_index below.
                } else if was_analysis {
                    // The analysis FIRST SCREEN owns the outcome (distinct
                    // completed / failed / cancelled panels) — no generic
                    // terminal toast here.
                    match &outcome {
                        JobOutcomeUi::Completed(_) => {}
                        JobOutcomeUi::Cancelled => log::info!("[jobs] {id} cancelled"),
                        JobOutcomeUi::Failed(msg) => log::warn!("[jobs] {id} failed: {msg}"),
                    }
                } else if kind != Some(JobKindUi::MaskRefine) {
                    // The snap flow communicates through its own dialog; no
                    // generic terminal toast for it.
                    match &outcome {
                        JobOutcomeUi::Completed(receipt) => self.toast(
                            format!(
                                "{} finished: {} — {}",
                                receipt.kind.as_str(),
                                crate::ui::export::count(receipt.frames_written, "frame", "frames"),
                                receipt
                                    .outputs
                                    .first()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_default()
                            ),
                            ToastKind::Info,
                        ),
                        JobOutcomeUi::Cancelled => {
                            log::info!("[jobs] {id} cancelled");
                            self.toast("Job cancelled", ToastKind::Warn);
                        }
                        JobOutcomeUi::Failed(msg) => {
                            log::warn!("[jobs] {id} failed: {msg}");
                            self.toast(format!("Job failed: {msg}"), ToastKind::Error);
                        }
                    }
                }
                // ONE-PROJECT ANALYSIS: the analysis published its staged
                // generation into the SAME open document (the bridge performs
                // the atomic publish while draining this job's Terminal). The
                // document-reloaded flag drives the full cache refresh in
                // update(); a stale or failed analysis reports through the
                // outcome message above and keeps the prior generation.
                if was_analysis {
                    self.refresh();
                    // The FIRST SCREEN after Auto-annotate (the approved
                    // concept's overview): the redacted result with Export
                    // video as the primary action, "Edit annotations" one
                    // click away, the track bar and scrub slider staying
                    // put. Failure and cancellation land on their own
                    // distinct panels; the zero-detection wording comes
                    // from the enabled detection classes.
                    self.analysis_result = Some(match &outcome {
                        JobOutcomeUi::Completed(_) => crate::ui::dock::ResultOutcome::Succeeded,
                        JobOutcomeUi::Cancelled => crate::ui::dock::ResultOutcome::Cancelled,
                        JobOutcomeUi::Failed(msg) => {
                            crate::ui::dock::ResultOutcome::Failed(msg.clone())
                        }
                    });
                    if matches!(outcome, JobOutcomeUi::Completed(_)) {
                        // Show the rendered result (the operator can toggle
                        // back to the raw frame at any time).
                        self.preview_redaction = true;
                        self.requested_image = None;
                    }
                    self.result_mode = true;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Jobs started from UI
    // -----------------------------------------------------------------------

    fn start_export(&mut self, request: ExportRequest) {
        // Revalidate identity at Start: the head may have moved while the
        // dialog was open. The revision shown in the preflight IS the one
        // exported (the engine pins the saved head when the job starts);
        // a moved head is surfaced before the export is authorized.
        let current_head = self
            .project
            .as_ref()
            .map(|p| p.head_revision.0)
            .unwrap_or(0);
        if self.export_dialog.revision_moved.is_none()
            && self.export_dialog.preflight_revision != current_head
        {
            self.export_dialog.revision_moved = Some(current_head);
            self.export_dialog.preflight_revision = current_head;
            self.toast(
                format!(
                    "The document moved to revision {current_head}. Start exports that revision; press Start again"
                ),
                ToastKind::Warn,
            );
            return;
        }
        match request.mode {
            ExportMode::Reviewed => {
                // Finish valid pending work first: a retrack in flight would
                // pin the pre-recompute revision. The engine refuses stale
                // ranges outright; this names them before the job starts.
                if !self.updating_spans.is_empty() {
                    let ranges = self
                        .updating_spans
                        .iter()
                        .map(|(t, _, (lo, hi))| {
                            if lo == hi {
                                format!("Object #{}, frame {}", t.0, lo)
                            } else {
                                format!("Object #{}, frames {}–{}", t.0, lo, hi)
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    self.toast(
                        format!(
                            "Export blocked: a retrack is running on {ranges}. Wait for it or cancel it"
                        ),
                        ToastKind::Warn,
                    );
                    return;
                }
                if !self.stale.is_empty() {
                    self.toast(
                        format!(
                            "Export blocked: stale coverage on {}",
                            blurcue_engine::pipeline::render::format_stale_ranges(&self.stale)
                        ),
                        ToastKind::Warn,
                    );
                    return;
                }
                let opts = ReviewedExportUi {
                    project_path: self
                        .project
                        .as_ref()
                        .map(|p| p.path.clone())
                        .unwrap_or_else(|| std::path::PathBuf::from(&request.output_video)),
                    output_video: request.output_video.clone(),
                    settings: request.settings.clone(),
                };
                match self.bridge.start_reviewed_export(opts) {
                    Ok(id) => self.register_job(id, JobKindUi::Render, request),
                    Err(e) => {
                        self.toast(format!("The export could not start: {e}"), ToastKind::Error)
                    }
                }
            }
            ExportMode::Direct => {
                let opts = DirectExportUi {
                    source_video: self
                        .source_info()
                        .map(|s| s.path.clone())
                        .unwrap_or_default(),
                    output_video: request.output_video.clone(),
                    also_save_project: request.also_save_project,
                    project_output: request.project_output.clone(),
                    settings: request.settings.clone(),
                    device: request.device,
                };
                match self.bridge.start_direct_export(opts) {
                    Ok(id) => self.register_job(id, JobKindUi::DirectExport, request),
                    Err(e) => {
                        self.toast(format!("The export could not start: {e}"), ToastKind::Error)
                    }
                }
            }
        }
        // Freeze the dialog state for the running job. The receipt label
        // binds the finished export to the exact project + revision it
        // consumed (a receipt outlives its dialog and still says what it
        // exported).
        self.export_dialog.running_job = self.jobs.last().map(|j| j.id);
        self.export_dialog.receipt = None;
        self.export_dialog.error = None;
        self.export_dialog.progress_completed = 0;
        self.export_dialog.progress_total = Some(self.frame_count());
        self.export_dialog.receipt_label = Some(format!(
            "{} at saved rev {}",
            self.project_label().unwrap_or_else(|| "project".into()),
            current_head
        ));
    }

    fn register_job(&mut self, id: u64, kind: JobKindUi, request: ExportRequest) {
        self.known_jobs.insert(id);
        self.jobs.push(JobRecord {
            id,
            kind,
            label: request.output_video.display().to_string(),
            completed: 0,
            total: Some(self.frame_count()),
            stage: None,
            started: Instant::now(),
            finished: None,
            finished_at: None,
            project: None,
            output: None,
        });
        let job_project = self.project_label();
        if let Some(j) = self.jobs.last_mut() {
            j.project = job_project;
        }
    }

    /// One-click batch refinement of every unmasked box observation into an
    /// accepted mask (pack-gated on segmentation; progress in the job strip).
    fn start_mask_batch(&mut self) {
        let caps = self.bridge.capabilities();
        if !caps.segmentation.available {
            let missing = Self::missing_packs_for_session(
                &caps,
                false,
                false,
                true,
                self.delivery.tracking_base_declined,
            );
            if !missing.is_empty() {
                self.defer_for_packs(
                    "Refine all boxes to masks",
                    missing,
                    crate::ui::model_delivery::PendingIntent::MaskBatch,
                );
                return;
            }
        }
        match self.bridge.start_mask_batch() {
            Ok(id) => {
                self.known_jobs.insert(id);
                self.jobs.push(JobRecord {
                    id,
                    kind: JobKindUi::MaskBatch,
                    label: "Refine all boxes to masks".into(),
                    completed: 0,
                    total: None,
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
                self.toast("Batch mask refinement started", ToastKind::Info);
            }
            Err(e) => self.toast(
                format!("Batch mask refinement failed: {e}"),
                ToastKind::Error,
            ),
        }
    }

    fn start_analysis(&mut self) {
        // Derive the requirement from the job configuration: automatic
        // annotation needs the detector AND the tracking pack.
        let caps = self.bridge.capabilities();
        let det_variant = self.bridge.settings().detector.variant;
        let missing = Self::missing_packs_for_session_with_detector(
            &caps,
            true,
            true,
            false,
            self.delivery.tracking_base_declined,
            det_variant,
        );
        if !missing.is_empty() {
            self.defer_for_packs(
                "Auto-annotate",
                missing,
                crate::ui::model_delivery::PendingIntent::Analysis,
            );
            return;
        }
        match self.bridge.start_analysis() {
            Ok(id) => {
                // A new run retires the previous result panel (its outcome
                // is superseded the moment this job publishes).
                self.analysis_result = None;
                self.known_jobs.insert(id);
                self.jobs.push(JobRecord {
                    id,
                    kind: JobKindUi::Analyze,
                    label: "Auto-annotate".into(),
                    completed: 0,
                    total: Some(self.frame_count()),
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
                self.toast("Auto-annotate started", ToastKind::Info);
            }
            Err(e) => self.toast(format!("Auto-annotate failed: {e}"), ToastKind::Error),
        }
    }

    // -----------------------------------------------------------------------
    // Document open/create/save-as
    // -----------------------------------------------------------------------

    fn open_project_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("BlurCue project", crate::ui::PROJECT_EXTENSIONS)
            .add_filter("All files", &["*"])
            .pick_file()
        {
            self.open_project_at(&path);
        }
    }

    /// Open the project at `path` (menu flow and the startup CLI argument).
    fn open_project_at(&mut self, path: &std::path::Path) {
        match self.bridge.open_project(path) {
            Ok(info) => {
                self.reset_view_state();
                self.project = Some(info);
                self.refresh();
                self.toast(format!("Opened {}", path.display()), ToastKind::Info);
                self.check_source_fingerprint();
            }
            Err(e) => self.toast(format!("Could not open: {e}"), ToastKind::Error),
        }
    }

    /// Fingerprint-checked relink: after a successful open, probe the stored
    /// source. A mismatch or unreadable file opens the relink dialog — the
    /// recorded path is never silently replaced.
    fn check_source_fingerprint(&mut self) {
        let Some(info) = self.project.as_ref() else {
            return;
        };
        let stored = crate::ui::relink::StoredSource {
            path: info.source.path.clone(),
            fingerprint: info.source.fingerprint.clone(),
        };
        match self.bridge.probe_fingerprint(&stored.path) {
            Ok(fp) if fp == stored.fingerprint => {} // fine
            Ok(fp) => {
                let mut d = crate::ui::relink::RelinkDialog::missing(stored.clone());
                d.set_candidate_result(
                    crate::ui::relink::Candidate {
                        path: stored.path.clone(),
                        fingerprint: Some(fp),
                    },
                    None,
                );
                self.push_dialog(OwnedDialog::Relink, self.ctx_focus());
                self.relink = Some(d);
            }
            Err(e) => {
                let mut d = crate::ui::relink::RelinkDialog::missing(stored.clone());
                d.set_candidate_result(
                    crate::ui::relink::Candidate {
                        path: stored.path.clone(),
                        fingerprint: None,
                    },
                    Some(e.to_string()),
                );
                self.push_dialog(OwnedDialog::Relink, self.ctx_focus());
                self.relink = Some(d);
            }
        }
    }

    /// Relink decision handling (H-RELINK). A verified relink restores the
    /// source; an unverified relink requires the dialog's explicit mismatch
    /// confirmation and updates the recorded fingerprint.
    fn handle_relink(&mut self, ctx: &egui::Context) {
        let Some(dialog) = self.relink.as_mut() else {
            return;
        };
        let Some(action) = crate::ui::relink::show_relink_dialog(ctx, dialog) else {
            return;
        };
        match action {
            crate::ui::relink::RelinkAction::ProbeCandidate(path) => {
                let fp = self.bridge.probe_fingerprint(&path);
                if let Some(d) = self.relink.as_mut() {
                    d.set_candidate_result(
                        crate::ui::relink::Candidate {
                            fingerprint: fp.as_ref().ok().cloned(),
                            path,
                        },
                        fp.err().map(|e| e.to_string()),
                    );
                }
            }
            crate::ui::relink::RelinkAction::RelinkVerified(path) => {
                // The fingerprint already verified against the record; the
                // engine re-verifies with the stored value.
                let stored = self.relink.as_ref().map(|d| d.stored.fingerprint.clone());
                match self.bridge.relink_source(&path, stored.as_deref(), false) {
                    Ok(_) => {
                        self.relink = None;
                        self.refresh();
                        self.toast("Source relinked. The file is the same", ToastKind::Info);
                    }
                    Err(e) => self.toast(format!("Relink failed: {e}"), ToastKind::Error),
                }
            }
            crate::ui::relink::RelinkAction::RelinkUnverified(path) => {
                let cand = self.relink.as_ref().and_then(|d| d.candidate.clone());
                let Some(cand) = cand else {
                    return;
                };
                match self
                    .bridge
                    .relink_source(&path, cand.fingerprint.as_deref(), true)
                {
                    Ok(_) => {
                        self.relink = None;
                        self.refresh();
                        self.toast(
                            "Source relinked to a different file. The recorded fingerprint was updated",
                            ToastKind::Warn,
                        );
                    }
                    Err(e) => self.toast(format!("Relink failed: {e}"), ToastKind::Error),
                }
            }
            crate::ui::relink::RelinkAction::Cancel => {
                self.relink = None;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Model delivery: combined requests, progress, deferred actions
    // -----------------------------------------------------------------------

    /// The catalog packs this action requires that are currently absent.
    /// Requirements derive from the actual job configuration, not a fixed
    /// list.
    fn missing_packs_for(
        caps: &crate::bridge::CapabilitiesUi,
        need_detection: bool,
        need_tracking: bool,
        need_segmentation: bool,
    ) -> Vec<crate::ui::model_delivery::RequestedPack> {
        Self::missing_packs_for_session_with_detector(
            caps,
            need_detection,
            need_tracking,
            need_segmentation,
            false,
            crate::bridge::DetectorVariantUi::Auto,
        )
    }

    /// `tracking_base_declined` suppresses the one-time UETrack-B request
    /// after the user chose to keep working with the installed fallback.
    fn missing_packs_for_session(
        caps: &crate::bridge::CapabilitiesUi,
        need_detection: bool,
        need_tracking: bool,
        need_segmentation: bool,
        tracking_base_declined: bool,
    ) -> Vec<crate::ui::model_delivery::RequestedPack> {
        Self::missing_packs_for_session_with_detector(
            caps,
            need_detection,
            need_tracking,
            need_segmentation,
            tracking_base_declined,
            crate::bridge::DetectorVariantUi::Auto,
        )
    }

    fn missing_packs_for_session_with_detector(
        caps: &crate::bridge::CapabilitiesUi,
        need_detection: bool,
        need_tracking: bool,
        need_segmentation: bool,
        tracking_base_declined: bool,
        detector_variant: crate::bridge::DetectorVariantUi,
    ) -> Vec<crate::ui::model_delivery::RequestedPack> {
        let mut missing = Vec::new();
        let det_pack_id = detector_variant.catalog_pack_id();
        let detector_current = caps.detector_available
            && match detector_variant {
                crate::bridge::DetectorVariantUi::Auto => {
                    crate::ui::model_delivery::detector_matches_any_catalog(&caps.model_sha256)
                }
                _ => crate::ui::model_delivery::detector_matches_catalog_pack(
                    det_pack_id,
                    &caps.model_sha256,
                ),
            };
        if need_detection && !detector_current {
            if let Some(m) = crate::ui::model_delivery::catalog_pack_meta(det_pack_id) {
                missing.push(m);
            }
        }
        if need_tracking {
            // UETrack-B is the preferred variant: missing entirely → one
            // explicit request; only Small installed → one explicit request
            // with the installed fallback surfaced (never a silent default).
            let tracking_small_only = caps.tracking.available
                && caps
                    .tracking
                    .pack_revision
                    .as_deref()
                    .is_some_and(|r| r.starts_with("uetrack-s-"));
            if !caps.tracking.available {
                if let Some(m) = crate::ui::model_delivery::catalog_pack_meta("tracking-base") {
                    missing.push(m);
                }
            } else if tracking_small_only && !tracking_base_declined {
                if let Some(m) = crate::ui::model_delivery::catalog_pack_meta("tracking-base") {
                    missing.push(m.with_fallback(
                        "UETrack-S is installed - the action runs with it until \
                         UETrack-B is downloaded.",
                    ));
                }
            }
        }
        if need_segmentation && !caps.segmentation.available {
            if let Some(m) = crate::ui::model_delivery::catalog_pack_meta("segmentation") {
                missing.push(m);
            }
        }
        missing
    }

    /// Open the combined request for `missing`, deferring `intent` until the
    /// packs arrive. The context names the action in the dialog.
    fn defer_for_packs(
        &mut self,
        context: &str,
        missing: Vec<crate::ui::model_delivery::RequestedPack>,
        intent: crate::ui::model_delivery::PendingIntent,
    ) {
        self.toast(
            format!(
                "{context} needs a model pack. Download or import it to continue ({})",
                intent.describe()
            ),
            ToastKind::Warn,
        );
        self.delivery.pending = Some(intent);
        self.delivery.request = Some(crate::ui::model_delivery::MissingPackRequest {
            context: context.to_owned(),
            packs: missing,
        });
    }

    /// Drain delivery events, refresh capabilities on completion, and resume
    /// the deferred action when its context still matches.
    fn handle_delivery(&mut self, ctx: &egui::Context) {
        let mut installed: Vec<(String, String)> = Vec::new();
        let mut failed: Vec<(String, String, String)> = Vec::new();
        for event in self.bridge.poll_delivery_events() {
            match event {
                crate::bridge::DeliveryEventUi::Started { pack_id } => {
                    log::info!("delivery started: {pack_id}");
                }
                crate::bridge::DeliveryEventUi::Verifying { .. } => {}
                crate::bridge::DeliveryEventUi::Installed {
                    pack_id, revision, ..
                } => installed.push((pack_id, revision)),
                crate::bridge::DeliveryEventUi::Failed {
                    pack_id,
                    stage,
                    message,
                } => failed.push((pack_id, stage, message)),
                crate::bridge::DeliveryEventUi::Cancelled { pack_id } => {
                    self.toast(
                        format!(
                            "{} download cancelled",
                            crate::ui::models::pack_title(&pack_id)
                        ),
                        ToastKind::Warn,
                    );
                }
            }
        }

        for (pack_id, revision) in installed {
            // Capabilities recompute against the freshly activated pack —
            // no restart. Warm sessions were reset by the bridge activation.
            self.refresh();
            let short = &revision[..12.min(revision.len())];
            self.toast(
                format!(
                    "{} installed (revision {short})",
                    crate::ui::models::pack_title(&pack_id)
                ),
                ToastKind::Info,
            );
            // Resume the pending action only when its context still matches
            // AND every pack the action needs has installed (the three
            // Installed events arrive in sequence — resuming on the first
            // would re-defer and lose the intent).
            if let Some(intent) = self.delivery.pending.clone() {
                let caps = self.bridge.capabilities();
                let (need_det, need_trk, need_seg) = match &intent {
                    crate::ui::model_delivery::PendingIntent::Analysis => (true, true, false),
                    crate::ui::model_delivery::PendingIntent::TrackWalk { .. }
                    | crate::ui::model_delivery::PendingIntent::TrackBoth { .. } => {
                        (false, true, false)
                    }
                    crate::ui::model_delivery::PendingIntent::BoxSnap { .. }
                    | crate::ui::model_delivery::PendingIntent::MaskRefine { .. }
                    | crate::ui::model_delivery::PendingIntent::MaskBatch => (false, false, true),
                };
                let satisfied = (!need_det || caps.detector_available)
                    && (!need_trk || caps.tracking.available)
                    && (!need_seg || caps.segmentation.available);
                if !satisfied {
                    continue; // keep the intent pending for the next event
                }
                self.delivery.pending = None;
                if self.pending_intent_still_valid(&intent) {
                    log::info!("delivery: resuming deferred action: {}", intent.describe());
                    self.resume_pending_intent(intent);
                } else {
                    self.delivery.pending = None;
                    self.toast(
                        "The video or the selected box changed during the download. \
                         Run the action again"
                            .to_owned(),
                        ToastKind::Warn,
                    );
                }
            }
            // All requested packs done → close the request window.
            if let Some(req) = &self.delivery.request {
                if req
                    .outstanding_ids(&self.bridge.delivery_statuses())
                    .is_empty()
                {
                    self.delivery.request = None;
                }
            }
        }
        for (pack_id, stage, message) in failed {
            self.toast(
                format!(
                    "{} download failed ({stage}): {message}",
                    crate::ui::models::pack_title(&pack_id)
                ),
                ToastKind::Error,
            );
        }

        // The request dialog + its actions.
        if let Some(mut request) = self.delivery.request.take() {
            let statuses = self.bridge.delivery_statuses();
            match crate::ui::model_delivery::show_missing_pack_dialog(ctx, &mut request, &statuses)
            {
                Some(crate::ui::model_delivery::RequestAction::Download(ids)) => {
                    let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
                    match self.bridge.request_pack_download(&id_refs) {
                        Ok(()) => self.toast(
                            format!(
                                "Downloading {}…",
                                crate::ui::export::count(ids.len(), "model pack", "model packs")
                            ),
                            ToastKind::Info,
                        ),
                        Err(e) => self.toast(
                            format!("The download could not start: {e}"),
                            ToastKind::Error,
                        ),
                    }
                    // Keep the window open to show progress.
                    self.delivery.request = Some(request);
                }
                Some(crate::ui::model_delivery::RequestAction::Import(pack_id)) => {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title(format!(
                            "Choose the verified {} pack folder",
                            crate::ui::models::pack_title(&pack_id)
                        ))
                        .pick_folder()
                    {
                        match self.bridge.import_pack_dir(&dir, &pack_id) {
                            Ok(_) => self.toast(
                                format!(
                                    "{} verified and installed",
                                    crate::ui::models::pack_title(&pack_id)
                                ),
                                ToastKind::Info,
                            ),
                            Err(e) => self.toast(
                                format!(
                                    "{} could not be imported: {e}",
                                    crate::ui::models::pack_title(&pack_id)
                                ),
                                ToastKind::Error,
                            ),
                        }
                    }
                    self.delivery.request = Some(request);
                }
                Some(crate::ui::model_delivery::RequestAction::Cancel) => {
                    for s in statuses {
                        self.bridge.cancel_pack_download(&s.pack_id);
                    }
                    self.delivery.pending = None;
                    self.delivery.request = None;
                    self.toast(
                        "Download cancelled. Run the action again when you are ready",
                        ToastKind::Warn,
                    );
                }
                Some(crate::ui::model_delivery::RequestAction::KeepWaiting) => {
                    // Close; the pending intent stays and Model Settings
                    // still offers Download/Retry. A pure UETrack-B request
                    // (fallback note present) declined here is not repeated
                    // this session.
                    if request
                        .packs
                        .iter()
                        .all(|p| p.id == "tracking-base" && p.fallback_note.is_some())
                    {
                        self.delivery.tracking_base_declined = true;
                    }
                    self.delivery.request = None;
                }
                Some(crate::ui::model_delivery::RequestAction::ProceedWithFallback) => {
                    // Run the action now with the installed fallback pack
                    // (e.g. UETrack-S while UETrack-B is not downloaded).
                    self.delivery.request = None;
                    if let Some(intent) = self.delivery.pending.take() {
                        if self.pending_intent_still_valid(&intent) {
                            log::info!(
                                "delivery: proceeding with installed fallback: {}",
                                intent.describe()
                            );
                            self.resume_pending_intent(intent);
                        } else {
                            self.toast(
                                "The video or the selected box changed. Run the action again"
                                    .to_owned(),
                                ToastKind::Warn,
                            );
                        }
                    }
                }
                None => self.delivery.request = Some(request),
            }
        }

        // Keep the UI ticking while anything downloads (progress repaints).
        if self
            .bridge
            .delivery_statuses()
            .iter()
            .any(|s| s.in_flight())
        {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    /// True when the deferred action's video, seed and revision still match
    /// (same project open; for seeded actions the track still has its box at
    /// the seed frame).
    fn pending_intent_still_valid(
        &self,
        intent: &crate::ui::model_delivery::PendingIntent,
    ) -> bool {
        // The project must still be open (any document change re-binds
        // revisions; a different video invalidates every seed).
        if self.project.is_none() {
            return false;
        }
        match intent {
            crate::ui::model_delivery::PendingIntent::Analysis => true,
            crate::ui::model_delivery::PendingIntent::TrackWalk { track, seed, .. }
            | crate::ui::model_delivery::PendingIntent::TrackBoth { track, seed, .. } => self
                .bridge
                .observations_at(crate::bridge::frame_key_at(seed.0))
                .ok()
                .is_some_and(|rows| rows.iter().any(|o| o.track == *track)),
            crate::ui::model_delivery::PendingIntent::BoxSnap { .. } => true,
            crate::ui::model_delivery::PendingIntent::MaskRefine { .. } => true,
            crate::ui::model_delivery::PendingIntent::MaskBatch => true,
        }
    }

    /// Re-run the deferred action with its stored arguments (the seed
    /// confirm edit, if any, was already committed before the deferral).
    fn resume_pending_intent(&mut self, intent: crate::ui::model_delivery::PendingIntent) {
        match intent {
            crate::ui::model_delivery::PendingIntent::Analysis => self.start_analysis(),
            crate::ui::model_delivery::PendingIntent::TrackWalk {
                track,
                seed,
                rect,
                request,
            } => {
                self.dispatch_track_walk(track, seed, rect, request);
            }
            crate::ui::model_delivery::PendingIntent::TrackBoth {
                track,
                seed,
                rect,
                until_loss,
                span,
            } => {
                // Resume the ORIGINAL bidirectional request (the seed box
                // must still exist — pending_intent_still_valid checked it).
                self.selected = Some(track);
                self.start_track_both_at(track, seed, rect, until_loss, span);
            }
            crate::ui::model_delivery::PendingIntent::BoxSnap { track, frame, rect } => {
                self.start_box_snap(track, frame, rect);
            }
            crate::ui::model_delivery::PendingIntent::MaskRefine { track } => {
                self.start_mask_refine(track);
            }
            crate::ui::model_delivery::PendingIntent::MaskBatch => self.start_mask_batch(),
        }
    }

    /// Issue the track-walk job and register its UI job record (shared by
    /// the interactive action and the deferred resume).
    fn dispatch_track_walk(
        &mut self,
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
        request: crate::bridge::WalkRequestUi,
    ) {
        match self
            .bridge
            .start_track_walk(track, seed, rect, request, false)
        {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::Propagation,
                    label: format!("Track from frame {}", seed.0),
                    completed: 0,
                    total: None,
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
            }
            Err(e) => self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn),
        }
    }

    fn open_video_dialog(&mut self) {
        // One picker, both kinds (the toolbar's Open…): a .blurcue file
        // opens as a project with its edits; a video creates the project
        // beside it. The classification is the same as drag-and-drop.
        let Some(picked) = rfd::FileDialog::new()
            .add_filter(
                "Videos and BlurCue projects",
                crate::ui::OPEN_MEDIA_AND_PROJECT_EXTENSIONS,
            )
            .add_filter("All files", &["*"])
            .pick_file()
        else {
            return;
        };
        let is_project = picked
            .extension()
            .map(|e| e.to_string_lossy().eq_ignore_ascii_case("blurcue"))
            .unwrap_or(false);
        if is_project {
            self.open_project_at(&picked);
            return;
        }
        let video = picked;
        let default_name = video
            .file_stem()
            .map(|s| format!("{}.blurcue", s.to_string_lossy()))
            .unwrap_or_else(|| "project.blurcue".into());
        let Some(project_path) = rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("BlurCue project", &["blurcue"])
            .save_file()
        else {
            return;
        };
        match self.bridge.create_project_for_video(&video, &project_path) {
            Ok(info) => {
                self.reset_view_state();
                self.project = Some(info);
                self.refresh();
                self.toast(
                    format!(
                        "Project created for {}. Draw boxes or run Auto-annotate",
                        video.display()
                    ),
                    ToastKind::Info,
                );
            }
            Err(e) => self.toast(
                format!("Could not create the project: {e}"),
                ToastKind::Error,
            ),
        }
    }

    fn save_as_dialog(&mut self) {
        let Some(dest) = rfd::FileDialog::new()
            .set_file_name("copy.blurcue")
            .add_filter("BlurCue project", &["blurcue"])
            .save_file()
        else {
            return;
        };
        match self.bridge.save_as(&dest) {
            Ok(info) => {
                self.project = Some(info);
                self.toast(format!("Copy saved to {}", dest.display()), ToastKind::Info);
            }
            Err(e) => self.toast(format!("Save as failed: {e}"), ToastKind::Error),
        }
    }

    fn reset_view_state(&mut self) {
        self.selected = None;
        self.hidden.clear();
        self.playhead = 0;
        self.playing = false;
        self.play_anchor = None;
        self.texture = None;
        self.requested_image = None;
        self.displayed_frame = None;
        self.pending_canvas_edit = None;
        self.canvas.reset_view();
        self.timeline.view = None;
        self.cached_revision = None;
        // Per-document overlays and flows do not survive a document switch.
        self.propagate.open = false;
        self.propagate_anchor = None;
        self.pending_both = None;
        self.dock = DockState {
            until_loss: true,
            ..DockState::default()
        };
        self.relink = None;
        // The post-analysis first screen belongs to the previous document.
        self.result_mode = false;
        self.analysis_result = None;
        // Editor defaults from Settings (overlays-on-open, draw-snap): the
        // saved values seed each new session; the rail toggles remain the
        // live overrides for the rest of it.
        let saved = self.bridge.settings();
        self.show_overlays = saved.editor.show_review_overlays;
        self.auto_snap = saved.editor.snap_new_boxes;
        // Keyframe-editor state is per-document: previews, updating ranges,
        // supersede markers and latency samples reset; in-flight jobs are
        // cancelled (their results are document-pinned and would be dropped
        // anyway — cancelling frees the workers promptly).
        self.mask_preview = None;
        self.updating_spans.clear();
        self.latency.clear();
        self.explained_missing_tracker = false;
        // Project identity is authoritative: the save line, the export
        // draft and its receipt belonged to the PREVIOUS document and must
        // never bleed into this one.
        self.autosave = None;
        self.export_dialog = ExportDialogState::default();
        // Jobs are scoped to the project that started them. Document-pinned
        // jobs (they publish into the OPEN session) are cancelled; pure
        // file-output jobs (reviewed render, direct export) keep running and
        // stay in the labeled activity history under their own project.
        let job_ids: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| j.finished.is_none() && j.kind.is_document_pinned())
            .map(|j| j.id)
            .collect();
        for id in job_ids {
            self.bridge.cancel_job(id);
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

    fn refresh_observations_cache(&mut self) {
        let rev = self.cached_revision;
        let doc_id = self.project.as_ref().map(|p| p.document_id.as_str());
        let hit = self.cached_playhead_obs.as_ref().is_some_and(|c| {
            c.playhead == self.playhead && c.revision == rev && c.document_id.as_deref() == doc_id
        });
        if !hit {
            let obs = self
                .bridge
                .observations_at(bridge::frame_key_at(self.playhead))
                .unwrap_or_default();
            self.cached_playhead_obs = Some(PlayheadObsCache {
                playhead: self.playhead,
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
    /// fetch the committed mask by its observation id and state the quality
    /// explicitly (observation score = verified; absent = unknown).
    fn mask_inspector_payload(&mut self) -> Option<crate::ui::mask_inspector::MaskInspect> {
        let track = self.selected?;
        let (id, score) = {
            let o = self.observations_here().iter().find(|o| o.track == track)?;
            (o.mask?, o.score)
        };
        let mask = self.bridge.mask(id).ok().flatten()?;
        Some(crate::ui::mask_inspector::MaskInspect {
            mask,
            quality: match score {
                Some(s) => crate::ui::mask_inspector::MaskQuality::Verified(s),
                None => crate::ui::mask_inspector::MaskQuality::Unknown,
            },
        })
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

    /// Manual anchor frames of a track (interpolation endpoints, propagate
    /// dialog extent, written-count honoring).
    fn manual_anchor_frames(&self, track: TrackId) -> Vec<u32> {
        self.bridge
            .observations_for_track(track)
            .unwrap_or_default()
            .into_iter()
            .filter(|o| o.origin.is_manual())
            .map(|o| o.frame.index.0)
            .collect()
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

    // -----------------------------------------------------------------------
    // Keyframe editor flows: background box snap, refine-to-mask, tracking
    // -----------------------------------------------------------------------

    /// After a committed canvas edit: start the automatic background BOX snap
    /// Start the background box snap (one at a time; opt-out respected).
    fn start_box_snap(
        &mut self,
        track: TrackId,
        frame: blurcue_domain::FrameKey,
        rect: NormalizedRect,
    ) {
        let caps = self.bridge.capabilities();
        if !caps.segmentation.available {
            // Manual drawing is independent of snapping: nothing here blocks
            // the edit. The pack request opens once per session.
            let missing = Self::missing_packs_for(&caps, false, false, true);
            if !missing.is_empty() && !self.delivery.snap_prompted {
                self.delivery.snap_prompted = true;
                self.defer_for_packs(
                    "Box snapping",
                    missing,
                    crate::ui::model_delivery::PendingIntent::BoxSnap { track, frame, rect },
                );
            }
            return;
        }
        match self.bridge.start_box_snap(track, frame, rect) {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::MaskRefine,
                    label: "Snap box".into(),
                    completed: 0,
                    total: Some(1),
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
            }
            Err(e) => {
                log::info!("box snap unavailable: {e}");
            }
        }
    }

    /// Explicit refine-to-mask probe on the selected box (preview/accept).
    fn start_mask_refine(&mut self, track: TrackId) {
        let Some(frame) = self.displayed_frame else {
            self.toast("Wait for the frame to display", ToastKind::Warn);
            return;
        };
        let Some(obs) = self
            .bridge
            .observations_at(frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == track))
        else {
            self.toast("There is no box on this frame to refine", ToastKind::Warn);
            return;
        };
        // Mask refinement needs the segmentation pack.
        let caps = self.bridge.capabilities();
        if !caps.segmentation.available {
            let missing = Self::missing_packs_for(&caps, false, false, true);
            if !missing.is_empty() {
                self.defer_for_packs(
                    "Mask refinement",
                    missing,
                    crate::ui::model_delivery::PendingIntent::MaskRefine { track },
                );
                return;
            }
        }
        match self.bridge.start_mask_refine(track, frame, obs.rect) {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::MaskRefine,
                    label: "Refine to mask".into(),
                    completed: 0,
                    total: Some(1),
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
                self.toast("Refining to a mask…", ToastKind::Info);
            }
            Err(e) => {
                self.toast(
                    format!("Mask refinement is unavailable: {e}"),
                    ToastKind::Warn,
                );
            }
        }
    }

    /// Track forwards/backwards from the displayed frame's box. A derived
    /// box is confirmed as the seed first (explicit track-start); the walk
    /// keeps the stable track ID and lands as one undoable patch. With
    /// `until_loss` the walk requests the remaining media (capped by the
    /// single-walk extent) and stops at object loss: end of video, the box
    /// leaving the view, a plausibility rejection, or a merge into another
    /// track — the precise stop frame and reason surface on completion.
    fn start_track_action(&mut self, forward: bool, until_loss: bool, span: u32) {
        let Some(track) = self.selected else {
            self.toast("Select an object to track from", ToastKind::Warn);
            return;
        };
        let Some(frame) = self.displayed_frame else {
            self.toast("Wait for the frame to display", ToastKind::Warn);
            return;
        };
        let Some(obs) = self
            .bridge
            .observations_at(frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == track))
        else {
            self.toast(
                "There is no box on this frame. Draw one, or move to a frame that has one",
                ToastKind::Warn,
            );
            return;
        };
        // Explicit track-start on a derived box confirms it as the seed (a
        // human decision, undoable). Manual boxes are already protected.
        if !obs.origin.is_manual()
            && self
                .commit_edit(
                    EditCommand::ConfirmTrackSeed { track, frame },
                    "Box confirmed",
                )
                .is_none()
        {
            return;
        }
        let max_frames = if until_loss {
            let remaining = if forward {
                self.frame_count()
                    .saturating_sub(u64::from(frame.index.0) + 1)
            } else {
                u64::from(frame.index.0)
            };
            // One walk covers at most the single-walk extent; pressing the
            // action again continues from the new displayed box.
            u32::try_from(remaining.max(1)).unwrap_or(u32::MAX)
        } else {
            span.max(1)
        };
        let request = if forward {
            crate::bridge::WalkRequestUi::Forward {
                max_frames,
                until_loss,
            }
        } else {
            crate::bridge::WalkRequestUi::Backward {
                max_frames,
                until_loss,
            }
        };
        // Forward/backward tracking needs the tracking pack; absent packs
        // open the combined request and defer the action.
        let caps = self.bridge.capabilities();
        if !caps.tracking.available {
            let missing = Self::missing_packs_for_session(
                &caps,
                false,
                true,
                false,
                self.delivery.tracking_base_declined,
            );
            if !missing.is_empty() {
                self.defer_for_packs(
                    "Tracking",
                    missing,
                    crate::ui::model_delivery::PendingIntent::TrackWalk {
                        track,
                        seed: frame.index,
                        rect: obs.rect,
                        request,
                    },
                );
                return;
            }
        }
        match self
            .bridge
            .start_track_walk(track, frame.index, obs.rect, request, false)
        {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::Propagation,
                    label: format!(
                        "Track {} from frame {} ({})",
                        if forward { "forward" } else { "backward" },
                        frame.index.0,
                        if until_loss {
                            "until lost".to_owned()
                        } else {
                            crate::ui::export::count(max_frames, "frame", "frames")
                        }
                    ),
                    completed: 0,
                    total: if until_loss {
                        None
                    } else {
                        Some(u64::from(max_frames))
                    },
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
            }
            Err(e) => {
                self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn);
            }
        }
    }

    /// "Track both directions" (the approved interaction): ONE seed
    /// confirmation, both walks started from the SAME box and frame, results
    /// held until both settle and applied as ONE undoable patch. Each side
    /// stops at its own anchor, loss or video boundary; a cancelled leg
    /// contributes nothing while the other side still lands.
    fn start_track_both(&mut self, until_loss: bool, span: u32) {
        if self.pending_both.is_some() {
            self.toast(
                "A two-direction tracking run is already in progress. Wait for it or cancel it",
                ToastKind::Warn,
            );
            return;
        }
        let Some(track) = self.selected else {
            self.toast("Select an object to track from", ToastKind::Warn);
            return;
        };
        let Some(frame) = self.displayed_frame else {
            self.toast("Wait for the frame to display", ToastKind::Warn);
            return;
        };
        let Some(obs) = self
            .bridge
            .observations_at(frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == track))
        else {
            self.toast(
                "There is no box on this frame. Draw one, or move to a frame that has one",
                ToastKind::Warn,
            );
            return;
        };
        // ONE seed confirmation for both directions (manual boxes are
        // already protected).
        if !obs.origin.is_manual()
            && self
                .commit_edit(
                    EditCommand::ConfirmTrackSeed { track, frame },
                    "Box confirmed",
                )
                .is_none()
        {
            return;
        }
        self.start_track_both_at(track, frame.index, obs.rect, until_loss, span);
    }

    /// The seeded bidirectional core (interactive entry AND the deferred
    /// resume share it): both walks start from the SAME box and frame.
    fn start_track_both_at(
        &mut self,
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
        until_loss: bool,
        span: u32,
    ) {
        if self.pending_both.is_some() {
            self.toast(
                "A two-direction tracking run is already in progress. Wait for it or cancel it",
                ToastKind::Warn,
            );
            return;
        }
        // Both directions need the tracking pack; absent packs open the
        // combined request and defer the action.
        let caps = self.bridge.capabilities();
        if !caps.tracking.available {
            let missing = Self::missing_packs_for_session(
                &caps,
                false,
                true,
                false,
                self.delivery.tracking_base_declined,
            );
            if !missing.is_empty() {
                // ONE deferred operation: the whole bidirectional request
                // resumes from the same box and frame after installation.
                self.defer_for_packs(
                    "Tracking (both directions)",
                    missing,
                    crate::ui::model_delivery::PendingIntent::TrackBoth {
                        track,
                        seed,
                        rect,
                        until_loss,
                        span,
                    },
                );
                return;
            }
        }
        let (max_fwd, max_bwd) = if until_loss {
            (
                u32::try_from(self.frame_count().saturating_sub(u64::from(seed.0) + 1))
                    .unwrap_or(u32::MAX)
                    .max(1),
                u32::try_from(u64::from(seed.0)).unwrap_or(u32::MAX).max(1),
            )
        } else {
            (span.max(1), span.max(1))
        };
        let mut start_leg = |forward: bool, max_frames: u32| {
            let request = if forward {
                crate::bridge::WalkRequestUi::Forward {
                    max_frames,
                    until_loss,
                }
            } else {
                crate::bridge::WalkRequestUi::Backward {
                    max_frames,
                    until_loss,
                }
            };
            self.bridge
                .start_track_walk(track, seed, rect, request, false)
        };
        // Start both legs; a failure to start one cancels the other so no
        // half-run ever commits alone.
        let fwd_result = start_leg(true, max_fwd);
        let bwd_result = start_leg(false, max_bwd);
        match (fwd_result, bwd_result) {
            (Ok(fwd_job), Ok(bwd_job)) => {
                self.known_jobs.insert(fwd_job);
                self.known_jobs.insert(bwd_job);
                for (job, label, total) in [
                    (
                        fwd_job,
                        "track both directions · forward".to_string(),
                        Some(u64::from(max_fwd)),
                    ),
                    (
                        bwd_job,
                        "track both directions · backward".to_string(),
                        Some(u64::from(max_bwd)),
                    ),
                ] {
                    self.jobs.push(JobRecord {
                        id: job,
                        kind: JobKindUi::Propagation,
                        label,
                        completed: 0,
                        total,
                        stage: None,
                        started: Instant::now(),
                        finished: None,
                        finished_at: None,
                        project: None,
                        output: None,
                    });
                    let job_project = self.project_label();
                    if let Some(j) = self.jobs.last_mut() {
                        j.project = job_project;
                    }
                }
                self.pending_both = Some(PendingBothWalks {
                    track,
                    seed,
                    fwd_job,
                    bwd_job,
                    fwd: None,
                    bwd: None,
                });
                self.toast(
                    "Tracking both directions. The result arrives as one edit you can undo",
                    ToastKind::Info,
                );
            }
            (Ok(fwd_job), Err(e)) | (Err(e), Ok(fwd_job)) => {
                self.bridge.cancel_job(fwd_job);
                self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn);
            }
            (Err(e), Err(_)) => {
                self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn);
            }
        }
    }

    /// Commit the held "Track both directions" legs as ONE undoable patch
    /// once both sides have settled. A cancelled or empty leg contributes
    /// nothing; the other side still lands.
    fn finish_track_both(&mut self) {
        let Some(pending) = self.pending_both.take() else {
            return;
        };
        if !pending.settled() {
            self.pending_both = Some(pending);
            return;
        }
        let PendingBothWalks {
            track,
            seed,
            fwd,
            bwd,
            ..
        } = pending;
        let boxes =
            combine_both_directions(bwd.as_deref().unwrap_or(&[]), fwd.as_deref().unwrap_or(&[]));
        let seed_key = blurcue_domain::FrameKey::new(blurcue_domain::SourceId(1), seed);
        let applied = self.commit_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: seed_key,
                boxes: boxes.clone(),
            },
            "track both directions",
        );
        if applied.is_some() {
            self.toast(
                format!(
                    "Tracked both directions: {} as one edit you can undo",
                    crate::ui::export::count(boxes.len(), "box", "boxes")
                ),
                ToastKind::Info,
            );
        }
    }

    /// After a committed keyframe change: recompute the dependent span up to
    /// the neighboring protected keyframes on the warm tracking worker. A
    /// newer edit supersedes the previous retrack for the same track.
    fn maybe_start_span_retrack(&mut self, track: TrackId, seed: FrameIndex, rect: NormalizedRect) {
        // The eligible window from the cached document state: derived frames
        // between the neighboring protected keyframes.
        let Some((lo, hi)) = self.retrack_window(track, seed) else {
            return;
        };
        if lo > hi {
            return; // zero intervening frames (seed abuts another keyframe)
        }
        // Supersede any in-flight retrack for this track: cancel it; its
        // result is revision-pinned and would be dropped anyway.
        let superseded: Vec<u64> = self
            .updating_spans
            .iter()
            .filter(|(t, _, _)| *t == track)
            .map(|(_, job, _)| *job)
            .collect();
        for job in superseded {
            self.bridge.cancel_job(job);
            self.updating_spans.retain(|(_, j, _)| *j != job);
            if let Some(rec) = self
                .jobs
                .iter_mut()
                .find(|j| j.id == job && j.finished.is_none())
            {
                rec.finished = Some(JobOutcomeUi::Cancelled);
                rec.finished_at = Some(Instant::now());
            }
        }
        match self.bridge.start_track_walk(
            track,
            seed,
            rect,
            crate::bridge::WalkRequestUi::SpanRetrack,
            true,
        ) {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::Propagation,
                    label: format!("Retrack Object #{}", track.0),
                    completed: 0,
                    total: None,
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: None,
                    output: None,
                });
                let job_project = self.project_label();
                if let Some(j) = self.jobs.last_mut() {
                    j.project = job_project;
                }
                self.updating_spans.push((track, job, (lo, hi)));
                self.latency.pending_edits.push((track, Instant::now()));
            }
            Err(e) => {
                // A missing tracking pack leaves manual edits usable; the
                // unavailable action is explained once per session.
                if !self.explained_missing_tracker {
                    self.toast(
                        format!(
                            "Neighboring frames were not retracked: {e}. Drawing, moving and undoing still work; install the tracking model pack to retrack spans"
                        ),
                        ToastKind::Warn,
                    );
                    self.explained_missing_tracker = true;
                } else {
                    log::info!("span retrack unavailable: {e}");
                }
            }
        }
    }

    /// The derived-frame window a seed edit invalidates: (lo, hi) inclusive
    /// between the nearest protected keyframes AND capped by the tracked
    /// extent — only EXISTING dependent rows recompute, never unseen video
    /// (None = track not cached or no dependent rows on either side).
    fn retrack_window(&self, track: TrackId, seed: FrameIndex) -> Option<(u32, u32)> {
        let marks = self
            .keyframes
            .iter()
            .find(|(t, _)| *t == track)
            .map(|(_, m)| m)?;
        let mut protected: Vec<u32> = marks.iter().map(|m| m.frame).collect();
        protected.sort_unstable();
        let lo = protected
            .iter()
            .rev()
            .find(|f| **f < seed.0)
            .map(|f| f + 1)
            .unwrap_or(0);
        let hi = protected
            .iter()
            .find(|f| **f > seed.0)
            .map(|f| f.saturating_sub(1))
            .unwrap_or(u32::MAX);
        // The window is capped by the media the timeline knows about.
        let hi = hi.min(self.frame_count().saturating_sub(1) as u32);
        // Cap each side by the tracked extent (the farthest existing row
        // within the protected span) — the automatic retrack never extends
        // the track.
        let rows = self.bridge.observations_for_track(track).ok()?;
        let below = rows
            .iter()
            .filter(|o| o.frame.index.0 >= lo && o.frame.index.0 < seed.0)
            .map(|o| o.frame.index.0)
            .min();
        let above = rows
            .iter()
            .filter(|o| o.frame.index.0 > seed.0 && o.frame.index.0 <= hi)
            .map(|o| o.frame.index.0)
            .max();
        match (below, above) {
            (None, None) => None,
            (below, above) => Some((below.unwrap_or(seed.0), above.unwrap_or(seed.0))),
        }
    }

    /// The candidate silhouette as an RGBA texture for the canvas overlay
    /// (green where masked, transparent elsewhere).
    fn candidate_texture(
        ctx: &egui::Context,
        c: &blurcue_engine::pipeline::mask::MaskCandidate,
    ) -> Option<egui::TextureHandle> {
        if c.width == 0 || c.height == 0 {
            return None;
        }
        let mut pixels = Vec::with_capacity((c.width as usize) * (c.height as usize) * 4);
        for &on in c.data.iter().take((c.width as usize) * (c.height as usize)) {
            let rgba: [u8; 4] = if on {
                [80, 230, 120, 115]
            } else {
                [0, 0, 0, 0]
            };
            pixels.extend_from_slice(&rgba);
        }
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [c.width as usize, c.height as usize],
            &pixels,
        );
        Some(ctx.load_texture("mask-candidate", image, egui::TextureOptions::NEAREST))
    }

    /// Accept the refine-to-mask preview: ONE undoable AcceptMask with the
    /// exact tight-packed bitmap. Acceptance re-verifies the revision pin:
    /// the SAME document must be open at the SAME head revision the probe
    /// started from, the track must still exist, and the box must still sit
    /// where it was when the candidate was computed (a move while the
    /// preview is open invalidates the candidate — its bitmap lives in the
    /// old pixel coordinates).
    fn accept_mask_preview(&mut self) {
        let Some(preview) = self.mask_preview.take() else {
            return;
        };
        if !self.result_pin_matches(&preview.document_id, preview.base_revision) {
            self.toast(
                "The mask preview is out of date: the document changed. Run Refine to mask again",
                ToastKind::Warn,
            );
            return;
        }
        let current = self
            .bridge
            .observations_at(preview.frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == preview.track));
        let Some(obs) = current else {
            self.toast(
                "The mask preview is out of date: the box no longer exists. Run Refine to mask again",
                ToastKind::Warn,
            );
            return;
        };
        if obs.rect != preview.box_rect {
            self.toast(
                "The mask preview is out of date: the box moved. Run Refine to mask again",
                ToastKind::Warn,
            );
            return;
        }
        let Some(mask) = preview.candidate.to_roi_mask() else {
            self.toast("The mask was empty, so the box was kept", ToastKind::Warn);
            return;
        };
        self.commit_edit(
            EditCommand::AcceptMask {
                track: preview.track,
                frame: preview.frame,
                mask,
            },
            "accept mask",
        );
        self.toast(
            format!(
                "Mask accepted (IoU {:.2}, {:.0}% of the box)",
                preview.candidate.iou,
                preview.candidate.coverage * 100.0
            ),
            ToastKind::Info,
        );
    }

    /// Discard the refine-to-mask preview: keep the box redaction.
    fn discard_mask_preview(&mut self) {
        if self.mask_preview.take().is_some() {
            self.toast("Mask discarded. The box was kept", ToastKind::Info);
        }
    }

    // -----------------------------------------------------------------------
    // Propagate dialog (plan 3, third action)
    // -----------------------------------------------------------------------

    fn open_propagate_dialog(&mut self) {
        let Some(track) = self.selected else {
            self.toast(
                "Select an object first, then hold its box or interpolate",
                ToastKind::Info,
            );
            return;
        };
        let Some(anchor) = self.nearest_anchor_frame(track) else {
            self.toast(
                "There is no box here to hold or interpolate from",
                ToastKind::Warn,
            );
            return;
        };
        self.propagate_anchor = Some(anchor);
        self.propagate = PropagateDialogState {
            error: None,
            open: true,
            direction: Default::default(),
            extent_end: self.track_last_frame(track),
            use_next_anchor: false,
            mode: Default::default(),
        };
        self.push_dialog(OwnedDialog::Propagate, self.ctx_focus());
    }

    fn apply_dock_action(&mut self, action: DockAction) {
        match action {
            DockAction::Select(id) => {
                self.selected = Some(id);
                self.dock.sync_defaults(self.playhead);
                self.reveal_selected_lane();
                // A selection is an editing act: leave the result first
                // screen and (at compact width) put the inspector forward.
                self.result_mode = false;
                self.dock.details_focus = true;
            }
            DockAction::EditAnnotations => {
                // The result first screen's way into editing.
                self.result_mode = false;
                self.dock.details_focus = false;
            }
            DockAction::ResultExport => {
                self.open_export_dialog(None);
            }
            DockAction::RetryAnalysis => {
                self.start_analysis();
            }
            DockAction::ToggleVisible(id, now_visible) => {
                if now_visible {
                    self.hidden.retain(|h| *h != id);
                } else {
                    self.hidden.push(id);
                }
            }
            DockAction::JumpToTrack(track) => {
                // Reveal: jump to the track's first appearance and select it.
                if let Some((lo, _)) = self
                    .spans
                    .iter()
                    .find(|(t, _)| *t == track)
                    .and_then(|(_, s)| *s)
                {
                    self.selected = Some(track);
                    self.dock.sync_defaults(lo);
                    self.set_playhead(lo);
                    self.reveal_selected_lane();
                }
            }
            DockAction::Track {
                forward,
                until_loss,
                span,
            } => {
                self.selected = match self.selected {
                    Some(t) => Some(t),
                    None => return,
                };
                self.start_track_action(forward, until_loss, span);
            }
            DockAction::TrackBoth { until_loss, span } => {
                self.start_track_both(until_loss, span);
            }
            DockAction::OpenPropagate => {
                self.open_propagate_dialog();
            }
            DockAction::RequestMask => {
                let Some(track) = self.selected else { return };
                // Explicit refine-to-mask: probe on the warm mask worker,
                // preview, accept/discard (the button is only enabled when
                // the segmentation pack is present).
                self.start_mask_refine(track);
            }
            DockAction::RevertMask => {
                let Some(track) = self.selected else { return };
                self.commit_edit(
                    EditCommand::RevertMaskToBox {
                        track,
                        frame: bridge::frame_key_at(self.playhead),
                    },
                    "revert to box",
                );
            }
            DockAction::SuppressSpan { from, to } => {
                let Some(track) = self.selected else { return };
                let span = FrameSpan::new(FrameIndex(from), FrameIndex(to));
                self.commit_edit(EditCommand::SuppressSpan { track, span }, "Span excluded");
            }
            DockAction::SplitAt(at) => {
                let Some(track) = self.selected else { return };
                self.commit_edit(
                    EditCommand::SplitTrack {
                        track,
                        at: FrameIndex(at),
                    },
                    "split track",
                );
            }
            DockAction::MergeFrom(source) => {
                let Some(target) = self.selected else { return };
                self.commit_edit(
                    EditCommand::MergeTracks { target, source },
                    "Objects merged",
                );
            }
            DockAction::EndHere(at) => {
                let Some(track) = self.selected else { return };
                // "End here": keep through `at`, remove the boxes after it.
                self.commit_edit(
                    EditCommand::TrimTrack {
                        track,
                        from: None,
                        to: Some(FrameIndex(at)),
                    },
                    "end track here",
                );
            }
            DockAction::DeleteTrackConfirmed => {
                let Some(track) = self.selected else { return };
                self.commit_edit(EditCommand::DeleteTrack { track }, "Object deleted");
                self.selected = None;
            }
            DockAction::RemoveSuppression(id) => {
                self.commit_edit(
                    EditCommand::RemoveSuppression { suppression: id },
                    "Exclusion removed",
                );
            }
            DockAction::SetClass(class) => {
                let Some(track) = self.selected else { return };
                self.commit_edit(EditCommand::SetTrackClass { track, class }, "Class changed");
            }
            DockAction::Rename(label) => {
                let Some(track) = self.selected else { return };
                self.commit_edit(EditCommand::SetTrackLabel { track, label }, "Label set");
            }
        }
    }

    // -----------------------------------------------------------------------
    // Frame update
    // -----------------------------------------------------------------------

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        use egui::Key;
        // Drop stack entries whose dialog closed itself this frame (Save,
        // Cancel, Apply, title-bar X). Pushing happens in the open helpers.
        self.sync_dialog_stack();
        // ⌘, opens Settings from ANYWHERE — including over the Export
        // dialog and from the canvas. The popup then owns input until it
        // closes; Escape returns to whatever was under it.
        if ctx.input(|i| i.key_pressed(Key::Comma) && i.modifiers.command) {
            self.open_settings_dialog(ctx);
        }
        let top = self.dialog_stack.last().map(|(d, _)| *d);
        if let Some(dialog) = top {
            // THE dialog owns input: Escape closes exactly the top entry —
            // even when one of its fields holds keyboard focus — and every
            // other key is swallowed so nothing edits the document.
            let esc = ctx.input(|i| i.key_pressed(Key::Escape));
            let wants = ctx.wants_keyboard_input();
            log::debug!("[dialog] top={dialog:?} esc={esc} wants_kbd={wants}");
            if esc {
                self.close_owned_dialog(dialog, ctx);
            }
            return;
        }
        // A focused text/numeric field owns the keyboard entirely (typing,
        // arrows, Enter); no global shortcut may act.
        if ctx.wants_keyboard_input() {
            return;
        }

        // Read all inputs in one immutable pass, then mutate.
        let (
            space,
            right,
            left,
            comma,
            period,
            delete,
            z,
            y,
            b,
            p,
            t,
            m,
            e,
            v,
            o,
            r,
            h,
            tab,
            home,
            end,
            num0,
            num1,
            num2,
            enter,
            escape,
            cmd,
            shift,
        ) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::Comma),
                i.key_pressed(Key::Period),
                i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace),
                i.key_pressed(Key::Z),
                i.key_pressed(Key::Y),
                i.key_pressed(Key::B),
                i.key_pressed(Key::P),
                i.key_pressed(Key::T),
                i.key_pressed(Key::M),
                i.key_pressed(Key::E),
                i.key_pressed(Key::V),
                i.key_pressed(Key::O),
                i.key_pressed(Key::R),
                i.key_pressed(Key::H),
                i.key_pressed(Key::Tab),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
                i.key_pressed(Key::Num0),
                i.key_pressed(Key::Num1),
                i.key_pressed(Key::Num2),
                i.key_pressed(Key::Enter),
                i.key_pressed(Key::Escape),
                // `command` = Cmd on macOS, Ctrl elsewhere — the platform
                // shortcut convention (egui's `ctrl` is the physical Ctrl).
                i.modifiers.command,
                i.modifiers.shift,
            )
        });
        if space {
            self.toggle_play();
        }
        if right || period {
            self.step(if shift && right { 10 } else { 1 });
        }
        if left || (comma && !cmd) {
            self.step(if shift && left { -10 } else { -1 });
        }
        if home && !cmd {
            self.set_playhead(0);
        }
        if end && !cmd {
            let last = self.frame_count().saturating_sub(1).min(u32::MAX as u64) as u32;
            self.set_playhead(last);
        }
        // Safe Delete: plain Delete/Backspace removes the selected box on the
        // CURRENT frame; Shift+Delete removes the entire track (undoable).
        if delete {
            if let Some(track) = self.selected {
                if shift {
                    self.commit_edit(EditCommand::DeleteTrack { track }, "Object deleted");
                    self.selected = None;
                } else {
                    let frame = self.edit_frame();
                    self.commit_edit(
                        EditCommand::DeleteObservation { track, frame },
                        "Box removed",
                    );
                }
            }
        }
        if z && cmd && !shift {
            self.undo();
        }
        if (z && cmd && shift) || (y && cmd) {
            self.redo();
        }
        if b && !cmd {
            self.canvas.tool = if self.canvas.tool == Tool::DrawBox {
                Tool::Select
            } else {
                Tool::DrawBox
            };
        }
        // V: the Select tool (distinct from Draw; Escape also lands here).
        if v && !cmd {
            self.canvas.tool = Tool::Select;
        }
        // Tab / Shift+Tab: cycle through tracks (auto-seeks if off-frame).
        if tab && !cmd {
            self.cycle_track(!shift);
        }
        // O (plain): CVAT-style "Outside / Exclude this frame" on selected track.
        // Cmd+O: Open video or project.
        if o && cmd {
            self.open_video_dialog();
        } else if o && !cmd {
            if let Some(track) = self.selected {
                let at = self.playhead;
                let span = FrameSpan::new(FrameIndex(at), FrameIndex(at));
                self.commit_edit(EditCommand::SuppressSpan { track, span }, "Frame excluded");
            }
        }
        // R: quick toggle Redaction preview (verify blur coverage).
        if r && !cmd {
            self.preview_redaction = !self.preview_redaction;
            self.requested_image = None;
        }
        // H: quick toggle Boxes overlay.
        if h && !cmd {
            self.show_overlays = !self.show_overlays;
            self.requested_image = None;
        }
        // 0 / Cmd+0: reset canvas zoom & pan.
        if num0 {
            self.canvas.reset_view();
        }
        // 1 / 2: quick class switch (Face / Plate) on selected track or draw tool.
        if (num1 || num2) && !cmd {
            let target_name = if num1 { "face" } else { "plate" };
            if let Some(cid) = self.class_map.id_of(target_name) {
                if let Some(track) = self.selected {
                    self.commit_edit(
                        EditCommand::SetTrackClass { track, class: cid },
                        "Class changed",
                    );
                } else {
                    self.draw_class = cid;
                }
            }
        }
        if p && !cmd {
            self.open_propagate_dialog();
        }
        // T / Shift+T: track the selected box forwards/backwards from its
        // displayed frame (the same direct action as the inspector buttons).
        if t && !cmd && !shift {
            self.start_track_action(true, self.dock.until_loss, self.dock.propagate_span.max(1));
        }
        if t && !cmd && shift {
            self.start_track_action(false, self.dock.until_loss, self.dock.propagate_span.max(1));
        }
        // Cmd/Ctrl+T: track BOTH directions from the displayed box (the
        // dock's primary action; two independent walks, one undoable edit).
        if t && cmd && !shift {
            self.start_track_both(self.dock.until_loss, self.dock.propagate_span.max(1));
        }
        // M: explicit refine-to-mask probe on the selected box.
        if m && !cmd {
            if let Some(track) = self.selected {
                self.start_mask_refine(track);
            }
        }
        // Enter: accept the open mask preview (Escape discards).
        if enter && self.mask_preview.is_some() {
            self.accept_mask_preview();
        }
        // Cmd+E (Ctrl+E elsewhere): open the reviewed export dialog.
        if e && cmd {
            self.open_export_dialog(Some(ExportMode::Reviewed));
        }
        // [ / ]: previous/next protected keyframe (selected track when set).
        if ctx.input(|i| i.key_pressed(Key::OpenBracket)) {
            self.jump_keyframe(false);
        }
        if ctx.input(|i| i.key_pressed(Key::CloseBracket)) {
            self.jump_keyframe(true);
        }
        if escape {
            // Plain Escape (no dialog open): deselect and land on Select.
            self.selected = None;
            self.canvas.tool = Tool::Select;
        }
    }

    /// Cycle through tracks (`Tab` / `Shift+Tab`), seeking to the track's
    /// first appearance if it has no box at the current playhead.
    fn cycle_track(&mut self, forward: bool) {
        if self.tracks.is_empty() {
            return;
        }
        let idx = self
            .selected
            .and_then(|sel| self.tracks.iter().position(|t| t.id == sel));
        let next_idx = match (idx, forward) {
            (None, true) => 0,
            (None, false) => self.tracks.len() - 1,
            (Some(i), true) => (i + 1) % self.tracks.len(),
            (Some(i), false) => (i + self.tracks.len() - 1) % self.tracks.len(),
        };
        let track = self.tracks[next_idx].id;
        self.result_mode = false;
        self.selected = Some(track);
        self.dock.sync_defaults(self.playhead);
        let on_frame = self.observations_here().iter().any(|o| o.track == track);
        if !on_frame {
            if let Some((_, Some((first, _)))) = self.spans.iter().find(|(t, _)| *t == track) {
                self.set_playhead(*first);
            }
        }
        self.reveal_selected_lane();
    }

    /// Reconcile the owned-dialog stack with the dialogs' own open flags:
    /// entries whose dialog is gone are dropped (they may close themselves
    /// via Save/Cancel/Apply/X; this never pushes).
    fn sync_dialog_stack(&mut self) {
        self.dialog_stack.retain(|(dialog, _)| match dialog {
            OwnedDialog::Export => self.export_dialog.open,
            OwnedDialog::Settings => self.settings_page.open,
            OwnedDialog::Propagate => self.propagate.open,
            OwnedDialog::MaskPreview => self.mask_preview.is_some(),
            OwnedDialog::Relink => self.relink.is_some(),
            OwnedDialog::Diagnostics => self.show_diagnostics,
        });
    }

    /// Push a dialog onto the ownership stack with the CURRENTLY focused
    /// widget recorded as the restore target. Pushing an already-open
    /// dialog is a no-op (it stays where it is in the stack).
    fn push_dialog(&mut self, dialog: OwnedDialog, focus: Option<egui::Id>) {
        if !self.dialog_stack.iter().any(|(d, _)| *d == dialog) {
            self.dialog_stack.push((dialog, focus));
        }
    }

    /// Open the ONE Settings page above whatever is open (⌘, and every
    /// Settings button route through here). `ctx` supplies the CURRENT
    /// appearance — the Cancel/Escape restore target.
    fn open_settings_dialog(&mut self, ctx: &egui::Context) {
        if self.settings_page.open {
            return;
        }
        let live = self.bridge.settings();
        self.settings_page
            .open_with(live, crate::ui::tokens::AppearancePreference::of(ctx));
        self.push_dialog(OwnedDialog::Settings, self.ctx_focus());
    }

    /// Close exactly the TOP dialog (the input owner) and restore focus to
    /// the control that opened it (or nowhere when the canvas had focus).
    fn close_owned_dialog(&mut self, dialog: OwnedDialog, ctx: &egui::Context) {
        match dialog {
            OwnedDialog::Settings => {
                // Discard the draft (same as Cancel) — including the
                // appearance draft's live preview.
                if let Some(ap) = self.settings_page.appearance {
                    crate::ui::tokens::set_appearance(ctx, ap.original);
                }
                self.settings_page.draft = None;
                self.settings_page.open = false;
                self.settings_page.error = None;
            }
            OwnedDialog::Export => {
                // A running export keeps its dialog (progress + cancel);
                // Escape must not orphan a running job surface.
                if self.export_dialog.running_job.is_none() {
                    self.export_dialog.close();
                } else {
                    return; // stay open: the stack entry stays too
                }
            }
            OwnedDialog::Propagate => {
                self.propagate.open = false;
                self.propagate_anchor = None;
            }
            OwnedDialog::MaskPreview => self.discard_mask_preview(),
            OwnedDialog::Relink => self.relink = None,
            OwnedDialog::Diagnostics => self.show_diagnostics = false,
        }
        // Restore focus to the recorded opener (a vanished widget simply
        // does not take focus; the canvas is the fallback).
        if let Some((_, Some(id))) = self.dialog_stack.pop() {
            ctx.memory_mut(|mem| mem.request_focus(id));
        }
    }

    /// Drop a dialog's stack entry and restore focus to the control that
    /// opened it (the Save/Cancel route — Escape goes through
    /// `close_owned_dialog`, which pops the same entry).
    fn restore_focus_after_dialog(&mut self, dialog: OwnedDialog, ctx: &egui::Context) {
        if let Some(pos) = self.dialog_stack.iter().position(|(d, _)| *d == dialog) {
            let (_, focus) = self.dialog_stack.remove(pos);
            if let Some(id) = focus {
                ctx.memory_mut(|mem| mem.request_focus(id));
            }
        }
    }

    /// The currently focused widget (the dialog opener's restore target):
    /// the value captured last frame, i.e. the widget under focus BEFORE
    /// the dialog opened.
    fn ctx_focus(&self) -> Option<egui::Id> {
        self.last_focus
    }

    /// True while the background presentation-index pass is running (the
    /// known timeline grows underneath playback).
    fn indexing_in_progress(&self) -> bool {
        self.jobs
            .iter()
            .any(|j| j.kind == JobKindUi::Indexing && j.finished.is_none())
    }

    fn advance_playback(&mut self) {
        if !self.playing {
            return;
        }
        if self.times.is_empty() {
            self.playing = false;
            return;
        }
        let Some(anchor) = self.play_anchor else {
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: self.playhead,
            });
            return;
        };
        let elapsed = anchor.started.elapsed().as_secs_f64() * self.speed as f64;
        let target = advance_index_by(anchor.index, elapsed, &self.times);
        let last = self.frame_count_u32().saturating_sub(1);
        if target >= last {
            if self.indexing_in_progress() && target == last {
                // The presentation index is still growing: park at the
                // frontier and keep playing (re-anchored so the playhead
                // resumes smoothly once more times arrive, without a
                // catch-up jump).
                self.playhead = last;
                self.play_anchor = Some(PlayAnchor {
                    started: Instant::now(),
                    index: last,
                });
                self.requested_image = None;
            } else {
                self.playhead = last;
                self.playing = false;
                self.play_anchor = None;
                self.requested_image = None;
            }
        } else if target != self.playhead {
            self.playhead = target;
            // Re-anchor to avoid drift accumulation across variable steps.
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: target,
            });
            self.requested_image = None;
        }
    }

    fn draw_menu(&mut self, ctx: &egui::Context) {
        let cmd = egui::Modifiers::COMMAND;
        let key = |modifiers, key| kit::shortcut(ctx, modifiers, key);
        egui::TopBottomPanel::top("menu")
            .frame(
                egui::Frame::new()
                    .fill(Palette::of(ctx).surface)
                    .inner_margin(egui::Margin::symmetric(tokens::SPACE_XS as i8, 0)),
            )
            .show(ctx, |ui| {
                egui::MenuBar::new().ui(ui, |ui| {
                    // One menu item = a button with its shortcut at the right.
                    let item = |ui: &mut egui::Ui, label: &str, shortcut: String| {
                        ui.add(egui::Button::new(label).shortcut_text(shortcut))
                            .clicked()
                    };
                    ui.menu_button("File", |ui| {
                        if item(ui, "Open video…", key(cmd, egui::Key::O)) {
                            self.open_video_dialog();
                        }
                        if item(ui, "Open project…", String::new()) {
                            self.open_project_dialog();
                        }
                        ui.separator();
                        if item(ui, "Save", String::new()) {
                            // The project document writes transactionally on
                            // every committed edit; nothing to flush.
                            self.toast("Every edit is saved automatically", ToastKind::Info);
                        }
                        if item(ui, "Save as…", String::new()) {
                            self.save_as_dialog();
                        }
                        ui.separator();
                        if item(ui, "Auto-annotate", String::new()) {
                            self.start_analysis();
                        }
                        if item(ui, "Refine all boxes to masks…", String::new()) {
                            self.start_mask_batch();
                        }
                        if item(ui, "Export video…", String::new()) {
                            self.open_export_dialog(None);
                        }
                        if item(ui, "Export with current edits…", key(cmd, egui::Key::E)) {
                            self.open_export_dialog(Some(ExportMode::Reviewed));
                        }
                        if item(ui, "Export automatically…", String::new()) {
                            self.open_export_dialog(Some(ExportMode::Direct));
                        }
                        ui.separator();
                        if item(ui, "Settings…", key(cmd, egui::Key::Comma)) {
                            self.open_settings_dialog(ctx);
                        }
                        if item(ui, "Diagnostics…", String::new()) {
                            self.show_diagnostics = true;
                            self.push_dialog(OwnedDialog::Diagnostics, self.ctx_focus());
                        }
                    });
                    ui.menu_button("View", |ui| {
                        ui.checkbox(&mut self.show_overlays, "Annotation overlays")
                            .on_hover_text(format!(
                                "Show or hide the boxes ({})",
                                key(egui::Modifiers::NONE, egui::Key::H)
                            ));
                        ui.checkbox(&mut self.preview_redaction, "Redaction preview")
                            .on_hover_text(format!(
                                "Show the redacted picture ({})",
                                key(egui::Modifiers::NONE, egui::Key::R)
                            ));
                        if item(
                            ui,
                            "Reset video zoom",
                            key(egui::Modifiers::NONE, egui::Key::Num0),
                        ) {
                            self.canvas.reset_view();
                        }
                        if item(ui, "Fit timeline", String::new()) {
                            self.timeline.view = None;
                        }
                    });
                });
            });
    }

    fn open_export_dialog(&mut self, mode: Option<ExportMode>) {
        let settings = self.bridge.settings();
        // The preflight speaks about THIS document: name and saved revision
        // snapshotted now, revalidated at Start (never inherited from a
        // previously open document).
        self.export_dialog.opened_project = self.project_label();
        self.export_dialog.preflight_revision = self
            .project
            .as_ref()
            .map(|p| p.head_revision.0)
            .unwrap_or(0);
        self.export_dialog.revision_moved = None;
        // Absolute default next to the source video — a CWD-relative path
        // would land somewhere the operator cannot find (the receipt's
        // Reveal file must open the real file).
        let default_output = self
            .source_info()
            .and_then(|s| {
                let stem = s.path.file_stem()?.to_string_lossy().to_string();
                let parent = s
                    .path
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                Some(parent.join(format!("{stem}-anonymized.mp4")))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("output-anonymized.mp4"));
        // Route default: the result the operator just reviewed. Any
        // stored analysis generation (even with edit revision ZERO — no
        // manual edits yet) renders as "Use current edits"; a fresh video
        // with nothing stored defaults to the automatic route. The other
        // route is always one explicit click away in the dialog.
        let default_mode = mode.unwrap_or(default_export_route(self.analysis_generation));
        self.export_dialog.open = true;
        self.push_dialog(OwnedDialog::Export, self.ctx_focus());
        self.export_dialog.mode = Some(default_mode);
        self.export_dialog.output_video = default_output.display().to_string();
        self.export_dialog.also_save_project = settings.export.also_save_project;
        self.export_dialog.project_output = String::new();
        self.export_dialog.effect = settings.render.effect;
        self.export_dialog.blur_radius_px = settings.render.blur_radius_px;
        self.export_dialog.pixelate_block_px = settings.render.pixelate_block_px;
        self.export_dialog.crf = settings.export.video_crf;
        // The saved requested device is the export dialog's default (the
        // dialog keeps its own per-export override).
        self.export_dialog.device = settings.device;
        self.export_dialog.receipt = None;
        self.export_dialog.error = None;
    }

    /// Open a dropped VIDEO file: create the project next to it (same stem)
    /// so the journey never stalls on a save dialog.
    fn open_video_at(&mut self, video: &std::path::Path) {
        let stem = video
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "project".into());
        let project_path = video
            .parent()
            .map(|parent| parent.join(format!("{stem}.blurcue")))
            .unwrap_or_else(|| std::path::PathBuf::from(format!("{stem}.blurcue")));
        match self.bridge.create_project_for_video(video, &project_path) {
            Ok(info) => {
                self.reset_view_state();
                self.refresh();
                self.toast(
                    format!(
                        "Opened {} ({} frames)",
                        info.path.display(),
                        info.frame_count
                    ),
                    ToastKind::Info,
                );
            }
            Err(e) => {
                self.toast(format!("Could not open: {e}"), ToastKind::Error);
            }
        }
    }

    /// Propagate modal (plan 3, third action): direction/extent/mode with an
    /// apply-on-confirm summary; the apply is ONE undoable edit command.
    fn draw_propagate_dialog(&mut self, ctx: &egui::Context) {
        if !self.propagate.open {
            return;
        }
        let Some(track) = self.selected else {
            self.propagate.open = false;
            return;
        };
        let Some(anchor) = self.propagate_anchor else {
            self.propagate.open = false;
            return;
        };
        let anchors = self.manual_anchor_frames(track);
        let track_end = self
            .tracks
            .iter()
            .find(|t| t.id == track)
            .and_then(|t| t.end_frame())
            .map(|f| f.0);
        let caps = self.bridge.capabilities();
        let class_name = self
            .class_map
            .name(
                self.tracks
                    .iter()
                    .find(|t| t.id == track)
                    .map(|t| t.class)
                    .unwrap_or(self.draw_class),
            )
            .unwrap_or("unknown")
            .to_owned();
        let inputs = PropagateInputs {
            anchor,
            manual_anchors: &anchors,
            track_end,
            frame_count: self.frame_count_u32(),
            tracker_available: caps.tracking.available,
            anchor_is_manual: anchors.contains(&anchor),
        };
        let cx = PropagateContext {
            track,
            track_label: format_track_label(&class_name, track),
            inputs,
        };
        let mut state = std::mem::take(&mut self.propagate);
        let action = propagate::show_dialog(ctx, &mut state, &cx);
        self.propagate = state;
        match action {
            Some(PropagateAction::Apply(plan)) => {
                // Close on success; on conflict the dialog stays so the user
                // can retry after the refreshed state.
                if self.commit_edit(plan.command, plan.describe).is_some() {
                    self.propagate.open = false;
                }
            }
            Some(PropagateAction::ApplyTracker {
                track,
                anchor,
                forward,
                max_frames,
            }) => {
                // Tracker propagation via the primary walk action (the dialog
                // exposes it as one of the named actions; the buttons in the
                // inspector are the primary entry).
                let Some(rect) = self
                    .bridge
                    .observations_at(blurcue_domain::FrameKey::new(
                        blurcue_domain::SourceId(1),
                        blurcue_domain::FrameIndex(anchor),
                    ))
                    .ok()
                    .and_then(|obs| obs.iter().find(|o| o.track == track).map(|o| o.rect))
                else {
                    self.propagate.open = false;
                    return;
                };
                let request = if forward {
                    crate::bridge::WalkRequestUi::Forward {
                        max_frames,
                        until_loss: false,
                    }
                } else {
                    crate::bridge::WalkRequestUi::Backward {
                        max_frames,
                        until_loss: false,
                    }
                };
                match self.bridge.start_track_walk(
                    track,
                    blurcue_domain::FrameIndex(anchor),
                    rect,
                    request,
                    false,
                ) {
                    Ok(job) => {
                        self.propagate.open = false;
                        self.known_jobs.insert(job);
                        self.jobs.push(JobRecord {
                            id: job,
                            kind: JobKindUi::Propagation,
                            label: format!(
                                "Track {} from Object #{}",
                                if forward { "forward" } else { "backward" },
                                track.0
                            ),
                            completed: 0,
                            total: Some(max_frames as u64),
                            stage: None,
                            started: Instant::now(),
                            finished: None,
                            finished_at: None,
                            project: None,
                            output: None,
                        });
                        let job_project = self.project_label();
                        if let Some(j) = self.jobs.last_mut() {
                            j.project = job_project;
                        }
                        self.toast("Tracking started", ToastKind::Info);
                    }
                    Err(e) => {
                        self.toast(format!("Tracking could not start: {e}"), ToastKind::Error)
                    }
                }
            }
            Some(PropagateAction::Close) => self.propagate.open = false,
            None => {}
        }
    }

    /// Refine-to-mask preview modal: the probed candidate's exact metrics;
    /// Accept applies ONE undoable AcceptMask, Discard keeps the box.
    fn draw_snap_dialog(&mut self, ctx: &egui::Context) {
        let Some(preview) = self.mask_preview.as_ref() else {
            return;
        };
        let p = Palette::of(ctx);
        let name = self
            .tracks
            .iter()
            .find(|t| t.id == preview.track)
            .map(|t| format_track_label(self.class_map.name(t.class).unwrap_or("object"), t.id))
            .unwrap_or_else(|| format!("Object #{}", preview.track.0));
        let frame = preview.frame.index.0;
        let mut action: Option<bool> = None; // Some(true)=accept, Some(false)=discard
        let mut open = true;
        let accept_tip = format!(
            "Apply the mask ({})",
            kit::shortcut(ctx, egui::Modifiers::NONE, egui::Key::Enter)
        );
        egui::Window::new("Refine to mask")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(tokens::medium_at(
                    format!("Mask candidate for {name}"),
                    tokens::TEXT_TITLE,
                ));
                ui.label(tokens::meta(format!("Frame {frame}"), &p));
                ui.add_space(tokens::SPACE_S);
                ui.label(tokens::mono_muted(
                    format!(
                        "Box {:.3} × {:.3} · IoU {:.2} · covers {:.0}% of the box",
                        preview.box_rect.w,
                        preview.box_rect.h,
                        preview.candidate.iou,
                        preview.candidate.coverage * 100.0,
                    ),
                    &p,
                ));
                ui.add_space(tokens::SPACE_S);
                ui.add(
                    egui::Label::new(tokens::meta(
                        "The mask follows the object's outline. Accept applies it; Discard keeps \
                         the box. You can undo either way.",
                        &p,
                    ))
                    .wrap(),
                );
                ui.add_space(tokens::SPACE_S);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                    if kit::button(ui, "Accept mask")
                        .style(kit::ButtonStyle::Primary)
                        .tooltip(&accept_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        action = Some(true);
                    }
                    if kit::button(ui, "Discard").ui(ui, &p).clicked() {
                        action = Some(false);
                    }
                });
            });
        match action {
            Some(true) => self.accept_mask_preview(),
            Some(false) => self.discard_mask_preview(),
            None => {}
        }
        if !open && self.mask_preview.is_some() {
            // Window closed via the title bar X: treat as discard.
            self.discard_mask_preview();
        }
    }

    /// The top bar: project name + real save state at left; Open,
    /// Auto-annotate, Export at right. It shares the menu bar's surface; the
    /// hairline under the tool rail closes the header block.
    fn draw_topbar(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let project_name = self.project.as_ref().map(|proj| {
            proj.path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| proj.path.display().to_string())
        });
        // The save line reads the OPEN document: revision from its saved
        // head (refresh() keeps it current), recency from this session's
        // autosave mark — cleared on every project switch, so B can never
        // display A's revision.
        let save = match (&self.project, &self.autosave) {
            (None, _) => SaveState::None,
            (Some(p), None) => SaveState::Saved {
                revision: p.head_revision.0,
                secs_ago: None,
            },
            (Some(p), Some(mark)) => SaveState::Saved {
                revision: p.head_revision.0,
                secs_ago: Some(mark.at.elapsed().as_secs_f32()),
            },
        };
        let spotlight_annotate = self.project.is_some() && self.tracks.is_empty();
        let spotlight_export = self.project.is_some() && !self.tracks.is_empty();
        let reviewed_available = self.project.is_some() && self.analysis_generation > 0;
        let data = TopBarData {
            project_name: project_name.as_deref(),
            save,
            spotlight_annotate,
            spotlight_export,
            reviewed_available,
        };
        let action = egui::TopBottomPanel::top("topbar")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(0, tokens::SPACE_S as i8)),
            )
            .show(ctx, |ui| topbar::show(ui, &p, &data))
            .inner;
        match action {
            Some(TopBarAction::Open) => self.open_video_dialog(),
            Some(TopBarAction::AutoAnnotate) => self.start_analysis(),
            Some(TopBarAction::Export) => self.open_export_dialog(None),
            Some(TopBarAction::Settings) => self.open_settings_dialog(ctx),
            None => {}
        }
    }

    /// The Activity strip: shown only when a job is active, recently finished,
    /// or a model download is running (recovers 36px of canvas height when idle).
    fn draw_activity(&mut self, ctx: &egui::Context) {
        let has_activity = !self.jobs.is_empty() || self.pending_both.is_some();
        if !has_activity {
            return;
        }
        let p = Palette::of(ctx);
        let panel = egui::TopBottomPanel::top("activity")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(egui::Margin::symmetric(0, 0)),
            )
            .exact_height(crate::ui::jobs::ACTIVITY_H);
        panel.show(ctx, |ui| {
            // Active rows + at most ONE kept finished row (the pinned
            // surface owns completion: outcome, Reveal file, Retry).
            // "Track both directions" is ONE activity entry: its two leg
            // jobs are hidden and an aggregate row (combined units, the
            // legs still running as the stage) stands in for them.
            let both_legs: [u64; 2] = self
                .pending_both
                .as_ref()
                .map(|p| [p.fwd_job, p.bwd_job])
                .unwrap_or([0, 0]);
            let both_active = self.pending_both.is_some();
            // The aggregate stage string ("forward · backward" — the legs
            // still running) lives long enough for the row's borrow.
            let both_stage_string: Option<String> = self.pending_both.as_ref().map(|pending| {
                let legs: Vec<&JobRecord> = self
                    .jobs
                    .iter()
                    .filter(|j| both_legs.contains(&j.id))
                    .collect();
                let remaining = [
                    (
                        pending.bwd_job,
                        legs.iter()
                            .find(|j| j.id == pending.bwd_job)
                            .map(|j| j.finished.is_some())
                            .unwrap_or(false),
                        "backward",
                    ),
                    (
                        pending.fwd_job,
                        legs.iter()
                            .find(|j| j.id == pending.fwd_job)
                            .map(|j| j.finished.is_some())
                            .unwrap_or(false),
                        "forward",
                    ),
                ];
                remaining
                    .iter()
                    .filter(|(_, done, _)| !done)
                    .map(|(_, _, name)| *name)
                    .collect::<Vec<_>>()
                    .join(" · ")
            });
            let both_stage: Option<&str> = both_stage_string.as_deref();
            let labeled: Vec<(String, &JobRecord)> = self
                .jobs
                .iter()
                .filter(|j| j.finished.is_none())
                .filter(|j| !(both_active && both_legs.contains(&j.id)))
                .map(|j| (self.job_display_label(j), j))
                .collect::<Vec<_>>();
            let mut rows: Vec<JobRow> = labeled
                .iter()
                .map(|(display, j)| JobRow {
                    id: j.id,
                    kind: j.kind,
                    label: display.as_str(),
                    completed: j.completed,
                    total: j.total,
                    stage: j.stage.as_deref(),
                    elapsed_secs: j.started.elapsed().as_secs_f64(),
                    finished: false,
                    outcome: None,
                    output: None,
                })
                .collect();
            if let Some(pending) = self.pending_both.as_ref() {
                let legs: Vec<&JobRecord> = self
                    .jobs
                    .iter()
                    .filter(|j| both_legs.contains(&j.id))
                    .collect();
                let completed: u64 = legs.iter().map(|j| j.completed).sum();
                let total = match (
                    legs.first().and_then(|j| j.total),
                    legs.get(1).and_then(|j| j.total),
                ) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
                rows.insert(
                    0,
                    JobRow {
                        id: pending.fwd_job,
                        kind: JobKindUi::Propagation,
                        label: "Track both directions",
                        completed,
                        total,
                        stage: both_stage,
                        elapsed_secs: legs
                            .first()
                            .map(|j| j.started.elapsed().as_secs_f64())
                            .unwrap_or(0.0),
                        finished: false,
                        outcome: None,
                        output: None,
                    },
                );
            }
            let finished_label: Option<String> = self
                .jobs
                .iter()
                .find(|j| j.finished.is_some())
                .map(|j| self.job_display_label(j));
            if let Some(j) = self.jobs.iter().find(|j| j.finished.is_some()) {
                let outcome = match j.finished {
                    Some(JobOutcomeUi::Failed(_)) => crate::ui::jobs::RowOutcome::Failed,
                    Some(JobOutcomeUi::Cancelled) => crate::ui::jobs::RowOutcome::Cancelled,
                    _ => crate::ui::jobs::RowOutcome::Complete,
                };
                rows.push(JobRow {
                    id: j.id,
                    kind: j.kind,
                    label: finished_label.as_deref().unwrap_or(&j.label),
                    completed: j.completed,
                    total: j.total,
                    stage: None,
                    elapsed_secs: j.started.elapsed().as_secs_f64(),
                    finished: true,
                    outcome: Some(outcome),
                    output: j.output.as_deref(),
                });
            }
            let data = JobsStripData {
                rows: &rows,
                expanded: self.activity_expanded,
            };
            match jobs::show(ui, &p, &data) {
                Some(JobStripAction::Cancel(id)) => {
                    self.bridge.cancel_job(id);
                    // Cancelling either leg of "Track both directions"
                    // discards the WHOLE operation (the Terminal handler
                    // drops every held result — nothing lands alone).
                    if let Some(pending) = self.pending_both.as_ref() {
                        let ids = [pending.fwd_job, pending.bwd_job];
                        if ids.contains(&id) {
                            for other in ids {
                                self.bridge.cancel_job(other);
                            }
                        }
                    }
                    self.toast("Cancelling…", ToastKind::Warn);
                }
                Some(JobStripAction::ToggleExpand) => {
                    self.activity_expanded = !self.activity_expanded;
                }
                Some(JobStripAction::Reveal(path)) => {
                    reveal_in_file_manager(&path);
                }
                Some(JobStripAction::RetryAnalysis) => {
                    self.jobs.retain(|j| j.finished.is_none());
                    self.start_analysis();
                }
                Some(JobStripAction::DismissFinished) => {
                    self.jobs.retain(|j| j.finished.is_none());
                }
                None => {}
            }
        });
    }

    /// The tool rail (the row above the canvas): the Select and Draw tools
    /// with a visible on state, the Snap toggle, and — separated at the right
    /// edge — the overlay (boxes) and Redaction preview switches so "hide
    /// boxes" can never be confused with "disable redaction". The rail also
    /// states what is drawn on the video (overlays off, or masks on this
    /// frame), so nothing needs to sit over the footage itself.
    fn draw_tool_rail(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        let masks_here = self
            .observations_here()
            .iter()
            .filter(|o| o.mask.is_some())
            .count();
        let key = |modifiers, key| kit::shortcut(ctx, modifiers, key);
        let select_tip = format!(
            "Click a box to select it; drag to move, use the handles to resize ({})",
            key(egui::Modifiers::NONE, egui::Key::V)
        );
        let draw_tip = format!(
            "Draw a new box on the video; it snaps to the object ({})",
            key(egui::Modifiers::NONE, egui::Key::B)
        );
        let preview_tip = format!(
            "Show the redacted picture, as the exported video will look ({})",
            key(egui::Modifiers::NONE, egui::Key::R)
        );
        egui::TopBottomPanel::top("tool-rail")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(0, tokens::SPACE_S as i8)),
            )
            .show(ctx, |ui| {
                kit::top_hairline(ui, &p);
                if self.result_mode {
                    self.result_rail_row(ui, &p);
                    return;
                }
                ui.horizontal(|ui| {
                    ui.add_space(tokens::SPACE_M);
                    if kit::button(ui, "Select")
                        .icon(kit::Icon::Select)
                        .toggle(self.canvas.tool == Tool::Select)
                        .tooltip(&select_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        self.canvas.tool = Tool::Select;
                    }
                    // Active tool: the class and the snap toggle sit right next
                    // to it while drawing.
                    let draw_active = self.canvas.tool == Tool::DrawBox;
                    if kit::button(ui, "Draw box")
                        .icon(kit::Icon::DrawBox)
                        .toggle(draw_active)
                        .tooltip(&draw_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        self.canvas.tool = Tool::DrawBox;
                    }
                    if draw_active {
                        egui::ComboBox::from_id_salt("draw-class")
                            .selected_text(self.class_map.name(self.draw_class).unwrap_or("?"))
                            .width(96.0)
                            .show_ui(ui, |ui| {
                                for (i, name) in self.class_map.names().iter().enumerate() {
                                    if ui
                                        .selectable_label(self.draw_class.0 == i as u8, name)
                                        .clicked()
                                    {
                                        self.draw_class = ClassId(i as u8);
                                    }
                                }
                            });
                        // Automatic box snapping is an opt-out product default.
                        if ui.checkbox(&mut self.auto_snap, "Snap").changed() {
                            log::info!("auto-snap {}", if self.auto_snap { "on" } else { "off" });
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(tokens::SPACE_M);
                        // The REDACTION PREVIEW switch: renders the actual
                        // composited output instead of the raw frame.
                        let preview_on = self.preview_redaction;
                        if kit::button(ui, "Redaction preview")
                            .icon(kit::Icon::Mosaic)
                            .toggle(preview_on)
                            .tooltip(&preview_tip)
                            .ui(ui, &p)
                            .clicked()
                        {
                            self.preview_redaction = !preview_on;
                            self.requested_image = None;
                        }
                        // Dense footage first: box identity labels follow the
                        // selection and the pointer; every label is opt-in.
                        ui.checkbox(&mut self.show_all_labels, "All labels")
                            .on_hover_text(
                                "Name every box (off: only the selected and hovered boxes)",
                            );
                        // The eye controls ONLY annotation visibility — it
                        // never changes what gets redacted or exported.
                        let boxes_resp = ui
                            .checkbox(&mut self.show_overlays, "Boxes")
                            .on_hover_text("Show or hide the boxes (never affects the export)");
                        if boxes_resp.changed() {
                            self.requested_image = None;
                        }
                        // What is drawn on the video, stated here instead of
                        // over the picture.
                        if !self.show_overlays {
                            ui.label(tokens::faint("Overlays off", &p));
                        } else if masks_here > 0 {
                            ui.label(tokens::faint(
                                match masks_here {
                                    1 => "1 mask on this frame".to_owned(),
                                    n => format!("{n} masks on this frame"),
                                },
                                &p,
                            ));
                        }
                    });
                });
            });
    }

    /// The result first screen's rail row: the job outcome status at left,
    /// Edit annotations and the Redacted switch at right.
    fn result_rail_row(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let preview_tip = format!(
            "Show the redacted picture ({})",
            kit::shortcut(ui.ctx(), egui::Modifiers::NONE, egui::Key::R)
        );
        ui.horizontal(|ui| {
            ui.add_space(tokens::SPACE_M);
            // Status line from the REAL outcome + enabled classes.
            let status = match self.analysis_result.as_ref() {
                Some(crate::ui::dock::ResultOutcome::Succeeded) => {
                    if self.tracks.is_empty() {
                        crate::ui::dock::zero_detection_message(
                            &self.model_settings.detector.selected_classes,
                        )
                    } else {
                        "Auto-annotate complete".to_string()
                    }
                }
                Some(crate::ui::dock::ResultOutcome::Failed(_)) => "Auto-annotate failed".into(),
                Some(crate::ui::dock::ResultOutcome::Cancelled) => "Auto-annotate cancelled".into(),
                None => "Auto-annotate complete".to_string(),
            };
            let failed = matches!(
                self.analysis_result,
                Some(crate::ui::dock::ResultOutcome::Failed(_))
            );
            kit::status(ui, status, if failed { p.error } else { p.ok });

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(tokens::SPACE_M);
                // The way into editing.
                if kit::button(ui, "Edit annotations")
                    .tooltip("Leave the result view and adjust the boxes")
                    .ui(ui, p)
                    .clicked()
                {
                    self.result_mode = false;
                    self.dock.details_focus = false;
                }
                // The Redacted toggle: the result/preview switch.
                let preview_on = self.preview_redaction;
                if kit::button(ui, if preview_on { "Redacted" } else { "Original" })
                    .icon(kit::Icon::Mosaic)
                    .toggle(preview_on)
                    .tooltip(&preview_tip)
                    .ui(ui, p)
                    .clicked()
                {
                    self.preview_redaction = !preview_on;
                    self.requested_image = None;
                }
            });
        });
    }

    /// Transport row drawn INSIDE the central panel, directly under the
    /// canvas (the mock's `.transport`): step + play, real-PTS time, seek
    /// slider, distinctly named keyframe/issue jump groups.
    /// The transport: its OWN bottom panel, registered before the timeline
    /// panel so it claims the window's bottom edge first. egui measures the
    /// panel's content, so the reserved height is the REAL measured height
    /// of the whole row (buttons + labels + padding + separator) — the
    /// timeline can never paint into it and no transport target is
    /// partially hidden (painting, focus and hit-testing share one rect).
    fn draw_transport_panel(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        egui::TopBottomPanel::bottom("transport")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(0, tokens::SPACE_S as i8)),
            )
            .show(ctx, |ui| {
                kit::top_hairline(ui, &p);
                // One row, exactly one target each: the panel clips at its
                // own edge, so a control's visible bounds are its live
                // bounds.
                self.transport_row(ui, &p);
            });
    }

    fn transport_row(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let duration = self.source_info().map(|s| s.duration_seconds);
        let data = TransportData {
            playhead: self.playhead,
            frame_count: self.frame_count(),
            media_time: self.media_time_at(self.playhead),
            duration_seconds: duration,
            playing: self.playing,
            speed: self.speed,
            decoding: self.decoding,
            canvas_zoom: (self.canvas.zoom * 100.0).round() as u32,
        };
        let action = show_transport(ui, p, &data);
        if let Some(action) = action {
            self.handle_transport_action(action);
        }
    }

    fn handle_transport_action(&mut self, action: TransportAction) {
        match action {
            TransportAction::PlayPause => self.toggle_play(),
            TransportAction::StepBack => self.step(-1),
            TransportAction::StepForward => self.step(1),
            TransportAction::SetSpeed(s) => {
                self.speed = s;
                self.play_anchor = Some(PlayAnchor {
                    started: Instant::now(),
                    index: self.playhead,
                });
            }
            TransportAction::JumpPrevKeyframe => self.jump_keyframe(false),
            TransportAction::JumpNextKeyframe => self.jump_keyframe(true),
        }
    }

    /// The right dock: Tracks / Review tabs above the selected-track details
    /// (the single side panel of the redesign; replaces the old left track
    /// list + right inspector pair).
    fn draw_dock(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        egui::SidePanel::right("dock")
            .resizable(true)
            .default_width(300.0)
            // At the width limit the canvas stays the primary surface
            // (1024-wide windows keep ≥ 60% of the frame visible).
            .width_range(240.0..=(ctx.content_rect().width() * 0.4).clamp(280.0, 420.0))
            .min_width(240.0)
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(egui::Margin::symmetric(
                        tokens::SPACE_M as i8,
                        tokens::SPACE_S as i8,
                    )),
            )
            .show(ctx, |ui| {
                let selected_id = self.selected;
                let track = selected_id.and_then(|id| self.tracks.iter().find(|t| t.id == id));
                let is_manual = track.map(|t| t.is_manual()).unwrap_or(false);
                let obs_here = selected_id.and_then(|id| {
                    self.observations_here()
                        .iter()
                        .find(|o| o.track == id)
                        .cloned()
                });
                let caps = self.bridge.capabilities();
                let effect = self.model_settings.render.effect;
                let redaction_label = match effect {
                    crate::bridge::EffectUi::Blur => "Blur",
                    crate::bridge::EffectUi::Pixelate => "Pixelate",
                    crate::bridge::EffectUi::Blackout => "Blackout",
                };
                // The post-analysis FIRST SCREEN: the dock shows the result
                // panel (cloned outcome — the panel borrows only classes).
                let outcome = self.analysis_result.clone();
                let result = if self.result_mode {
                    outcome.map(|outcome| {
                        let duration_seconds = self.source_info().map(|s| s.duration_seconds);
                        crate::ui::dock::ResultPanel {
                            outcome,
                            classes: self.model_settings.detector.selected_classes.clone(),
                            tracks: self.tracks.len(),
                            revision: self
                                .project
                                .as_ref()
                                .map(|p| p.head_revision.0)
                                .unwrap_or(0),
                            duration_seconds,
                        }
                    })
                } else {
                    None
                };
                // Compact WINDOW (≈1024 wide): the inspector may fill the
                // dock; 1440×900 and wider keep the list+details layout.
                let compact = ctx.content_rect().width() < 1200.0;
                let data = DockData {
                    tracks: &self.tracks,
                    spans: &self.spans,
                    class_map: &self.class_map,
                    selected: self.selected,
                    hidden: &self.hidden,
                    playhead: self.playhead,
                    observation_here: obs_here.as_ref(),
                    suppressions: &self.suppressions,
                    caps: &caps,
                    masks_enabled: self.model_settings.masks_enabled,
                    redaction_label,
                    manual_track: is_manual,
                    compact,
                    result,
                };
                let mut dock = std::mem::take(&mut self.dock);
                let action = crate::ui::dock::show(ui, &mut dock, &p, &data);
                self.dock = dock;
                if let Some(a) = action {
                    self.apply_dock_action(a);
                }
            });
    }

    fn draw_central(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        // File drops land on the whole window; classify by extension.
        let dropped = dropped_file_path(ctx);
        let dropped_is_project = dropped.as_ref().is_some_and(|path| {
            path.extension()
                .map(|e| e.to_string_lossy().eq_ignore_ascii_case("blurcue"))
                .unwrap_or(false)
        });
        // No project: the centered Open target owns the window.
        if self.project.is_none() {
            let caps = self.bridge.capabilities();
            let det_variant = self.model_settings.detector.variant;
            let statuses = self.bridge.delivery_statuses();
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(p.surface))
                .show(ctx, |ui| {
                    // A drop acts immediately; the buttons open the dialogs.
                    let dropped_action = if dropped.is_some() {
                        Some(if dropped_is_project {
                            EmptyAction::DroppedProject
                        } else {
                            EmptyAction::DroppedVideo
                        })
                    } else {
                        None
                    };
                    match empty::show(ui, &p, dropped_action, &caps, det_variant, &statuses) {
                        Some(EmptyAction::OpenVideo) => self.open_video_dialog(),
                        Some(EmptyAction::DroppedVideo) => {
                            if let Some(path) = dropped {
                                self.open_video_at(&path);
                            }
                        }
                        Some(EmptyAction::OpenProject) => self.open_project_dialog(),
                        Some(EmptyAction::DroppedProject) => {
                            if let Some(path) = dropped {
                                self.open_project_at(&path);
                            }
                        }
                        Some(EmptyAction::SelectDetectorVariant(v)) => {
                            let mut next = self.bridge.settings();
                            next.detector.variant = v;
                            if let Err(e) = self.bridge.set_settings(next.clone()) {
                                self.toast(
                                    format!("Settings could not be saved: {e}"),
                                    ToastKind::Error,
                                );
                            } else {
                                self.model_settings = next;
                                self.refresh();
                            }
                        }
                        Some(EmptyAction::DownloadCoreModels(ids)) => {
                            let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
                            match self.bridge.request_pack_download(&refs) {
                                Ok(()) => self.toast(
                                    format!(
                                        "Downloading {}…",
                                        crate::ui::export::count(
                                            ids.len(),
                                            "model pack",
                                            "model packs"
                                        )
                                    ),
                                    ToastKind::Info,
                                ),
                                Err(e) => self.toast(
                                    format!("The download could not start: {e}"),
                                    ToastKind::Error,
                                ),
                            }
                        }
                        Some(EmptyAction::OpenModelSettings) => {
                            self.settings_page.last_category = Some(3);
                            self.open_settings_dialog(ctx);
                        }
                        None => {}
                    }
                });
            return;
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.canvas_surround))
            .show(ctx, |ui| {
                // The canvas fills the central panel: the transport and the
                // timeline own measured panels below it (never a hardcoded
                // reservation the row can overflow).
                let obs = self.canvas_observations();
                let mask_inspector = self.mask_inspector_payload();
                let images_ok = self.bridge.images_available();
                let preview_unavailable = !images_ok && !self.decoding;
                let texture = self.texture.as_ref();
                let frame_size = self
                    .source_info()
                    .map(|s| (s.display_width, s.display_height))
                    .unwrap_or((16, 9));
                // The refine-to-mask candidate overlays the video while the user
                // decides — only when the previewed frame is the displayed one
                // (the bitmap lives in that frame's pixel coordinates). The
                // silhouette texture is built lazily on first paint.
                if let Some(preview) = self.mask_preview.as_mut() {
                    if preview.overlay_texture.is_none() {
                        preview.overlay_texture =
                            Self::candidate_texture(ui.ctx(), &preview.candidate);
                    }
                }
                let mask_overlay = self.mask_preview.as_ref().and_then(|preview| {
                    let displayed = self
                        .displayed_frame
                        .unwrap_or(bridge::frame_key_at(self.playhead));
                    if displayed != preview.frame {
                        return None;
                    }
                    let c = &preview.candidate;
                    Some(MaskSilhouette {
                        texture: preview.overlay_texture.as_ref()?,
                        roi: NormalizedRect::new(
                            c.roi_x as f32 / c.frame_width.max(1) as f32,
                            c.roi_y as f32 / c.frame_height.max(1) as f32,
                            c.width as f32 / c.frame_width.max(1) as f32,
                            c.height as f32 / c.frame_height.max(1) as f32,
                        )
                        .expect("candidate roi rect"),
                    })
                });
                let data = CanvasData {
                    observations: &obs,
                    class_map: &self.class_map,
                    selected: self.selected,
                    show_overlays: self.show_overlays,
                    // Hover labels use the previous frame's pointer (one
                    // frame behind at worst; labels are advisory).
                    pointer_norm: self.canvas.last_pointer_norm,
                    show_all_labels: self.show_all_labels,
                    frame_size,
                    texture,
                    preview_unavailable,
                    // Snapping is automatic now: no pending-preview overlay.
                    snap_preview: None,
                    mask_overlay,
                };
                let mut canvas_state = std::mem::take(&mut self.canvas);
                canvas_state.mask_inspector = mask_inspector;
                let action = canvas::show(ui, &mut canvas_state, &p, &data);
                self.canvas = canvas_state;
                match action {
                    Some(CanvasAction::SelectTrack(id)) => {
                        // Clicking a box is an editing act: leave the result
                        // first screen, keep the frame, show the tracking
                        // controls (compact: inspector forward).
                        self.result_mode = false;
                        self.selected = Some(id);
                        self.dock.sync_defaults(self.playhead);
                        self.canvas.tool = Tool::Select;
                        self.dock.details_focus = true;
                        self.reveal_selected_lane();
                    }
                    Some(CanvasAction::Deselect) => self.selected = None,
                    Some(CanvasAction::CommitNewBox(rect)) => {
                        let frame = self.edit_frame();
                        let cmd = EditCommand::CreateManualTrack {
                            frame,
                            class: self.draw_class,
                            rect,
                        };
                        // Keep DrawBox mode sticky (CVAT/Label Studio parity:
                        // Esc or V returns to Select).
                        self.commit_canvas_edit(cmd, "Box drawn");
                    }
                    Some(CanvasAction::CommitMove(track, rect)) => {
                        self.commit_canvas_edit(
                            EditCommand::SetObservationRect {
                                track,
                                frame: self.edit_frame(),
                                rect,
                            },
                            "Box moved",
                        );
                    }
                    Some(CanvasAction::CommitResize(track, rect)) => {
                        self.commit_canvas_edit(
                            EditCommand::SetObservationRect {
                                track,
                                frame: self.edit_frame(),
                                rect,
                            },
                            "Box resized",
                        );
                    }
                    None => {}
                }
            });
    }

    /// The timeline: its own panel spanning the FULL window width (the dock
    /// stops above it), with vertically scrollable, click-selectable lanes.
    fn draw_timeline_panel(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        // Splitter travel is CONSTRAINED against the window: the ruler and
        // the lane band must survive at their limits while the canvas keeps
        // enough room to stay the review surface (1024×700: max ≈ 45% of
        // the height, never under the 120 px minimum).
        let timeline_max = (ctx.content_rect().height() * 0.45).clamp(160.0, 420.0);
        // Default height scales with the window; the timeline spans the
        // FOOTAGE column only (the dock is full height), so it no longer
        // competes with the inspector for vertical space.
        let timeline_default = (ctx.content_rect().height() * 0.30).clamp(120.0, 210.0);
        egui::TopBottomPanel::bottom("timeline")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::same(0)),
            )
            .resizable(true)
            .default_height(timeline_default)
            .min_height(120.0)
            .max_height(timeline_max)
            .show(ctx, |ui| {
                // Lazy thumbnail requests for the visible window (bounded
                // batch per frame; replies matched by slot in the drain).
                if self.timeline.thumbs.enabled && self.frame_count() > 0 {
                    let view = self
                        .timeline
                        .view
                        .unwrap_or(crate::ui::models::TimelineView::new(0, 16));
                    let visible = (
                        view.first_index,
                        view.first_index
                            .saturating_add(view.frames_visible.saturating_sub(1)),
                    );
                    for slot in self.timeline.thumbs.drain_requests(
                        visible,
                        self.playhead,
                        self.frame_count(),
                    ) {
                        self.thumb_tag += 1;
                        self.bridge.request_image(
                            bridge::frame_key_at(slot),
                            ImageKind::Thumbnail { slot },
                            self.thumb_tag,
                        );
                    }
                }
                let timeline_data = TimelineData {
                    frame_count: self.frame_count(),
                    playhead: self.playhead,
                    lanes: &self.lanes,
                    suppressions: &self.suppressions,
                    selected: self.selected,
                    keyframes: &self.keyframes,
                    updating_spans: &self.updating_spans,
                    stale_spans: &self.stale,
                    times: &self.times,
                };
                let mut timeline_state = std::mem::take(&mut self.timeline);
                let action = timeline::show(ui, &mut timeline_state, &p, &timeline_data);
                self.timeline = timeline_state;
                match action {
                    Some(TimelineAction::Seek(idx)) => self.set_playhead(idx),
                    Some(TimelineAction::SelectTrack(id)) => {
                        // Clicking a lane selects the same track everywhere
                        // (canvas, dock, timeline share one selection) and
                        // leaves the result first screen.
                        self.result_mode = false;
                        self.selected = Some(id);
                        self.dock.sync_defaults(self.playhead);
                        self.dock.details_focus = true;
                        self.reveal_selected_lane();
                    }
                    Some(TimelineAction::KeyframeJump(frame, id)) => {
                        // Clicking a keyframe glyph jumps to its TRUE frame
                        // and selects its track (glyph clicks take precedence
                        // over the lane's plain select).
                        self.result_mode = false;
                        if self.selected != Some(id) {
                            self.selected = Some(id);
                            self.dock.sync_defaults(self.playhead);
                            self.dock.details_focus = true;
                            self.reveal_selected_lane();
                        }
                        self.set_playhead(frame);
                    }
                    None => {}
                }
            });
    }

    /// The ONE Settings page: draft edit with explicit Save (validated,
    /// committed to the bridge mirror) / Cancel / Escape. Opening snapshot
    /// the live mirror; a running job keeps its frozen start-time values.
    fn draw_settings_page(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let caps = self.bridge.capabilities();
        if let Some(rx) = &self.batch_probe_rx {
            match rx.try_recv() {
                Ok(Ok(report)) => {
                    if let Some(draft) = self.settings_page.draft.as_mut() {
                        draft.detector.max_batch_size = report.recommended.clamp(1, 64);
                    }
                    self.settings_page.batch_probe_running = false;
                    self.settings_page.batch_probe_note = Some(report.detail);
                    self.batch_probe_rx = None;
                }
                Ok(Err(err)) => {
                    self.settings_page.batch_probe_running = false;
                    self.settings_page.batch_probe_note =
                        Some(format!("Auto-detect failed: {err}"));
                    self.batch_probe_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.settings_page.batch_probe_running = false;
                    self.settings_page.batch_probe_note =
                        Some("Auto-detect probe stopped unexpectedly".into());
                    self.batch_probe_rx = None;
                }
            }
        }
        let mut page = std::mem::take(&mut self.settings_page);
        let statuses = self.bridge.delivery_statuses();
        // The same job the activity row shows, reflected here while Settings
        // is open (the approved design keeps one job surface).
        let job_note = self.jobs.iter().find(|j| j.finished.is_none()).map(|j| {
            format!(
                "{} · {} ({})",
                j.kind.as_str(),
                j.label,
                j.kind.stage_label()
            )
        });
        let action =
            crate::ui::settings::show(ctx, &mut page, &p, &caps, &statuses, job_note.as_deref());
        self.settings_page = page;
        match action {
            Some(crate::ui::settings::SettingsAction::Save(settings, appearance)) => {
                match self.bridge.set_settings(settings.clone()) {
                    Ok(()) => {
                        self.model_settings = settings.clone();
                        // Editor defaults take effect for THIS session too
                        // (the tool-rail toggles stay live overrides).
                        self.auto_snap = settings.editor.snap_new_boxes;
                        // The appearance choice was previewing live; the
                        // save makes it durable (Cancel/Escape would have
                        // restored the original instead).
                        if let Some(pref) = appearance {
                            crate::ui::tokens::store_appearance(pref);
                        }
                        self.settings_page.open = false;
                        self.settings_page.error = None;
                        // Save closes the dialog: restore focus to the
                        // opener exactly like Escape does.
                        self.restore_focus_after_dialog(OwnedDialog::Settings, ctx);
                        self.toast("Settings saved. New jobs use them", ToastKind::Info);
                    }
                    Err(e) => {
                        // The draft stays open with every edit intact; the
                        // previous settings remain authoritative everywhere.
                        self.settings_page.open = true;
                        self.toast(
                            format!(
                                "Settings were not saved: {e}. Your changes are still in the dialog"
                            ),
                            ToastKind::Error,
                        );
                    }
                }
            }
            Some(crate::ui::settings::SettingsAction::Discard) => {
                // The appearance draft previewed live: restore what the
                // dialog OPENED with (same rules as every other draft).
                if let Some(ap) = self.settings_page.appearance {
                    crate::ui::tokens::set_appearance(ctx, ap.original);
                }
                self.settings_page.draft = None;
                self.settings_page.open = false;
                self.settings_page.error = None;
                // Cancel closes the dialog: restore focus to the opener
                // exactly like Escape does.
                self.restore_focus_after_dialog(OwnedDialog::Settings, ctx);
            }
            Some(crate::ui::settings::SettingsAction::DownloadPack(id)) => {
                if let Err(e) = self.bridge.request_pack_download(&[id.as_str()]) {
                    self.toast(
                        format!("The download could not start: {e}"),
                        ToastKind::Error,
                    );
                }
            }
            Some(crate::ui::settings::SettingsAction::CancelPackDownload(id)) => {
                self.bridge.cancel_pack_download(&id);
            }
            Some(crate::ui::settings::SettingsAction::ImportPackDir(id)) => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title(format!(
                        "Choose the verified {} pack folder",
                        crate::ui::models::pack_title(&id)
                    ))
                    .pick_folder()
                {
                    match self.bridge.import_pack_dir(&dir, &id) {
                        Ok(_) => {
                            self.refresh();
                            self.toast(
                                format!(
                                    "{} verified and installed",
                                    crate::ui::models::pack_title(&id)
                                ),
                                ToastKind::Info,
                            );
                        }
                        Err(e) => self.toast(
                            format!(
                                "{} could not be imported: {e}",
                                crate::ui::models::pack_title(&id)
                            ),
                            ToastKind::Error,
                        ),
                    }
                }
            }
            Some(crate::ui::settings::SettingsAction::Diagnostics) => {
                self.show_diagnostics = true;
                self.push_dialog(OwnedDialog::Diagnostics, self.ctx_focus());
            }
            Some(crate::ui::settings::SettingsAction::ProbeBatchSize(variant, device)) => {
                self.settings_page.batch_probe_running = true;
                self.settings_page.batch_probe_note = Some("Probing safe GPU batch size…".into());
                self.batch_probe_rx = Some(self.bridge.start_batch_size_probe(variant, device));
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            None => {}
        }
    }

    fn draw_diagnostics(&mut self, ctx: &egui::Context) {
        if !self.show_diagnostics {
            return;
        }
        let mut open = self.show_diagnostics;
        let p = Palette::of(ctx);
        let label = |text: &str| tokens::meta(text, &p);
        let mono = |text: String| tokens::mono(text);
        egui::Window::new("Diagnostics")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                let caps = self.bridge.capabilities();
                kit::section_label(ui, &p, "Build");
                egui::Grid::new("diag-grid").num_columns(2).show(ui, |ui| {
                    ui.label(label("App version"));
                    ui.label(env!("CARGO_PKG_VERSION"));
                    ui.end_row();
                    ui.label(label("Revision"));
                    ui.label(mono(
                        option_env!("BLURCUE_REVISION")
                            .unwrap_or("Unknown")
                            .to_owned(),
                    ));
                    ui.end_row();
                    ui.label(label("Platform"));
                    ui.label(format!("{} {}", caps.platform_os, caps.platform_arch));
                    ui.end_row();
                    ui.label(label("Provider"));
                    ui.label(mono(crate::ui::models::friendly_provider(
                        &caps.actual_provider,
                    )));
                    ui.end_row();
                    ui.label(label("Accelerated"));
                    ui.label(if caps.accelerated { "Yes" } else { "No" });
                    ui.end_row();
                    ui.label(label("Detector SHA-256"));
                    ui.monospace(&caps.model_sha256);
                    ui.end_row();
                    ui.label(label("Tracking pack"));
                    ui.label(if caps.tracking.available {
                        format!(
                            "{} ({})",
                            caps.tracking.pack_revision.clone().unwrap_or_default(),
                            caps.tracking
                                .pack_sha256
                                .as_deref()
                                .map(short_sha)
                                .unwrap_or_default()
                        )
                    } else {
                        format!(
                            "absent — {}",
                            caps.tracking
                                .unavailable_reason
                                .as_deref()
                                .unwrap_or("unknown")
                        )
                    });
                    ui.end_row();
                    ui.label(label("Mask pack"));
                    ui.label(if caps.segmentation.available {
                        format!(
                            "{} ({})",
                            caps.segmentation.pack_revision.clone().unwrap_or_default(),
                            caps.segmentation
                                .pack_sha256
                                .as_deref()
                                .map(short_sha)
                                .unwrap_or_default()
                        )
                    } else {
                        format!(
                            "absent — {}",
                            caps.segmentation
                                .unavailable_reason
                                .as_deref()
                                .unwrap_or("unknown")
                        )
                    });
                    ui.end_row();
                    if let Some(p) = &self.project {
                        ui.label(label("Document"));
                        ui.label(format!("{} ({})", p.document_id, p.path.display()));
                        ui.end_row();
                        ui.label(label("Source"));
                        ui.label(p.source.path.display().to_string());
                        ui.end_row();
                        ui.label(label("Head revision"));
                        ui.label(format!(
                            "{}",
                            self.bridge.head_revision().map(|r| r.0).unwrap_or(0)
                        ));
                        ui.end_row();
                        ui.label(label("Frames"));
                        ui.label(format!("{}", p.frame_count));
                        ui.end_row();
                        ui.label(label("Objects"));
                        ui.label(format!("{}", self.tracks.len()));
                        ui.end_row();
                    }
                });

                kit::section_label(ui, &p, "Editor latency (this session)");
                egui::Grid::new("latency-grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        let fmt = |v: Option<f64>| match v {
                            Some(x) => format!("{x:.1} ms"),
                            None => "—".into(),
                        };
                        ui.label(label("Drag frame, input to paint (p50 / p95)"));
                        ui.label(format!(
                            "{} / {} ({} samples while dragging)",
                            fmt(LatencyLog::p50(&self.latency.drag_frame_ms)),
                            fmt(LatencyLog::p95(&self.latency.drag_frame_ms)),
                            self.latency.drag_frame_ms.len()
                        ));
                        ui.end_row();
                        ui.label(label("Box snap (inference / total)"));
                        let snap_inf: Vec<f64> =
                            self.latency.snap.iter().map(|s| s.0 as f64).collect();
                        let snap_tot: Vec<f64> =
                            self.latency.snap.iter().map(|s| s.1 as f64).collect();
                        ui.label(format!(
                            "{} / {} (cold first, then warm; {} snaps)",
                            fmt(LatencyLog::p95(&snap_inf)),
                            fmt(LatencyLog::p95(&snap_tot)),
                            self.latency.snap.len()
                        ));
                        ui.end_row();
                        ui.label(label("Track walk (inference / total), p95"));
                        let walk_inf: Vec<f64> =
                            self.latency.walk.iter().map(|s| s.0 as f64).collect();
                        let walk_tot: Vec<f64> =
                            self.latency.walk.iter().map(|s| s.1 as f64).collect();
                        ui.label(format!(
                            "{} / {} ({} walks)",
                            fmt(LatencyLog::p95(&walk_inf)),
                            fmt(LatencyLog::p95(&walk_tot)),
                            self.latency.walk.len()
                        ));
                        ui.end_row();
                        ui.label(label("Edit to updated span (p50 / p95)"));
                        let spans: Vec<f64> = self
                            .latency
                            .edit_to_span
                            .iter()
                            .map(|s| *s as f64)
                            .collect();
                        ui.label(format!(
                            "{} / {} ({} retracks measured)",
                            fmt(LatencyLog::p50(&spans)),
                            fmt(LatencyLog::p95(&spans)),
                            self.latency.edit_to_span.len()
                        ));
                        ui.end_row();
                    });

                kit::section_label(ui, &p, "Effective settings");
                let s = self.bridge.settings();
                ui.add(egui::Label::new(tokens::mono_muted(
                    format!(
                        "Effect {} · blur {} px · pixelate {} px · CRF {}",
                        s.render.effect.as_str(),
                        s.render.blur_radius_px,
                        s.render.pixelate_block_px,
                        s.export.video_crf
                    ),
                    &p,
                )));
                ui.add(egui::Label::new(tokens::mono_muted(
                    format!(
                        "Classes {} · high {:.2} · low {:.2} · margin {:.2}",
                        s.detector.selected_classes.join(","),
                        s.detector.high_score_threshold,
                        s.detector.low_score_threshold,
                        s.detector.box_margin
                    ),
                    &p,
                )));

                kit::section_label(ui, &p, "Job history");
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .show(ui, |ui| {
                        egui::Grid::new("job-history")
                            .num_columns(5)
                            .striped(true)
                            .show(ui, |ui| {
                                for job in
                                    self.job_history.iter().rev().chain(self.jobs.iter().rev())
                                {
                                    ui.label(mono(format!("#{}", job.id)));
                                    ui.label(mono(job.kind.as_str().to_owned()));
                                    ui.label(job.label.clone());
                                    ui.label(mono(format!(
                                        "{} / {}",
                                        job.completed,
                                        job.total
                                            .map(|t| t.to_string())
                                            .unwrap_or_else(|| "?".into())
                                    )));
                                    ui.label(match &job.finished {
                                        Some(JobOutcomeUi::Completed(r)) => {
                                            crate::ui::export::count(
                                                r.frames_written,
                                                "frame written",
                                                "frames written",
                                            )
                                        }
                                        Some(JobOutcomeUi::Cancelled) => "Cancelled".into(),
                                        Some(JobOutcomeUi::Failed(e)) => format!("Failed: {e}"),
                                        None => format!(
                                            "Running {:.0} s",
                                            job.started.elapsed().as_secs_f64()
                                        ),
                                    });
                                    ui.end_row();
                                }
                            });
                    });
            });
        self.show_diagnostics = open;
    }

    /// The toast: a neutral surface, a semantic dot, 180 ms fade and a 6 px
    /// rise in, a 200 ms fade out before it goes.
    fn draw_toast(&mut self, ctx: &egui::Context) {
        let Some(toast) = &self.toast else { return };
        let elapsed = toast.at.elapsed().as_secs_f64();
        if elapsed > TOAST_TTL {
            self.toast = None;
            return;
        }
        let p = Palette::of(ctx);
        let t_in = (elapsed / 0.18).min(1.0);
        let t_out = ((TOAST_TTL - elapsed) / 0.2).min(1.0);
        let opacity = t_in.min(t_out) as f32;
        let rise = (1.0 - t_in as f32) * 6.0;
        let dot = match toast.kind {
            ToastKind::Info => p.accent,
            ToastKind::Warn => p.stale,
            ToastKind::Error => p.error,
        };
        egui::Area::new(egui::Id::new("toast"))
            .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -40.0 + rise])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_opacity(opacity);
                egui::Frame::new()
                    .fill(p.panel_elevated)
                    .stroke(egui::Stroke::new(1.0, p.divider))
                    .corner_radius(tokens::RADIUS_CONTROL as u8)
                    .inner_margin(egui::Margin::symmetric(
                        tokens::SPACE_L as i8,
                        tokens::SPACE_S as i8,
                    ))
                    .shadow(p.floating_shadow)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                            let (rect, _) = ui.allocate_exact_size(
                                egui::vec2(tokens::SPACE_S, tokens::SPACE_S),
                                egui::Sense::hover(),
                            );
                            ui.painter().circle_filled(rect.center(), 3.0, dot);
                            ui.add(egui::Label::new(
                                egui::RichText::new(&toast.message).color(p.text),
                            ));
                        });
                    });
            });
    }

    fn draw_export_dialog(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let source_video = self
            .source_info()
            .map(|s| s.path.clone())
            .unwrap_or_default();
        let geometry_summary = crate::ui::export::geometry_summary(
            self.geometry_obs_count,
            self.geometry_mask_count,
            self.suppressions.len(),
        );
        // Each exclusion names its object (with the class, for the class dot).
        let exclusions: Vec<crate::ui::export::ExclusionLine> = self
            .suppressions
            .iter()
            .map(|s| {
                let track = self.tracks.iter().find(|t| t.id == s.track);
                let class_name = track
                    .map(|t| self.class_map.name(t.class).unwrap_or("object"))
                    .unwrap_or("object")
                    .to_owned();
                let label = track
                    .map(|t| format_track_label(&class_name, t.id))
                    .unwrap_or_else(|| format!("Object #{}", s.track.0));
                crate::ui::export::ExclusionLine {
                    class_name,
                    label,
                    from: s.from.0,
                    to: s.to.0,
                }
            })
            .collect();
        let cx = ExportContext {
            project: self.project.as_ref(),
            source_video,
            settings: &self.model_settings,
            stale: &self.stale,
            retrack_in_flight: !self.updating_spans.is_empty(),
            geometry_summary: &geometry_summary,
            exclusions: &exclusions,
        };
        let mut dialog = std::mem::take(&mut self.export_dialog);
        let action = crate::ui::export::show(ctx, &mut dialog, &p, &cx);
        self.export_dialog = dialog;
        match action {
            Some(ExportDialogAction::Start(request)) => self.start_export(*request),
            Some(ExportDialogAction::CancelJob(id)) => {
                self.bridge.cancel_job(id);
                self.toast("Cancelling…", ToastKind::Warn);
            }
            Some(ExportDialogAction::RevealFile(path)) => {
                reveal_in_file_manager(&path);
            }
            Some(ExportDialogAction::JumpToFirstStale) => {
                // Select the first stale span's track and jump to its start;
                // the fix itself is the dock's Track action (or undo).
                if let Some(first) = self.stale.iter().min_by_key(|s| s.from) {
                    self.selected = Some(first.track);
                    self.dock.sync_defaults(first.from.0);
                    self.set_playhead(first.from.0);
                    self.reveal_selected_lane();
                }
            }
            None => {}
        }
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

impl<B: Bridge> eframe::App for BlurCueApp<B> {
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
        self.handle_shortcuts(ctx);
        self.advance_playback();
        self.pump_jobs();
        // Background presentation index: the timeline grows while the scan
        // runs; completion persists the index into the project.
        match self.bridge.poll_index() {
            crate::bridge::IndexPoll::Idle => {}
            crate::bridge::IndexPoll::Grew | crate::bridge::IndexPoll::Completed => {
                self.refresh();
                self.requested_image = None; // frame count may have changed
            }
            crate::bridge::IndexPoll::Repaired(explanation) => {
                // The stored timing disagreed with the source and was
                // rebuilt (edits untouched) — never a silent rewrite.
                self.refresh();
                self.requested_image = None;
                self.toast(
                    format!("{explanation}. Displayed times now follow the source"),
                    ToastKind::Warn,
                );
            }
            crate::bridge::IndexPoll::Failed(e) => {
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
        self.draw_export_dialog(ctx);
        self.handle_relink(ctx);
        self.handle_delivery(ctx);
        self.draw_settings_page(ctx);
        self.draw_diagnostics(ctx);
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

        // Keep animating while playing so PTS-driven playback advances.
        if self.playing || self.decoding || self.jobs.iter().any(|j| j.finished.is_none()) {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (unit tested)
// ---------------------------------------------------------------------------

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
