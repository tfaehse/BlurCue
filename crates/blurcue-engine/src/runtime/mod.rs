//! Engine runtime: the desktop app's in-process bridge to the engine.
//!
//! Threading model (nothing decode/composite-shaped runs on the UI thread):
//! - IMAGE WORKER — owns the engine's `PreviewSession` (source reader +
//!   composited preview). `request_image` posts a tagged request; the worker
//!   coalesces queued requests down to the newest, syncs the preview
//!   snapshot to the observed head revision, decodes/composites and sends
//!   the reply on `img_tx`. Replies carry tag, frame key, document id and
//!   document revision so stale results can be discarded end to end.
//! - INDEX WORKER — one cancellable forward decode
//!   (`crate::media_index`) recording real integer PTS + time base
//!   per presented frame, reporting partial times into a shared buffer as
//!   the index grows (play/step/seek work during the scan), a REAL job for
//!   progress reporting, and a typed error on failure (never an empty-vector
//!   success). The completed index is persisted into the open document's
//!   frame rows so a reopen never rescans.
//! - ANALYSIS WORKER — staged auto-annotate into the open document
//!   (`pipeline::analyze::run_auto_annotate_staged`): analyze a verified
//!   staging copy of the open project, then publish atomically on the UI
//!   thread with an intervening-edit check. No sibling database is ever
//!   created; failure/cancellation keeps the prior generation.
//!
//! What is REAL here today:
//! - document lifecycle through `crate::editor::EditorSession`
//!   (open, save-as, queries, edits with expected-base revisions, undo/redo);
//! - export jobs through `crate::pipeline` (`run_direct_export`,
//!   `run_reviewed_export`) with `CancelFlag` cancellation and live progress
//!   driven off the shared `PipelineTrace`;
//! - the frame-index pass (`Indexing` job), the image worker and staged
//!   analysis described above;
//! - capability/settings mirrors.

pub mod types;
pub use types::*;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use crate::EngineError;
use crate::editor::EditorSession;
use crate::pipeline::analyze as staged_pipeline;
use crate::pipeline::direct::{DirectExportOptions, run_direct_export};
use crate::pipeline::render::{RenderOptions, run_reviewed_export};
use crate::pipeline::{CancelFlag, PipelineTrace};
use blurcue_domain::{
    ClassMap, EditCommand, FrameIndex, FrameKey, MediaTime, NormalizedRect, Observation,
    RevisionId, SourceId, Suppression, Track, TrackId,
};

/// One pending image request as posted to the worker. The worker resolves it
/// against the document state it names (head revision + document id travel
/// with every reply for stale-result discard).
struct ImageRequest {
    tag: u64,
    kind: ImageKind,
    key: FrameKey,
    settings: Settings,
    head: RevisionId,
    document_id: String,
}

/// The image workers: one dedicated thread for interactive canvas frames
/// (coalesced to newest request) and a separate low-priority thread with its
/// own decoder for timeline thumbnails so thumbnail seeks never thrash or
/// starve playhead scrubbing.
struct ImageWorker {
    req_tx: mpsc::Sender<ImageRequest>,
    thumb_tx: mpsc::Sender<ImageRequest>,
    canvas_handle: Option<std::thread::JoinHandle<()>>,
    thumb_handle: Option<std::thread::JoinHandle<()>>,
}

impl ImageWorker {
    fn start(
        project_path: PathBuf,
        preview: crate::preview::PreviewSession,
        settings: Settings,
        img_tx: mpsc::Sender<ImageReply>,
    ) -> Self {
        let (req_tx, req_rx) = mpsc::channel();
        let canvas_tx = img_tx.clone();
        let canvas_handle = std::thread::Builder::new()
            .name("blurcue-preview-worker".into())
            .spawn(move || canvas_worker_loop(preview, req_rx, canvas_tx))
            .expect("spawn preview worker");

        let (thumb_tx, thumb_rx) = mpsc::channel();
        let thumb_handle = std::thread::Builder::new()
            .name("blurcue-thumb-worker".into())
            .spawn(move || thumb_worker_loop(project_path, settings, thumb_rx, img_tx))
            .expect("spawn thumbnail worker");

        Self {
            req_tx,
            thumb_tx,
            canvas_handle: Some(canvas_handle),
            thumb_handle: Some(thumb_handle),
        }
    }

    /// Close channels and join both preview/thumbnail worker threads so no
    /// transient SQLite read handle can race a Windows file swap.
    fn stop_and_join(mut self) {
        drop(self.req_tx);
        drop(self.thumb_tx);
        if let Some(h) = self.canvas_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.thumb_handle.take() {
            let _ = h.join();
        }
    }
}

/// Thumbnail target size: fit within `max_w` px wide, keep aspect ratio.
fn thumbnail_size(width: u32, height: u32, max_w: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (1, 1);
    }
    if width <= max_w {
        return (width, height);
    }
    let th = ((u64::from(height) * u64::from(max_w)) / u64::from(width)).max(1) as u32;
    (max_w, th)
}

/// Nearest-neighbour downsample of packed RGB8 (stride = width·3,
/// half-pixel sample centers — the same convention as the model
/// preprocessing). Bounded output by construction.
fn downsample_rgb(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Result<Vec<u8>, String> {
    let (sw, sh) = (
        usize::try_from(sw).map_err(|e| e.to_string())?,
        usize::try_from(sh).map_err(|e| e.to_string())?,
    );
    let (dw, dh) = (
        usize::try_from(dw).map_err(|e| e.to_string())?,
        usize::try_from(dh).map_err(|e| e.to_string())?,
    );
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err("empty thumbnail geometry".into());
    }
    if src.len() < sw * sh * 3 {
        return Err(format!(
            "thumbnail source {} B < {}x{}x3",
            src.len(),
            sw,
            sh
        ));
    }
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = ((y + 1) * sh / dh).saturating_sub(1).min(sh - 1);
        for x in 0..dw {
            let sx = ((x + 1) * sw / dw).saturating_sub(1).min(sw - 1);
            let s = (sy * sw + sx) * 3;
            let d = (y * dw + x) * 3;
            out[d] = src[s];
            out[d + 1] = src[s + 1];
            out[d + 2] = src[s + 2];
        }
    }
    Ok(out)
}

fn make_image_reply(
    req: &ImageRequest,
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    error: Option<String>,
) -> ImageReply {
    ImageReply {
        tag: req.tag,
        key: req.key,
        kind: req.kind,
        pixels,
        width,
        height,
        error,
        document_id: req.document_id.clone(),
        document_revision: req.head.0,
    }
}

fn canvas_worker_loop(
    mut preview: crate::preview::PreviewSession,
    req_rx: mpsc::Receiver<ImageRequest>,
    img_tx: mpsc::Sender<ImageReply>,
) {
    while let Ok(mut req) = req_rx.recv() {
        // Coalesce seek bursts: only the newest queued canvas request is serviced.
        while let Ok(newer) = req_rx.try_recv() {
            req = newer;
        }
        if let Err(e) = preview.sync_to_revision(req.head) {
            if img_tx
                .send(make_image_reply(
                    &req,
                    Vec::new(),
                    0,
                    0,
                    Some(e.to_string()),
                ))
                .is_err()
            {
                break;
            }
            continue;
        }
        let kind = if req.kind == ImageKind::Raw {
            crate::capabilities::PreviewKind::Raw
        } else {
            crate::capabilities::PreviewKind::Preview
        };
        let reply = match preview.frame_with(req.key, kind, &req.settings) {
            Ok(px) => make_image_reply(&req, px.pixels, px.width, px.height, None),
            Err(e) => make_image_reply(&req, Vec::new(), 0, 0, Some(e.to_string())),
        };
        if img_tx.send(reply).is_err() {
            break;
        }
    }
}

fn thumb_worker_loop(
    project_path: PathBuf,
    settings: Settings,
    thumb_rx: mpsc::Receiver<ImageRequest>,
    img_tx: mpsc::Sender<ImageReply>,
) {
    // Open the dedicated thumbnail reader lazily on the first request so
    // projects that never show thumbnails pay zero extra decoder cost.
    let mut preview: Option<crate::preview::PreviewSession> = None;
    while let Ok(req) = thumb_rx.recv() {
        let ImageKind::Thumbnail { slot } = req.kind else {
            continue;
        };
        if preview.is_none() {
            match crate::preview::PreviewSession::open(&project_path, settings.clone()) {
                Ok(p) => preview = Some(p),
                Err(e) => {
                    if img_tx
                        .send(make_image_reply(
                            &req,
                            Vec::new(),
                            0,
                            0,
                            Some(e.to_string()),
                        ))
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
            }
        }
        let p = preview.as_mut().expect("opened above");
        let _ = p.sync_to_revision(req.head);
        let reply = match p.frame_with(
            self::types::frame_key_at(slot),
            crate::capabilities::PreviewKind::Raw,
            &req.settings,
        ) {
            Ok(px) => {
                let (tw, th) = thumbnail_size(px.width, px.height, 160);
                match downsample_rgb(&px.pixels, px.width, px.height, tw, th) {
                    Ok(small) => make_image_reply(&req, small, tw, th, None),
                    Err(e) => make_image_reply(&req, Vec::new(), 0, 0, Some(e)),
                }
            }
            Err(e) => make_image_reply(&req, Vec::new(), 0, 0, Some(e.to_string())),
        };
        if img_tx.send(reply).is_err() {
            break;
        }
    }
}

/// Bookkeeping for an analysis job started by this bridge: the base revision
/// the result is pinned to and, once the staged pass succeeds, the staging
/// file awaiting publication into the open document.
#[derive(Clone)]
struct AnalysisJobState {
    base: RevisionId,
    staged: Option<PathBuf>,
}

pub struct EngineRuntime {
    session: Option<EditorSession>,
    info: Option<ProjectInfo>,
    /// Warm model workers (tracking + mask sessions opened once, reused
    /// across snaps/walks/refines; embeddings cached per frame). Reset on
    /// project switch and pack import.
    workers: crate::workers::Workers,
    /// The raw frame on screen, published by the canvas preview for the
    /// mask worker (masking the shown frame needs no second decode).
    shared_frames: crate::frame_share::RecentRawFrame,
    /// Image worker for the open document (None: no image path; the UI
    /// shows an explicit unavailable state).
    img_worker: Option<ImageWorker>,
    /// Reply channel of the image worker; workers hold cloned senders.
    img_tx: mpsc::Sender<ImageReply>,
    img_rx: mpsc::Receiver<ImageReply>,
    /// Presentation times for projects whose document has no frame index
    /// yet (fresh manual-box projects). Grown incrementally by the index
    /// worker; play/pause/step/seek work while it grows.
    times_shared: Arc<Mutex<Vec<MediaTime>>>,
    /// Final index result (typed error or the completed times) from the
    /// index worker, drained on the UI thread in `poll_index`.
    times_result_rx: Option<mpsc::Receiver<StoredIndexResult>>,
    /// Job id of the running frame-index pass (reported to the UI as a real
    /// job via [`Bridge::bridge_started_jobs`]).
    times_job: Option<u64>,
    /// The open document's stored index was checked (or built) once this
    /// session. The check demuxes the whole source; rerunning it on every
    /// poll looped "Complete → indexing → Complete" forever, so it runs
    /// once per document open and only re-runs when the workers reset
    /// (a different or content-swapped document).
    index_check_done: bool,
    /// Times length already reported through `poll_index` (`Grew` beats).
    index_reported_len: usize,
    /// Set when an analysis publish replaced the document content in place.
    document_reloaded: bool,
    /// One-shot failure queued by helper paths (e.g. a preview-session open
    /// failure), drained by `poll_index` so nothing fails silently.
    index_poll: IndexPoll,
    /// Analysis jobs this bridge started, by job id.
    analysis_jobs: BTreeMap<u64, AnalysisJobState>,
    jobs: BTreeMap<u64, RealJob>,
    next_job_id: u64,
    settings: UserSettings,
    /// Why the saved settings could not be loaded at startup (drained once
    /// by the UI and shown; never a silent fallback).
    settings_load_error: Option<String>,
    /// Model delivery service (download / import / atomic activation) over
    /// the embedded signed catalog. Created lazily on first use.
    delivery: Option<std::sync::Arc<crate::download::DeliveryService>>,
    /// In-flight editor jobs (snaps, walks, both-direction runs) with their
    /// pins; settles their results into the open document.
    editor_results: crate::session::EditorResults,
    /// Events queued behind an editor outcome (the job's Terminal), drained
    /// first by `poll_job_event`.
    editor_outbox: std::collections::VecDeque<(u64, JobEventUi)>,
    /// Per-user root for settings, model delivery/import and the capability
    /// report (`UserDirs::from_os()` in the app; a temp root in tests).
    user_dirs: crate::resources::UserDirs,
}

/// Live atomic progress source sampled directly on `poll_job_event` (no
/// background sleeping poller thread per job).
enum ProgressSource {
    DecodeTrace {
        trace: Arc<PipelineTrace>,
        total: Option<u64>,
    },
    AnalysisTrace {
        trace: Arc<PipelineTrace>,
        total: u64,
    },
    AtomicPair {
        done: Arc<AtomicU64>,
        total: Arc<AtomicU64>,
        stage: &'static str,
    },
    WalkSteps {
        fwd: Arc<AtomicU64>,
        bwd: Arc<AtomicU64>,
        total: Option<u64>,
    },
}

impl ProgressSource {
    fn sample(&self) -> (u64, Option<u64>, Option<String>) {
        match self {
            ProgressSource::DecodeTrace { trace, total } => {
                (trace.progress().frames_decoded(), *total, None)
            }
            ProgressSource::AnalysisTrace { trace, total } => {
                let progress = trace.progress();
                let forward_over =
                    progress.forward_done() || (*total > 0 && progress.frames_analyzed() >= *total);
                if forward_over {
                    let (backfill_done, backfill_total) = progress.backfill_tracks();
                    (
                        backfill_done,
                        (backfill_total > 0).then_some(backfill_total),
                        Some("Backfilling tracks".to_string()),
                    )
                } else {
                    (
                        progress.frames_analyzed(),
                        (*total > 0).then_some(*total),
                        None,
                    )
                }
            }
            ProgressSource::AtomicPair { done, total, stage } => {
                let t = total.load(Ordering::SeqCst);
                (
                    done.load(Ordering::SeqCst),
                    (t > 0).then_some(t),
                    Some((*stage).to_string()),
                )
            }
            ProgressSource::WalkSteps { fwd, bwd, total } => (
                fwd.load(Ordering::SeqCst) + bwd.load(Ordering::SeqCst),
                *total,
                None,
            ),
        }
    }
}

struct RealJob {
    cancel: CancelFlag,
    events: mpsc::Receiver<JobEventUi>,
    /// Kept so worker threads can clone a sender for this job.
    tx: mpsc::Sender<JobEventUi>,
    progress: Option<ProgressSource>,
    last_progress: Option<(u64, Option<u64>, Option<String>)>,
    finished: bool,
    /// The job's worker thread, joined on shutdown so a quit never cuts a
    /// job off mid-write.
    thread: Option<std::thread::JoinHandle<()>>,
}

impl RealJob {
    fn running(&self) -> bool {
        match &self.thread {
            Some(h) => !h.is_finished(),
            // Jobs without an own thread run on the warm workers and are
            // stopped through their cancel flag alone.
            None => false,
        }
    }
}

/// The user settings file (`settings.toml` under the user data dir, the
/// same file the CLI reads). Resolution order: `crate::settings` module docs.
fn settings_file_path(dirs: &crate::resources::UserDirs) -> std::path::PathBuf {
    dirs.settings_file()
}

/// Resolve the saved settings. A user file that exists but does not parse
/// is reported (the second value) and left untouched on disk; the app then
/// runs on the installed defaults until the user saves new settings.
fn load_saved_settings(dirs: &crate::resources::UserDirs) -> (UserSettings, Option<String>) {
    match UserSettings::resolve(dirs.root()) {
        Ok(s) => (s, None),
        Err(err) => {
            log::error!("saved settings unreadable ({err}); using installed defaults");
            let installed = UserSettings::resolve_installed()
                .expect("installed desktop.toml must parse (broken installation)");
            (installed, Some(err.to_string()))
        }
    }
}

fn persist_settings(
    dirs: &crate::resources::UserDirs,
    settings: &UserSettings,
) -> std::io::Result<()> {
    settings.save(&settings_file_path(dirs))
}

impl EngineRuntime {
    pub fn new() -> Self {
        Self::with_user_dirs(crate::resources::UserDirs::from_os())
    }

    /// Runtime whose settings, model delivery/import and capability report
    /// live under `user_dirs` (tests pass a temp root; no global state).
    pub fn with_user_dirs(user_dirs: crate::resources::UserDirs) -> Self {
        let (img_tx, img_rx) = mpsc::channel();
        // Warm the capability cache off-thread: the first report verifies the
        // installed packs (hundreds of MB) and must not stall the first frame.
        let warm_dirs = user_dirs.clone();
        std::thread::spawn(move || {
            let _ = crate::capabilities::report_in(
                &warm_dirs,
                "auto",
                crate::settings::DetectorVariantChoice::Auto,
            );
        });
        // Saved app defaults survive restarts (persisted on every Save).
        let (settings, settings_load_error) = load_saved_settings(&user_dirs);
        let shared_frames = crate::frame_share::RecentRawFrame::default();
        Self {
            session: None,
            info: None,
            workers: crate::workers::Workers::spawn(
                crate::DeviceChoice::Auto,
                shared_frames.clone(),
            ),
            shared_frames,
            img_worker: None,
            img_tx,
            img_rx,
            times_shared: Arc::new(Mutex::new(Vec::new())),
            times_result_rx: None,
            times_job: None,
            index_check_done: false,
            index_reported_len: 0,
            document_reloaded: false,
            index_poll: IndexPoll::Idle,
            analysis_jobs: BTreeMap::new(),
            jobs: BTreeMap::new(),
            next_job_id: 0,
            settings,
            settings_load_error,
            delivery: None,
            editor_results: crate::session::EditorResults::default(),
            editor_outbox: std::collections::VecDeque::new(),
            user_dirs,
        }
    }

    /// Whether mask probes for `track` pose a centre point (faces and plates;
    /// see `centre_point_for_class`).
    fn track_takes_centre_point(&self, track: TrackId) -> BridgeResult<bool> {
        let session = self.session()?;
        let classes = session.class_map().map_err(map_engine_err)?;
        let class = session
            .tracks()
            .map_err(map_engine_err)?
            .into_iter()
            .find(|t| t.id == track)
            .map(|t| t.class);
        Ok(class
            .and_then(|c| classes.name(c))
            .is_some_and(crate::pipeline::mask::centre_point_for_class))
    }

    fn session(&self) -> BridgeResult<&EditorSession> {
        self.session.as_ref().ok_or(BridgeError::NoProject)
    }

    fn session_mut(&mut self) -> BridgeResult<&mut EditorSession> {
        self.session.as_mut().ok_or(BridgeError::NoProject)
    }

    /// Presentation times: prefer the project's indexed frames; fall back to
    /// the growing background scan for fresh manual-box projects.
    fn times_or_fallback(&self) -> BridgeResult<Vec<MediaTime>> {
        let session = self.session()?;
        let doc_times = session.presentation_times(SINGLE_SOURCE)?;
        if !doc_times.is_empty() {
            return Ok(doc_times);
        }
        Ok(self.times_shared.lock().expect("times lock").clone())
    }

    /// Recreate the image worker for the (newly opened or content-swapped)
    /// document: fresh preview session, fresh pinned snapshot. The previous
    /// worker thread exits when its request channel closes.
    fn restart_image_worker(&mut self) {
        self.img_worker = None;
        let Some(path) = self.info.as_ref().map(|i| i.path.clone()) else {
            return;
        };
        let settings = self.settings.engine.clone();
        self.shared_frames.clear();
        match crate::preview::PreviewSession::open(&path, settings.clone()) {
            Ok(mut preview) => {
                preview.share_raw_frames(self.shared_frames.clone());
                self.img_worker = Some(ImageWorker::start(
                    path,
                    preview,
                    settings,
                    self.img_tx.clone(),
                ));
            }
            Err(e) => {
                // Surface through the same channel as indexing failures: a
                // project without a working preview path must say why.
                self.index_poll = IndexPoll::Failed(format!("preview session: {e}"));
            }
        }
    }

    /// Validation pass landed: rebuild the stored rows in place when the
    /// check disagreed (frame-indexed edits are keyed by presentation index
    /// and survive untouched); a matching index is left alone. The repair
    /// is loudly reported ([`IndexPoll::Repaired`]), never silent.
    fn finish_index_check(
        &mut self,
        check: Result<(crate::media_index::IndexCheck, Option<Vec<MediaTime>>), String>,
        job: Option<u64>,
    ) -> IndexPoll {
        // The validation job always terminates (it produced the check).
        let outcome = match &check {
            Ok((c, _)) if c.matches() => JobOutcomeUi::Completed(JobReceiptUi {
                kind: JobKindUi::Indexing,
                outputs: Vec::new(),
                output_sha256: Vec::new(),
                frames_written: c.stored_frames as u64,
                audio_packets_written: 0,
                revision: None,
                detector_schedule: None,
                project_label: None,
                job_tag: "frame index check".into(),
            }),
            Ok(_) => JobOutcomeUi::Completed(JobReceiptUi {
                kind: JobKindUi::Indexing,
                outputs: Vec::new(),
                output_sha256: Vec::new(),
                frames_written: 0,
                audio_packets_written: 0,
                revision: None,
                detector_schedule: None,
                project_label: None,
                job_tag: "frame index check (rebuild pending)".into(),
            }),
            Err(e) => JobOutcomeUi::Failed(e.clone()),
        };
        if let Some(id) = job {
            if let Some(record) = self.jobs.get_mut(&id) {
                let _ = record.tx.send(JobEventUi::Terminal { job: id, outcome });
            }
        }
        let Ok((check, fresh)) = check else {
            return IndexPoll::Failed(format!(
                "frame index check: {}",
                check.err().unwrap_or_default()
            ));
        };
        if check.matches() {
            // Nothing to do — the stored rows are trustworthy.
            return IndexPoll::Idle;
        }
        let explanation = check.explanation();
        // Reuse the fresh presentation times already scanned on the worker
        // thread instead of re-demuxing the entire video synchronously on the UI thread.
        let rebuilt = match fresh {
            Some(fresh_times) => self
                .session_mut()
                .and_then(|s| {
                    s.rebuild_presentation_times(SINGLE_SOURCE, &fresh_times)
                        .map_err(map_engine_err)
                })
                .map_err(|e| e.to_string()),
            None => Err("missing fresh presentation times from validation worker".into()),
        };
        match rebuilt {
            Ok(n) => {
                let mut v = self.times_shared.lock().expect("times lock");
                *v = Vec::new(); // poller refresh re-reads from the document
                drop(v);
                IndexPoll::Repaired(format!(
                    "{explanation} — rebuilt {n} frame row(s) from the source; edits untouched"
                ))
            }
            Err(e) => IndexPoll::Failed(format!("frame index rebuild failed: {e}")),
        }
    }

    /// Kick off (once) the background presentation-index pass that records
    /// real PTS for every presented frame, for projects without a document
    /// frame index (fresh manual-box projects). The pass is a REAL job —
    /// allocated here, incremental `Progress` beats while decoding, and a
    /// `Terminal` when the index lands (or fails).
    ///
    /// A project that already carries an index is VALIDATED against a
    /// fresh demux scan instead of rescanning blindly: a stored index that
    /// disagrees with the source binding (e.g. rows written from a
    /// synthetic timestamp approximation) is rebuilt from the real demuxed
    /// times in place — frame-indexed edits are keyed by presentation
    /// index and survive untouched. The rebuild is reported loudly
    /// ([`IndexPoll::Repaired`]), never silent.
    fn start_indexing_if_needed(&mut self) {
        if self.times_job.is_some() || self.times_result_rx.is_some() || self.index_check_done {
            return;
        }
        let Some(info) = self.info.as_ref() else {
            return;
        };
        // Stored rows? Then validate + repair-in-place (no rescan of the
        // shared buffer; the UI keeps the stored times until the check
        // lands). Otherwise run the normal build pass.
        let stored = self
            .session
            .as_ref()
            .and_then(|s| s.presentation_times(SINGLE_SOURCE).ok())
            .unwrap_or_default();
        let validating = !stored.is_empty();
        let video = info.source.path.clone();
        let id = self.allocate_job();
        self.times_job = Some(id);
        let (result_tx, result_rx) = mpsc::channel();
        self.times_result_rx = Some(result_rx);
        let job_tx = self.jobs[&id].tx.clone();
        let cancel = self.jobs[&id].cancel.clone();
        let shared = self.times_shared.clone();
        let handle = std::thread::spawn(move || {
            // Real presentation times, one forward demux (container scan
            // fast path; decode fallback only when the container is not
            // trustworthy). Partial times grow into the shared buffer (the
            // UI can play/step/seek while the index grows) and incremental
            // progress drives the indeterminate job bar.
            let mut shared_len = 0usize;
            let mut progress = |times: &[MediaTime], _decoded: u64| {
                if !validating && times.len() > shared_len {
                    let mut v = shared.lock().expect("times lock");
                    v.extend_from_slice(&times[shared_len..]);
                    shared_len = v.len();
                }
            };
            let result =
                crate::media_index::build_presentation_times(&video, &mut progress, &cancel);
            // Validation route: compare the fresh scan with the stored rows
            // and ship the check to the poller (which rebuilds when needed).
            if validating {
                let check = result.map(|fresh| {
                    let mut first_divergent = None;
                    for (i, (a, b)) in stored.iter().zip(fresh.iter()).enumerate() {
                        if a.pts != b.pts || a.time_base != b.time_base {
                            first_divergent = Some(i as u32);
                            break;
                        }
                    }
                    let c = crate::media_index::IndexCheck {
                        source_frames: fresh.len(),
                        stored_frames: stored.len(),
                        first_divergent,
                    };
                    let payload = if c.matches() { None } else { Some(fresh) };
                    (c, payload)
                });
                let _ = result_tx.send(StoredIndexResult::Check(check.map_err(|e| e.to_string())));
                return;
            }
            let frames = result.as_ref().map(|t| t.len()).unwrap_or(0) as u64;
            let outcome = match &result {
                Ok(times) => JobOutcomeUi::Completed(JobReceiptUi {
                    kind: JobKindUi::Indexing,
                    outputs: Vec::new(),
                    output_sha256: Vec::new(),
                    frames_written: times.len() as u64,
                    audio_packets_written: 0,
                    revision: None,
                    detector_schedule: None,
                    project_label: None,
                    job_tag: "frame index".into(),
                }),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(e.to_string()),
            };
            let _ = job_tx.send(JobEventUi::Terminal { job: id, outcome });
            let _ = frames; // carried on the receipt above
            let _ = result_tx.send(StoredIndexResult::Fresh(result));
        });
        self.attach_thread(id, handle);
    }
}

/// What the index worker hands back: a fresh index (build pass) or an
/// index check against the stored rows (validation pass).
enum StoredIndexResult {
    Fresh(Result<Vec<MediaTime>, EngineError>),
    Check(Result<(crate::media_index::IndexCheck, Option<Vec<MediaTime>>), String>),
}

impl Default for EngineRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for EngineRuntime {
    fn drop(&mut self) {
        // Cancelled jobs remove their own temp files; give them a moment.
        self.shutdown(std::time::Duration::from_secs(5));
        if let Some(worker) = self.img_worker.take() {
            worker.stop_and_join();
        }
    }
}

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

impl From<EngineError> for BridgeError {
    fn from(err: EngineError) -> Self {
        map_engine_err(err)
    }
}

/// One mask-probe request for the open document's source (the embedding key
/// covers source identity, frame, display transform and the pack revision —
/// never the prompt box, so different boxes on one frame share an encoder
/// run).
fn snap_request(
    info: &ProjectInfo,
    frame: FrameKey,
    rect: NormalizedRect,
    centre_point: bool,
) -> crate::pipeline::mask::MaskRefineRequest {
    crate::pipeline::mask::MaskRefineRequest {
        source: info.source.path.clone(),
        fingerprint: info.source.fingerprint.clone(),
        frame: FrameIndex(frame.index.0),
        rect,
        orientation: info.source.orientation,
        source_width: info.source.display_width,
        source_height: info.source.display_height,
        device: crate::DeviceChoice::Auto,
        project: Some(info.path.clone()),
        centre_point,
    }
}

fn map_engine_err(err: EngineError) -> BridgeError {
    match err {
        EngineError::StaleEdit { expected, head } => BridgeError::StaleEdit { expected, head },
        EngineError::Cancelled => BridgeError::Cancelled,
        EngineError::Job(m) => BridgeError::Job(m),
        EngineError::Config(m) => BridgeError::Job(m),
        EngineError::WorkerGone(m) => BridgeError::Job(m.to_owned()),
        e @ (EngineError::Resource(_)
        | EngineError::Catalog(_)
        | EngineError::Delivery(_)
        | EngineError::PackImport(_)) => BridgeError::Job(e.to_string()),
        EngineError::Media(m) => BridgeError::Media(m.to_string()),
        EngineError::Io(e) => BridgeError::Io(e.to_string()),
        EngineError::Project(p) => BridgeError::Project(p.to_string()),
        EngineError::Domain(d) => BridgeError::Job(d.to_string()),
        EngineError::Inference(i) => BridgeError::Job(i.to_string()),
        EngineError::StaleCoverage(ranges) => BridgeError::Job(format!("stale coverage: {ranges}")),
    }
}

/// The frame count the OPEN document reports right now (0 when unknown or
/// no project). Live queries beat the stale `ProjectInfo` snapshot: the
/// presentation index persists shortly after a video is opened, and job
/// totals frozen from the pre-index snapshot render as "123 / ?" forever.
fn live_frame_count(bridge: &EngineRuntime, source_path: &std::path::Path) -> u64 {
    let matches = bridge
        .info
        .as_ref()
        .is_some_and(|i| i.source.path == *source_path);
    if !matches {
        return 0;
    }
    bridge
        .session()
        .ok()
        .and_then(|s| s.frame_count(SINGLE_SOURCE).ok())
        .filter(|c| *c > 0)
        .unwrap_or(0)
}

fn receipt_to_ui(receipt: crate::jobs::JobReceipt) -> JobReceiptUi {
    JobReceiptUi {
        kind: match receipt.kind {
            crate::jobs::JobKind::DirectExport => JobKindUi::DirectExport,
            crate::jobs::JobKind::Analyze => JobKindUi::Analyze,
            crate::jobs::JobKind::Render => JobKindUi::Render,
            crate::jobs::JobKind::Propagation => JobKindUi::Propagation,
            crate::jobs::JobKind::LiveMask => JobKindUi::MaskRefine,
            crate::jobs::JobKind::MaskBatch => JobKindUi::MaskBatch,
        },
        outputs: receipt.outputs,
        output_sha256: receipt.output_sha256,
        frames_written: receipt.frames_written,
        audio_packets_written: receipt.audio_packets_written,
        revision: receipt.revision,
        job_tag: receipt.job_tag,
        detector_schedule: receipt.detector_schedule,
        project_label: None,
    }
}

// ---------------------------------------------------------------------------
// Analysis publication (staged auto-annotate; runs on the UI thread when the
// analysis job's Terminal event is drained)
// ---------------------------------------------------------------------------

impl EngineRuntime {
    /// Publish (or discard) the staged generation of an analysis job. The
    /// publish re-checks the base revision on the open document: an
    /// intervening edit makes the result stale — the staged copy is
    /// discarded, the prior generation kept, and the outcome reports it.
    fn publish_analysis_if_ready(&mut self, job: u64, outcome: JobOutcomeUi) -> JobOutcomeUi {
        let Some(state) = self.analysis_jobs.get(&job).cloned() else {
            return outcome;
        };
        let Some(staged) = state.staged else {
            // Failed/cancelled run: the engine already removed the staging
            // file; nothing to publish, prior generation untouched.
            return outcome;
        };
        // Stop and join preview/thumbnail workers BEFORE renaming over the
        // live `.blurcue` file so no transient read handle can block the swap
        // on Windows (`ERROR_SHARING_VIOLATION`).
        if let Some(worker) = self.img_worker.take() {
            worker.stop_and_join();
        }
        let publish_result = {
            let Some(session) = self.session.as_mut() else {
                return outcome;
            };
            session
                .publish_staged(&staged, state.base)
                .map_err(map_engine_err)
        };
        match publish_result {
            Ok(()) => {
                // Same path, same id, same revision — but different content.
                // The UI refreshes caches via `take_document_reloaded`; the
                // image worker needs a fresh session for the new generation.
                self.document_reloaded = true;
                self.restart_image_worker();
                outcome
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                EditorSession::discard_staged(&staged);
                self.restart_image_worker();
                JobOutcomeUi::Failed(format!(
                    "analysis superseded by your edits (rev {expected} -> {head}) — prior generation kept; run Auto-annotate again to refresh detections"
                ))
            }
            Err(e) => {
                EditorSession::discard_staged(&staged);
                self.restart_image_worker();
                JobOutcomeUi::Failed(format!("publish analysis: {e} — prior generation kept"))
            }
        }
    }
}

/// Remove job temp files left behind by an earlier BlurCue process that
/// died mid-job, next to `path` (a project or output file).
pub fn sweep_dir_of(path: &Path) {
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        crate::resources::sweep_stale_job_files(dir, STALE_JOB_FILE_AGE);
    }
}

/// Job temp files untouched for this long, from another process, are stale.
const STALE_JOB_FILE_AGE: std::time::Duration = std::time::Duration::from_secs(15 * 60);

fn source_info_from_session(session: &EditorSession) -> BridgeResult<SourceInfo> {
    let binding = session.source().map_err(map_engine_err)?;
    let tf = blurcue_domain::DisplayTransform::new(
        binding.orientation,
        binding.coded_width,
        binding.coded_height,
    );
    let (display_width, display_height) = tf.display_size();
    let hdr_tone_mapped = crate::resources::source_is_hdr(&binding.path);
    Ok(SourceInfo {
        path: binding.path,
        display_width,
        display_height,
        orientation: binding.orientation,
        time_base: binding.time_base,
        start_pts: binding.start_pts,
        fingerprint: binding.fingerprint,
        duration_seconds: binding.duration_seconds,
        hdr_tone_mapped,
    })
}

impl EngineRuntime {
    pub fn open_project(&mut self, path: &Path) -> BridgeResult<ProjectInfo> {
        sweep_dir_of(path);
        let session = EditorSession::open(path).map_err(map_engine_err)?;
        let head = session.head_revision().map_err(map_engine_err)?;
        let document_id = session.document_id().map_err(map_engine_err)?;
        let source = source_info_from_session(&session)?;
        let frame_count = session.frame_count(SINGLE_SOURCE).map_err(map_engine_err)?;
        self.session = Some(session);
        let info = ProjectInfo {
            path: path.to_path_buf(),
            document_id: document_id.0,
            head_revision: head,
            source,
            frame_count,
        };
        self.info = Some(info.clone());
        self.reset_workers();
        Ok(info)
    }

    pub fn create_project_for_video(
        &mut self,
        video: &Path,
        project_path: &Path,
    ) -> BridgeResult<ProjectInfo> {
        let session =
            EditorSession::create_from_video(project_path, video).map_err(map_engine_err)?;
        let head = session.head_revision().map_err(map_engine_err)?;
        let document_id = session.document_id().map_err(map_engine_err)?;
        let source = source_info_from_session(&session)?;
        // Fresh manual-box projects start with an empty frame index; the
        // index worker builds it in the background (cancellable, off the UI
        // thread) and persists it when complete.
        let frame_count = session.frame_count(SINGLE_SOURCE).unwrap_or(0);
        self.session = Some(session);
        let info = ProjectInfo {
            path: project_path.to_path_buf(),
            document_id: document_id.0,
            head_revision: head,
            source,
            frame_count,
        };
        self.info = Some(info.clone());
        self.reset_workers();
        Ok(info)
    }

    pub fn save_as(&mut self, dest: &Path) -> BridgeResult<ProjectInfo> {
        self.session()?.save_as(dest).map_err(map_engine_err)?;
        let mut info = self.info.clone().ok_or(BridgeError::NoProject)?;
        info.path = dest.to_path_buf();
        self.info = Some(info.clone());
        // The preview session resolves snapshots by project path: repoint it.
        self.restart_image_worker();
        Ok(info)
    }

    pub fn project(&self) -> Option<&ProjectInfo> {
        self.info.as_ref()
    }

    pub fn head_revision(&self) -> BridgeResult<RevisionId> {
        self.session()?.head_revision().map_err(map_engine_err)
    }

    pub fn tracks(&self) -> BridgeResult<Vec<Track>> {
        self.session()?.tracks().map_err(map_engine_err)
    }

    pub fn observations_at(&self, key: FrameKey) -> BridgeResult<Vec<Observation>> {
        self.session()?.observations_at(key).map_err(map_engine_err)
    }

    pub fn observations_for_track(&self, track: TrackId) -> BridgeResult<Vec<Observation>> {
        self.session()?
            .observations_for_track(track)
            .map_err(map_engine_err)
    }

    pub fn stale_spans(&self) -> BridgeResult<Vec<blurcue_domain::StaleSpan>> {
        self.session()?.stale_spans().map_err(map_engine_err)
    }

    pub fn suppressions(&self) -> BridgeResult<Vec<Suppression>> {
        self.session()?.suppressions().map_err(map_engine_err)
    }

    pub fn presentation_times(&self) -> BridgeResult<Vec<MediaTime>> {
        self.times_or_fallback()
    }

    pub fn frame_count(&self) -> BridgeResult<u64> {
        let session = self.session()?;
        let doc_count = session.frame_count(SINGLE_SOURCE).map_err(map_engine_err)?;
        if doc_count > 0 {
            return Ok(doc_count);
        }
        Ok(self.times_shared.lock().expect("times lock").len() as u64)
    }

    pub fn class_map(&self) -> BridgeResult<ClassMap> {
        self.session()?.class_map().map_err(map_engine_err)
    }

    /// Whether `track` may be snapped or refined to a mask (burned-in text
    /// keeps its box; see [`crate::overlay::class_takes_masks`]).
    pub fn track_takes_masks(&self, track: TrackId) -> BridgeResult<bool> {
        let session = self.session()?;
        let classes = session.class_map().map_err(map_engine_err)?;
        let class = session
            .tracks()
            .map_err(map_engine_err)?
            .into_iter()
            .find(|t| t.id == track)
            .map(|t| t.class);
        Ok(class
            .and_then(|c| classes.name(c))
            .is_none_or(crate::overlay::class_takes_masks))
    }

    fn require_mask_track(&self, track: TrackId) -> BridgeResult<()> {
        if self.track_takes_masks(track)? {
            Ok(())
        } else {
            Err(BridgeError::Job(
                "burned-in text keeps its box; masks don't apply to it".into(),
            ))
        }
    }

    pub fn mask(
        &self,
        id: blurcue_domain::track::MaskId,
    ) -> BridgeResult<Option<blurcue_domain::RoiMask>> {
        self.session()?.mask(id).map_err(map_engine_err)
    }

    pub fn probe_fingerprint(&self, path: &Path) -> BridgeResult<String> {
        crate::resources::probe_file_fingerprint(path).map_err(|e| BridgeError::Job(e.to_string()))
    }

    pub fn relink_source(
        &mut self,
        path: &Path,
        fingerprint: Option<&str>,
        relink_unverified: bool,
    ) -> BridgeResult<SourceInfo> {
        {
            let session = self.session_mut()?;
            session
                .relink_source(path, fingerprint, relink_unverified)
                .map_err(map_engine_err)?;
        }
        let source = source_info_from_session(self.session()?)?;
        if let Some(info) = self.info.as_mut() {
            info.source = source.clone();
        }
        Ok(source)
    }

    // ---- model delivery -------------------------------------------------------

    pub fn request_pack_download(&mut self, pack_ids: &[&str]) -> BridgeResult<()> {
        let service = self.delivery();
        for (_id, result) in service.request_all(pack_ids) {
            if let Err(e) = result {
                // An in-flight duplicate is success for the requesting UI.
                if !matches!(e, crate::download::DeliveryError::AlreadyInFlight(_)) {
                    return Err(BridgeError::Job(e.to_string()));
                }
            }
        }
        Ok(())
    }

    pub fn cancel_pack_download(&mut self, pack_id: &str) {
        self.delivery().cancel(pack_id);
    }

    pub fn poll_delivery_events(&mut self) -> Vec<DeliveryEventUi> {
        self.delivery()
            .poll_events()
            .into_iter()
            .filter_map(|event| match event {
                crate::download::DeliveryEvent::Started { pack_id } => {
                    Some(DeliveryEventUi::Started { pack_id })
                }
                crate::download::DeliveryEvent::FileProgress { .. }
                | crate::download::DeliveryEvent::PackProgress { .. } => {
                    None // progress is read via delivery_statuses(), not events
                }
                crate::download::DeliveryEvent::Verifying { pack_id } => {
                    Some(DeliveryEventUi::Verifying { pack_id })
                }
                crate::download::DeliveryEvent::Installed {
                    pack_id,
                    revision,
                    location,
                    bytes,
                } => {
                    log::info!("delivery: {pack_id} installed at {}", location.display());
                    Some(DeliveryEventUi::Installed {
                        pack_id,
                        revision,
                        bytes,
                    })
                }
                crate::download::DeliveryEvent::Failed {
                    pack_id,
                    stage,
                    message,
                } => Some(DeliveryEventUi::Failed {
                    pack_id,
                    stage: stage.to_owned(),
                    message,
                }),
                crate::download::DeliveryEvent::Cancelled { pack_id } => {
                    Some(DeliveryEventUi::Cancelled { pack_id })
                }
            })
            .collect()
    }

    pub fn delivery_statuses(&mut self) -> Vec<PackDeliveryStatusUi> {
        self.delivery().snapshot()
    }

    pub fn import_pack_dir(&mut self, dir: &Path, pack_id: &str) -> BridgeResult<CapabilitiesUi> {
        let catalog = crate::catalog::ModelCatalog::embedded();
        let pack = catalog
            .pack(pack_id)
            .ok_or_else(|| BridgeError::Job(format!("catalog has no pack {pack_id:?}")))?;
        crate::download::import_pack_dir(&self.user_dirs, dir, pack)
            .map_err(|e| BridgeError::Job(e.to_string()))?;
        self.workers.reset();
        Ok(self.capabilities())
    }

    pub fn apply_edit(
        &mut self,
        cmd: EditCommand,
        expected_base: RevisionId,
    ) -> BridgeResult<EditAck> {
        let outcome = self.session_mut()?.apply_edit(cmd, expected_base)?;
        let ack = EditAck {
            revision: outcome.revision,
            created_tracks: outcome.created_tracks,
            created_suppressions: outcome.created_suppressions,
        };
        if let Some(info) = self.info.as_mut() {
            info.head_revision = ack.revision;
        }
        Ok(ack)
    }

    pub fn undo(&mut self, expected_base: RevisionId) -> BridgeResult<RevisionId> {
        let outcome = self.session_mut()?.undo(expected_base)?;
        if let Some(info) = self.info.as_mut() {
            info.head_revision = outcome.revision;
        }
        Ok(outcome.revision)
    }

    pub fn redo(&mut self, expected_base: RevisionId) -> BridgeResult<RevisionId> {
        let outcome = self.session_mut()?.redo(expected_base)?;
        if let Some(info) = self.info.as_mut() {
            info.head_revision = outcome.revision;
        }
        Ok(outcome.revision)
    }

    // ---- async images --------------------------------------------------------

    pub fn images_available(&self) -> bool {
        self.img_worker.is_some()
    }

    pub fn request_image(&mut self, key: FrameKey, kind: ImageKind, tag: u64) {
        let Some(worker) = self.img_worker.as_ref() else {
            return;
        };
        let head = self
            .session()
            .and_then(|s| s.head_revision().map_err(map_engine_err))
            .unwrap_or(RevisionId(0));
        let document_id = self
            .info
            .as_ref()
            .map(|i| i.document_id.clone())
            .unwrap_or_default();
        let req = ImageRequest {
            tag,
            kind,
            key,
            settings: self.settings.engine.clone(),
            head,
            document_id,
        };
        match kind {
            ImageKind::Thumbnail { .. } => {
                let _ = worker.thumb_tx.send(req);
            }
            ImageKind::Raw | ImageKind::Preview => {
                let _ = worker.req_tx.send(req);
            }
        }
    }

    pub fn poll_image(&mut self) -> Option<ImageReply> {
        self.img_rx.try_recv().ok()
    }

    // ---- jobs -----------------------------------------------------------------

    pub fn start_direct_export(&mut self, opts: DirectExportUi) -> BridgeResult<u64> {
        sweep_dir_of(&opts.output_video);
        let engine_opts = DirectExportOptions {
            source: opts.source_video.clone(),
            output_video: opts.output_video.clone(),
            project_output: if opts.also_save_project {
                opts.project_output.clone()
            } else {
                None
            },
            settings: opts.settings.clone(),
            // The engine re-exports DeviceChoice, so the UI device picker
            // maps straight through (auto picks the best available
            // accelerator; cpu forces CPU box mode).
            detector_device: opts.device.device_choice(),
            caps: Default::default(),
            // The Complete mode's backward pass honors the SAME saved
            // reverse-pass policy Auto-annotate does (frozen at job start).
            backfill: opts.settings.backfill.options(),
        };

        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.job_tx(id);
        // Total for the determinate bar: the open project's frame count when
        // it matches the exported source (0 -> indeterminate). Live from the
        // open document, for the same reason as the analysis total: the info
        // snapshot predates a just-finished presentation-index persist.
        let total = self
            .info
            .as_ref()
            .filter(|i| i.source.path == opts.source_video)
            .map(|i| live_frame_count(self, &i.source.path))
            .unwrap_or(0);
        let trace = Arc::new(crate::pipeline::PipelineTrace::default());
        self.set_job_progress(
            id,
            ProgressSource::DecodeTrace {
                trace: Arc::clone(&trace),
                total: (total > 0).then_some(total),
            },
        );
        let handle = std::thread::spawn(move || {
            let outcome = match run_direct_export(engine_opts, cancel, trace) {
                Ok((receipt, _trace)) => JobOutcomeUi::Completed(receipt_to_ui(receipt)),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(map_engine_err(e).to_string()),
            };
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    pub fn start_reviewed_export(&mut self, opts: ReviewedExportUi) -> BridgeResult<u64> {
        sweep_dir_of(&opts.output_video);
        let engine_opts = RenderOptions {
            project_path: opts.project_path.clone(),
            output_video: opts.output_video.clone(),
            settings: opts.settings.clone(),
            caps: Default::default(),
        };
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.job_tx(id);
        let trace = Arc::new(PipelineTrace::default());
        let total = engine_total_frames(&engine_opts.project_path);
        self.set_job_progress(
            id,
            ProgressSource::DecodeTrace {
                trace: Arc::clone(&trace),
                total,
            },
        );
        let handle = std::thread::spawn(move || {
            let outcome = match run_reviewed_export(engine_opts, cancel, trace) {
                Ok(receipt) => JobOutcomeUi::Completed(receipt_to_ui(receipt)),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(map_engine_err(e).to_string()),
            };
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    pub fn start_mask_batch(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.job_tx(id);
        let project_path = info.path.clone();
        let frames_done = Arc::new(AtomicU64::new(0));
        let frames_total = Arc::new(AtomicU64::new(0));
        self.set_job_progress(
            id,
            ProgressSource::AtomicPair {
                done: Arc::clone(&frames_done),
                total: Arc::clone(&frames_total),
                stage: "Refining masks",
            },
        );
        let handle = std::thread::spawn(move || {
            let frames_done_cb = Arc::clone(&frames_done);
            let frames_total_cb = Arc::clone(&frames_total);
            let progress = move |p: crate::pipeline::mask_batch::BatchMaskProgress| {
                frames_total_cb.store(p.frames_total, Ordering::SeqCst);
                frames_done_cb.store(p.frames_done, Ordering::SeqCst);
            };
            let outcome = match crate::pipeline::mask_batch::run_batch_mask_refinement(
                &project_path,
                crate::DeviceChoice::Auto,
                cancel,
                Some(&progress),
            ) {
                Ok(receipt) => JobOutcomeUi::Completed(JobReceiptUi {
                    kind: JobKindUi::MaskBatch,
                    outputs: vec![project_path.clone()],
                    output_sha256: Vec::new(),
                    frames_written: receipt.boxes_masked,
                    audio_packets_written: 0,
                    revision: None,
                    detector_schedule: None,
                    project_label: None,
                    job_tag: format!(
                        "mask-batch-{}of{}-{}frames",
                        receipt.boxes_masked, receipt.boxes_total, receipt.frames_processed
                    ),
                }),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(map_engine_err(e).to_string()),
            };
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    /// Scan the open video for burned-in on-screen text (dashcam date,
    /// speed, GPS): delivers `OverlaysFound` with the regions to confirm.
    /// Nothing is changed until [`Self::redact_overlays`].
    pub fn start_overlay_scan(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.job_tx(id);
        let handle = std::thread::spawn(move || {
            let outcome =
                match crate::overlay::detect_overlays(&info.source.path, Some(&info.path), &cancel)
                {
                    Ok(found) => {
                        let regions: Vec<NormalizedRect> = found.iter().map(|r| r.rect).collect();
                        let n = regions.len() as u64;
                        let _ = tx.send(JobEventUi::OverlaysFound {
                            job: id,
                            document_id: info.document_id.clone(),
                            regions,
                        });
                        JobOutcomeUi::Completed(JobReceiptUi {
                            kind: JobKindUi::OverlayScan,
                            outputs: Vec::new(),
                            output_sha256: Vec::new(),
                            frames_written: n,
                            audio_packets_written: 0,
                            revision: None,
                            detector_schedule: None,
                            project_label: None,
                            job_tag: format!("overlay-scan-{n}"),
                        })
                    }
                    Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                    Err(e) => JobOutcomeUi::Failed(map_engine_err(e).to_string()),
                };
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    /// Redact confirmed burned-in text regions for the whole clip as one
    /// undoable edit (one "text" track per region, held over every frame).
    pub fn redact_overlays(
        &mut self,
        regions: &[NormalizedRect],
        expected_base: RevisionId,
    ) -> BridgeResult<EditAck> {
        let created = crate::overlay::redact_overlays(self.session_mut()?, regions, expected_base)?;
        let revision = self.session()?.head_revision().map_err(map_engine_err)?;
        if let Some(info) = self.info.as_mut() {
            info.head_revision = revision;
        }
        Ok(EditAck {
            revision,
            created_tracks: created,
            created_suppressions: Vec::new(),
        })
    }

    pub fn start_analysis(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        // Freeze the base revision NOW: the staged result is pinned to it and
        // an edit after submission makes the result stale.
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let opts = staged_pipeline::StagedAnalysisOptions {
            project_path: info.path.clone(),
            base_revision: base,
            settings: self.settings.engine.clone(),
            // The requested device from Settings (Automatic settles for the
            // measured-best provider; CPU forces CPU box mode).
            detector_device: self.settings.preferences.device.device_choice(),
            caps: Default::default(),
            // The saved offline-reverse policy (on by default: forward pass +
            // backward backfill in one job). Manual editing and per-job
            // opt-outs stay.
            backfill: self.settings.engine.backfill.options(),
        };
        let id = self.allocate_job();
        self.analysis_jobs
            .insert(id, AnalysisJobState { base, staged: None });
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let trace = Arc::new(crate::pipeline::PipelineTrace::default());
        // Total from the project (or the frame-index pass) when known; the
        // poller sends Progress for every frame the trace records until the
        // runner signals completion. Once the forward pass is over, the bar
        // switches to the BACKWARD BACKFILL stage (track k/n) instead of a
        // silent spinner — the phase processes every track that still lacks
        // its beginning and used to run without any feedback.
        // The frame count live from the OPEN document at submission. The
        // `info` snapshot was taken when the project was created/opened —
        // before the presentation-index persist on a brand-new video — so a
        // job submitted seconds later would otherwise pin total 0 and the
        // whole forward pass would run as "123 / ?" even though the
        // timeline already knows the real count.
        let total = live_frame_count(self, &info.source.path);
        self.set_job_progress(
            id,
            ProgressSource::AnalysisTrace {
                trace: Arc::clone(&trace),
                total,
            },
        );
        let handle = std::thread::spawn(move || {
            let mut staged_ready: Option<(PathBuf, u64, u32)> = None;
            let outcome = match staged_pipeline::run_auto_annotate_staged(opts, cancel, trace) {
                Ok(staged) => {
                    staged_ready = Some((
                        staged.staging_path.clone(),
                        staged.base_revision.0,
                        staged.generation,
                    ));
                    // The published project is the SAME file (one-project
                    // analysis; no sibling database).
                    JobOutcomeUi::Completed(JobReceiptUi {
                        kind: JobKindUi::Analyze,
                        outputs: vec![info.path.clone()],
                        output_sha256: Vec::new(),
                        frames_written: staged.frames_analyzed,
                        audio_packets_written: 0,
                        revision: Some(staged.base_revision.0),
                        detector_schedule: None,
                        project_label: None,
                        job_tag: format!("analyze-gen{}", staged.generation),
                    })
                }
                Err(e) => match map_engine_err(e) {
                    BridgeError::Cancelled => JobOutcomeUi::Cancelled,
                    other => JobOutcomeUi::Failed(other.to_string()),
                },
            };
            if let Some((staging_path, base_revision, generation)) = staged_ready {
                let _ = tx.send(JobEventUi::StagedReady {
                    job: id,
                    staging_path,
                    base_revision,
                    generation,
                });
            }
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    /// Tracker-driven walk on the warm track worker (UETrack-S pack
    /// required), pinned to (document, head revision) at submission. When
    /// the result arrives, `poll_job_event` drops it if the pin no longer
    /// matches, otherwise commits the boxes as ONE undoable
    /// `ApplyTrackingPatch`, and surfaces [`JobEventUi::EditorResult`].
    /// A `SpanRetrack` request (the automatic post-edit retrack) runs both
    /// directions on the worker and merges the boxes into a single patch.
    pub fn start_track_walk(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        request: WalkRequestUi,
    ) -> BridgeResult<u64> {
        let automatic = matches!(request, WalkRequestUi::SpanRetrack);
        let (job, pin) = self.spawn_track_walk(track, seed_frame, seed_rect, request)?;
        self.editor_results.register_walk(
            job,
            pin,
            track,
            FrameKey::new(SINGLE_SOURCE, seed_frame),
            automatic,
        );
        Ok(job)
    }

    /// "Track both directions": ONE call starting both walks from the same
    /// box, frame and base revision. The engine holds the legs until both
    /// settled and commits them as ONE undoable patch (surfaced as one
    /// [`JobEventUi::EditorResult`] on the leg that settles last). A
    /// cancelled or failed leg discards the whole run; cancelling either leg
    /// through [`Self::cancel_job`] cancels both. Fails while another
    /// both-direction run is pending (see [`Self::pending_both_directions`]).
    pub fn start_track_both(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        max_forward: u32,
        max_backward: u32,
    ) -> BridgeResult<crate::session::BothDirectionsJobs> {
        self.editor_results
            .ensure_both_idle()
            .map_err(|e| BridgeError::Job(e.to_string()))?;
        let forward = self.spawn_track_walk(
            track,
            seed_frame,
            seed_rect,
            WalkRequestUi::Forward {
                max_frames: max_forward,
                until_loss: false,
            },
        )?;
        let backward = match self.spawn_track_walk(
            track,
            seed_frame,
            seed_rect,
            WalkRequestUi::Backward {
                max_frames: max_backward,
                until_loss: false,
            },
        ) {
            Ok(leg) => leg,
            Err(e) => {
                // No half-run ever commits alone.
                self.cancel_job(forward.0);
                return Err(e);
            }
        };
        let jobs = crate::session::BothDirectionsJobs {
            forward: forward.0,
            backward: backward.0,
        };
        self.editor_results
            .register_both(
                jobs,
                forward.1,
                track,
                FrameKey::new(SINGLE_SOURCE, seed_frame),
            )
            .map_err(|e| BridgeError::Job(e.to_string()))?;
        Ok(jobs)
    }

    /// The pending "Track both directions" run, if any (its two leg jobs).
    pub fn pending_both_directions(&self) -> Option<crate::session::BothDirectionsJobs> {
        self.editor_results.pending_both()
    }

    /// Spawn one walk job (unregistered); returns the job and its pin.
    fn spawn_track_walk(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        request: WalkRequestUi,
    ) -> BridgeResult<(u64, crate::session::ResultPin)> {
        use crate::pipeline::retrack as walk;
        let automatic = matches!(request, WalkRequestUi::SpanRetrack);
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let pin = crate::session::ResultPin::of(self.session()?).map_err(map_engine_err)?;
        let base = pin.base;
        // Single SQL pass for tracks + other-track observations (avoids N+1 queries).
        let (target_class, target_end_frame, target_obs, target_suppressions, others) = {
            let session = self.session()?;
            let all_tracks = session.tracks().map_err(map_engine_err)?;
            let target = all_tracks
                .iter()
                .find(|t| t.id == track)
                .ok_or(BridgeError::UnknownTrack(track))?;
            let class_by_track: std::collections::HashMap<TrackId, blurcue_domain::ClassId> =
                all_tracks.iter().map(|t| (t.id, t.class)).collect();

            let mut others = std::collections::BTreeMap::new();
            for o in session
                .observations_except_track(track)
                .map_err(map_engine_err)?
            {
                if let Some(&class) = class_by_track.get(&o.track) {
                    others.entry(o.frame.index.0).or_insert_with(Vec::new).push(
                        crate::pipeline::retrack::OtherTrackBox {
                            track: o.track,
                            class,
                            rect: o.rect,
                            anchored: o.anchor.is_some(),
                        },
                    );
                }
            }
            let target_obs = session
                .observations_for_track(track)
                .map_err(map_engine_err)?
                .into_iter()
                .map(|o| {
                    (
                        o.frame.index.0,
                        walk::ObservationInfo {
                            rect: o.rect,
                            origin: o.origin,
                            anchor: o.anchor,
                            masked: o.mask.is_some(),
                        },
                    )
                })
                .collect();
            let target_suppressions = session
                .suppressions()
                .map_err(map_engine_err)?
                .iter()
                .filter(|s| s.track == track)
                .map(|s| (s.from.0, s.to.0))
                .collect();
            (
                target.class,
                target.end_frame().map(|f| f.0),
                target_obs,
                target_suppressions,
                others,
            )
        };
        let snapshot = walk::TrackSnapshot {
            track,
            source: SINGLE_SOURCE,
            class: target_class,
            observations: target_obs,
            suppressions: target_suppressions,
            end_frame: target_end_frame,
            others,
        };
        // The seed box must exist (the UI only offers tracking on a box).
        if snapshot.rect_at(seed_frame.0).is_none() {
            return Err(BridgeError::Job(format!(
                "no observation for track {0} at frame {1} — select the box to track from",
                track.0, seed_frame.0
            )));
        }
        // The automatic retrack never extends into unseen video: each side
        // is capped by the tracked extent (existing rows) within the span.
        // Explicit user walks keep the span bounds only.
        let retrack_frames = walk::span_retrack_frames(&snapshot, seed_frame);
        let policy = crate::tracking::RecoveryPolicy::from_settings(&self.settings.engine.recovery);
        let presentation_times = self
            .session()?
            .presentation_times(SINGLE_SOURCE)
            .unwrap_or_default();
        // Owned plan ingredients (moved into the job thread).
        let plan_of = move |forward: bool, max_frames: u32| walk::WalkPlan {
            source: info.source.path.clone(),
            track,
            source_id: SINGLE_SOURCE,
            seed_frame,
            seed_rect,
            direction: if forward {
                walk::WalkDirection::Forward { max_frames }
            } else {
                walk::WalkDirection::Backward { max_frames }
            },
            snapshot: snapshot.clone(),
            policy: policy.clone(),
            device: crate::DeviceChoice::Auto,
            // Manual walks have no size floor (the user asked for the span).
            min_accept_side_px: None,
            presentation_times: presentation_times.clone(),
        };

        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let workers = self.workers.clone();
        let max_span = crate::tracking::recovery::PROPAGATION_MAX_SPAN;
        let fwd_steps = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let bwd_steps = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let progress_total: Option<u64> = match request {
            WalkRequestUi::Forward { max_frames, .. }
            | WalkRequestUi::Backward { max_frames, .. } => Some(u64::from(max_frames)),
            WalkRequestUi::SpanRetrack => Some(u64::from(
                retrack_frames.0.min(max_span) + retrack_frames.1.min(max_span),
            )),
        };
        self.set_job_progress(
            id,
            ProgressSource::WalkSteps {
                fwd: Arc::clone(&fwd_steps),
                bwd: Arc::clone(&bwd_steps),
                total: progress_total,
            },
        );
        let handle = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let run_one = |forward: bool,
                           max_frames: u32|
             -> Result<
                (Vec<blurcue_domain::TrackingPatchBox>, Vec<String>, u64),
                BridgeError,
            > {
                let rx = workers
                    .submit_walk(
                        plan_of(forward, max_frames),
                        cancel.clone(),
                        Some(if forward {
                            fwd_steps.clone()
                        } else {
                            bwd_steps.clone()
                        }),
                    )
                    .map_err(map_engine_err)?;
                loop {
                    if cancel.is_cancelled() {
                        return Err(BridgeError::Cancelled);
                    }
                    match rx.recv_timeout(Duration::from_millis(100)) {
                        Ok(result) => {
                            let receipt = result.map_err(map_engine_err)?;
                            let text = receipt.stop_reason_text();
                            return Ok((receipt.accepted, vec![text], receipt.inference_ms));
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(BridgeError::Job("tracking worker stopped".into()));
                        }
                    }
                }
            };
            let outcome = (|| {
                let (mut boxes, stop_text, inference_ms) = match request {
                    WalkRequestUi::Forward { max_frames, .. } => run_one(true, max_frames)?,
                    WalkRequestUi::Backward { max_frames, .. } => run_one(false, max_frames)?,
                    WalkRequestUi::SpanRetrack => {
                        // Both directions from the updated seed outwards,
                        // bounded by the protected boundaries AND the tracked
                        // extent (existing rows only — the retrack never
                        // extends into unseen video). Zero eligible frames on
                        // either side is fine (abutting anchors).
                        let fwd = retrack_frames.0.min(max_span);
                        let bwd = retrack_frames.1.min(max_span);
                        let mut boxes = Vec::new();
                        let mut texts = Vec::new();
                        let mut inf = 0u64;
                        if fwd > 0 {
                            let (b, t, i) = run_one(true, fwd)?;
                            boxes = b;
                            texts = t;
                            inf = i;
                        }
                        if bwd > 0 {
                            let (b2, t2, i2) = run_one(false, bwd)?;
                            boxes.extend(b2);
                            texts.extend(t2);
                            inf += i2;
                        }
                        (boxes, texts, inf)
                    }
                };
                boxes.sort_by_key(|b| b.frame);
                Ok((boxes, stop_text, inference_ms))
            })();
            match outcome {
                Ok((boxes, stop_text, inference_ms)) => {
                    let _ = tx.send(JobEventUi::EditorRaw(crate::session::RawJobResult::walk(
                        boxes,
                        stop_text,
                        crate::session::ResultTiming {
                            inference_ms,
                            total_ms: started.elapsed().as_millis() as u64,
                        },
                    )));
                    let receipt = JobReceiptUi {
                        kind: JobKindUi::Propagation,
                        outputs: vec![],
                        output_sha256: Vec::new(),
                        frames_written: 0,
                        audio_packets_written: 0,
                        revision: Some(base.0),
                        detector_schedule: None,
                        project_label: None,
                        job_tag: format!(
                            "track{}-{}",
                            track.0,
                            if automatic { "retrack" } else { "walk" }
                        ),
                    };
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Completed(receipt),
                    });
                }
                Err(BridgeError::Cancelled) => {
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Cancelled,
                    });
                }
                Err(e) => {
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Failed(e.to_string()),
                    });
                }
            }
        });
        self.attach_thread(id, handle);
        Ok((id, pin))
    }

    /// Background box snap on the warm mask worker (EfficientViT-SAM-L0
    /// pack required), pinned at submission. A current result is committed
    /// by the engine as ONE undoable `SetObservationRect` (the mask's tight
    /// bounds as a BOX on the same keyframe) and surfaced as
    /// [`JobEventUi::EditorResult`]; a late result is dropped. An
    /// empty/failed snap keeps the drawn box and the Terminal event explains
    /// why.
    pub fn start_box_snap(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        self.require_mask_track(track)?;
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let pin = crate::session::ResultPin::of(self.session()?).map_err(map_engine_err)?;
        let request = snap_request(&info, frame, rect, self.track_takes_centre_point(track)?);
        let id = self.allocate_job();
        self.editor_results.register_snap(id, pin, track, frame);
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let workers = self.workers.clone();
        let handle = std::thread::spawn(move || {
            let rx = match workers.submit_snap(request, cancel.clone()) {
                Ok(rx) => rx,
                Err(e) => {
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Failed(map_engine_err(e).to_string()),
                    });
                    return;
                }
            };
            loop {
                if cancel.is_cancelled() {
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Cancelled,
                    });
                    return;
                }
                match rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(result) => {
                        let event = JobEventUi::EditorRaw(crate::session::RawJobResult::snap(
                            result.as_ref().ok().map(|snap| snap.rect),
                            crate::session::ResultTiming {
                                inference_ms: result.as_ref().map(|s| s.inference_ms).unwrap_or(0),
                                total_ms: result.as_ref().map(|s| s.total_ms).unwrap_or(0),
                            },
                        ));
                        let _ = tx.send(event);
                        let outcome = match result {
                            Ok(_) => JobOutcomeUi::Completed(JobReceiptUi {
                                kind: JobKindUi::MaskRefine,
                                outputs: vec![],
                                output_sha256: Vec::new(),
                                frames_written: 1,
                                audio_packets_written: 0,
                                revision: None,
                                detector_schedule: None,
                                project_label: None,
                                job_tag: format!("snap-f{}", frame.index.0),
                            }),
                            Err(e) => match map_engine_err(e) {
                                BridgeError::Cancelled => JobOutcomeUi::Cancelled,
                                other => JobOutcomeUi::Failed(other.to_string()),
                            },
                        };
                        let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        let _ = tx.send(JobEventUi::Terminal {
                            job: id,
                            outcome: JobOutcomeUi::Failed("mask worker stopped".into()),
                        });
                        return;
                    }
                }
            }
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    /// Explicit refine-to-mask probe on the warm mask worker: delivers
    /// `MaskReady` with the exact candidate (tight-packed by the engine);
    /// nothing is applied until the user accepts in the preview dialog.
    pub fn start_mask_refine(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        self.require_mask_track(track)?;
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let request = snap_request(&info, frame, rect, self.track_takes_centre_point(track)?);
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let workers = self.workers.clone();
        let document_id = info.document_id.clone();
        let handle = std::thread::spawn(move || {
            let rx = match workers.submit_refine(request, cancel.clone()) {
                Ok(rx) => rx,
                Err(e) => {
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Failed(map_engine_err(e).to_string()),
                    });
                    return;
                }
            };
            loop {
                if cancel.is_cancelled() {
                    let _ = tx.send(JobEventUi::Terminal {
                        job: id,
                        outcome: JobOutcomeUi::Cancelled,
                    });
                    return;
                }
                match rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(result) => {
                        match result {
                            Ok(candidate) => {
                                let _ = tx.send(JobEventUi::MaskReady {
                                    job: id,
                                    document_id,
                                    base_revision: base.0,
                                    track,
                                    frame,
                                    candidate,
                                });
                                let _ = tx.send(JobEventUi::Terminal {
                                    job: id,
                                    outcome: JobOutcomeUi::Completed(JobReceiptUi {
                                        kind: JobKindUi::MaskRefine,
                                        outputs: vec![],
                                        output_sha256: Vec::new(),
                                        frames_written: 1,
                                        audio_packets_written: 0,
                                        revision: None,
                                        detector_schedule: None,
                                        project_label: None,
                                        job_tag: format!("mask-f{}", frame.index.0),
                                    }),
                                });
                            }
                            Err(e) => {
                                let _ = tx.send(JobEventUi::Terminal {
                                    job: id,
                                    outcome: JobOutcomeUi::Failed(map_engine_err(e).to_string()),
                                });
                            }
                        }
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        let _ = tx.send(JobEventUi::Terminal {
                            job: id,
                            outcome: JobOutcomeUi::Failed("mask worker stopped".into()),
                        });
                        return;
                    }
                }
            }
        });
        self.attach_thread(id, handle);
        Ok(id)
    }

    pub fn poll_job_event(&mut self, job: u64) -> Option<JobEventUi> {
        if let Some(pos) = self.editor_outbox.iter().position(|(j, _)| *j == job) {
            let (_, event) = self.editor_outbox.remove(pos)?;
            if matches!(event, JobEventUi::Terminal { .. }) {
                if let Some(entry) = self.jobs.get_mut(&job) {
                    entry.finished = true;
                }
            }
            return Some(event);
        }
        let entry = self.jobs.get_mut(&job)?;
        if entry.finished {
            return None;
        }
        let ev = match entry.events.try_recv() {
            Ok(ev) => ev,
            Err(_) => {
                if let Some(src) = entry.progress.as_ref() {
                    let sample = src.sample();
                    if entry.last_progress.as_ref() != Some(&sample) {
                        entry.last_progress = Some(sample.clone());
                        return Some(JobEventUi::Progress {
                            job,
                            completed: sample.0,
                            total: sample.1,
                            stage: sample.2,
                        });
                    }
                }
                return None;
            }
        };
        match ev {
            // Internal: the staged pass finished; hold the staging file for
            // publication when the Terminal event is drained. Never surfaced.
            JobEventUi::StagedReady {
                job,
                staging_path,
                base_revision,
                generation,
            } => {
                if let Some(state) = self.analysis_jobs.get_mut(&job) {
                    state.staged = Some(staging_path);
                    state.base = RevisionId(base_revision);
                    let _ = generation; // carried on the receipt's job_tag
                } else {
                    // Unknown job (document switched mid-analysis): discard.
                    EditorSession::discard_staged(&staging_path);
                }
                None
            }
            // Snap / walk result: pin check, both-direction combine and
            // commit happen here, on the thread owning the session.
            JobEventUi::EditorRaw(raw) => {
                let settle = self
                    .editor_results
                    .on_result(job, raw, self.session.as_mut());
                self.apply_editor_settle(job, settle)
            }
            JobEventUi::Terminal { job, outcome } => {
                let outcome = self.publish_analysis_if_ready(job, outcome);
                self.analysis_jobs.remove(&job);
                let settle = self.editor_results.on_terminal(
                    job,
                    matches!(outcome, JobOutcomeUi::Completed(_)),
                    self.session.as_mut(),
                );
                let terminal = JobEventUi::Terminal { job, outcome };
                if let Some(event) = self.apply_editor_settle(job, settle) {
                    // The outcome goes first; the Terminal follows on the
                    // next poll (the job counts as finished from then on).
                    self.editor_outbox.push_back((job, terminal));
                    return Some(event);
                }
                if let Some(entry) = self.jobs.get_mut(&job) {
                    entry.finished = true;
                }
                Some(terminal)
            }
            other => Some(other),
        }
    }

    /// Carry out what settling an editor result asks for (cancel jobs,
    /// track the new head) and wrap its outcome event for the UI.
    fn apply_editor_settle(
        &mut self,
        job: u64,
        settle: crate::session::Settle,
    ) -> Option<JobEventUi> {
        for other in settle.cancel {
            self.cancel_job(other);
        }
        let result = settle.event?;
        if let crate::session::ResultOutcome::Applied(applied) = &result.outcome {
            if let Some(info) = self.info.as_mut() {
                info.head_revision = applied.revision;
            }
        }
        Some(JobEventUi::EditorResult { job, result })
    }

    fn attach_thread(&mut self, job: u64, handle: std::thread::JoinHandle<()>) {
        if let Some(entry) = self.jobs.get_mut(&job) {
            entry.thread = Some(handle);
        }
    }

    /// Jobs still running that the user started (the background frame-index
    /// pass is not counted: it is safe to stop at any time).
    pub fn running_user_jobs(&self) -> usize {
        self.jobs
            .iter()
            .filter(|(id, job)| Some(**id) != self.times_job && job.running())
            .count()
    }

    /// Cancel every running job and wait (up to `timeout`) for their threads
    /// to unwind, so staged outputs and staging projects are cleaned up by
    /// the jobs themselves. Returns true when every job finished in time.
    pub fn shutdown(&mut self, timeout: std::time::Duration) -> bool {
        for job in self.jobs.values() {
            if job.running() {
                job.cancel.cancel();
            }
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if !self.jobs.values().any(RealJob::running) {
                break;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        for job in self.jobs.values_mut() {
            if let Some(h) = job.thread.take() {
                let _ = h.join();
            }
        }
        true
    }

    /// Cancel a job. Cancelling either leg of a pending "Track both
    /// directions" run cancels both (nothing of it lands).
    pub fn cancel_job(&mut self, job: u64) {
        let sibling = self
            .editor_results
            .pending_both()
            .and_then(|both| both.sibling(job));
        for id in std::iter::once(job).chain(sibling) {
            if let Some(entry) = self.jobs.get_mut(&id) {
                if !entry.finished {
                    entry.cancel.cancel();
                }
            }
        }
    }

    pub fn bridge_started_jobs(&self) -> Vec<(u64, JobKindUi, String)> {
        // The frame-index pass — build OR stored-index validation (plan 5:
        // indexing is observable like any job).
        match self.times_job {
            Some(id) if self.jobs.get(&id).map(|j| !j.finished).unwrap_or(false) => {
                vec![(id, JobKindUi::Indexing, "frame index".into())]
            }
            _ => Vec::new(),
        }
    }

    pub fn capabilities(&self) -> CapabilitiesUi {
        let c = crate::capabilities::report_in(
            &self.user_dirs,
            "auto",
            self.settings.engine.detector.variant,
        );
        CapabilitiesUi {
            requested_provider: c.detector.requested,
            actual_provider: c.detector.actual_provider,
            accelerated: c.detector.accelerated,
            model_sha256: c.detector.model_sha256,
            detector_available: c.detector.available,
            tracking: c.tracking,
            segmentation: c.segmentation,
            platform_os: c.platform.os,
            platform_arch: c.platform.arch,
        }
    }

    pub fn poll_index(&mut self) -> IndexPoll {
        self.start_indexing_if_needed();
        // Final result from the index worker: persist the completed index
        // into the open document (reopen never rescans) and report — or,
        // for the validation pass, rebuild the stored rows in place when
        // they disagree with the demuxed source.
        if let Some(rx) = self.times_result_rx.as_ref() {
            if let Ok(result) = rx.try_recv() {
                let job = self.times_job.take();
                self.times_result_rx = None;
                self.times_job = None;
                // The one pass per open document has landed (built, checked,
                // or failed): never respawn it automatically — a repeat run
                // looped "Complete → indexing → Complete" forever.
                self.index_check_done = true;
                match result {
                    StoredIndexResult::Check(check) => {
                        return self.finish_index_check(check, job);
                    }
                    StoredIndexResult::Fresh(Ok(times)) => {
                        let persisted = self.session_mut().and_then(|s| {
                            s.persist_presentation_times(SINGLE_SOURCE, &times)
                                .map_err(map_engine_err)
                        });
                        match persisted {
                            Ok(_) => {
                                let mut v = self.times_shared.lock().expect("times lock");
                                *v = times;
                                self.index_reported_len = v.len();
                                return IndexPoll::Completed;
                            }
                            Err(e) => {
                                // The scan succeeded but persistence failed:
                                // the in-memory index still serves this
                                // session; the failure is reported.
                                return IndexPoll::Failed(format!("persist frame index: {e}"));
                            }
                        }
                    }
                    StoredIndexResult::Fresh(Err(EngineError::Cancelled)) => {
                        return IndexPoll::Idle;
                    }
                    StoredIndexResult::Fresh(Err(e)) => return IndexPoll::Failed(e.to_string()),
                }
            }
        }
        // Growth beats while the scan runs.
        let len = self.times_shared.lock().expect("times lock").len();
        if len > self.index_reported_len {
            self.index_reported_len = len;
            return IndexPoll::Grew;
        }
        let failed = std::mem::replace(&mut self.index_poll, IndexPoll::Idle);
        if matches!(failed, IndexPoll::Failed(_)) {
            return failed;
        }
        IndexPoll::Idle
    }

    pub fn take_document_reloaded(&mut self) -> bool {
        std::mem::replace(&mut self.document_reloaded, false)
    }

    pub fn settings(&self) -> UserSettings {
        self.settings.clone()
    }

    /// Why the saved settings could not be loaded at startup, once (the UI
    /// shows it; the app runs on the installed defaults meanwhile).
    pub fn take_settings_load_error(&mut self) -> Option<String> {
        self.settings_load_error.take()
    }

    pub fn start_batch_size_probe(
        &self,
        variant: self::types::DetectorVariantUi,
        device: self::types::DeviceChoiceUi,
    ) -> std::sync::mpsc::Receiver<Result<self::types::BatchProbeUi, String>> {
        let (tx, rx) = std::sync::mpsc::channel();
        let eng_device = match device {
            self::types::DeviceChoiceUi::Auto => crate::DeviceChoice::Auto,
            self::types::DeviceChoiceUi::Cpu => crate::DeviceChoice::Cpu,
        };
        std::thread::spawn(move || {
            let res = crate::diagnostics::probe_detector_batch_size(variant, eng_device)
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        rx
    }

    pub fn set_settings(&mut self, settings: UserSettings) -> BridgeResult<()> {
        // Persist atomically BEFORE the in-memory swap. A failed write keeps
        // the previous saved AND live settings (the caller keeps the draft
        // open and shows the error) — a half-applied settings change is
        // never silently accepted.
        persist_settings(&self.user_dirs, &settings).map_err(|e| {
            log::error!("settings persist failed: {e}");
            BridgeError::Io(format!("settings persist failed: {e}"))
        })?;
        self.settings = settings;
        Ok(())
    }

    pub fn analysis_generation(&self) -> BridgeResult<u64> {
        match self.session() {
            Ok(session) => Ok(u64::from(session.generation()?)),
            Err(_) => Ok(0), // no project: analysis never ran
        }
    }
}

impl EngineRuntime {
    /// The model delivery service (created lazily on first use; one per
    /// process, backed by the embedded signed catalog).
    fn delivery(&mut self) -> std::sync::Arc<crate::download::DeliveryService> {
        let user_dirs = &self.user_dirs;
        self.delivery
            .get_or_insert_with(|| crate::download::DeliveryService::app_default(user_dirs.clone()))
            .clone()
    }

    /// Clear per-document worker state (index + image worker + analysis
    /// bookkeeping + warm model sessions/embeddings), then start the workers
    /// for the freshly opened document.
    fn reset_workers(&mut self) {
        // Cancel any in-flight document-scoped index or analysis jobs before
        // dropping their handles so they don't keep burning CPU/VRAM or
        // holding file handles on the previous project.
        if let Some(id) = self.times_job.take() {
            self.cancel_job(id);
        }
        let analysis_ids: Vec<u64> = self.analysis_jobs.keys().copied().collect();
        for id in analysis_ids {
            self.cancel_job(id);
        }
        self.times_shared = Arc::new(Mutex::new(Vec::new()));
        self.times_result_rx = None;
        self.index_check_done = false;
        self.index_reported_len = 0;
        self.document_reloaded = false;
        self.analysis_jobs.clear();
        // A pending both-direction run belongs to the previous document.
        if let Some(both) = self.editor_results.abandon_both() {
            self.cancel_job(both.forward);
            self.cancel_job(both.backward);
        }
        // Warm model workers drop their sessions and cached embeddings:
        // stale inference state must never survive a project switch.
        self.workers.reset();
        self.restart_image_worker();
        self.start_indexing_if_needed();
    }

    fn allocate_job(&mut self) -> u64 {
        self.next_job_id += 1;
        let id = self.next_job_id;
        let (tx, rx) = mpsc::channel();
        self.jobs.insert(
            id,
            RealJob {
                cancel: CancelFlag::new(),
                events: rx,
                tx,
                progress: None,
                last_progress: None,
                finished: false,
                thread: None,
            },
        );
        id
    }

    fn set_job_progress(&mut self, id: u64, progress: ProgressSource) {
        if let Some(job) = self.jobs.get_mut(&id) {
            job.progress = Some(progress);
        }
    }

    fn job_tx(&self, id: u64) -> mpsc::Sender<JobEventUi> {
        self.jobs[&id].tx.clone()
    }
}

/// Total frame count for a project path (read through the engine session so
/// no project types are named here). Errors surface as `None` (spinner).
fn engine_total_frames(project_path: &Path) -> Option<u64> {
    let session = EditorSession::open(project_path).ok()?;
    session.frame_count(SourceId(1)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::EffectChoice;

    use crate::resources::UserDirs;

    #[test]
    fn mode_changes_and_reselection_never_touch_stored_values() {
        let mut s = Settings::default().detector;
        s.tile_size_px = 768;
        s.tile_overlap = 0.27;
        s.min_full_frame_dim = 1536;
        // Selecting Full frame only keeps the values.
        s.schedule_mode = self::types::ScheduleModeUi::FullFrameOnly;
        assert_eq!(
            s.view_schedule(),
            self::types::ViewScheduleUi::FullFrameOnly
        );
        assert_eq!(s.tile_size_px, 768);
        // Reselecting Automatic keeps the values (the reviewed regression:
        // it used to rebuild 640/0.15/1280).
        s.schedule_mode = self::types::ScheduleModeUi::Auto;
        assert_eq!(s.tile_size_px, 768);
        assert_eq!(s.tile_overlap, 0.27);
        assert_eq!(s.min_full_frame_dim, 1536);
        // Selecting the SAME mode again changes nothing.
        s.schedule_mode = self::types::ScheduleModeUi::Auto;
        assert_eq!(
            s.view_schedule(),
            self::types::ViewScheduleUi::Auto {
                tile_size_px: 768,
                tile_overlap: 0.27,
                min_full_frame_dim: 1536,
            }
        );
    }

    #[test]
    fn saved_settings_round_trip_through_the_real_file() {
        // The REAL load/persist paths against a temp user-data dir: what
        // Save writes, a restart reads back unchanged.
        let dir = std::env::temp_dir().join(format!(
            "blurcue-settings-rt-{}-{}/",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let dirs = UserDirs::at(&dir);
        let mut s = UserSettings::default();
        // The acceptance values, committed through the actual writer.
        s.engine.detector.tile_size_px = 768;
        s.engine.detector.tile_overlap = 0.27;
        s.engine.detector.min_full_frame_dim = 1536;
        persist_settings(&dirs, &s).expect("persist");
        let reloaded = load_saved_settings(&dirs).0;
        assert_eq!(reloaded.engine.detector.tile_size_px, 768);
        assert_eq!(reloaded.engine.detector.tile_overlap, 0.27);
        assert_eq!(reloaded.engine.detector.min_full_frame_dim, 1536);
        assert_eq!(
            reloaded.engine.detector.schedule_mode,
            self::types::ScheduleModeUi::Auto
        );
        // Full frame only + dormant values survive the same round trip.
        s.engine.detector.schedule_mode = self::types::ScheduleModeUi::FullFrameOnly;
        persist_settings(&dirs, &s).expect("persist full");
        let reloaded = load_saved_settings(&dirs).0;
        assert_eq!(
            reloaded.engine.detector.schedule_mode,
            self::types::ScheduleModeUi::FullFrameOnly
        );
        assert_eq!(
            reloaded.engine.detector.tile_size_px, 768,
            "dormant values kept"
        );
        assert_eq!(
            reloaded.engine.detector.view_schedule(),
            self::types::ViewScheduleUi::FullFrameOnly
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Jobs freeze a copy of the engine settings at submission: later
    /// settings edits cannot reach an in-flight job's copy.
    #[test]
    fn job_settings_are_frozen_at_submission() {
        let before = UserSettings::default();
        let job_a = before.engine.clone();
        let mut after = before.clone();
        after.engine.render.effect = self::types::EffectUi::Pixelate;
        after.engine.render.pixelate_block_px = 32;
        after.engine.export.video_crf = 30;
        let job_b = after.engine.clone();
        assert_eq!(job_a.render.effect, EffectChoice::Blur);
        assert_eq!(job_a.export.video_crf, 20);
        assert_eq!(job_b.render.effect, EffectChoice::Pixelate);
        assert_eq!(job_b.export.video_crf, 30);
    }

    /// A broken user settings file is reported, not silently replaced, and
    /// stays on disk until the user saves.
    #[test]
    fn broken_settings_file_is_reported() {
        let dir =
            std::env::temp_dir().join(format!("blurcue-settings-broken-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dirs = UserDirs::at(&dir);
        std::fs::write(settings_file_path(&dirs), "[render]\neffect = 3\n").unwrap();
        let mut bridge = EngineRuntime::with_user_dirs(dirs.clone());
        let err = bridge.take_settings_load_error().expect("error surfaced");
        assert!(err.contains("settings.toml"), "{err}");
        assert_eq!(bridge.take_settings_load_error(), None, "reported once");
        assert_eq!(
            bridge.settings(),
            UserSettings::resolve_installed().unwrap()
        );
        assert!(
            settings_file_path(&dirs).is_file(),
            "file left for the user"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_saved_before_box_shapes_still_load() {
        // settings.json written by older versions (the old UI mirror) has no
        // render.shape; it still loads through the real startup path.
        let dir =
            std::env::temp_dir().join(format!("blurcue-settings-legacy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dirs = UserDirs::at(&dir);
        std::fs::write(
            dir.join("settings.json"),
            r#"{"render": {"effect": "Blur", "blur_radius_px": 31, "pixelate_block_px": 24},
                "editor": {"snap_new_boxes": false, "show_review_overlays": true}}"#,
        )
        .unwrap();
        let (loaded, err) = load_saved_settings(&dirs);
        assert_eq!(err, None);
        assert_eq!(loaded.engine.render.shape, self::types::ShapeUi::Auto);
        assert_eq!(
            loaded.engine.render.blur_radius_px, 31,
            "other values survive"
        );
        assert!(!loaded.preferences.snap_new_boxes);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed persist keeps the previous settings authoritative: the
    /// bridge reports the error and the mirror is untouched (the caller
    /// keeps the draft open instead of silently losing the file).
    #[test]
    fn settings_persist_failure_keeps_previous_state() {
        // A path INSIDE a regular file can never become a directory.
        let blocker =
            std::env::temp_dir().join(format!("blurcue-settings-blocker-{}", std::process::id()));
        std::fs::write(&blocker, b"this is a file, not a dir").unwrap();
        let mut bridge = EngineRuntime::with_user_dirs(UserDirs::at(&blocker));
        let before = bridge.settings();
        let mut edited = before.clone();
        edited.engine.export.video_crf = 44;
        let result = bridge.set_settings(edited);
        assert!(result.is_err(), "persist into an unwritable dir fails");
        assert_eq!(bridge.settings(), before, "previous settings preserved");
        std::fs::remove_file(&blocker).unwrap();
    }

    /// Saved defaults survive a restart: set_settings persists atomically
    /// and a fresh bridge loads the same values (hermetic user dir).
    #[test]
    fn settings_persist_across_restart() {
        let dir =
            std::env::temp_dir().join(format!("blurcue-settings-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dirs = UserDirs::at(&dir);
        let mut bridge = EngineRuntime::with_user_dirs(dirs.clone());
        let mut saved = bridge.settings();
        saved.engine.render.effect = self::types::EffectUi::Blackout;
        saved.engine.export.video_crf = 28;
        saved.engine.tracking.max_age_frames = 55;
        saved.engine.backfill.enabled = false;
        saved.engine.detector.velocity_margin_scale = 0.25;
        saved.preferences.snap_new_boxes = false;
        bridge
            .set_settings(saved.clone())
            .expect("persist must succeed in the hermetic dir");
        assert_eq!(bridge.settings(), saved, "in-memory mirror updated");
        // A NEW bridge (= an app restart) loads the persisted file.
        let restarted = EngineRuntime::with_user_dirs(dirs.clone());
        assert_eq!(
            restarted.settings(),
            saved,
            "saved defaults survive restart"
        );
        // Cleanup: remove the file so other suites start from defaults.
        let _ = std::fs::remove_file(settings_file_path(&dirs));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod in_app_flow {
    //! Headless drive of the exact code path the UI buttons invoke:
    //! Open Video -> indexing in the background with seekable partial times
    //! -> canvas image requests answered OFF the UI thread -> Run analysis
    //! into the SAME document (staged; no sibling database) -> reopen shows
    //! the persisted index. Runs the REAL detector on the REAL fixture.

    use super::*;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    fn fixture() -> PathBuf {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/clips/cfr30_silent.mp4");
        assert!(p.is_file(), "fixture missing: {}", p.display());
        p
    }

    fn workdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("blurcue-inapp-{}-{}", tag, std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn burned_in_text_tracks_refuse_snap_and_mask_refine() {
        let work = workdir("text-masks");
        let project = work.join("text.blurcue");
        let mut bridge = EngineRuntime::new();
        bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");
        let deadline = Instant::now() + Duration::from_secs(60);
        while bridge.poll_index() != IndexPoll::Completed {
            assert!(Instant::now() < deadline, "indexing timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        let rect = NormalizedRect::new(0.0, 0.0, 0.25, 0.09).unwrap();
        let base = bridge.head_revision().unwrap();
        bridge.redact_overlays(&[rect], base).expect("redact");
        let track = bridge.tracks().unwrap()[0].id;
        assert!(!bridge.track_takes_masks(track).unwrap());
        let frame = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(3));
        assert!(bridge.start_box_snap(track, frame, rect).is_err());
        assert!(bridge.start_mask_refine(track, frame, rect).is_err());
        // Unknown tracks (and every detector class) stay maskable.
        assert!(bridge.track_takes_masks(TrackId(9999)).unwrap());
        drop(bridge);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn open_video_then_run_analysis_from_the_app_surface() {
        // The analysis resolves its detector model from the OS user dir /
        // resource roots; no test redirects process-global state anymore.
        let work = workdir("flow");
        let project = work.join("my-video.blurcue");

        // --- File > Open Video... (create_project_for_video) ----------------
        let mut bridge = EngineRuntime::new();
        let info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video creates a project");
        let document_id = info.document_id.clone();
        assert_eq!(info.source.display_width, 640);
        assert_eq!(info.source.display_height, 360);
        assert!(bridge.images_available(), "preview worker must be live");

        // --- canvas image request (Raw + Preview) off the UI thread ---------
        let key = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(5));
        bridge.request_image(key, ImageKind::Raw, 1);
        let raw = wait_for_reply(&mut bridge, 1);
        assert!(raw.error.is_none(), "raw frame request failed: {raw:?}");
        assert_eq!(raw.tag, 1);
        assert_eq!(raw.document_id, document_id);
        assert_eq!(raw.pixels.len(), 640 * 360 * 3);
        assert!(raw.pixels.iter().any(|b| *b != 0), "frame has content");

        bridge.request_image(key, ImageKind::Preview, 2);
        let preview = wait_for_reply(&mut bridge, 2);
        assert!(preview.error.is_none(), "preview failed: {preview:?}");
        assert_eq!(preview.pixels.len(), raw.pixels.len());

        // --- background indexing completes and persists ---------------------
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut completed = false;
        while Instant::now() < deadline {
            if bridge.poll_index() == IndexPoll::Completed {
                completed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(completed, "frame index job never completed");
        assert_eq!(
            bridge.frame_count().expect("frame count"),
            90,
            "index persisted into the project (90 frames)"
        );
        assert_eq!(bridge.presentation_times().unwrap().len(), 90);

        // --- File > Run analysis... (real detector, staged into THIS file) --
        let job = bridge.start_analysis().expect("analysis job starts");
        let deadline = Instant::now() + Duration::from_secs(240);
        let mut progress_events = 0u32;
        let terminal = loop {
            if Instant::now() > deadline {
                panic!("analysis timed out");
            }
            if let Some(ev) = bridge.poll_job_event(job) {
                match ev {
                    // Live trace progress (plan 5): drain like the UI does.
                    JobEventUi::Progress { .. } => progress_events += 1,
                    JobEventUi::Terminal { .. } => break Some(ev),
                    _ => {}
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        match terminal {
            Some(JobEventUi::Terminal {
                outcome: JobOutcomeUi::Completed(receipt),
                ..
            }) => {
                assert_eq!(receipt.kind, JobKindUi::Analyze);
                // ONE-PROJECT ANALYSIS: the output is the SAME document; no
                // sibling database or staging leftover may remain.
                assert_eq!(receipt.outputs, vec![project.clone()]);
                let leftovers: Vec<PathBuf> = std::fs::read_dir(&work)
                    .unwrap()
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| {
                                // The project file plus its live WAL sidecars
                                // are the ONLY allowed entries.
                                !(n == "my-video.blurcue" || n.starts_with("my-video.blurcue-"))
                            })
                            .unwrap_or(false)
                    })
                    .collect();
                assert!(
                    leftovers.is_empty(),
                    "analysis must not create sibling databases or staging leftovers: {leftovers:?}"
                );
            }
            other => panic!("analysis job failed: {other:?}"),
        }
        let _ = progress_events; // progress beats are drained, not asserted
        // (their count depends on analysis duration vs the 150 ms poller)

        // The publish reloaded the document in place.
        assert!(
            bridge.take_document_reloaded(),
            "analysis publish must flag the document as reloaded"
        );
        assert_eq!(
            bridge.project().map(|p| p.document_id.clone()),
            Some(document_id.clone()),
            "same document continues after analysis"
        );

        // --- Reopen: the persisted index survives; no rescan needed ---------
        drop(bridge);
        let mut reopened = EngineRuntime::new();
        let info2 = reopened.open_project(&project).expect("reopen");
        assert_eq!(info2.document_id, document_id);
        // The index is already present: reopen never REBUILDS (no fresh
        // "frame index" job); it runs a validation CHECK against the
        // stored rows instead.
        let jobs = reopened.bridge_started_jobs();
        assert!(
            jobs.iter().all(|(_, _, tag)| *tag == "frame index"),
            "reopen must not start any job other than the index check: {jobs:?}"
        );

        assert_eq!(reopened.frame_count().unwrap(), 90);
        let tracks = reopened.tracks().expect("tracks query");
        // testsrc2 is a synthetic pattern with no real faces/plates: zero
        // tracks is a legitimate detector outcome here. The pipeline facts
        // we assert instead: the frame index persisted and every observation
        // row that exists maps to an active-or-ended track.
        for t in &tracks {
            assert!(t.is_active() || t.end_frame().is_some());
        }
        let _ = std::fs::remove_dir_all(&work);
    }

    /// Drain image replies until the one answering `tag` arrives (the worker
    /// runs concurrently; the UI-side loop does exactly this every frame).
    fn wait_for_reply(bridge: &mut EngineRuntime, tag: u64) -> ImageReply {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(reply) = bridge.poll_image() {
                if reply.tag == tag {
                    return reply;
                }
                // Stale reply (superseded tag): dropped, keep polling.
            }
            assert!(
                Instant::now() < deadline,
                "image reply for tag {tag} never arrived"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Seek-during-indexing: while the index is still growing, a request for
    /// a frame beyond the recorded prefix must still resolve (the worker
    /// seeks by presentation index), and partial times must be visible.
    #[test]
    fn seek_beyond_the_growing_index_resolves_while_indexing() {
        let work = workdir("seek-index");
        let project = work.join("seek-video.blurcue");
        let mut bridge = EngineRuntime::new();
        let _info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");

        // Request a frame at the very end of the clip immediately: indexing
        // has almost certainly not reached it yet (both workers race).
        let last = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(89));
        bridge.request_image(last, ImageKind::Raw, 100);
        let reply = wait_for_reply(&mut bridge, 100);
        assert!(
            reply.error.is_none(),
            "late-frame seek during indexing failed: {:?}",
            reply.error
        );
        assert_eq!(reply.pixels.len(), 640 * 360 * 3);

        // Wait for the index to complete; it must still land afterwards.
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            match bridge.poll_index() {
                IndexPoll::Completed => break,
                IndexPoll::Failed(e) => panic!("indexing failed: {e}"),
                _ => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        assert_eq!(bridge.frame_count().unwrap(), 90);
        let times = bridge.presentation_times().unwrap();
        assert_eq!(times.len(), 90);
        // The last frame's PTS matches the stream (2.966667s at 30 fps CFR;
        // the exact rational comes from the demuxer, never nominal fps).
        assert!(
            (times[89].seconds_f64() - 89.0 / 30.0).abs() < 1e-6,
            "last pts {} != 89/30 s",
            times[89].seconds_f64()
        );
        let _ = std::fs::remove_dir_all(&work);
    }

    /// Burst of requests coalesces: the newest tag's reply must arrive; any
    /// earlier replies that raced through carry their own (older) tags so
    /// the UI can drop them, and never mislabel pixels.
    #[test]
    fn image_replies_coalesce_to_the_latest_request() {
        let work = workdir("coalesce");
        let project = work.join("coalesce-video.blurcue");
        let mut bridge = EngineRuntime::new();
        let _info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");

        let f5 = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(5));
        let f6 = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(6));
        let f7 = FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(7));
        bridge.request_image(f5, ImageKind::Raw, 1);
        bridge.request_image(f6, ImageKind::Raw, 2);
        bridge.request_image(f7, ImageKind::Raw, 3);

        // The reply answering the LATEST tag must arrive with the right key.
        let mut saw_latest = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Some(reply) = bridge.poll_image() {
                if reply.tag == 3 {
                    assert_eq!(reply.key, f7, "latest tag must answer the latest frame");
                    assert!(reply.error.is_none(), "{:?}", reply.error);
                    saw_latest = true;
                } else {
                    // An older reply that raced through: still consistent.
                    let expected = match reply.tag {
                        1 => f5,
                        2 => f6,
                        _ => panic!("unknown tag {}", reply.tag),
                    };
                    assert_eq!(reply.key, expected, "reply/tag mismatch (stale mislabel)");
                }
                if saw_latest {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_latest, "latest request was never serviced");
        let _ = std::fs::remove_dir_all(&work);
    }
}
