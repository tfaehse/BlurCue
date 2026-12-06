//! Real engine-backed bridge (feature `engine`).
//!
//! Threading model (nothing decode/composite-shaped runs on the UI thread):
//! - IMAGE WORKER — owns the engine's `PreviewSession` (source reader +
//!   composited preview). `request_image` posts a tagged request; the worker
//!   coalesces queued requests down to the newest, syncs the preview
//!   snapshot to the observed head revision, decodes/composites and sends
//!   the reply on `img_tx`. Replies carry tag, frame key, document id and
//!   document revision so stale results can be discarded end to end.
//! - INDEX WORKER — one cancellable forward decode
//!   (`blurcue_engine::media_index`) recording real integer PTS + time base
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
//! - document lifecycle through `blurcue_engine::editor::EditorSession`
//!   (open, save-as, queries, edits with expected-base revisions, undo/redo);
//! - export jobs through `blurcue_engine::pipeline` (`run_direct_export`,
//!   `run_reviewed_export`) with `CancelFlag` cancellation and live progress
//!   driven off the shared `PipelineTrace`;
//! - the frame-index pass (`Indexing` job), the image worker and staged
//!   analysis described above;
//! - capability/settings mirrors.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use blurcue_domain::{
    ClassMap, EditCommand, FrameIndex, FrameKey, MediaTime, NormalizedRect, Observation,
    RevisionId, SourceId, Suppression, Track, TrackId,
};
use blurcue_engine::EngineError;
use blurcue_engine::editor::EditorSession;
use blurcue_engine::pipeline::analyze as staged_pipeline;
use blurcue_engine::pipeline::direct::{DirectExportOptions, run_direct_export};
use blurcue_engine::pipeline::render::{RenderOptions, run_reviewed_export};
use blurcue_engine::pipeline::{CancelFlag, PipelineTrace};
use blurcue_engine::settings::{
    DetectorVariantChoice, EffectChoice, ExportSettings, RenderSettings, Settings,
    TrackerVariantChoice, ViewSchedule,
};

use crate::bridge::{
    Bridge, BridgeError, BridgeResult, CapabilitiesUi, DeliveryEventUi, DeliveryPhaseUi,
    DirectExportUi, EditAck, ImageKind, ImageReply, IndexPoll, JobEventUi, JobKindUi, JobOutcomeUi,
    JobReceiptUi, PackCapabilityUi, PackDeliveryStatusUi, ProjectInfo, ReviewedExportUi,
    SINGLE_SOURCE, SettingsUi, SourceInfo, WalkRequestUi,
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

/// The image worker thread: owns the preview session for the open document.
struct ImageWorker {
    req_tx: mpsc::Sender<ImageRequest>,
}

impl ImageWorker {
    fn start(
        preview: blurcue_engine::preview::PreviewSession,
        img_tx: mpsc::Sender<ImageReply>,
    ) -> Self {
        let (req_tx, req_rx) = mpsc::channel();
        std::thread::spawn(move || image_worker_loop(preview, req_rx, img_tx));
        Self { req_tx }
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

fn image_worker_loop(
    mut preview: blurcue_engine::preview::PreviewSession,
    req_rx: mpsc::Receiver<ImageRequest>,
    img_tx: mpsc::Sender<ImageReply>,
) {
    let resolve = |preview: &mut blurcue_engine::preview::PreviewSession,
                   req: &ImageRequest|
     -> ImageReply {
        let reply = |pixels: Vec<u8>, width: u32, height: u32, error: Option<String>| ImageReply {
            tag: req.tag,
            key: req.key,
            kind: req.kind,
            pixels,
            width,
            height,
            error,
            document_id: req.document_id.clone(),
            document_revision: req.head.0,
        };
        match &req.kind {
            ImageKind::Raw | ImageKind::Preview => {
                let kind = if req.kind == ImageKind::Raw {
                    blurcue_engine::capabilities::PreviewKind::Raw
                } else {
                    blurcue_engine::capabilities::PreviewKind::Preview
                };
                match preview.frame_with(req.key, kind, &req.settings) {
                    Ok(px) => reply(px.pixels, px.width, px.height, None),
                    Err(e) => reply(Vec::new(), 0, 0, Some(e.to_string())),
                }
            }
            ImageKind::Thumbnail { slot } => {
                // Bounded thumbnail: decode the slot's first frame raw and
                // downsample to ≤160 px wide. Only requested slots are
                // decoded (the UI drains requests for visible slots).
                let slot = *slot;
                match preview.frame_with(
                    crate::bridge::frame_key_at(slot),
                    blurcue_engine::capabilities::PreviewKind::Raw,
                    &req.settings,
                ) {
                    Ok(px) => {
                        let (tw, th) = thumbnail_size(px.width, px.height, 160);
                        match downsample_rgb(&px.pixels, px.width, px.height, tw, th) {
                            Ok(small) => reply(small, tw, th, None),
                            Err(e) => reply(Vec::new(), 0, 0, Some(e.to_string())),
                        }
                    }
                    Err(e) => reply(Vec::new(), 0, 0, Some(e.to_string())),
                }
            }
        }
    };
    while let Ok(mut req) = req_rx.recv() {
        // Coalesce seek bursts: only the newest queued request is serviced.
        while let Ok(newer) = req_rx.try_recv() {
            req = newer;
        }
        // Re-pin the preview snapshot when the head moved (edit/undo/redo);
        // a mismatch here is a document-level failure, reported per reply.
        if let Err(e) = preview.sync_to_revision(req.head) {
            let _ = img_tx.send(ImageReply {
                tag: req.tag,
                key: req.key,
                kind: req.kind,
                pixels: Vec::new(),
                width: 0,
                height: 0,
                error: Some(e.to_string()),
                document_id: req.document_id,
                document_revision: req.head.0,
            });
            continue;
        }
        if img_tx.send(resolve(&mut preview, &req)).is_err() {
            break; // bridge dropped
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

pub struct RealBridge {
    session: Option<EditorSession>,
    info: Option<ProjectInfo>,
    /// Warm model workers (tracking + mask sessions opened once, reused
    /// across snaps/walks/refines; embeddings cached per frame). Reset on
    /// project switch and pack import.
    workers: blurcue_engine::workers::Workers,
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
    settings: SettingsUi,
    /// Model delivery service (download / import / atomic activation) over
    /// the embedded signed catalog. Created lazily on first use.
    delivery: Option<std::sync::Arc<blurcue_engine::download::DeliveryService>>,
}

struct RealJob {
    cancel: CancelFlag,
    events: mpsc::Receiver<JobEventUi>,
    /// Kept so worker threads can clone a sender for this job.
    tx: mpsc::Sender<JobEventUi>,
    finished: bool,
}

/// App settings file: JSON at the user data dir (same root the model packs
/// live under). Written atomically (temp file + rename) so a crash between
/// writes can never leave a truncated file behind.
fn settings_file_path() -> std::path::PathBuf {
    blurcue_engine::resources::user_data_dir().join("settings.json")
}

fn load_saved_settings() -> SettingsUi {
    let path = settings_file_path();
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(_) => return SettingsUi::default(), // no file yet: first launch
    };
    match serde_json::from_slice::<SettingsUi>(&bytes) {
        Ok(s) => s,
        Err(err) => {
            log::warn!("saved settings unreadable ({err}); using defaults");
            SettingsUi::default()
        }
    }
}

fn persist_settings(settings: &SettingsUi) -> std::io::Result<()> {
    let path = settings_file_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let bytes = serde_json::to_vec_pretty(settings).map_err(std::io::Error::other)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &path)
}

impl RealBridge {
    pub fn new() -> Self {
        let (img_tx, img_rx) = mpsc::channel();
        // Warm the capability cache off-thread: the first report verifies the
        // installed packs (hundreds of MB) and must not stall the first frame.
        std::thread::spawn(|| {
            let _ = blurcue_engine::capabilities::report("auto");
        });
        // Saved app defaults survive restarts (persisted on every Save).
        let settings = load_saved_settings();
        Self {
            session: None,
            info: None,
            workers: blurcue_engine::workers::Workers::spawn(blurcue_engine::DeviceChoice::Auto),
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
            delivery: None,
        }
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
        match blurcue_engine::preview::PreviewSession::open(&path, engine_settings(&self.settings))
        {
            Ok(preview) => {
                self.img_worker = Some(ImageWorker::start(preview, self.img_tx.clone()));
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
        check: Result<blurcue_engine::media_index::IndexCheck, String>,
        job: Option<u64>,
    ) -> IndexPoll {
        // The validation job always terminates (it produced the check).
        let outcome = match &check {
            Ok(c) if c.matches() => JobOutcomeUi::Completed(JobReceiptUi {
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
        let Ok(check) = check else {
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
        let rebuilt = (|| -> Result<u64, String> {
            let video = self
                .info
                .as_ref()
                .map(|i| i.source.path.clone())
                .ok_or("no source")?;
            let cancel = blurcue_engine::pipeline::CancelFlag::new();
            let fresh = blurcue_engine::media_index::build_presentation_times(
                &video,
                &mut |_, _| {},
                &cancel,
            )
            .map_err(|e| e.to_string())?;
            self.session_mut()
                .and_then(|s| {
                    s.rebuild_presentation_times(SINGLE_SOURCE, &fresh)
                        .map_err(map_engine_err)
                })
                .map_err(|e| e.to_string())
        })();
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
        std::thread::spawn(move || {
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
            let result = blurcue_engine::media_index::build_presentation_times(
                &video,
                &mut progress,
                &cancel,
            );
            // Validation route: compare the fresh scan with the stored rows
            // and ship the check to the poller (which rebuilds when needed).
            if validating {
                let check = result.as_ref().map(|fresh| {
                    let mut first_divergent = None;
                    for (i, (a, b)) in stored.iter().zip(fresh.iter()).enumerate() {
                        if a.pts != b.pts || a.time_base != b.time_base {
                            first_divergent = Some(i as u32);
                            break;
                        }
                    }
                    blurcue_engine::media_index::IndexCheck {
                        source_frames: fresh.len(),
                        stored_frames: stored.len(),
                        first_divergent,
                    }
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
    }
}

/// What the index worker hands back: a fresh index (build pass) or an
/// index check against the stored rows (validation pass).
enum StoredIndexResult {
    Fresh(Result<Vec<MediaTime>, EngineError>),
    Check(Result<blurcue_engine::media_index::IndexCheck, String>),
}

impl Default for RealBridge {
    fn default() -> Self {
        Self::new()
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

fn engine_settings(ui: &SettingsUi) -> Settings {
    settings_to_engine(ui)
}

fn preview_settings(ui: &SettingsUi) -> Settings {
    settings_to_engine(ui)
}

/// One mask-probe request for the open document's source (the embedding key
/// covers source identity, frame, display transform and the pack revision —
/// never the prompt box, so different boxes on one frame share an encoder
/// run).
fn snap_request(
    info: &ProjectInfo,
    frame: FrameKey,
    rect: NormalizedRect,
) -> blurcue_engine::pipeline::mask::MaskRefineRequest {
    blurcue_engine::pipeline::mask::MaskRefineRequest {
        source: info.source.path.clone(),
        fingerprint: info.source.fingerprint.clone(),
        frame: FrameIndex(frame.index.0),
        rect,
        orientation: info.source.orientation,
        source_width: info.source.display_width,
        source_height: info.source.display_height,
        device: blurcue_engine::DeviceChoice::Auto,
    }
}

fn map_engine_err(err: EngineError) -> BridgeError {
    match err {
        EngineError::StaleEdit { expected, head } => BridgeError::StaleEdit { expected, head },
        EngineError::Cancelled => BridgeError::Cancelled,
        EngineError::Job(m) => BridgeError::Job(m),
        EngineError::Config(m) => BridgeError::Job(m),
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
fn live_frame_count(bridge: &RealBridge, source_path: &std::path::Path) -> u64 {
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

fn receipt_to_ui(receipt: blurcue_engine::jobs::JobReceipt) -> JobReceiptUi {
    JobReceiptUi {
        kind: match receipt.kind {
            blurcue_engine::jobs::JobKind::DirectExport => JobKindUi::DirectExport,
            blurcue_engine::jobs::JobKind::Analyze => JobKindUi::Analyze,
            blurcue_engine::jobs::JobKind::Render => JobKindUi::Render,
            blurcue_engine::jobs::JobKind::Propagation => JobKindUi::Propagation,
            blurcue_engine::jobs::JobKind::LiveMask => JobKindUi::MaskRefine,
            blurcue_engine::jobs::JobKind::MaskBatch => JobKindUi::MaskBatch,
        },
        outputs: receipt.outputs,
        output_sha256: receipt.output_sha256,
        frames_written: receipt.frames_written,
        audio_packets_written: receipt.audio_packets_written,
        revision: receipt.revision,
        job_tag: receipt.job_tag,
        detector_schedule: receipt.detector_schedule.map(|s| {
            crate::bridge::DetectorScheduleReceiptUi {
                mode: s.mode,
                source_width: s.source_width,
                source_height: s.source_height,
                planned_views_per_frame: s.planned_views_per_frame,
                observed_view_calls: s.observed_view_calls,
                presented_frames: s.presented_frames,
            }
        }),
        project_label: None,
    }
}

fn detector_variant_to_engine(v: crate::bridge::DetectorVariantUi) -> DetectorVariantChoice {
    match v {
        crate::bridge::DetectorVariantUi::Auto => DetectorVariantChoice::Auto,
        crate::bridge::DetectorVariantUi::Large => DetectorVariantChoice::Large,
        crate::bridge::DetectorVariantUi::Medium => DetectorVariantChoice::Medium,
        crate::bridge::DetectorVariantUi::Nano => DetectorVariantChoice::Nano,
    }
}

/// Map the UI settings mirror onto the engine's full settings struct. Every
/// engine field the UI exposes is carried 1:1; the editor defaults drive the
/// engine's `review_overlays_default` (its only editor-side field). Jobs
/// freeze this conversion at submission.
fn settings_to_engine(s: &SettingsUi) -> Settings {
    Settings {
        detector: blurcue_engine::settings::DetectorSettings {
            high_score_threshold: s.detector.high_score_threshold,
            low_score_threshold: s.detector.low_score_threshold,
            selected_classes: s.detector.selected_classes.clone(),
            view_schedule: match s.detector.view_schedule() {
                crate::bridge::ViewScheduleUi::FullFrameOnly => ViewSchedule::FullFrameOnly,
                crate::bridge::ViewScheduleUi::Auto {
                    tile_size_px,
                    tile_overlap,
                    min_full_frame_dim,
                } => ViewSchedule::Auto {
                    tile_size_px,
                    tile_overlap,
                    min_full_frame_dim,
                },
            },
            merge_iou: s.detector.merge_iou,
            box_margin: s.detector.box_margin,
            variant: detector_variant_to_engine(s.detector.variant),
            roi_zoom_refine: s.detector.roi_zoom_refine,
            max_batch_size: s.detector.max_batch_size.max(1),
            ..Settings::default().detector
        },
        tracking: blurcue_engine::settings::TrackingSettings {
            high_gate_distance: s.tracking.high_gate_distance,
            low_gate_distance: s.tracking.low_gate_distance,
            max_age_frames: s.tracking.max_age_frames,
            min_hits: s.tracking.min_hits,
        },
        recovery: blurcue_engine::settings::RecoverySettings {
            enabled: s.recovery.enabled,
            max_recovery_gap_frames: s.recovery.max_recovery_gap_frames,
            min_confidence: s.recovery.min_confidence,
            max_failed_attempts: s.recovery.max_failed_attempts,
            min_visible_fraction: s.recovery.min_visible_fraction,
            max_cross_iou: s.recovery.max_cross_iou,
            variant: match s.recovery.variant {
                crate::bridge::TrackerVariantUi::Auto => TrackerVariantChoice::Auto,
                crate::bridge::TrackerVariantUi::Base => TrackerVariantChoice::Base,
                crate::bridge::TrackerVariantUi::Small => TrackerVariantChoice::Small,
            },
        },
        masks: blurcue_engine::settings::MaskSettings {
            enabled: s.masks_enabled,
        },
        render: RenderSettings {
            effect: match s.render.effect {
                crate::bridge::EffectUi::Blur => EffectChoice::Blur,
                crate::bridge::EffectUi::Pixelate => EffectChoice::Pixelate,
                crate::bridge::EffectUi::Blackout => EffectChoice::Blackout,
            },
            blur_radius_px: s.render.blur_radius_px,
            pixelate_block_px: s.render.pixelate_block_px,
            review_overlays_default: s.editor.show_review_overlays,
        },
        export: ExportSettings {
            also_save_project: s.export.also_save_project,
            video_crf: s.export.video_crf,
            video_preset: s.export.video_preset.clone(),
        },
    }
}

// ---------------------------------------------------------------------------
// Analysis publication (staged auto-annotate; runs on the UI thread when the
// analysis job's Terminal event is drained)
// ---------------------------------------------------------------------------

impl RealBridge {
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
        let Some(session) = self.session.as_mut() else {
            return outcome;
        };
        match session
            .publish_staged(&staged, state.base)
            .map_err(map_engine_err)
        {
            Ok(()) => {
                // Same path, same id, same revision — but different content.
                // The UI refreshes caches via `take_document_reloaded`; the
                // image worker needs a fresh snapshot for the new generation.
                self.document_reloaded = true;
                self.restart_image_worker();
                outcome
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                EditorSession::discard_staged(&staged);
                JobOutcomeUi::Failed(format!(
                    "analysis superseded by your edits (rev {expected} -> {head}) — prior generation kept; run Auto-annotate again to refresh detections"
                ))
            }
            Err(e) => {
                EditorSession::discard_staged(&staged);
                JobOutcomeUi::Failed(format!("publish analysis: {e} — prior generation kept"))
            }
        }
    }
}

impl Bridge for RealBridge {
    fn open_project(&mut self, path: &Path) -> BridgeResult<ProjectInfo> {
        let session = EditorSession::open(path).map_err(map_engine_err)?;
        let head = session.head_revision().map_err(map_engine_err)?;
        let document_id = session.document_id().map_err(map_engine_err)?;
        // Source info from a frozen snapshot (types stay inferred — the
        // desktop may not name blurcue_project types).
        let snapshot = session.snapshot().map_err(map_engine_err)?;
        let binding = snapshot.source().map_err(|e| map_engine_err(e.into()))?;
        let tf = blurcue_domain::DisplayTransform::new(
            binding.orientation,
            binding.coded_width,
            binding.coded_height,
        );
        let (display_width, display_height) = tf.display_size();
        let source = SourceInfo {
            path: binding.path.clone(),
            display_width,
            display_height,
            orientation: binding.orientation,
            time_base: binding.time_base,
            start_pts: binding.start_pts,
            fingerprint: binding.fingerprint.clone(),
            duration_seconds: binding.duration_seconds,
        };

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
        drop(snapshot); // end the frozen read view (types stay inferred)
        Ok(info)
    }

    fn create_project_for_video(
        &mut self,
        video: &Path,
        project_path: &Path,
    ) -> BridgeResult<ProjectInfo> {
        let session =
            EditorSession::create_from_video(project_path, video).map_err(map_engine_err)?;
        let head = session.head_revision().map_err(map_engine_err)?;
        let document_id = session.document_id().map_err(map_engine_err)?;
        let snapshot = session.snapshot().map_err(map_engine_err)?;
        let binding = snapshot.source().map_err(|e| map_engine_err(e.into()))?;
        let tf = blurcue_domain::DisplayTransform::new(
            binding.orientation,
            binding.coded_width,
            binding.coded_height,
        );
        let (display_width, display_height) = tf.display_size();
        let source = SourceInfo {
            path: binding.path.clone(),
            display_width,
            display_height,
            orientation: binding.orientation,
            time_base: binding.time_base,
            start_pts: binding.start_pts,
            fingerprint: binding.fingerprint.clone(),
            duration_seconds: binding.duration_seconds,
        };
        // Fresh manual-box projects start with an empty frame index; the
        // index worker builds it in the background ( cancellable, off the UI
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
        drop(snapshot);
        Ok(info)
    }

    fn save_as(&mut self, dest: &Path) -> BridgeResult<ProjectInfo> {
        self.session()?.save_as(dest).map_err(map_engine_err)?;
        let mut info = self.info.clone().ok_or(BridgeError::NoProject)?;
        info.path = dest.to_path_buf();
        self.info = Some(info.clone());
        // The preview session resolves snapshots by project path: repoint it.
        self.restart_image_worker();
        Ok(info)
    }

    fn project(&self) -> Option<&ProjectInfo> {
        self.info.as_ref()
    }

    fn head_revision(&self) -> BridgeResult<RevisionId> {
        self.session()?.head_revision().map_err(map_engine_err)
    }

    fn tracks(&self) -> BridgeResult<Vec<Track>> {
        self.session()?.tracks().map_err(map_engine_err)
    }

    fn observations_at(&self, key: FrameKey) -> BridgeResult<Vec<Observation>> {
        self.session()?.observations_at(key).map_err(map_engine_err)
    }

    fn observations_for_track(&self, track: TrackId) -> BridgeResult<Vec<Observation>> {
        self.session()?
            .observations_for_track(track)
            .map_err(map_engine_err)
    }

    fn stale_spans(&self) -> BridgeResult<Vec<blurcue_domain::StaleSpan>> {
        self.session()?.stale_spans().map_err(map_engine_err)
    }

    fn suppressions(&self) -> BridgeResult<Vec<Suppression>> {
        self.session()?.suppressions().map_err(map_engine_err)
    }

    fn presentation_times(&self) -> BridgeResult<Vec<MediaTime>> {
        self.times_or_fallback()
    }

    fn frame_count(&self) -> BridgeResult<u64> {
        let session = self.session()?;
        let doc_count = session.frame_count(SINGLE_SOURCE).map_err(map_engine_err)?;
        if doc_count > 0 {
            return Ok(doc_count);
        }
        Ok(self.times_shared.lock().expect("times lock").len() as u64)
    }

    fn class_map(&self) -> BridgeResult<ClassMap> {
        self.session()?.class_map().map_err(map_engine_err)
    }

    fn mask(
        &self,
        id: blurcue_domain::track::MaskId,
    ) -> BridgeResult<Option<blurcue_domain::RoiMask>> {
        self.session()?.mask(id).map_err(map_engine_err)
    }

    fn probe_fingerprint(&self, path: &Path) -> BridgeResult<String> {
        blurcue_engine::resources::probe_file_fingerprint(path).map_err(BridgeError::Job)
    }

    fn relink_source(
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
        // Re-read the source binding so the returned SourceInfo carries the
        // relinked path (and refreshed fingerprint) exactly as at open.
        let snapshot = self.session()?.snapshot().map_err(map_engine_err)?;
        let binding = snapshot.source().map_err(|e| map_engine_err(e.into()))?;
        let tf = blurcue_domain::DisplayTransform::new(
            binding.orientation,
            binding.coded_width,
            binding.coded_height,
        );
        let (display_width, display_height) = tf.display_size();
        let source = SourceInfo {
            path: binding.path.clone(),
            display_width,
            display_height,
            orientation: binding.orientation,
            time_base: binding.time_base,
            start_pts: binding.start_pts,
            fingerprint: binding.fingerprint.clone(),
            duration_seconds: binding.duration_seconds,
        };
        drop(snapshot);
        if let Some(info) = self.info.as_mut() {
            info.source = source.clone();
        }
        Ok(source)
    }

    // ---- model delivery -------------------------------------------------------

    fn request_pack_download(&mut self, pack_ids: &[&str]) -> BridgeResult<()> {
        let service = self.delivery();
        for (_id, result) in service.request_all(pack_ids) {
            if let Err(e) = result {
                // An in-flight duplicate is success for the requesting UI.
                if !matches!(
                    e,
                    blurcue_engine::download::DeliveryError::AlreadyInFlight(_)
                ) {
                    return Err(BridgeError::Job(e.to_string()));
                }
            }
        }
        Ok(())
    }

    fn cancel_pack_download(&mut self, pack_id: &str) {
        self.delivery().cancel(pack_id);
    }

    fn poll_delivery_events(&mut self) -> Vec<DeliveryEventUi> {
        self.delivery()
            .poll_events()
            .into_iter()
            .filter_map(|event| match event {
                blurcue_engine::download::DeliveryEvent::Started { pack_id } => {
                    Some(DeliveryEventUi::Started { pack_id })
                }
                blurcue_engine::download::DeliveryEvent::FileProgress { .. }
                | blurcue_engine::download::DeliveryEvent::PackProgress { .. } => {
                    None // progress is read via delivery_statuses(), not events
                }
                blurcue_engine::download::DeliveryEvent::Verifying { pack_id } => {
                    Some(DeliveryEventUi::Verifying { pack_id })
                }
                blurcue_engine::download::DeliveryEvent::Installed {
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
                blurcue_engine::download::DeliveryEvent::Failed {
                    pack_id,
                    stage,
                    message,
                } => Some(DeliveryEventUi::Failed {
                    pack_id,
                    stage: stage.to_owned(),
                    message,
                }),
                blurcue_engine::download::DeliveryEvent::Cancelled { pack_id } => {
                    Some(DeliveryEventUi::Cancelled { pack_id })
                }
            })
            .collect()
    }

    fn delivery_statuses(&mut self) -> Vec<PackDeliveryStatusUi> {
        self.delivery()
            .snapshot()
            .into_iter()
            .map(|s| PackDeliveryStatusUi {
                pack_id: s.pack_id,
                phase: match s.phase {
                    blurcue_engine::download::DeliveryPhase::Idle => DeliveryPhaseUi::Idle,
                    blurcue_engine::download::DeliveryPhase::Downloading => {
                        DeliveryPhaseUi::Downloading
                    }
                    blurcue_engine::download::DeliveryPhase::Verifying => {
                        DeliveryPhaseUi::Verifying
                    }
                    blurcue_engine::download::DeliveryPhase::Activating => {
                        DeliveryPhaseUi::Activating
                    }
                    blurcue_engine::download::DeliveryPhase::Installed => {
                        DeliveryPhaseUi::Installed
                    }
                    blurcue_engine::download::DeliveryPhase::Failed => DeliveryPhaseUi::Failed,
                    blurcue_engine::download::DeliveryPhase::Cancelled => {
                        DeliveryPhaseUi::Cancelled
                    }
                },
                done_bytes: s.done_bytes,
                total_bytes: s.total_bytes,
                current_file: s.current_file,
                revision: s.revision,
                error: s.error,
            })
            .collect()
    }

    fn import_pack_dir(&mut self, dir: &Path, pack_id: &str) -> BridgeResult<CapabilitiesUi> {
        let catalog = blurcue_engine::catalog::ModelCatalog::embedded();
        let pack = catalog
            .pack(pack_id)
            .ok_or_else(|| BridgeError::Job(format!("catalog has no pack {pack_id:?}")))?;
        blurcue_engine::download::import_pack_dir(dir, pack).map_err(BridgeError::Job)?;
        self.workers.reset();
        Ok(self.capabilities())
    }

    fn apply_edit(&mut self, cmd: EditCommand, expected_base: RevisionId) -> BridgeResult<EditAck> {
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

    fn undo(&mut self, expected_base: RevisionId) -> BridgeResult<RevisionId> {
        let outcome = self.session_mut()?.undo(expected_base)?;
        if let Some(info) = self.info.as_mut() {
            info.head_revision = outcome.revision;
        }
        Ok(outcome.revision)
    }

    fn redo(&mut self, expected_base: RevisionId) -> BridgeResult<RevisionId> {
        let outcome = self.session_mut()?.redo(expected_base)?;
        if let Some(info) = self.info.as_mut() {
            info.head_revision = outcome.revision;
        }
        Ok(outcome.revision)
    }

    // ---- async images --------------------------------------------------------

    fn images_available(&self) -> bool {
        self.img_worker.is_some()
    }

    fn request_image(&mut self, key: FrameKey, kind: ImageKind, tag: u64) {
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
        let _ = worker.req_tx.send(ImageRequest {
            tag,
            kind,
            key,
            settings: preview_settings(&self.settings),
            head,
            document_id,
        });
    }

    fn poll_image(&mut self) -> Option<ImageReply> {
        self.img_rx.try_recv().ok()
    }

    // ---- jobs -----------------------------------------------------------------

    fn start_direct_export(&mut self, opts: DirectExportUi) -> BridgeResult<u64> {
        let engine_opts = DirectExportOptions {
            source: opts.source_video.clone(),
            output_video: opts.output_video.clone(),
            project_output: if opts.also_save_project {
                opts.project_output.clone()
            } else {
                None
            },
            settings: settings_to_engine(&opts.settings),
            // The engine re-exports DeviceChoice, so the UI device picker
            // maps straight through (auto picks the best available
            // accelerator; cpu forces CPU box mode).
            detector_device: match opts.device {
                crate::bridge::DeviceChoiceUi::Auto => blurcue_engine::DeviceChoice::Auto,
                crate::bridge::DeviceChoiceUi::Cpu => blurcue_engine::DeviceChoice::Cpu,
            },
            caps: Default::default(),
            // The Complete mode's backward pass honors the SAME saved
            // reverse-pass policy Auto-annotate does (frozen at job start).
            backfill: blurcue_engine::pipeline::backfill::BackfillOptions {
                enabled: opts.settings.backfill.enabled,
                max_frames_per_track: opts.settings.backfill.max_frames_per_track,
                min_seed_side_px: opts.settings.backfill.min_seed_side_px as f32,
            },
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
        std::thread::spawn(move || {
            let trace = Arc::new(blurcue_engine::pipeline::PipelineTrace::default());
            // Live progress from the shared trace (decode deliveries vs the
            // known total), same as the reviewed path.
            let done = Arc::new(AtomicBool::new(false));
            {
                let tx = tx.clone();
                let trace = trace.clone();
                let done = done.clone();
                std::thread::spawn(move || {
                    while !done.load(Ordering::SeqCst) {
                        let _ = tx.send(JobEventUi::Progress {
                            job: id,
                            completed: trace.decode_deliveries(),
                            total: if total > 0 { Some(total) } else { None },
                            stage: None,
                        });
                        std::thread::sleep(Duration::from_millis(150));
                    }
                });
            }
            let outcome = match run_direct_export(engine_opts, cancel, trace.clone()) {
                Ok((receipt, _trace)) => JobOutcomeUi::Completed(receipt_to_ui(receipt)),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(map_engine_err(e).to_string()),
            };
            done.store(true, Ordering::SeqCst);
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        Ok(id)
    }

    fn start_reviewed_export(&mut self, opts: ReviewedExportUi) -> BridgeResult<u64> {
        let engine_opts = RenderOptions {
            project_path: opts.project_path.clone(),
            output_video: opts.output_video.clone(),
            settings: settings_to_engine(&opts.settings),
            caps: Default::default(),
        };
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.job_tx(id);
        std::thread::spawn(move || {
            let trace = Arc::new(PipelineTrace::default());
            // Live progress from the shared trace (decode deliveries vs
            // total). The poller stops when the runner signals completion.
            let done = Arc::new(AtomicBool::new(false));
            {
                let tx = tx.clone();
                let trace = trace.clone();
                let done = done.clone();
                let total = engine_total_frames(&engine_opts.project_path);
                std::thread::spawn(move || {
                    while !done.load(Ordering::SeqCst) {
                        let _ = tx.send(JobEventUi::Progress {
                            job: id,
                            completed: trace.decode_deliveries(),
                            total,
                            stage: None,
                        });
                        std::thread::sleep(Duration::from_millis(150));
                    }
                });
            }
            let outcome = match run_reviewed_export(engine_opts, cancel, trace) {
                Ok(receipt) => JobOutcomeUi::Completed(receipt_to_ui(receipt)),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(map_engine_err(e).to_string()),
            };
            done.store(true, Ordering::SeqCst);
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        Ok(id)
    }

    fn start_mask_batch(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.job_tx(id);
        let project_path = info.path.clone();
        // Shared counters the progress poller reads: the engine reports
        // per-frame progress; the strip shows "refining masks k / n".
        let frames_done = Arc::new(AtomicU64::new(0));
        let frames_total = Arc::new(AtomicU64::new(0));
        let done = Arc::new(AtomicBool::new(false));
        {
            let tx = tx.clone();
            let frames_done = Arc::clone(&frames_done);
            let frames_total = Arc::clone(&frames_total);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                while !done.load(Ordering::SeqCst) {
                    let t = frames_total.load(Ordering::SeqCst);
                    let _ = tx.send(JobEventUi::Progress {
                        job: id,
                        completed: frames_done.load(Ordering::SeqCst),
                        total: (t > 0).then_some(t),
                        stage: Some("Refining masks".to_string()),
                    });
                    std::thread::sleep(Duration::from_millis(150));
                }
            });
        }
        std::thread::spawn(move || {
            let frames_done_cb = Arc::clone(&frames_done);
            let frames_total_cb = Arc::clone(&frames_total);
            let progress = move |p: blurcue_engine::pipeline::mask_batch::BatchMaskProgress| {
                frames_total_cb.store(p.frames_total, Ordering::SeqCst);
                frames_done_cb.store(p.frames_done, Ordering::SeqCst);
            };
            let outcome = match blurcue_engine::pipeline::mask_batch::run_batch_mask_refinement(
                &project_path,
                blurcue_engine::DeviceChoice::Auto,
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
            done.store(true, Ordering::SeqCst);
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        Ok(id)
    }

    fn start_analysis(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        // Freeze the base revision NOW: the staged result is pinned to it and
        // an edit after submission makes the result stale.
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let opts = staged_pipeline::StagedAnalysisOptions {
            project_path: info.path.clone(),
            base_revision: base,
            settings: engine_settings(&self.settings),
            // The requested device from Settings (Automatic settles for the
            // measured-best provider; CPU forces CPU box mode).
            detector_device: match self.settings.device {
                crate::bridge::DeviceChoiceUi::Auto => blurcue_engine::DeviceChoice::Auto,
                crate::bridge::DeviceChoiceUi::Cpu => blurcue_engine::DeviceChoice::Cpu,
            },
            caps: Default::default(),
            // The saved offline-reverse policy (on by default: forward pass +
            // backward backfill in one job). Manual editing and per-job
            // opt-outs stay.
            backfill: blurcue_engine::pipeline::backfill::BackfillOptions {
                enabled: self.settings.backfill.enabled,
                max_frames_per_track: self.settings.backfill.max_frames_per_track,
                min_seed_side_px: self.settings.backfill.min_seed_side_px as f32,
            },
        };
        let id = self.allocate_job();
        self.analysis_jobs
            .insert(id, AnalysisJobState { base, staged: None });
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let trace = Arc::new(blurcue_engine::pipeline::PipelineTrace::default());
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
        let done = Arc::new(AtomicBool::new(false));
        {
            let tx = tx.clone();
            let trace = trace.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                while !done.load(Ordering::SeqCst) {
                    // Once the forward pass is over the bar switches to the
                    // backfill stage IMMEDIATELY (even while the walk set is
                    // still being planned, and even when the frame total was
                    // unknown) — the frozen "900" look is exactly what this
                    // exists to prevent.
                    let forward_over = trace.eof_seen.load(Ordering::SeqCst)
                        || (total > 0 && trace.analysis_completions() >= total);
                    let backfill_total = trace.backfill_tracks_total.load(Ordering::SeqCst);
                    let (completed, stage, tot) = if forward_over {
                        (
                            trace.backfill_tracks_done.load(Ordering::SeqCst),
                            Some("Backfilling tracks".to_string()),
                            (backfill_total > 0).then_some(backfill_total),
                        )
                    } else {
                        (
                            trace.analysis_completions(),
                            None,
                            if total > 0 { Some(total) } else { None },
                        )
                    };
                    let _ = tx.send(JobEventUi::Progress {
                        job: id,
                        completed,
                        total: tot,
                        stage,
                    });
                    std::thread::sleep(Duration::from_millis(150));
                }
            });
        }
        std::thread::spawn(move || {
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
            done.store(true, Ordering::SeqCst);
            let _ = tx.send(JobEventUi::Terminal { job: id, outcome });
        });
        Ok(id)
    }

    /// Tracker-driven walk on the warm track worker (UETrack-S pack
    /// required). The walk never writes the document: the accepted boxes
    /// come back as one `WalkReady` pinned to (document, track, seed frame,
    /// base revision) and the UI commits them as one revision-checked patch.
    /// A `SpanRetrack` request runs both directions on the worker and merges
    /// the boxes into a single patch.
    fn start_track_walk(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        request: WalkRequestUi,
        automatic: bool,
    ) -> BridgeResult<u64> {
        use blurcue_engine::pipeline::retrack as walk;
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let document_id = info.document_id.clone();
        // OTHER tracks' boxes per frame: the until-loss merge check (a walk
        // that drifts onto another track's object stops and says so).
        // Anchored rows carry independently supported evidence — same-class
        // walks must not approach them even at low IoU.
        let mut others = std::collections::BTreeMap::new();
        {
            let session = self.session()?;
            for t in session.tracks().map_err(map_engine_err)? {
                if t.id == track {
                    continue;
                }
                for o in session
                    .observations_for_track(t.id)
                    .map_err(map_engine_err)?
                {
                    others.entry(o.frame.index.0).or_insert_with(Vec::new).push(
                        blurcue_engine::pipeline::retrack::OtherTrackBox {
                            track: t.id,
                            class: t.class,
                            rect: o.rect,
                            anchored: o.anchor.is_some(),
                        },
                    );
                }
            }
        }
        let snapshot = walk::TrackSnapshot {
            track,
            source: SINGLE_SOURCE,
            class: self
                .session()?
                .tracks()
                .map_err(map_engine_err)?
                .iter()
                .find(|t| t.id == track)
                .map(|t| t.class)
                .ok_or(BridgeError::NoProject)?,
            observations: self
                .session()?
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
                .collect(),
            suppressions: self
                .session()?
                .suppressions()
                .map_err(map_engine_err)?
                .iter()
                .filter(|s| s.track == track)
                .map(|s| (s.from.0, s.to.0))
                .collect(),
            end_frame: self
                .session()?
                .tracks()
                .map_err(map_engine_err)?
                .iter()
                .find(|t| t.id == track)
                .and_then(|t| t.end_frame())
                .map(|f| f.0),
            others,
        };
        // The seed box must exist (the UI only offers tracking on a box).
        if snapshot.rect_at(seed_frame.0).is_none() {
            return Err(BridgeError::Job(format!(
                "no observation for track {0} at frame {1} — select the box to track from",
                track.0, seed_frame.0
            )));
        }
        let span = walk::recompute_span(&snapshot, seed_frame);
        // The automatic retrack never extends into unseen video: each side
        // is capped by the tracked extent (existing rows) within the span.
        // Explicit user walks keep the span bounds only.
        let retrack_frames = walk::span_retrack_frames(&snapshot, seed_frame);
        let policy = blurcue_engine::tracking::RecoveryPolicy::from_settings(
            &engine_settings(&self.settings).recovery,
        );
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
            device: blurcue_engine::DeviceChoice::Auto,
            // Manual walks have no size floor (the user asked for the span).
            min_accept_side_px: None,
            presentation_times: presentation_times.clone(),
        };

        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let workers = self.workers.clone();
        let max_span = blurcue_engine::tracking::recovery::PROPAGATION_MAX_SPAN;
        // The updating range the UI marks on the timeline while pending.
        let span_marked = match request {
            WalkRequestUi::SpanRetrack => (
                seed_frame.0.saturating_sub(retrack_frames.1),
                seed_frame.0.saturating_add(retrack_frames.0),
            ),
            WalkRequestUi::Forward { max_frames, .. } => (
                (seed_frame.0 + 1).min(span.1),
                (seed_frame.0.saturating_add(max_frames)).min(span.1),
            ),
            WalkRequestUi::Backward { max_frames, .. } => (
                seed_frame.0.saturating_sub(max_frames).max(span.0),
                seed_frame.0.saturating_sub(1).max(span.0),
            ),
        };
        // Live walk progress: per-side counters summed by a poller so the
        // span retrack reports CUMULATIVE accepted steps. The total is
        // known only for bounded spans; until-loss walks stay indeterminate
        // with a live count, and the stop reason lands on the terminal
        // event.
        let fwd_steps = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let bwd_steps = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let walk_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let progress_total: Option<u64> = match request {
            WalkRequestUi::Forward { max_frames, .. }
            | WalkRequestUi::Backward { max_frames, .. } => Some(u64::from(max_frames)),
            WalkRequestUi::SpanRetrack => Some(u64::from(
                retrack_frames.0.min(max_span) + retrack_frames.1.min(max_span),
            )),
        };
        {
            let tx = tx.clone();
            let fwd = fwd_steps.clone();
            let bwd = bwd_steps.clone();
            let done = walk_done.clone();
            std::thread::spawn(move || {
                while !done.load(Ordering::SeqCst) {
                    let _ = tx.send(JobEventUi::Progress {
                        job: id,
                        completed: fwd.load(Ordering::SeqCst) + bwd.load(Ordering::SeqCst),
                        total: progress_total,
                        stage: None,
                    });
                    std::thread::sleep(Duration::from_millis(100));
                }
            });
        }
        std::thread::spawn(move || {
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
            walk_done.store(true, Ordering::SeqCst);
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
                    let _ = tx.send(JobEventUi::WalkReady {
                        job: id,
                        document_id,
                        base_revision: base.0,
                        track,
                        seed: FrameKey::new(SINGLE_SOURCE, seed_frame),
                        boxes,
                        stop_text,
                        automatic,
                        span: span_marked,
                        inference_ms,
                        total_ms: started.elapsed().as_millis() as u64,
                    });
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
        Ok(id)
    }

    /// Background box snap on the warm mask worker (EfficientViT-SAM-L0
    /// pack required). Delivers `SnapReady` with the mask's tight bounds as
    /// a BOX; an empty/failed snap delivers `tight: None` (the drawn box is
    /// kept) and the Terminal event explains why.
    fn start_box_snap(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let request = snap_request(&info, frame, rect);
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let workers = self.workers.clone();
        let document_id = info.document_id.clone();
        std::thread::spawn(move || {
            let rx = match workers.submit_snap(request) {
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
                        let event = JobEventUi::SnapReady {
                            job: id,
                            document_id,
                            base_revision: base.0,
                            track,
                            frame,
                            tight: result.as_ref().ok().map(|snap| snap.rect),
                            inference_ms: result.as_ref().map(|s| s.inference_ms).unwrap_or(0),
                            total_ms: result.as_ref().map(|s| s.total_ms).unwrap_or(0),
                        };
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
        Ok(id)
    }

    /// Explicit refine-to-mask probe on the warm mask worker: delivers
    /// `MaskReady` with the exact candidate (tight-packed by the engine);
    /// nothing is applied until the user accepts in the preview dialog.
    fn start_mask_refine(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let request = snap_request(&info, frame, rect);
        let id = self.allocate_job();
        let cancel = self.jobs[&id].cancel.clone();
        let tx = self.jobs[&id].tx.clone();
        let workers = self.workers.clone();
        let document_id = info.document_id.clone();
        std::thread::spawn(move || {
            let rx = match workers.submit_refine(request) {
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
        Ok(id)
    }

    fn poll_job_event(&mut self, job: u64) -> Option<JobEventUi> {
        let entry = self.jobs.get_mut(&job)?;
        if entry.finished {
            return None;
        }
        let ev = match entry.events.try_recv() {
            Ok(ev) => ev,
            Err(_) => return None,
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
            JobEventUi::Terminal { job, outcome } => {
                let outcome = self.publish_analysis_if_ready(job, outcome);
                self.analysis_jobs.remove(&job);
                if let Some(entry) = self.jobs.get_mut(&job) {
                    entry.finished = true;
                }
                Some(JobEventUi::Terminal { job, outcome })
            }
            other => Some(other),
        }
    }

    fn cancel_job(&mut self, job: u64) {
        if let Some(entry) = self.jobs.get_mut(&job) {
            if !entry.finished {
                entry.cancel.cancel();
            }
        }
    }

    fn bridge_started_jobs(&self) -> Vec<(u64, JobKindUi, String)> {
        // The frame-index pass — build OR stored-index validation (plan 5:
        // indexing is observable like any job).
        match self.times_job {
            Some(id) if self.jobs.get(&id).map(|j| !j.finished).unwrap_or(false) => {
                vec![(id, JobKindUi::Indexing, "frame index".into())]
            }
            _ => Vec::new(),
        }
    }

    fn capabilities(&self) -> CapabilitiesUi {
        let c = blurcue_engine::capabilities::report_with_detector(
            "auto",
            detector_variant_to_engine(self.settings.detector.variant),
        );
        CapabilitiesUi {
            requested_provider: c.detector.requested,
            actual_provider: c.detector.actual_provider,
            accelerated: c.detector.accelerated,
            model_sha256: c.detector.model_sha256,
            detector_available: c.detector.available,
            tracking: PackCapabilityUi {
                available: c.tracking.available,
                unavailable_reason: c.tracking.unavailable_reason,
                pack_sha256: c.tracking.pack_sha256,
                pack_revision: c.tracking.pack_revision,
                qualified_revision: c.tracking.qualified_revision,
            },
            segmentation: PackCapabilityUi {
                available: c.segmentation.available,
                unavailable_reason: c.segmentation.unavailable_reason,
                pack_sha256: c.segmentation.pack_sha256,
                pack_revision: c.segmentation.pack_revision,
                qualified_revision: c.segmentation.qualified_revision,
            },
            platform_os: c.platform.os,
            platform_arch: c.platform.arch,
        }
    }

    fn poll_index(&mut self) -> IndexPoll {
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

    fn take_document_reloaded(&mut self) -> bool {
        std::mem::replace(&mut self.document_reloaded, false)
    }

    fn settings(&self) -> SettingsUi {
        self.settings.clone()
    }

    fn start_batch_size_probe(
        &self,
        variant: crate::bridge::DetectorVariantUi,
        device: crate::bridge::DeviceChoiceUi,
    ) -> std::sync::mpsc::Receiver<Result<crate::bridge::BatchProbeUi, String>> {
        let (tx, rx) = std::sync::mpsc::channel();
        let eng_variant = detector_variant_to_engine(variant);
        let eng_device = match device {
            crate::bridge::DeviceChoiceUi::Auto => blurcue_engine::DeviceChoice::Auto,
            crate::bridge::DeviceChoiceUi::Cpu => blurcue_engine::DeviceChoice::Cpu,
        };
        std::thread::spawn(move || {
            let res =
                blurcue_engine::diagnostics::probe_detector_batch_size(eng_variant, eng_device)
                    .map(|r| crate::bridge::BatchProbeUi {
                        recommended: r.recommended,
                        max_ok: r.max_ok,
                        provider: r.provider,
                        detail: r.detail,
                    })
                    .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        rx
    }

    fn set_settings(&mut self, settings: SettingsUi) -> BridgeResult<()> {
        // Persist atomically BEFORE the in-memory swap. A failed write keeps
        // the previous saved AND live settings (the caller keeps the draft
        // open and shows the error) — a half-applied settings change is
        // never silently accepted.
        persist_settings(&settings).map_err(|e| {
            log::error!("settings persist failed: {e}");
            BridgeError::Io(format!("settings persist failed: {e}"))
        })?;
        self.settings = settings;
        Ok(())
    }

    fn analysis_generation(&self) -> BridgeResult<u64> {
        match self.session() {
            Ok(session) => Ok(u64::from(session.generation()?)),
            Err(_) => Ok(0), // no project: analysis never ran
        }
    }
}

impl RealBridge {
    /// The model delivery service (created lazily on first use; one per
    /// process, backed by the embedded signed catalog).
    fn delivery(&mut self) -> std::sync::Arc<blurcue_engine::download::DeliveryService> {
        self.delivery
            .get_or_insert_with(blurcue_engine::download::DeliveryService::app_default)
            .clone()
    }

    /// Clear per-document worker state (index + image worker + analysis
    /// bookkeeping + warm model sessions/embeddings), then start the workers
    /// for the freshly opened document.
    fn reset_workers(&mut self) {
        self.times_shared = Arc::new(Mutex::new(Vec::new()));
        self.times_result_rx = None;
        self.times_job = None;
        self.index_check_done = false;
        self.index_reported_len = 0;
        self.document_reloaded = false;
        self.analysis_jobs.clear();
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
                finished: false,
            },
        );
        id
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

    /// The user-data-dir override is PROCESS-GLOBAL: every test that uses
    /// it — the persistence tests here, and the in-app flow test, whose
    /// analysis resolves its detector model from it — holds this lock so
    /// parallel tests cannot repoint it mid-run.
    pub(super) static USER_DIR_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Points the process-global user-data dir at `dir` for one test and
    /// puts it back when the test ends, whatever the effective dir was
    /// before: the rest of the binary must not inherit a test's directory.
    struct UserDirGuard(PathBuf);

    impl UserDirGuard {
        fn new(dir: PathBuf) -> Self {
            let previous = blurcue_engine::resources::user_data_dir();
            blurcue_engine::resources::set_user_data_dir_for_tests(dir);
            Self(previous)
        }
    }

    impl Drop for UserDirGuard {
        fn drop(&mut self) {
            blurcue_engine::resources::set_user_data_dir_for_tests(self.0.clone());
        }
    }

    #[test]
    fn mode_changes_and_reselection_never_touch_stored_values() {
        let mut s = crate::bridge::SettingsUi::default().detector;
        s.tile_size_px = 768;
        s.tile_overlap = 0.27;
        s.min_full_frame_dim = 1536;
        // Selecting Full frame only keeps the values.
        s.schedule_mode = crate::bridge::ScheduleModeUi::FullFrameOnly;
        assert_eq!(
            s.view_schedule(),
            crate::bridge::ViewScheduleUi::FullFrameOnly
        );
        assert_eq!(s.tile_size_px, 768);
        // Reselecting Automatic keeps the values (the reviewed regression:
        // it used to rebuild 640/0.15/1280).
        s.schedule_mode = crate::bridge::ScheduleModeUi::Auto;
        assert_eq!(s.tile_size_px, 768);
        assert_eq!(s.tile_overlap, 0.27);
        assert_eq!(s.min_full_frame_dim, 1536);
        // Selecting the SAME mode again changes nothing.
        s.schedule_mode = crate::bridge::ScheduleModeUi::Auto;
        assert_eq!(
            s.view_schedule(),
            crate::bridge::ViewScheduleUi::Auto {
                tile_size_px: 768,
                tile_overlap: 0.27,
                min_full_frame_dim: 1536,
            }
        );
    }

    #[test]
    fn saved_settings_round_trip_through_the_real_file() {
        let _guard = USER_DIR_TEST_LOCK.lock().expect("test lock");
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
        let _user_dir = UserDirGuard::new(dir.clone());
        let mut s = SettingsUi::default();
        // The acceptance values, committed through the actual writer.
        s.detector.tile_size_px = 768;
        s.detector.tile_overlap = 0.27;
        s.detector.min_full_frame_dim = 1536;
        persist_settings(&s).expect("persist");
        let reloaded = load_saved_settings();
        assert_eq!(reloaded.detector.tile_size_px, 768);
        assert_eq!(reloaded.detector.tile_overlap, 0.27);
        assert_eq!(reloaded.detector.min_full_frame_dim, 1536);
        assert_eq!(
            reloaded.detector.schedule_mode,
            crate::bridge::ScheduleModeUi::Auto
        );
        // Full frame only + dormant values survive the same round trip.
        s.detector.schedule_mode = crate::bridge::ScheduleModeUi::FullFrameOnly;
        persist_settings(&s).expect("persist full");
        let reloaded = load_saved_settings();
        assert_eq!(
            reloaded.detector.schedule_mode,
            crate::bridge::ScheduleModeUi::FullFrameOnly
        );
        assert_eq!(reloaded.detector.tile_size_px, 768, "dormant values kept");
        assert_eq!(
            reloaded.detector.view_schedule(),
            crate::bridge::ViewScheduleUi::FullFrameOnly
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_mirror_maps_to_engine_defaults() {
        let ui = SettingsUi::default();
        let engine = settings_to_engine(&ui);
        assert_eq!(
            engine.detector.high_score_threshold,
            ui.detector.high_score_threshold
        );
        assert_eq!(
            engine.detector.low_score_threshold,
            ui.detector.low_score_threshold
        );
        assert_eq!(engine.detector.roi_zoom_refine, ui.detector.roi_zoom_refine);
        assert!(!engine.detector.roi_zoom_refine);
        assert_eq!(engine.detector.max_batch_size, ui.detector.max_batch_size);
        assert_eq!(engine.detector.max_batch_size, 8);
        assert_eq!(
            engine.detector.selected_classes,
            ui.detector.selected_classes
        );
        assert_eq!(engine.render.blur_radius_px, ui.render.blur_radius_px);
        assert_eq!(engine.export.video_crf, ui.export.video_crf);
        assert!(engine.recovery.enabled);
        // The extended fields map 1:1 (the variant resolves per job AFTER
        // this conversion; the choice itself must reach the engine).
        assert!(matches!(
            engine.recovery.variant,
            TrackerVariantChoice::Auto
        ));
        assert_eq!(engine.tracking.high_gate_distance, 0.8);
        assert_eq!(engine.tracking.low_gate_distance, 0.5);
        assert_eq!(engine.recovery.max_recovery_gap_frames, 45);
        assert_eq!(engine.recovery.max_failed_attempts, 2);
        assert!((engine.recovery.min_visible_fraction - 0.35).abs() < 1e-6);
        assert!((engine.recovery.max_cross_iou - 0.7).abs() < 1e-6);
        assert!(
            engine.render.review_overlays_default,
            "editor default drives the engine field"
        );
    }

    #[test]
    fn settings_mirror_carries_variant_and_overlay_choice() {
        let mut ui = SettingsUi::default();
        ui.recovery.variant = crate::bridge::TrackerVariantUi::Small;
        ui.editor.show_review_overlays = false;
        let engine = settings_to_engine(&ui);
        assert!(matches!(
            engine.recovery.variant,
            TrackerVariantChoice::Small
        ));
        assert!(!engine.render.review_overlays_default);
    }

    /// Two jobs started on opposite sides of a settings change: the running
    /// job keeps its frozen values (jobs convert the mirror at submission;
    /// later mirror edits cannot reach an in-flight job's copy).
    #[test]
    fn job_settings_are_frozen_at_submission() {
        let before = SettingsUi::default();
        // Job A starts; its options are the conversion AT THAT MOMENT.
        let job_a = settings_to_engine(&before);
        // The operator saves different settings…
        let mut after = before.clone();
        after.render.effect = crate::bridge::EffectUi::Pixelate;
        after.render.pixelate_block_px = 32;
        after.export.video_crf = 30;
        // …and job B converts the NEW mirror, while job A's frozen copy is
        // untouched (its effects and CRF cannot silently change mid-run).
        let job_b = settings_to_engine(&after);
        assert_eq!(job_a.render.effect, EffectChoice::Blur);
        assert_eq!(job_a.export.video_crf, 20);
        assert_eq!(job_b.render.effect, EffectChoice::Pixelate);
        assert_eq!(job_b.export.video_crf, 30);
        assert_ne!(job_a.render.effect, job_b.render.effect);
    }

    /// The user-data-dir override is process-global: the persistence tests
    /// serialize on it (parallel runs would poison each other's paths).
    static SETTINGS_OVERRIDE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A failed persist keeps the previous settings authoritative: the
    /// bridge reports the error and the mirror is untouched (the caller
    /// keeps the draft open instead of silently losing the file).
    #[test]
    fn settings_persist_failure_keeps_previous_state() {
        let _guard = USER_DIR_TEST_LOCK.lock().expect("test lock");
        let _guard = SETTINGS_OVERRIDE_LOCK.lock().unwrap();
        // A path INSIDE a regular file can never become a directory.
        let blocker =
            std::env::temp_dir().join(format!("blurcue-settings-blocker-{}", std::process::id()));
        std::fs::write(&blocker, b"this is a file, not a dir").unwrap();
        let _user_dir = UserDirGuard::new(blocker.clone());
        let mut bridge = RealBridge::new();
        let before = bridge.settings();
        let mut edited = before.clone();
        edited.export.video_crf = 44;
        let result = bridge.set_settings(edited);
        assert!(result.is_err(), "persist into an unwritable dir fails");
        assert_eq!(bridge.settings(), before, "previous settings preserved");
        std::fs::remove_file(&blocker).unwrap();
    }

    /// Saved defaults survive a restart: set_settings persists atomically
    /// and a fresh bridge loads the same values (hermetic user dir).
    #[test]
    fn settings_persist_across_restart() {
        let _guard = USER_DIR_TEST_LOCK.lock().expect("test lock");
        let _guard = SETTINGS_OVERRIDE_LOCK.lock().unwrap();
        let dir =
            std::env::temp_dir().join(format!("blurcue-settings-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _user_dir = UserDirGuard::new(dir.clone());
        let mut bridge = RealBridge::new();
        let mut saved = bridge.settings();
        saved.render.effect = crate::bridge::EffectUi::Blackout;
        saved.export.video_crf = 28;
        saved.tracking.max_age_frames = 55;
        saved.backfill.enabled = false;
        saved.editor.snap_new_boxes = false;
        bridge
            .set_settings(saved.clone())
            .expect("persist must succeed in the hermetic dir");
        assert_eq!(bridge.settings(), saved, "in-memory mirror updated");
        // A NEW bridge (= an app restart) loads the persisted file.
        let restarted = RealBridge::new();
        assert_eq!(
            restarted.settings(),
            saved,
            "saved defaults survive restart"
        );
        // Cleanup: remove the file so other suites start from defaults.
        let _ = std::fs::remove_file(settings_file_path());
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
    use crate::bridge::Bridge;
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
    fn open_video_then_run_analysis_from_the_app_surface() {
        // The analysis resolves its detector model from the process-global
        // user-data dir: hold the lock the persistence tests redirect it
        // under, so this run can never look for the model in their temp dir.
        let _guard = super::tests::USER_DIR_TEST_LOCK.lock().expect("test lock");
        let work = workdir("flow");
        let project = work.join("my-video.blurcue");

        // --- File > Open Video... (create_project_for_video) ----------------
        let mut bridge = RealBridge::new();
        let info = bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video creates a project");
        let document_id = info.document_id.clone();
        assert_eq!(info.source.display_width, 640);
        assert_eq!(info.source.display_height, 360);
        assert!(
            Bridge::images_available(&bridge),
            "preview worker must be live"
        );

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
        let mut reopened = RealBridge::new();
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
    fn wait_for_reply(bridge: &mut RealBridge, tag: u64) -> ImageReply {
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
        let mut bridge = RealBridge::new();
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
        let mut bridge = RealBridge::new();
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
