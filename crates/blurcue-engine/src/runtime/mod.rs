//! Engine runtime: the desktop app's in-process bridge to the engine.
//!
//! Submodules separate the runtime's concerns:
//! - [`types`] — UI-facing value types (`ProjectInfo`, `JobEventUi`, `EditAck`, etc.)
//! - `preview_worker` — dedicated canvas + thumbnail decode/composite workers
//! - `indexing` — background presentation-time indexing and stored-index validation
//! - `jobs` — internal [`jobs::RuntimeJobEvent`] envelope, job starters,
//!   staged-analysis publication, and pin-checked editor-result settlement
//!
//! This module owns the [`EngineRuntime`] struct, document lifecycle,
//! synchronous session queries/edits, settings persistence, capabilities,
//! and model delivery.

mod indexing;
mod jobs;
mod preview_worker;
pub mod types;

#[cfg(test)]
mod tests;

pub use types::*;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};

use blurcue_domain::{
    ClassMap, EditCommand, EditFootprint, FrameKey, MediaTime, Observation, RevisionId,
    Suppression, Track, TrackId,
};

use crate::EngineError;
use crate::editor::EditorSession;
use crate::jobs::executor::JobRegistry;

use indexing::StoredIndexResult;
use jobs::{AnalysisJobState, RuntimeJobEvent};
use preview_worker::{ImageRequest, ImageWorker};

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
    /// job via [`Self::bridge_started_jobs`]).
    times_job: Option<u64>,
    /// The open document's stored index was checked (or built) once this
    /// session.
    index_check_done: bool,
    /// Times length already reported through `poll_index` (`Grew` beats).
    index_reported_len: usize,
    /// Set when an analysis publish replaced the document content in place.
    document_reloaded: bool,
    /// What changed in the open document since the read model last asked
    /// ([`EngineRuntime::take_document_changes`]).
    doc_changes: DocumentChanges,
    /// One-shot failure queued by helper paths (e.g. a preview-session open
    /// failure), drained by `poll_index` so nothing fails silently.
    index_poll: IndexPoll,
    /// Analysis jobs this runtime started, by job id.
    analysis_jobs: BTreeMap<u64, AnalysisJobState>,
    /// Every background job (exports, analysis, index pass, editor jobs).
    jobs: JobRegistry<RuntimeJobEvent>,
    settings: UserSettings,
    /// Why the saved settings could not be loaded at startup (drained once
    /// by the UI and shown; never a silent fallback).
    settings_load_error: Option<String>,
    /// Model delivery service (download / import / atomic activation) over
    /// the embedded signed catalog. Created lazily on first use.
    delivery: Option<Arc<crate::download::DeliveryService>>,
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
        let (settings, settings_load_error) = load_saved_settings(&user_dirs);
        let shared_frames = crate::frame_share::RecentRawFrame::default();
        Self {
            session: None,
            info: None,
            workers: crate::workers::Workers::spawn(
                crate::DeviceChoice::Auto,
                shared_frames.clone(),
                user_dirs.clone(),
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
            doc_changes: DocumentChanges::Everything,
            index_poll: IndexPoll::Idle,
            analysis_jobs: BTreeMap::new(),
            jobs: JobRegistry::default(),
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
    pub(super) fn track_takes_centre_point(&self, track: TrackId) -> BridgeResult<bool> {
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

    pub(super) fn session(&self) -> BridgeResult<&EditorSession> {
        self.session.as_ref().ok_or(BridgeError::NoProject)
    }

    pub(super) fn session_mut(&mut self) -> BridgeResult<&mut EditorSession> {
        self.session.as_mut().ok_or(BridgeError::NoProject)
    }

    /// Recreate the image worker for the (newly opened or content-swapped)
    /// document: fresh preview session, fresh pinned snapshot. The previous
    /// worker thread exits when its request channel closes.
    pub(super) fn restart_image_worker(&mut self) {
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
                self.index_poll = IndexPoll::Failed(format!("preview session: {e}"));
            }
        }
    }

    // ---- document lifecycle & queries --------------------------------------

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
        self.doc_changes = DocumentChanges::Everything;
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
        self.doc_changes = DocumentChanges::Everything;
        self.reset_workers();
        Ok(info)
    }

    pub fn save_as(&mut self, dest: &Path) -> BridgeResult<ProjectInfo> {
        self.session()?.save_as(dest).map_err(map_engine_err)?;
        let mut info = self.info.clone().ok_or(BridgeError::NoProject)?;
        info.path = dest.to_path_buf();
        self.info = Some(info.clone());
        self.doc_changes = DocumentChanges::Everything;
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

    /// Visible observations of `tracks` (every track when `None`), grouped
    /// by track, in one SQL pass; same visibility and order as
    /// [`Self::observations_for_track`]. Tracks without visible
    /// observations are absent.
    pub fn observations_for_tracks(
        &self,
        tracks: Option<&[TrackId]>,
    ) -> BridgeResult<BTreeMap<TrackId, Vec<Observation>>> {
        self.session()?
            .observations_for_tracks(tracks)
            .map_err(map_engine_err)
    }

    /// What changed in the open document since the last call.
    pub fn take_document_changes(&mut self) -> DocumentChanges {
        std::mem::take(&mut self.doc_changes)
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

    pub(super) fn require_mask_track(&self, track: TrackId) -> BridgeResult<()> {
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

    // ---- edits -------------------------------------------------------------

    pub fn apply_edit(
        &mut self,
        cmd: EditCommand,
        expected_base: RevisionId,
    ) -> BridgeResult<EditAck> {
        let outcome = self.session_mut()?.apply_edit(cmd, expected_base)?;
        Ok(self.committed(expected_base, outcome))
    }

    pub fn undo(&mut self, expected_base: RevisionId) -> BridgeResult<EditAck> {
        let outcome = self.session_mut()?.undo(expected_base)?;
        Ok(self.committed(expected_base, outcome))
    }

    pub fn redo(&mut self, expected_base: RevisionId) -> BridgeResult<EditAck> {
        let outcome = self.session_mut()?.redo(expected_base)?;
        Ok(self.committed(expected_base, outcome))
    }

    fn committed(
        &mut self,
        base: RevisionId,
        outcome: blurcue_project::edits::EditOutcome,
    ) -> EditAck {
        let ack = EditAck {
            revision: outcome.revision,
            created_tracks: outcome.created_tracks,
            created_suppressions: outcome.created_suppressions,
            footprint: outcome.footprint,
        };
        self.record_edit(base, ack.revision, &ack.footprint);
        ack
    }

    pub(super) fn record_edit(
        &mut self,
        base: RevisionId,
        head: RevisionId,
        footprint: &EditFootprint,
    ) {
        if let Some(info) = self.info.as_mut() {
            info.head_revision = head;
        }
        self.doc_changes.record_edit(base, head, footprint);
    }

    // ---- async images ------------------------------------------------------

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

    // ---- model delivery, capabilities & settings ---------------------------

    fn delivery(&mut self) -> Arc<crate::download::DeliveryService> {
        let user_dirs = &self.user_dirs;
        self.delivery
            .get_or_insert_with(|| crate::download::DeliveryService::app_default(user_dirs.clone()))
            .clone()
    }

    pub fn request_pack_download(&mut self, pack_ids: &[&str]) -> BridgeResult<()> {
        let service = self.delivery();
        for (_id, result) in service.request_all(pack_ids) {
            if let Err(e) = result {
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
                | crate::download::DeliveryEvent::PackProgress { .. } => None,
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

    pub fn take_document_reloaded(&mut self) -> bool {
        std::mem::replace(&mut self.document_reloaded, false)
    }

    pub fn settings(&self) -> UserSettings {
        self.settings.clone()
    }

    pub fn take_settings_load_error(&mut self) -> Option<String> {
        self.settings_load_error.take()
    }

    pub fn set_settings(&mut self, settings: UserSettings) -> BridgeResult<()> {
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
            Err(_) => Ok(0),
        }
    }

    /// Clear per-document worker state (index + image worker + analysis
    /// bookkeeping + warm model sessions/embeddings), then start the workers
    /// for the freshly opened document.
    fn reset_workers(&mut self) {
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
        if let Some(both) = self.editor_results.abandon_both() {
            self.cancel_job(both.forward);
            self.cancel_job(both.backward);
        }
        self.workers.reset();
        self.restart_image_worker();
        self.start_indexing_if_needed();
    }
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

impl From<EngineError> for BridgeError {
    fn from(err: EngineError) -> Self {
        map_engine_err(err)
    }
}

pub(super) fn map_engine_err(err: EngineError) -> BridgeError {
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
