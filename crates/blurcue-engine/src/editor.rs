//! Document editing facade: the desktop layer calls the engine for all
//! project operations. The engine serializes writes for an open document;
//! stale edits (wrong base revision) are rejected with a typed error; every
//! committed edit is atomic and undoable.

use std::path::{Path, PathBuf};

use blurcue_domain::{
    ClassId, ClassMap, DocumentId, EditCommand, FrameIndex, FrameKey, MediaTime, NormalizedRect,
    Observation, RevisionId, SourceId, Suppression, Track, TrackId,
};
use blurcue_media::SourceReader;
use blurcue_project::document::ProjectDocument;
use blurcue_project::{edits::EditOutcome as ProjectEditOutcome, snapshot::Snapshot};

use crate::EngineError;

/// An open project document session. One per editor window; the engine
/// serializes writes behind this handle.
pub struct EditorSession {
    doc: ProjectDocument,
    path: PathBuf,
}

impl EditorSession {
    pub fn open(path: &Path) -> Result<Self, EngineError> {
        Ok(Self {
            doc: ProjectDocument::open(path)?,
            path: path.to_path_buf(),
        })
    }

    pub fn create(
        path: &Path,
        source: blurcue_project::document::SourceBinding,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            doc: ProjectDocument::create(path, source, &ClassMap::application())?,
            path: path.to_path_buf(),
        })
    }

    /// Create a project bound to a local video: the engine probes the media
    /// (media types never cross this boundary) and builds the source binding.
    pub fn create_from_video(project_path: &Path, video: &Path) -> Result<Self, EngineError> {
        let reader = SourceReader::open(video)?;
        let probe = reader.probe().clone();
        let v = probe.video.clone().ok_or_else(|| {
            EngineError::Media(blurcue_media::MediaError::UnsupportedInput(
                "no video stream".into(),
            ))
        })?;
        Ok(Self {
            doc: ProjectDocument::create(
                project_path,
                blurcue_project::document::SourceBinding {
                    path: video.to_path_buf(),
                    stream_index: v.stream_index,
                    fingerprint: probe.fingerprint.content.clone(),
                    bytes: probe.fingerprint.bytes,
                    duration_seconds: probe.fingerprint.duration_seconds,
                    coded_width: v.coded_width,
                    coded_height: v.coded_height,
                    orientation: v.orientation,
                    time_base: v.time_base,
                    start_pts: v.start_pts,
                },
                &ClassMap::application(),
            )?,
            path: project_path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn document_id(&self) -> Result<DocumentId, EngineError> {
        Ok(self.doc.document_id()?)
    }

    pub fn head_revision(&self) -> Result<RevisionId, EngineError> {
        Ok(self.doc.head_revision()?)
    }

    /// See [`ProjectDocument::ensure_class`].
    pub fn ensure_class(&mut self, name: &str) -> Result<blurcue_domain::ClassId, EngineError> {
        Ok(self.doc.ensure_class(name)?)
    }

    /// See [`ProjectDocument::next_track_id`].
    pub fn next_track_id(&self) -> Result<blurcue_domain::TrackId, EngineError> {
        Ok(self.doc.next_track_id()?)
    }

    pub fn class_map(&self) -> Result<ClassMap, EngineError> {
        Ok(self.doc.class_map()?)
    }

    /// The project's source binding (path, fingerprint, geometry, timing).
    pub fn source(&self) -> Result<blurcue_project::document::SourceBinding, EngineError> {
        Ok(self.doc.source()?)
    }

    // ---- analysis ingest (analyze-for-review path) ------------------------

    pub fn begin_generation(
        &mut self,
        settings_hash: &str,
        note: &str,
    ) -> Result<u32, EngineError> {
        Ok(self.doc.begin_generation(settings_hash, note)?)
    }

    pub fn ingest_frame(
        &mut self,
        frame: blurcue_project::document::IngestFrame,
    ) -> Result<blurcue_project::document::IngestReceipt, EngineError> {
        Ok(self.doc.ingest_frame(frame)?)
    }

    pub fn finish_generation(&mut self) -> Result<(), EngineError> {
        Ok(self.doc.finish_generation()?)
    }

    /// Persists a completed playback presentation-time index into the
    /// document's frame rows so a reopen never rescans the media. First
    /// write wins per presentation index; the head revision is untouched
    /// (the timeline index is not an edit). Returns the rows newly written.
    pub fn persist_presentation_times(
        &mut self,
        source: SourceId,
        times: &[MediaTime],
    ) -> Result<u64, EngineError> {
        Ok(self.doc.persist_presentation_times(source, times)?)
    }

    /// Replaces the stored frame rows with freshly demuxed times without
    /// touching observations (the stored-index repair path: rows are
    /// updated/inserted keyed by presentation index; frame-indexed edits
    /// keep their positions). Not an edit: the head revision is untouched.
    pub fn rebuild_presentation_times(
        &mut self,
        source: blurcue_domain::SourceId,
        times: &[MediaTime],
    ) -> Result<u64, EngineError> {
        Ok(self.doc.rebuild_presentation_times(source, times)?)
    }

    // ---- staged analysis publication ---------------------------------------

    /// Publishes a staged analysis copy over this session's document.
    /// Refuses (typed [`EngineError::StaleEdit`]) when the head moved past
    /// `expected_base` since the analysis was submitted — an intervening
    /// edit; the caller keeps the prior generation and discards the staged
    /// file. On success the staged generation becomes the live document
    /// (same path, same id, same revision; the undo history and manual
    /// edits preserved inside the staged copy take effect atomically).
    pub fn publish_staged(
        &mut self,
        staged: &Path,
        expected_base: RevisionId,
    ) -> Result<(), EngineError> {
        self.doc
            .replace_with(staged, expected_base)
            .map_err(to_engine_error)
    }

    /// Discards a staged analysis copy that will not be published (stale
    /// result, failed publish). Removes the file and its journal sidecars.
    pub fn discard_staged(staged: &Path) {
        for suffix in ["", "-wal", "-shm"] {
            let p = PathBuf::from(format!("{}{}", staged.display(), suffix));
            let _ = std::fs::remove_file(&p);
        }
    }

    // ---- edits -------------------------------------------------------------

    pub fn apply_edit(
        &mut self,
        cmd: EditCommand,
        expected_base: RevisionId,
    ) -> Result<ProjectEditOutcome, EngineError> {
        self.doc
            .apply_edit(cmd, expected_base)
            .map_err(to_engine_error)
    }

    /// One undoable edit for the whole command group.
    pub fn apply_edits_grouped(
        &mut self,
        cmds: Vec<EditCommand>,
        expected_base: RevisionId,
    ) -> Result<ProjectEditOutcome, EngineError> {
        self.doc
            .apply_edits_grouped(cmds, expected_base)
            .map_err(to_engine_error)
    }

    pub fn apply_edits_batch(
        &mut self,
        cmds: Vec<EditCommand>,
        expected_base: RevisionId,
    ) -> Result<ProjectEditOutcome, EngineError> {
        self.doc
            .apply_edits_batch(cmds, expected_base)
            .map_err(to_engine_error)
    }

    pub fn undo(&mut self, expected_base: RevisionId) -> Result<ProjectEditOutcome, EngineError> {
        self.doc.undo(expected_base).map_err(to_engine_error)
    }

    pub fn redo(&mut self, expected_base: RevisionId) -> Result<ProjectEditOutcome, EngineError> {
        self.doc.redo(expected_base).map_err(to_engine_error)
    }

    // ---- queries (current head revision) ------------------------------------

    pub fn tracks(&self) -> Result<Vec<Track>, EngineError> {
        Ok(self.doc.tracks()?)
    }

    pub fn observations_at(&self, key: FrameKey) -> Result<Vec<Observation>, EngineError> {
        Ok(self.doc.observations_at(key)?)
    }

    pub fn observations_for_track(&self, track: TrackId) -> Result<Vec<Observation>, EngineError> {
        Ok(self.doc.observations_for_track(track)?)
    }

    /// Visible observations of `tracks` (every track when `None`), grouped
    /// by track, in one SQL pass.
    pub fn observations_for_tracks(
        &self,
        tracks: Option<&[TrackId]>,
    ) -> Result<std::collections::BTreeMap<TrackId, Vec<Observation>>, EngineError> {
        Ok(self.doc.observations_for_tracks(tracks)?)
    }

    /// Visible observations of every track except `exclude` on frames
    /// `from..=to` of `source` (frame, then track order).
    pub fn observations_in_frames_except_track(
        &self,
        exclude: TrackId,
        source: SourceId,
        from: FrameIndex,
        to: FrameIndex,
    ) -> Result<Vec<Observation>, EngineError> {
        Ok(self
            .doc
            .observations_in_frames_except_track(exclude, source, from, to)?)
    }

    /// Contiguous stale-coverage ranges at the head revision: derived frames
    /// whose committed geometry predates the seed edit they depend on.
    pub fn stale_spans(&self) -> Result<Vec<blurcue_domain::StaleSpan>, EngineError> {
        Ok(self.doc.stale_spans()?)
    }

    pub fn suppressions(&self) -> Result<Vec<Suppression>, EngineError> {
        Ok(self.doc.suppressions()?)
    }

    pub fn presentation_times(&self, source: SourceId) -> Result<Vec<MediaTime>, EngineError> {
        Ok(self.doc.presentation_times(source)?)
    }

    pub fn frame_count(&self, source: SourceId) -> Result<u64, EngineError> {
        Ok(self.doc.frame_count(source)?)
    }

    /// Current analysis generation (published generations only; a staged
    /// generation in progress is invisible here).
    pub fn generation(&self) -> Result<u32, EngineError> {
        Ok(self.doc.generation()?)
    }

    // ---- snapshot + Save As -------------------------------------------------

    /// Frozen read view at the current head revision (for exports and
    /// concurrent inspection during an export).
    pub fn snapshot(&self) -> Result<Snapshot, EngineError> {
        Ok(self.doc.snapshot()?)
    }

    /// Save As from a consistent database snapshot; verifies the copy before
    /// replacing a destination. The current document stays untouched.
    pub fn save_as(&self, dest: &Path) -> Result<(), EngineError> {
        Ok(self.doc.save_as(dest)?)
    }

    /// Relink the source path (media moved). Pass the media layer's verified
    /// fingerprint when the content was confirmed; `None` with
    /// `relink_unverified = true` records an unverified relink (a mismatched
    /// fingerprint requires the explicit unverified decision).
    pub fn relink_source(
        &mut self,
        new_path: &Path,
        fingerprint: Option<&str>,
        relink_unverified: bool,
    ) -> Result<(), EngineError> {
        Ok(self
            .doc
            .set_source_path(new_path, fingerprint, relink_unverified)?)
    }

    // ---- review-loop data access ----------------------------------------------

    /// Fetch an accepted mask by id (desktop mask inspector payload).
    pub fn mask(
        &self,
        id: blurcue_domain::track::MaskId,
    ) -> Result<Option<blurcue_domain::RoiMask>, EngineError> {
        Ok(self.doc.mask(id)?)
    }

    // ---- convenience edit constructors ---------------------------------------

    /// Draw a manual box anywhere (missed target) as a new manual track.
    pub fn draw_manual_box(
        &mut self,
        key: FrameKey,
        class: ClassId,
        rect: NormalizedRect,
        base: RevisionId,
    ) -> Result<ProjectEditOutcome, EngineError> {
        self.apply_edit(
            EditCommand::CreateManualTrack {
                frame: key,
                class,
                rect,
            },
            base,
        )
    }
}

/// Re-raise stale-edit conflicts as the engine's typed variant so the UI can
/// refresh and surface the conflict without string parsing.
fn to_engine_error(e: blurcue_project::ProjectError) -> EngineError {
    match e {
        blurcue_project::ProjectError::StaleEdit { expected, head } => {
            EngineError::StaleEdit { expected, head }
        }
        other => EngineError::Project(other),
    }
}
