//! The project document handle: create/open, analysis ingest, edits,
//! queries, relinking, snapshots and Save As.
//!
//! A document is one SQLite file (`.blurcue`) in WAL mode holding exactly one
//! source video (by reference) and exactly one video timeline. All SQL lives
//! in this crate; the public surface uses [`blurcue_domain`] types verbatim.

use crate::ProjectError::{self, Corrupt, InvalidEdit, NotAProject};
use crate::ProjectResult;
use crate::edits::{self, EditOutcome};
use crate::mask_store;
use crate::observations as store;
use crate::schema::{INITIAL_SQL, SCHEMA_VERSION};
use crate::snapshot::{self, Snapshot};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use blurcue_domain::{
    ClassId, ClassMap, DocumentId, FrameIndex, FrameKey, MaskId, MediaTime, NormalizedRect,
    Observation, ObservationAnchor, ObservationOrigin, Orientation, Rational, RevisionId, RoiMask,
    SourceId, StaleSpan, Suppression, Track, TrackEndReason, TrackId, TrackOrigin, TrackStatus,
};

/// Binding of the single source video stored by reference. The fingerprint is
/// an opaque content string computed by the media layer; this crate never
/// reads media itself.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceBinding {
    pub path: PathBuf,
    pub stream_index: usize,
    pub fingerprint: String,
    pub bytes: u64,
    pub duration_seconds: f64,
    pub coded_width: u32,
    pub coded_height: u32,
    pub orientation: Orientation,
    pub time_base: Rational,
    pub start_pts: i64,
}

/// One analysis frame handed to [`ProjectDocument::ingest_frame`].
#[derive(Clone, Debug)]
pub struct IngestFrame {
    pub key: FrameKey,
    pub time: MediaTime,
    pub detections: Vec<IngestDetection>,
    pub track_events: Vec<TrackEvent>,
}

fn anchor_fields(
    stamp: &Option<(ObservationAnchor, String)>,
) -> (Option<ObservationAnchor>, Option<String>) {
    match stamp {
        Some((anchor, criterion)) => (Some(*anchor), Some(criterion.clone())),
        None => (None, None),
    }
}

/// One detection/tracker output on one frame, keyed by the *inference
/// session's* track id. The document maps it to a stable project
/// [`TrackId`] on first sight.
#[derive(Clone, Debug)]
pub struct IngestDetection {
    pub session_track: u64,
    pub class: ClassId,
    pub rect: NormalizedRect,
    pub origin: ObservationOrigin,
    pub score: Option<f32>,
    /// Persisted keyframe status computed by the analyzer (a genuine
    /// class-matched measurement that passed the recorded high threshold).
    /// The criterion text records what qualified it (threshold + revision).
    /// `None` keeps the row derived.
    pub anchor: Option<(ObservationAnchor, String)>,
}

/// Lifecycle events emitted alongside detections.
#[derive(Clone, Debug)]
pub enum TrackEvent {
    /// First frame where the session track existed.
    SessionFirstSeen {
        session_track: u64,
        class: ClassId,
        origin: TrackOrigin,
    },
    /// The session track ended; the project track is closed at `last_frame`
    /// unless a manual anchor exists later than it.
    SessionEnded {
        session_track: u64,
        last_frame: FrameIndex,
        reason: TrackEndReason,
    },
}

/// What one `ingest_frame` call did.
#[derive(Clone, Debug, PartialEq)]
pub struct IngestReceipt {
    pub frame: FrameKey,
    /// Project tracks allocated on first sight of a session track.
    pub new_tracks: Vec<TrackId>,
    /// Observations inserted (after replacement/suppression rules).
    pub observations: usize,
    /// Detections skipped because a user anchor occupies the track/frame slot
    /// (manual rows are never touched by reanalysis).
    pub skipped_manual: usize,
}

/// An open project document. Not `Sync`; the engine serializes writes per
/// document. `Send`.
pub struct ProjectDocument {
    conn: Connection,
    path: PathBuf,
    source: SourceId,
    /// Inference-session -> project-track cache for the current generation.
    session_cache: HashMap<(u32, u64), TrackId>,
}

impl ProjectDocument {
    // ---- lifecycle ---------------------------------------------------------

    /// Creates a new project file at `path`. The destination must not exist.
    /// The document starts with one source (`SourceId(1)`), the given class
    /// map, head revision 0 and analysis generation 0.
    pub fn create(path: &Path, source: SourceBinding, class_map: &ClassMap) -> ProjectResult<Self> {
        if path.exists() {
            return Err(ProjectError::Io(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("project destination exists: {}", path.display()),
            )));
        }
        let mut conn = open_conn(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
        )?;
        configure_conn(&conn)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(INITIAL_SQL)?;
        for step in crate::schema::MIGRATIONS {
            tx.execute_batch(step.sql)?;
        }
        let now = now_ms();
        for (key, value) in [
            (store::META_SCHEMA_VERSION, SCHEMA_VERSION.to_string()),
            (store::META_DOCUMENT_ID, uuid::Uuid::new_v4().to_string()),
            (store::META_HEAD_REVISION, "0".into()),
            (store::META_LIVE_TOP, "0".into()),
            (store::META_NEXT_TRACK, "1".into()),
            (store::META_NEXT_MASK, "1".into()),
            (store::META_NEXT_OBS, "1".into()),
            (store::META_NEXT_SUPPRESSION, "1".into()),
            (store::META_NEXT_SEQ, "1".into()),
            (store::META_CURRENT_GENERATION, "0".into()),
        ] {
            tx.execute(
                "INSERT INTO meta (key, value) VALUES (?1, ?2)",
                params![key, value],
            )?;
        }
        tx.execute(
            "INSERT INTO sources (source_id, path, stream_index, fingerprint, bytes,
                duration_seconds, coded_width, coded_height, orientation,
                time_base_num, time_base_den, start_pts, duration_pts)
             VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 0)",
            params![
                source.path.to_string_lossy(),
                source.stream_index as i64,
                source.fingerprint,
                source.bytes as i64,
                source.duration_seconds,
                source.coded_width as i64,
                source.coded_height as i64,
                store::orientation_text(source.orientation),
                source.time_base.num as i64,
                source.time_base.den as i64,
                source.start_pts,
            ],
        )?;
        for (index, name) in class_map.names().iter().enumerate() {
            tx.execute(
                "INSERT INTO class_map (class_id, name) VALUES (?1, ?2)",
                params![index as i64, name],
            )?;
        }
        tx.execute(
            "INSERT INTO generations (generation, created_at_ms, settings_hash, note)
             VALUES (0, ?1, '', 'initial analysis')",
            params![now],
        )?;
        tx.commit()?;
        Ok(Self {
            conn,
            path: path.to_path_buf(),
            source: SourceId(1),
            session_cache: HashMap::new(),
        })
    }

    /// Opens an existing project file. Unknown schema versions are rejected
    /// before any statement that could write; a file that is not a project
    /// document or is corrupt yields a typed error, never a panic.
    pub fn open(path: &Path) -> ProjectResult<Self> {
        if !path.exists() {
            return Err(ProjectError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("project file not found: {}", path.display()),
            )));
        }
        let mut conn = open_conn(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        conn.busy_timeout(std::time::Duration::from_millis(5_000))?;

        // Version check first: strictly read-only statements until the schema
        // version is known-good or upgradable.
        let row = conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![store::META_SCHEMA_VERSION],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(map_open_error)?;
        let found = row.ok_or_else(|| {
            NotAProject(format!(
                "missing {} meta row: {}",
                store::META_SCHEMA_VERSION,
                path.display()
            ))
        })?;
        let found: i64 = found.parse().map_err(|_| {
            NotAProject(format!(
                "malformed schema version {found:?} in {}",
                path.display()
            ))
        })?;
        crate::schema::migrate_if_needed(
            &mut conn,
            path,
            found,
            SCHEMA_VERSION,
            crate::schema::MIGRATIONS,
        )?;

        configure_conn(&conn)?;
        let source = store::source_row(&conn)?.id;
        Ok(Self {
            conn,
            path: path.to_path_buf(),
            source,
            session_cache: HashMap::new(),
        })
    }

    /// Flushes the write-ahead log into the main file so the document is one
    /// portable file after a clean close. The handle remains usable.
    pub fn close(&mut self) -> ProjectResult<()> {
        self.conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        Ok(())
    }

    /// Filesystem path of the open document.
    pub fn path(&self) -> &Path {
        &self.path
    }

    // ---- analysis ingest ---------------------------------------------------

    /// Appends one presented frame with its finalized detections and tracker
    /// events. Maps inference session tracks to stable project tracks on
    /// first sight: within a generation by session id, across generations by
    /// class and geometry (see `resolve_session`), never by session id alone.
    /// Enforces the reanalysis rules:
    ///
    /// * generated observations of earlier generations are replaced for
    ///   frames being re-ingested (an accepted mask survives on the new row);
    /// * manual rows are never touched;
    /// * detections falling inside a suppression span of their track are
    ///   dropped - a suppression is never resurrected;
    /// * `SessionEnded` closes the track unless a manual anchor exists later
    ///   than `last_frame`.
    pub fn ingest_frame(&mut self, frame: IngestFrame) -> ProjectResult<IngestReceipt> {
        if frame.key.source != self.source {
            return Err(InvalidEdit(format!(
                "ingest frame source {:?} is not the document source {:?}",
                frame.key.source, self.source
            )));
        }
        for det in &frame.detections {
            edits::validate_rect(&det.rect)?;
        }

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let generation = store::current_generation(&tx)?;
        let head = store::head_revision(&tx)?;

        for det in &frame.detections {
            if !store::class_exists(&tx, det.class)? {
                return Err(InvalidEdit(format!(
                    "ingest detection uses unknown class {:?}",
                    det.class
                )));
            }
        }

        // 1. First-seen events. Within a generation, each session track gets a
        // fresh project track here; cross-generation reconciliation runs once
        // the full trajectory is ingested in `finish_generation`, so a single
        // crossing frame can never attach a suppression to another object.
        let mut new_tracks = Vec::new();
        for event in &frame.track_events {
            if let TrackEvent::SessionFirstSeen {
                session_track,
                class,
                origin,
            } = event
            {
                resolve_session(
                    &tx,
                    &mut self.session_cache,
                    generation,
                    *session_track,
                    Some((*class, *origin)),
                    head,
                    &mut new_tracks,
                )?;
            }
        }

        // 2. Timeline row (first write wins; identical on re-ingest).
        let _ = store::insert_frame(&tx, frame.key.source, frame.key.index, frame.time)?;

        // 3. Detections under the reanalysis rules. Rows inside suppressed
        // spans are inserted normally: suppression is a visibility span
        // (read queries filter it), so removing a suppression restores the
        // geometry exactly.
        let mut observations = 0usize;
        let mut skipped_manual = 0usize;
        for det in &frame.detections {
            let track = resolve_session(
                &tx,
                &mut self.session_cache,
                generation,
                det.session_track,
                Some((det.class, TrackOrigin::Detection)),
                head,
                &mut new_tracks,
            )?;
            let existing = store::observation_row_at(&tx, track, frame.key)?;
            match existing {
                // Manual rows are never touched by reanalysis.
                Some(old) if old.origin.is_manual() => {
                    skipped_manual += 1;
                    continue;
                }
                // Replace a generated row. An accepted mask survives ONLY on
                // unchanged geometry: a mask is a pixel-space refinement of
                // the exact box it refined, so a replacement box at different
                // geometry invalidates it ATOMICALLY in this same transaction
                // (the new box supplies coverage; a moved or resized box under
                // the old mask would redact the old location and expose the
                // target). Manual rows are never touched (skipped above).
                Some(old) if det.origin.is_generated() => {
                    let preserved = match (old.mask_id, old.rect == det.rect) {
                        (Some(m), true) => mask_store::mask_row(&tx, m)?,
                        (Some(m), false) => {
                            // Unlink BEFORE the row goes: observations.mask_id
                            // references masks(mask_id) with immediate FK
                            // enforcement.
                            store::set_observation_mask(&tx, old.obs_id, None, head)?;
                            mask_store::delete_mask(&tx, m)?;
                            None
                        }
                        (None, _) => None,
                    };
                    store::delete_observation_by_id(&tx, old.obs_id)?;
                    let obs_id = store::bump_counter(&tx, store::META_NEXT_OBS)?;
                    let (anchor, criterion) = anchor_fields(&det.anchor);
                    store::insert_observation(
                        &tx,
                        &store::ObsRow {
                            obs_id,
                            track,
                            frame: frame.key,
                            rect: det.rect,
                            origin: det.origin,
                            score: det.score,
                            mask_id: None,
                            generation,
                            revision: head,
                            anchor,
                            anchor_criterion: criterion,
                            extent: None,
                            stale: false,
                        },
                    )?;
                    if let Some(mut mask_row) = preserved {
                        mask_row.obs_id = obs_id;
                        mask_store::insert_mask(&tx, &mask_row)?;
                        store::set_observation_mask(&tx, obs_id, Some(mask_row.mask_id), head)?;
                    }
                    observations += 1;
                }
                // Any other conflict: never overwrite.
                Some(_) => {
                    skipped_manual += 1;
                }
                None => {
                    let obs_id = store::bump_counter(&tx, store::META_NEXT_OBS)?;
                    let (anchor, criterion) = anchor_fields(&det.anchor);
                    store::insert_observation(
                        &tx,
                        &store::ObsRow {
                            obs_id,
                            track,
                            frame: frame.key,
                            rect: det.rect,
                            origin: det.origin,
                            score: det.score,
                            mask_id: None,
                            generation,
                            revision: head,
                            anchor,
                            anchor_criterion: criterion,
                            extent: None,
                            stale: false,
                        },
                    )?;
                    observations += 1;
                }
            }
        }

        // 4. Track lifecycle ends.
        for event in &frame.track_events {
            match event {
                TrackEvent::SessionFirstSeen { .. } => {}
                TrackEvent::SessionEnded {
                    session_track,
                    last_frame,
                    reason,
                } => {
                    let track = resolve_session(
                        &tx,
                        &mut self.session_cache,
                        generation,
                        *session_track,
                        None,
                        head,
                        &mut new_tracks,
                    )?;
                    if !store::has_manual_anchor_after(&tx, track, *last_frame)? {
                        store::set_track_status(
                            &tx,
                            track,
                            TrackStatus::Ended {
                                last_frame: *last_frame,
                                reason: *reason,
                            },
                            head,
                        )?;
                    }
                }
            }
        }

        tx.commit()?;
        Ok(IngestReceipt {
            frame: frame.key,
            new_tracks,
            observations,
            skipped_manual,
        })
    }

    /// Starts a reanalysis generation (`current + 1`), resetting the
    /// session-track mapping for the new run. Generated observations of
    /// earlier generations are replaced frame-by-frame as the new run
    /// re-ingests them.
    pub fn begin_generation(&mut self, settings_hash: &str, note: &str) -> ProjectResult<u32> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = store::current_generation(&tx)?;
        let next = current
            .checked_add(1)
            .ok_or_else(|| Corrupt("generation overflow".into()))?;
        tx.execute(
            "INSERT INTO generations (generation, created_at_ms, settings_hash, note)
             VALUES (?1, ?2, ?3, ?4)",
            params![next as i64, now_ms(), settings_hash, note],
        )?;
        store::meta_set(&tx, store::META_CURRENT_GENERATION, &next.to_string())?;
        tx.commit()?;
        self.session_cache.clear();
        Ok(next)
    }

    /// Marks the end of the current analysis generation's ingest.
    ///
    /// On a reanalysis generation (`generation > 0`), this also:
    /// 1. Reconciles any track newly allocated during this generation against
    ///    unclaimed earlier-generation analysis tracks of the same class using
    ///    full-trajectory spatial overlap (catching objects whose first
    ///    detection shifted by more than `RECONCILE_FRAME_WINDOW` frames);
    /// 2. Prunes un-refreshed earlier-generation generated observations
    ///    (`origin` in `detection`/`recovery`, no accepted mask, not
    ///    referenced by live undo/redo history) so objects dropped by a
    ///    reanalysis do not linger as ghosts.
    pub fn finish_generation(&mut self) -> ProjectResult<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let generation = store::current_generation(&tx)?;
        if generation > 0 {
            let head = store::head_revision(&tx)?;
            let protected = edits::history_protected(&tx)?;
            reconcile_new_tracks_at_finish(&tx, self.source, generation, head, &protected)?;
            prune_stale_generation_observations(&tx, self.source, generation, &protected)?;
            self.session_cache.clear();
        }
        tx.commit()?;
        // Passive checkpoint bounds WAL growth at generation boundaries; it
        // never blocks readers and cannot corrupt anything on interruption.
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        Ok(())
    }

    /// Persists a completed presentation-time index as timeline frame rows in
    /// one transaction (the same pattern as the analysis ingest's frame
    /// writes). First write wins per (source, presentation index); identical
    /// re-persists are no-ops. Returns the number of rows newly inserted.
    /// The timeline index is not an edit: the head revision is untouched.
    pub fn persist_presentation_times(
        &mut self,
        source: SourceId,
        times: &[MediaTime],
    ) -> ProjectResult<u64> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut inserted = 0u64;
        for (index, time) in times.iter().enumerate() {
            inserted += store::insert_frame(&tx, source, FrameIndex(index as u32), *time)? as u64;
        }
        tx.commit()?;
        Ok(inserted)
    }

    /// Replaces the frame rows with `times` WITHOUT touching any
    /// observation: existing rows are UPDATED in place (keyed by
    /// presentation index, which observations reference), missing rows are
    /// inserted, rows beyond `times` are left in place (reported — deleting
    /// them could orphan observations). Use when a stored index disagrees
    /// with the source binding (e.g. rows written from a synthetic
    /// timestamp approximation); the corrected rows keep every frame-indexed
    /// edit exactly where it was. Not an edit: the head revision is
    /// untouched. Returns the number of rows changed or inserted.
    pub fn rebuild_presentation_times(
        &mut self,
        source: SourceId,
        times: &[MediaTime],
    ) -> ProjectResult<u64> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut changed = 0u64;
        for (index, time) in times.iter().enumerate() {
            changed += store::upsert_frame(&tx, source, FrameIndex(index as u32), *time)? as u64;
        }
        tx.commit()?;
        Ok(changed)
    }

    /// Replaces this document's file with `staged` atomically and reopens.
    /// Refuses with [`ProjectError::StaleEdit`] when the current head is not
    /// `expected_base` (an intervening edit happened while the staged copy
    /// was produced; the caller keeps the prior generation and discards the
    /// staging file). On success the staged copy becomes the live document:
    /// same path, same document id, head revision `expected_base`. Both files
    /// are cleanly closed before the rename and their journal sidecars
    /// removed, so the swap cannot mix a stale WAL into the published file.
    pub fn replace_with(&mut self, staged: &Path, expected_base: RevisionId) -> ProjectResult<()> {
        let head = store::head_revision(&self.conn)?;
        if head != expected_base {
            return Err(ProjectError::StaleEdit {
                expected: expected_base.0,
                head: head.0,
            });
        }
        let document_id = store::document_id(&self.conn)?;
        let frames_before = store::frame_count(&self.conn, self.source)?;

        // Validate the staged copy BEFORE closing `self.conn` or renaming so a
        // corrupt staged file can never overwrite the live document or leave
        // `self.conn` wedged on an empty in-memory connection.
        {
            let staged_conn = open_conn(staged, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            let new_head = store::head_revision(&staged_conn)?;
            if new_head < expected_base {
                return Err(Corrupt(format!(
                    "published staged head {new_head:?} lost history against expected {expected_base:?}"
                )));
            }
            if store::document_id(&staged_conn)? != document_id {
                return Err(Corrupt(
                    "published staged document id diverges from the live document".into(),
                ));
            }
            if store::frame_count(&staged_conn, self.source)? < frames_before {
                return Err(Corrupt("published staged copy lost timeline frames".into()));
            }
        }

        // Close the live handle so the rename can replace the file
        // (Windows refuses to rename over an open file). An in-memory
        // connection takes the field's place until the new file is opened.
        self.conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        let closed = std::mem::replace(&mut self.conn, Connection::open_in_memory()?);
        if let Err((_conn, e)) = closed.close() {
            // Reopen the live document before propagating so the session is
            // never left wedged on an empty in-memory database.
            if let Ok(reopened) = open_conn(&self.path, OpenFlags::SQLITE_OPEN_READ_WRITE) {
                let _ = configure_conn(&reopened);
                self.conn = reopened;
            }
            return Err(e.into());
        }

        let sidecar =
            |base: &Path, suffix: &str| PathBuf::from(format!("{}{}", base.display(), suffix));
        for suffix in ["-wal", "-shm"] {
            let _ = std::fs::remove_file(sidecar(&self.path, suffix));
            let _ = std::fs::remove_file(sidecar(staged, suffix));
        }

        match std::fs::rename(staged, &self.path) {
            Ok(()) => {}
            Err(e) => {
                // Restore the live document before propagating: the session
                // must keep working on the prior generation.
                self.conn = open_conn(&self.path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
                configure_conn(&self.conn)?;
                return Err(e.into());
            }
        }

        let conn = open_conn(&self.path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        configure_conn(&conn)?;
        self.conn = conn;
        Ok(())
    }

    // ---- edits -------------------------------------------------------------

    /// Applies one atomic edit command. Fails with [`ProjectError::StaleEdit`]
    /// unless the current head equals `expected_base`. The inverse is computed
    /// from the pre-edit state inside the same transaction, the redo branch is
    /// discarded, and the head increments by one.
    pub fn apply_edit(
        &mut self,
        cmd: blurcue_domain::EditCommand,
        expected_base: RevisionId,
    ) -> ProjectResult<EditOutcome> {
        edits::apply_user_edit(&mut self.conn, cmd, expected_base)
    }

    /// Applies `cmds` in ONE transaction as ONE edit: one revision and one
    /// undo step for the whole group (e.g. "Refine all boxes to masks").
    pub fn apply_edits_grouped(
        &mut self,
        cmds: Vec<blurcue_domain::EditCommand>,
        expected_base: RevisionId,
    ) -> ProjectResult<EditOutcome> {
        edits::apply_user_edits_grouped(&mut self.conn, cmds, expected_base)
    }

    /// Applies a sequence of edit commands in ONE SQLite transaction. Fails
    /// with [`ProjectError::StaleEdit`] unless the head equals `expected_base`
    /// at start; otherwise each command advances the head revision and records
    /// its inverse in order.
    pub fn apply_edits_batch(
        &mut self,
        cmds: Vec<blurcue_domain::EditCommand>,
        expected_base: RevisionId,
    ) -> ProjectResult<EditOutcome> {
        edits::apply_user_edits_batch(&mut self.conn, cmds, expected_base)
    }

    /// Applies analysis-internal changes (offline gap bridging, backward
    /// backfill patches) in ONE transaction. Each command has exactly the row
    /// effects of the same user edit, but it is NOT an edit: no edit-log row,
    /// no undo step, the head revision, undo chain and redo stack are
    /// untouched (the contract of analysis ingest). All-or-nothing.
    pub fn apply_machine_edits(
        &mut self,
        cmds: Vec<blurcue_domain::EditCommand>,
    ) -> ProjectResult<EditOutcome> {
        edits::apply_machine_edits(&mut self.conn, cmds)
    }

    /// Analysis-internal tracklet merge: the row effects of
    /// [`blurcue_domain::EditCommand::MergeTracks`] applied as a machine
    /// change (see [`Self::apply_machine_edits`]), so a person's undo never
    /// un-merges an automatic link. Refused with
    /// [`ProjectError::InvalidEdit`] when the undo/redo history refers to
    /// either track: their recorded inverses must keep applying.
    pub fn merge_machine_tracks(&mut self, target: TrackId, source: TrackId) -> ProjectResult<()> {
        edits::merge_machine_tracks(&mut self.conn, target, source)
    }

    /// Undoes the top live command by committing its stored inverse as a new
    /// edit. Same stale checks as [`Self::apply_edit`].
    pub fn undo(&mut self, expected_base: RevisionId) -> ProjectResult<EditOutcome> {
        edits::undo(&mut self.conn, expected_base)
    }

    /// Re-applies the most recently undone command as a new edit. The redo
    /// branch is discarded by the next new edit.
    pub fn redo(&mut self, expected_base: RevisionId) -> ProjectResult<EditOutcome> {
        edits::redo(&mut self.conn, expected_base)
    }

    // ---- queries -----------------------------------------------------------

    pub fn tracks(&self) -> ProjectResult<Vec<Track>> {
        store::tracks(&self.conn)
    }

    pub fn observations_at(&self, frame: FrameKey) -> ProjectResult<Vec<Observation>> {
        store::observations_at(&self.conn, frame)
    }

    pub fn observations_for_track(&self, track: TrackId) -> ProjectResult<Vec<Observation>> {
        store::observations_for_track(&self.conn, track)
    }

    /// Visible observations of `tracks` (every track when `None`), grouped
    /// by track, in one SQL pass; same visibility and order as
    /// [`Self::observations_for_track`]. Tracks without visible
    /// observations are absent.
    pub fn observations_for_tracks(
        &self,
        tracks: Option<&[TrackId]>,
    ) -> ProjectResult<std::collections::BTreeMap<TrackId, Vec<Observation>>> {
        store::observations_for_tracks(&self.conn, tracks)
    }

    /// Visible observations of every track except `exclude` on frames
    /// `from..=to` of `source` (frame, then track order).
    pub fn observations_in_frames_except_track(
        &self,
        exclude: TrackId,
        source: SourceId,
        from: FrameIndex,
        to: FrameIndex,
    ) -> ProjectResult<Vec<Observation>> {
        store::observations_in_frames_except_track(&self.conn, exclude, source, from, to)
    }

    pub fn mask(&self, mask: MaskId) -> ProjectResult<Option<RoiMask>> {
        Ok(mask_store::mask_row(&self.conn, mask)?.map(|row| row.to_roi()))
    }

    /// Contiguous stale-coverage ranges at the head revision: derived frames
    /// whose committed geometry predates the seed edit they depend on.
    pub fn stale_spans(&self) -> ProjectResult<Vec<StaleSpan>> {
        store::stale_ranges(&self.conn)
    }

    pub fn suppressions(&self) -> ProjectResult<Vec<Suppression>> {
        store::suppressions(&self.conn)
    }

    /// Presentation-ordered media times of the source's timeline,
    /// index-aligned: element `i` is presentation index `i`.
    pub fn presentation_times(&self, source: SourceId) -> ProjectResult<Vec<MediaTime>> {
        store::presentation_times(&self.conn, source)
    }

    pub fn frame_count(&self, source: SourceId) -> ProjectResult<u64> {
        store::frame_count(&self.conn, source)
    }

    pub fn head_revision(&self) -> ProjectResult<RevisionId> {
        store::head_revision(&self.conn)
    }

    pub fn document_id(&self) -> ProjectResult<DocumentId> {
        store::document_id(&self.conn)
    }

    /// The single source binding of the document.
    pub fn source(&self) -> ProjectResult<SourceBinding> {
        Ok(store::source_row(&self.conn)?.binding)
    }

    pub fn source_id(&self) -> SourceId {
        self.source
    }

    pub fn class_map(&self) -> ProjectResult<ClassMap> {
        store::class_map(&self.conn)
    }

    /// The class id for `name`, appended to this document's class map when
    /// missing (application classes beyond the detector's, such as burned-in
    /// text). Older builds read the extra row as just another class name.
    pub fn ensure_class(&mut self, name: &str) -> ProjectResult<ClassId> {
        let map = store::class_map(&self.conn)?;
        if let Some(id) = map.id_of(name) {
            return Ok(id);
        }
        let next = u8::try_from(map.len())
            .map_err(|_| crate::ProjectError::Corrupt("class map full".into()))?;
        self.conn.execute(
            "INSERT INTO class_map (class_id, name) VALUES (?1, ?2)",
            params![next as i64, name],
        )?;
        Ok(ClassId(next))
    }

    /// The id the next created track will receive (tracks created by one
    /// grouped edit get consecutive ids from here).
    pub fn next_track_id(&self) -> ProjectResult<TrackId> {
        let v = store::meta_get_required(&self.conn, store::META_NEXT_TRACK)?;
        v.parse::<u64>()
            .map(TrackId)
            .map_err(|e| crate::ProjectError::Corrupt(format!("bad next_track_id {v:?}: {e}")))
    }

    /// Current analysis generation.
    pub fn generation(&self) -> ProjectResult<u32> {
        store::current_generation(&self.conn)
    }

    // ---- relinking ---------------------------------------------------------

    /// Relinks the source video to a new path. `fingerprint` is the media
    /// layer's content fingerprint of the candidate file, when known: a
    /// mismatch is refused with [`ProjectError::FingerprintMismatch`] unless
    /// `relink_unverified` is set, in which case the recorded fingerprint is
    /// updated too. With `None` only the path is rewritten.
    pub fn set_source_path(
        &mut self,
        path: &Path,
        fingerprint: Option<&str>,
        relink_unverified: bool,
    ) -> ProjectResult<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row = store::source_row(&tx)?;
        let new_fingerprint = match fingerprint {
            None => None,
            Some(found) if found == row.binding.fingerprint => None,
            Some(found) if relink_unverified => Some(found.to_string()),
            Some(found) => {
                return Err(ProjectError::FingerprintMismatch {
                    expected: row.binding.fingerprint,
                    found: found.to_string(),
                });
            }
        };
        store::update_source_path(&tx, row.id, path, new_fingerprint.as_deref())?;
        tx.commit()?;
        Ok(())
    }

    // ---- snapshots / Save As ----------------------------------------------

    /// Pins an independent read-only copy of the document's current state in
    /// memory (SQLite backup API). The snapshot never sees later edits.
    pub fn snapshot(&self) -> ProjectResult<Snapshot> {
        snapshot::snapshot(&self.conn)
    }

    /// Saves a verified copy of the document to `dest` without touching the
    /// open file: backup to a sibling temporary path, verify the copy
    /// (head revision, document id, frame count), fsync, then atomically
    /// rename. A failure at any point leaves the destination missing or the
    /// previous destination intact, never partially written.
    pub fn save_as(&self, dest: &Path) -> ProjectResult<()> {
        let source_row = store::source_row(&self.conn)?;
        snapshot::save_as(&self.conn, dest, source_row.id)
    }

    /// Updates geometry in-place for existing machine-origin, mask-less
    /// observations (e.g. offline RTS Kalman smoothing) in a single SQLite
    /// transaction without altering `origin`, `score`, or `anchor` stamps.
    /// Manual rows, observations with accepted masks, and rows/slots
    /// referenced by the live undo/redo history are silently skipped.
    pub fn smooth_machine_observations(
        &mut self,
        updates: &[(TrackId, FrameKey, NormalizedRect)],
    ) -> ProjectResult<usize> {
        if updates.is_empty() {
            return Ok(0);
        }
        let rev = self.head_revision()?;
        let tx = self.conn.unchecked_transaction()?;
        let protected = edits::history_protected(&tx)?;
        let mut updated = 0usize;
        for &(track, frame, rect) in updates {
            if protected.frames.contains(&(track, frame)) {
                continue;
            }
            let Some(row) = store::observation_row_at(&tx, track, frame)? else {
                continue;
            };
            if row.origin.is_manual()
                || row.mask_id.is_some()
                || protected.observations.contains(&row.obs_id)
            {
                continue;
            }
            store::set_observation_geometry(&tx, row.obs_id, rect, row.origin, rev)?;
            updated += 1;
        }
        tx.commit()?;
        Ok(updated)
    }

    // ---- test support ------------------------------------------------------

    #[cfg(test)]
    pub(crate) fn with_connection<T>(
        &self,
        f: impl FnOnce(&Connection) -> ProjectResult<T>,
    ) -> ProjectResult<T> {
        f(&self.conn)
    }
}

/// Minimum IoU between a new-generation detection and an earlier
/// generation's row to count as a spatial match during finish-time
/// trajectory reconciliation.
const RECONCILE_MIN_IOU: f32 = 0.3;

/// Frames either side searched for earlier-generation rows (a borderline
/// detection may start or skip a frame earlier or later).
const RECONCILE_FRAME_WINDOW: u32 = 2;
/// Finish-time trajectory matching: share of the new track's frames that
/// overlap the earlier track in time (have an earlier row within
/// [`RECONCILE_FRAME_WINDOW`]) and must also match it spatially. A different
/// object that merely crosses (or enters over) the earlier track's position
/// for a few frames stays far below this and keeps its own track.
const RECONCILE_MIN_COVERAGE: f32 = 0.6;
/// Finish-time trajectory matching: minimum spatially matching frames (or
/// every time-overlapping frame, when fewer overlap).
const RECONCILE_MIN_MATCHED: usize = 3;

/// Looks up (or allocates) the project track for an inference session track
/// within `generation`. `create` carries the class/origin for allocation on
/// first sight; `None` requires an existing mapping in the current
/// generation.
///
/// Session ids restart per analysis run and ByteTrack numbers tracks in
/// creation order, so a session id says nothing about which object it is in
/// another generation. Every session track first seen in a generation gets
/// its own generation-local track here; cross-generation reconciliation runs
/// once the full trajectory is ingested in [`ProjectDocument::finish_generation`]
/// (`reconcile_new_tracks_at_finish`) so a single overlapping entry frame can
/// never hand a suppression to a different object.
fn resolve_session(
    tx: &Connection,
    cache: &mut HashMap<(u32, u64), TrackId>,
    generation: u32,
    session_track: u64,
    create: Option<(ClassId, TrackOrigin)>,
    head: RevisionId,
    new_tracks: &mut Vec<TrackId>,
) -> ProjectResult<TrackId> {
    if let Some(track) = cache.get(&(generation, session_track)) {
        return Ok(*track);
    }
    // This generation's mapping (the cache is per handle; the table survives
    // a reopen mid-generation).
    let existing: Option<i64> = tx
        .query_row(
            "SELECT track_id FROM session_map
             WHERE generation = ?1 AND session_track = ?2",
            params![generation as i64, session_track as i64],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(id) = existing {
        let track = TrackId(id as u64);
        cache.insert((generation, session_track), track);
        return Ok(track);
    }
    let Some((class, origin)) = create else {
        return Err(InvalidEdit(format!(
            "session track {session_track} referenced before first sight"
        )));
    };
    if !store::class_exists(tx, class)? {
        return Err(InvalidEdit(format!("unknown class {class:?}")));
    }
    let track = TrackId(store::bump_counter(tx, store::META_NEXT_TRACK)? as u64);
    store::insert_track(
        tx,
        &store::TrackRow {
            track_id: track,
            class,
            label: None,
            origin,
            status: TrackStatus::Active,
            revision: head,
        },
    )?;
    tx.execute(
        "INSERT INTO session_map (generation, session_track, track_id) VALUES (?1, ?2, ?3)",
        params![generation as i64, session_track as i64, track.0 as i64],
    )?;
    cache.insert((generation, session_track), track);
    new_tracks.push(track);
    Ok(track)
}

/// Post-ingest trajectory reconciliation for a reanalysis generation: any
/// analysis track newly allocated in `generation` (e.g. because its first
/// detection landed more than `RECONCILE_FRAME_WINDOW` frames before or after
/// the earlier generation's observations) is matched by full-trajectory
/// spatial overlap against unclaimed earlier-generation analysis tracks of
/// the same class and merged onto the winning track.
fn reconcile_new_tracks_at_finish(
    tx: &Connection,
    source: SourceId,
    generation: u32,
    head: RevisionId,
    protected: &edits::HistoryProtected,
) -> ProjectResult<()> {
    struct NewTrack {
        id: TrackId,
        class: ClassId,
        status: TrackStatus,
    }

    let mut new_stmt = tx.prepare(
        "SELECT t.track_id, t.class_id, t.label, t.origin, t.status, t.end_frame, t.end_reason, t.revision
         FROM tracks t
         WHERE t.origin != 'manual'
           AND EXISTS (SELECT 1 FROM session_map m
                       WHERE m.track_id = t.track_id AND m.generation = ?1)
           AND NOT EXISTS (SELECT 1 FROM session_map m
                           WHERE m.track_id = t.track_id AND m.generation < ?1)
         ORDER BY t.track_id",
    )?;
    let new_tracks: Vec<NewTrack> = new_stmt
        .query_map(params![generation as i64], store::read_track_row)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|t| !protected.tracks.contains(&t.track_id.0))
        .map(|t| NewTrack {
            id: t.track_id,
            class: t.class,
            status: t.status,
        })
        .collect();
    if new_tracks.is_empty() {
        return Ok(());
    }

    let mut old_stmt = tx.prepare(
        "SELECT t.track_id, t.class_id
         FROM tracks t
         WHERE EXISTS (SELECT 1 FROM session_map m
                       WHERE m.track_id = t.track_id AND m.generation < ?1)
           AND NOT EXISTS (SELECT 1 FROM session_map m
                           WHERE m.track_id = t.track_id AND m.generation = ?1)
         ORDER BY t.track_id",
    )?;
    let old_tracks: Vec<(TrackId, ClassId)> = old_stmt
        .query_map(params![generation as i64], |r| {
            Ok((
                TrackId(r.get::<_, i64>(0)? as u64),
                ClassId(r.get::<_, i64>(1)? as u8),
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    if old_tracks.is_empty() {
        return Ok(());
    }

    let load_frames =
        |track: TrackId, gen_cmp: &str| -> ProjectResult<Vec<(u32, NormalizedRect)>> {
            let sql = format!(
                "SELECT frame_index, x, y, w, h
             FROM observations
             WHERE track_id = ?1 AND source_id = ?2 AND generation {gen_cmp} ?3
             ORDER BY frame_index"
            );
            let mut stmt = tx.prepare(&sql)?;
            let rows = stmt.query_map(
                params![track.0 as i64, source.0 as i64, generation as i64],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)? as u32,
                        r.get::<_, f64>(1)?,
                        r.get::<_, f64>(2)?,
                        r.get::<_, f64>(3)?,
                        r.get::<_, f64>(4)?,
                    ))
                },
            )?;
            let mut out = Vec::new();
            for row in rows {
                let (f, x, y, w, h) = row?;
                if let Ok(rect) = NormalizedRect::new(x as f32, y as f32, w as f32, h as f32) {
                    out.push((f, rect));
                }
            }
            Ok(out)
        };

    let mut new_obs_map: HashMap<TrackId, Vec<(u32, NormalizedRect)>> = HashMap::new();
    for nt in &new_tracks {
        new_obs_map.insert(nt.id, load_frames(nt.id, "=")?);
    }
    let mut old_obs_map: HashMap<TrackId, Vec<(u32, NormalizedRect)>> = HashMap::new();
    for &(old_id, _) in &old_tracks {
        old_obs_map.insert(old_id, load_frames(old_id, "<")?);
    }

    // Score every same-class (new, old) pair by total overlapping IoU.
    let mut candidates: Vec<(f32, usize, TrackId, TrackId)> = Vec::new();
    for nt in &new_tracks {
        let n_frames = &new_obs_map[&nt.id];
        if n_frames.is_empty() {
            continue;
        }
        for &(old_id, old_class) in &old_tracks {
            if old_class != nt.class {
                continue;
            }
            let o_frames = &old_obs_map[&old_id];
            if o_frames.is_empty() {
                continue;
            }
            let mut total_iou = 0.0f32;
            let mut matched = 0usize;
            let mut overlapping = 0usize;
            for &(nf, nr) in n_frames {
                let mut best_iou = 0.0f32;
                let mut overlaps = false;
                for &(of, or) in o_frames {
                    if of.abs_diff(nf) > RECONCILE_FRAME_WINDOW {
                        continue;
                    }
                    overlaps = true;
                    let iou = nr.iou(&or);
                    if iou > best_iou {
                        best_iou = iou;
                    }
                }
                if overlaps {
                    overlapping += 1;
                }
                if best_iou >= RECONCILE_MIN_IOU {
                    total_iou += best_iou;
                    matched += 1;
                }
            }
            // The same object matches over most of the time both tracks
            // exist; a passer-by matches only while crossing. Inheriting the
            // earlier track's suppressions on a weak match would unredact a
            // different object, so a weak match keeps the new track separate
            // (which errs toward redacting).
            let enough = matched >= RECONCILE_MIN_MATCHED.min(overlapping)
                && matched as f32 >= RECONCILE_MIN_COVERAGE * overlapping as f32;
            if matched > 0 && enough {
                candidates.push((total_iou, matched, nt.id, old_id));
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.3.0.cmp(&b.3.0))
            .then_with(|| a.2.0.cmp(&b.2.0))
    });

    let mut used_new = std::collections::HashSet::new();
    let mut used_old = std::collections::HashSet::new();
    let status_by_new: HashMap<TrackId, TrackStatus> =
        new_tracks.iter().map(|t| (t.id, t.status)).collect();

    for (_, _, new_id, old_id) in candidates {
        if !used_new.insert(new_id) || !used_old.insert(old_id) {
            continue;
        }
        let mut obs_stmt = tx.prepare(&format!(
            "SELECT {} FROM observations WHERE track_id = ?1 ORDER BY frame_index",
            store::OBS_COLS
        ))?;
        let new_rows: Vec<store::ObsRow> = obs_stmt
            .query_map(params![new_id.0 as i64], store::read_obs_row)?
            .collect::<Result<Vec<_>, _>>()?;
        drop(obs_stmt);

        for new_row in new_rows {
            let existing = store::observation_row_at(tx, old_id, new_row.frame)?;
            match existing {
                Some(old) if old.origin.is_manual() => {
                    store::delete_observation_by_id(tx, new_row.obs_id)?;
                }
                Some(old) if new_row.origin.is_generated() => {
                    if let Some(m) = old.mask_id
                        && old.rect != new_row.rect
                    {
                        store::set_observation_mask(tx, old.obs_id, None, head)?;
                        mask_store::delete_mask(tx, m)?;
                    }
                    let mut updated = old;
                    updated.rect = new_row.rect;
                    updated.origin = new_row.origin;
                    updated.score = new_row.score;
                    updated.generation = new_row.generation;
                    updated.anchor = new_row.anchor;
                    updated.anchor_criterion = new_row.anchor_criterion;
                    updated.extent = None;
                    updated.stale = false;
                    store::update_observation_content(tx, &updated)?;
                    store::delete_observation_by_id(tx, new_row.obs_id)?;
                }
                Some(_) => {
                    store::delete_observation_by_id(tx, new_row.obs_id)?;
                }
                // Never insert into an empty slot referenced by undo/redo
                // history (e.g. a deleted frame or an undone AddObservation on
                // the redo stack): keep the slot empty so Undo/Redo replays
                // cleanly, while still reconciling the rest of the track.
                None if protected.frames.contains(&(old_id, new_row.frame)) => {
                    store::delete_observation_by_id(tx, new_row.obs_id)?;
                }
                None => {
                    tx.execute(
                        "UPDATE observations SET track_id = ?1 WHERE obs_id = ?2",
                        params![old_id.0 as i64, new_row.obs_id],
                    )?;
                }
            }
        }

        if let Some(TrackStatus::Ended { last_frame, reason }) = status_by_new.get(&new_id).copied()
            && !store::has_manual_anchor_after(tx, old_id, last_frame)?
        {
            store::set_track_status(tx, old_id, TrackStatus::Ended { last_frame, reason }, head)?;
        }

        tx.execute(
            "UPDATE session_map SET track_id = ?1 WHERE generation = ?2 AND track_id = ?3",
            params![old_id.0 as i64, generation as i64, new_id.0 as i64],
        )?;
        store::delete_track_rows(tx, new_id)?;
    }

    Ok(())
}

/// Removes un-refreshed generated observations from earlier analysis
/// generations (`generation < current_generation`), while strictly sparing:
/// - manual / edited rows (only `detection` and `recovery` origins are pruned);
/// - observations carrying a user-accepted mask (`mask_id IS NOT NULL`);
/// - any observation id or `(track, frame)` slot referenced by the live undo
///   chain or redo stack.
fn prune_stale_generation_observations(
    tx: &Connection,
    source: SourceId,
    generation: u32,
    protected: &edits::HistoryProtected,
) -> ProjectResult<()> {
    let mut stmt = tx.prepare(
        "SELECT obs_id, track_id, frame_index
         FROM observations
         WHERE source_id = ?1
           AND generation < ?2
           AND origin IN ('detection', 'recovery')
           AND mask_id IS NULL",
    )?;
    let stale: Vec<(i64, TrackId, FrameKey)> = stmt
        .query_map(params![source.0 as i64, generation as i64], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                TrackId(r.get::<_, i64>(1)? as u64),
                FrameKey::new(source, FrameIndex(r.get::<_, i64>(2)? as u32)),
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    for (obs_id, track, frame) in stale {
        if protected.observations.contains(&obs_id) || protected.frames.contains(&(track, frame)) {
            continue;
        }
        store::delete_observation_by_id(tx, obs_id)?;
    }

    // Drop analysis tracks that pruning left completely empty (no observations,
    // no suppressions, not referenced by undo/redo history) so stricter reruns
    // do not leave ghost lanes in the track list.
    let mut empty_stmt = tx.prepare(
        "SELECT t.track_id
         FROM tracks t
         WHERE t.origin != 'manual'
           AND NOT EXISTS (SELECT 1 FROM observations o WHERE o.track_id = t.track_id)
           AND NOT EXISTS (SELECT 1 FROM suppressions s WHERE s.track_id = t.track_id)",
    )?;
    let empty_tracks: Vec<TrackId> = empty_stmt
        .query_map([], |r| Ok(TrackId(r.get::<_, i64>(0)? as u64)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(empty_stmt);
    for track in empty_tracks {
        if protected.tracks.contains(&track.0) {
            continue;
        }
        store::delete_track_rows(tx, track)?;
    }
    Ok(())
}

impl std::fmt::Debug for ProjectDocument {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectDocument")
            .field("path", &self.path)
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

fn open_conn(path: &Path, flags: OpenFlags) -> ProjectResult<Connection> {
    let conn = Connection::open_with_flags(path, flags)?;
    conn.busy_timeout(std::time::Duration::from_millis(5_000))?;
    Ok(conn)
}

/// Per-connection pragmas: enforced foreign keys, WAL journaling, and a
/// synchronous level that survives process crashes (NORMAL under WAL).
fn configure_conn(conn: &Connection) -> ProjectResult<()> {
    conn.pragma_update(None, "foreign_keys", "ON")?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "cache_size", -64_000)?;
    conn.pragma_update(None, "temp_store", "MEMORY")?;
    conn.pragma_update(None, "mmap_size", 268_435_456)?;
    Ok(())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Maps errors from the first (read-only) meta probe of `open` to typed
/// project errors; a file that is not SQLite at all must never panic.
fn map_open_error(err: rusqlite::Error) -> ProjectError {
    match &err {
        rusqlite::Error::SqliteFailure(ffi, msg) => match ffi.code {
            rusqlite::ErrorCode::NotADatabase => Corrupt(format!(
                "not a sqlite database{}",
                msg.clone().map(|m| format!(": {m}")).unwrap_or_default()
            )),
            _ => NotAProject(format!("unreadable project meta: {err}")),
        },
        _ => NotAProject(format!("unreadable project meta: {err}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_domain::Rational;

    fn binding() -> SourceBinding {
        SourceBinding {
            path: PathBuf::from("/media/orig.mp4"),
            stream_index: 0,
            fingerprint: "fp-doc".into(),
            bytes: 42,
            duration_seconds: 1.5,
            coded_width: 1920,
            coded_height: 1080,
            orientation: Orientation::Deg90,
            time_base: Rational::new(1, 60000),
            start_pts: 3003,
        }
    }

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("blurcue-doc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.blurcue"));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[test]
    fn create_open_roundtrip_source_and_class_map() {
        let path = temp_path("roundtrip");
        {
            let mut doc =
                ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
            assert_eq!(doc.source_id(), SourceId(1));
            assert_eq!(doc.generation().unwrap(), 0);
            assert_eq!(doc.head_revision().unwrap(), RevisionId(0));
            let id = doc.document_id().unwrap();
            assert!(!id.0.is_empty());
            let map = doc.class_map().unwrap();
            assert_eq!(map.len(), 5);
            doc.close().unwrap();
        }
        let mut doc = ProjectDocument::open(&path).unwrap();
        let s = doc.source().unwrap();
        assert_eq!(s.fingerprint, "fp-doc");
        assert_eq!(s.orientation, Orientation::Deg90);
        assert_eq!(s.time_base, Rational::new(1, 60000));
        assert_eq!(s.start_pts, 3003);
        assert_eq!(s.stream_index, 0);
        assert_eq!(s.coded_width, 1920);
        doc.close().unwrap();
    }

    #[test]
    fn create_refuses_existing_destination() {
        let path = temp_path("exists");
        let _doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        let err = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap_err();
        assert!(
            matches!(err, ProjectError::Io(e) if e.kind() == std::io::ErrorKind::AlreadyExists)
        );
    }

    #[test]
    fn v1_projects_migrate_to_v2_with_a_backup() {
        let path = temp_path("v1-migrate");
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        doc.close().unwrap();
        // Turn it back into a v1 file.
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "DROP INDEX IF EXISTS session_map_track;
             DROP TABLE edit_mask_blobs;
             ALTER TABLE edits DROP COLUMN format_version;
             ALTER TABLE redo_stack DROP COLUMN format_version;
             UPDATE meta SET value = '1' WHERE key = 'schema_version';",
        )
        .unwrap();
        drop(conn);

        let mut doc = ProjectDocument::open(&path).unwrap();
        let (version, has_table, has_index) = doc
            .with_connection(|c| {
                let v: String = c.query_row(
                    "SELECT value FROM meta WHERE key = 'schema_version'",
                    [],
                    |r| r.get(0),
                )?;
                let t: i64 = c.query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE name = 'edit_mask_blobs'",
                    [],
                    |r| r.get(0),
                )?;
                let idx: i64 = c.query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'session_map_track'",
                    [],
                    |r| r.get(0),
                )?;
                Ok((v, t, idx))
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION.to_string());
        assert_eq!(has_table, 1);
        assert_eq!(has_index, 1);
        doc.close().unwrap();
        let backup = path.with_file_name(format!(
            "{}.v1.bak",
            path.file_name().unwrap().to_string_lossy()
        ));
        assert!(backup.is_file(), "pre-migration backup written");
        let _ = std::fs::remove_file(backup);
    }

    #[test]
    fn open_rejects_unknown_schema_version_before_writes() {
        let path = temp_path("schema999");
        // Hand-write a minimal project-shaped db with a future version.
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO meta VALUES ('schema_version', '999');",
        )
        .unwrap();
        drop(conn);
        let before = std::fs::read(&path).unwrap();

        let err = ProjectDocument::open(&path).unwrap_err();
        assert!(
            matches!(
                err,
                ProjectError::UnsupportedSchema {
                    found: 999,
                    supported: SCHEMA_VERSION
                }
            ),
            "unexpected error: {err:?}"
        );
        // The rejection must not have written anything.
        let after = std::fs::read(&path).unwrap();
        assert_eq!(before, after, "open() wrote to a file with unknown schema");
    }

    #[test]
    fn open_rejects_non_project_and_corrupt_files() {
        let dir = std::env::temp_dir().join(format!("blurcue-doc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Valid sqlite file without our meta table.
        let meta_only = dir.join("meta_only.blurcue");
        let _ = std::fs::remove_file(&meta_only);
        let conn = Connection::open(&meta_only).unwrap();
        conn.execute_batch("CREATE TABLE other (x INTEGER);")
            .unwrap();
        drop(conn);
        let err = ProjectDocument::open(&meta_only).unwrap_err();
        assert!(matches!(err, ProjectError::NotAProject(_)), "got {err:?}");

        // Random bytes: not a database.
        let garbage = dir.join("garbage.blurcue");
        std::fs::write(&garbage, [0u8; 4096]).unwrap();
        let err = ProjectDocument::open(&garbage).unwrap_err();
        assert!(matches!(err, ProjectError::Corrupt(_)), "got {err:?}");

        // Truncated real project: header intact, content missing.
        let real = temp_path("truncated_src");
        let _doc = ProjectDocument::create(&real, binding(), &ClassMap::application()).unwrap();
        drop(_doc);
        let bytes = std::fs::read(&real).unwrap();
        let truncated = dir.join("truncated.blurcue");
        std::fs::write(&truncated, &bytes[..bytes.len() / 2]).unwrap();
        let result = ProjectDocument::open(&truncated);
        match result {
            Ok(doc) => {
                // A WAL-mode file truncated mid-page can still open if the
                // checkpointed content is intact; it must at least be usable.
                let _ = doc.frame_count(SourceId(1)).unwrap();
            }
            Err(err) => assert!(matches!(
                err,
                ProjectError::Corrupt(_) | ProjectError::NotAProject(_) | ProjectError::Sqlite(_)
            )),
        }
    }

    #[test]
    fn missing_file_is_a_clean_error() {
        let path = temp_path("nope");
        let err = ProjectDocument::open(&path).unwrap_err();
        assert!(matches!(err, ProjectError::Io(e) if e.kind() == std::io::ErrorKind::NotFound));
    }

    #[test]
    fn relink_requires_matching_fingerprint_unless_forced() {
        let path = temp_path("relink");
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        let new_path = PathBuf::from("/media/moved.mp4");

        // Mismatch without the force flag is refused.
        let err = doc
            .set_source_path(&new_path, Some("different"), false)
            .unwrap_err();
        assert!(
            matches!(err, ProjectError::FingerprintMismatch { ref expected, ref found }
                if expected == "fp-doc" && found == "different"),
            "got {err:?}"
        );
        assert_eq!(doc.source().unwrap().path, PathBuf::from("/media/orig.mp4"));

        // Matching fingerprint relinks.
        doc.set_source_path(&new_path, Some("fp-doc"), false)
            .unwrap();
        assert_eq!(doc.source().unwrap().path, new_path);
        assert_eq!(doc.source().unwrap().fingerprint, "fp-doc");

        // Forced relink accepts and records the new fingerprint.
        doc.set_source_path(&PathBuf::from("/media/recovered.mp4"), Some("fp-new"), true)
            .unwrap();
        let s = doc.source().unwrap();
        assert_eq!(s.path, PathBuf::from("/media/recovered.mp4"));
        assert_eq!(s.fingerprint, "fp-new");
        doc.close().unwrap();
    }

    #[test]
    fn presentation_times_are_index_aligned() {
        let path = temp_path("times");
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        for i in 0..4u32 {
            doc.ingest_frame(IngestFrame {
                key: FrameKey::new(SourceId(1), FrameIndex(i)),
                time: MediaTime::new(3003 * i64::from(i), Rational::new(1, 60000)),
                detections: vec![],
                track_events: vec![],
            })
            .unwrap();
        }
        assert_eq!(doc.frame_count(SourceId(1)).unwrap(), 4);
        let times = doc.presentation_times(SourceId(1)).unwrap();
        assert_eq!(times.len(), 4);
        assert_eq!(times[3], MediaTime::new(9009, Rational::new(1, 60000)));
        assert_eq!(doc.frame_count(SourceId(7)).unwrap(), 0);
        assert!(doc.presentation_times(SourceId(7)).unwrap().is_empty());
        doc.close().unwrap();
    }
}
