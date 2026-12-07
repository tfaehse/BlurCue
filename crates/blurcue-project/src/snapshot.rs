//! Read snapshots pinned via the SQLite backup API, and verified Save As.
//!
//! A [`Snapshot`] is an independent in-memory copy of the document taken at
//! one instant: later edits on the live document never change it, which is
//! what lets a long reviewed export pin one revision while the editor keeps
//! saving. `save_as` copies to a sibling temporary file, verifies the copy,
//! fsyncs and atomically renames it; the open document is never touched and a
//! failure never leaves a partial destination.

use crate::ProjectError::{Corrupt, InvalidEdit};
use crate::ProjectResult;
use crate::mask_store;
use crate::observations as store;
use crate::observations::SourceRow;
use rusqlite::backup::Backup;
use rusqlite::{Connection, OpenFlags};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;

use blurcue_domain::{
    ClassMap, DocumentId, FrameKey, MaskId, MediaTime, RevisionId, RoiMask, SourceId, Suppression,
    Track,
};

/// Pages copied per backup step; small documents finish in one step.
const BACKUP_PAGE_STEP: i32 = 256;

/// An immutable, independent read view of one document state.
pub struct Snapshot {
    conn: Connection,
}

impl Snapshot {
    /// Opens a lightweight read-only WAL connection directly against `path`
    /// without copying the database into memory. Ideal for short-lived point
    /// reads (such as compositing one preview frame); drop promptly so file
    /// swaps on Windows are never blocked. For long-running exports that must
    /// pin one revision across concurrent edits, use [`ProjectDocument::snapshot`].
    pub fn open_read_only(path: &Path) -> ProjectResult<Self> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(Duration::from_millis(5_000))?;
        Ok(Self { conn })
    }

    /// Head revision at the moment the snapshot was pinned.
    pub fn head_revision(&self) -> ProjectResult<RevisionId> {
        store::head_revision(&self.conn)
    }

    pub fn document_id(&self) -> ProjectResult<DocumentId> {
        store::document_id(&self.conn)
    }

    pub fn tracks(&self) -> ProjectResult<Vec<Track>> {
        store::tracks(&self.conn)
    }

    pub fn observations_at(
        &self,
        frame: FrameKey,
    ) -> ProjectResult<Vec<blurcue_domain::Observation>> {
        store::observations_at(&self.conn, frame)
    }

    pub fn mask(&self, mask: MaskId) -> ProjectResult<Option<RoiMask>> {
        Ok(mask_store::mask_row(&self.conn, mask)?.map(|row| row.to_roi()))
    }

    pub fn presentation_times(&self, source: SourceId) -> ProjectResult<Vec<MediaTime>> {
        store::presentation_times(&self.conn, source)
    }

    pub fn frame_count(&self, source: SourceId) -> ProjectResult<u64> {
        store::frame_count(&self.conn, source)
    }

    /// Contiguous stale-coverage ranges at the pinned revision: derived
    /// frames whose committed geometry predates the seed edit they depend
    /// on. A reviewed export refuses these ranges instead of silently
    /// rendering outdated redaction.
    pub fn stale_spans(&self) -> ProjectResult<Vec<blurcue_domain::StaleSpan>> {
        store::stale_ranges(&self.conn)
    }

    pub fn suppressions(&self) -> ProjectResult<Vec<Suppression>> {
        store::suppressions(&self.conn)
    }

    pub fn source(&self) -> ProjectResult<crate::document::SourceBinding> {
        Ok(store::source_row(&self.conn)?.binding)
    }

    pub fn class_map(&self) -> ProjectResult<ClassMap> {
        store::class_map(&self.conn)
    }
}

/// Pins a consistent in-memory copy of `from`'s current state.
pub(crate) fn snapshot(from: &Connection) -> ProjectResult<Snapshot> {
    let mut conn = Connection::open_in_memory()?;
    {
        let backup = Backup::new(from, &mut conn)?;
        backup.run_to_completion(BACKUP_PAGE_STEP, Duration::from_millis(1), None)?;
    }
    Ok(Snapshot { conn })
}

/// Copies `source_conn` into `dest` through a verified sibling temporary file
/// and an atomic rename. The source file is only read, never written.
pub(crate) fn save_as(
    source_conn: &Connection,
    dest: &Path,
    source_id: SourceId,
) -> ProjectResult<()> {
    if dest.is_dir() {
        return Err(InvalidEdit(format!(
            "project destination is a directory: {}",
            dest.display()
        )));
    }
    let tmp = dest.with_extension(format!("blurcue.tmp-{}", std::process::id()));
    // A crashed run of the same pid could have left a stale temporary file.
    let _ = std::fs::remove_file(&tmp);

    let outcome = write_verified_copy(source_conn, &tmp, source_id);
    if let Err(err) = outcome {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }

    // Test-only hook: fail after the verified backup exists, before the
    // rename. The destination must remain untouched.
    if crate::test_hooks::FAIL_SAVE_AS_AFTER_BACKUP.load(Ordering::SeqCst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(crate::ProjectError::Io(std::io::Error::other(
            "simulated failure after backup (test hook)",
        )));
    }

    // Durable copy, then atomic publication. The sync handle must carry
    // write access: on Windows, FlushFileBuffers on a read-only-opened file
    // fails with Access Denied (the copy itself was already closed by the
    // backup above).
    {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp)?;
        file.sync_all()?;
    }
    sync_parent_dir(dest)?;
    std::fs::rename(&tmp, dest)?;
    sync_parent_dir(dest)?;
    Ok(())
}

fn write_verified_copy(
    source_conn: &Connection,
    tmp: &Path,
    source_id: SourceId,
) -> ProjectResult<()> {
    let mut dest_conn = Connection::open_with_flags(
        tmp,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    )?;
    dest_conn.busy_timeout(Duration::from_millis(5_000))?;
    {
        let backup = Backup::new(source_conn, &mut dest_conn)?;
        backup.run_to_completion(BACKUP_PAGE_STEP, Duration::from_millis(1), None)?;
    }
    verify_copy(source_conn, &dest_conn, source_id)?;
    drop(dest_conn);
    Ok(())
}

/// Compares head revision, document id and frame count between the live
/// document and the copy. Any divergence aborts the save.
fn verify_copy(
    source_conn: &Connection,
    copy: &Connection,
    source_id: SourceId,
) -> ProjectResult<()> {
    let src_head = store::head_revision(source_conn)?;
    let copy_head = store::head_revision(copy)?;
    if src_head != copy_head {
        return Err(Corrupt(format!(
            "copy head {copy_head:?} diverges from source head {src_head:?}"
        )));
    }
    let src_id = store::document_id(source_conn)?;
    let copy_id = store::document_id(copy)?;
    if src_id != copy_id {
        return Err(Corrupt(format!(
            "copy document id diverges from source ({:?} vs {:?})",
            copy_id.0, src_id.0
        )));
    }
    let src_frames = store::frame_count(source_conn, source_id)?;
    let copy_frames = store::frame_count(copy, source_id)?;
    if src_frames != copy_frames {
        return Err(Corrupt(format!(
            "copy frame count {copy_frames} diverges from source {src_frames}"
        )));
    }
    let src_source = store::source_row(source_conn)?;
    let copy_source: SourceRow = store::source_row(copy)?;
    if src_source.binding.fingerprint != copy_source.binding.fingerprint {
        return Err(Corrupt(
            "copy source fingerprint diverges from source".into(),
        ));
    }
    Ok(())
}

/// fsyncs the containing directory so the rename itself is durable (unix).
fn sync_parent_dir(dest: &Path) -> ProjectResult<()> {
    #[cfg(unix)]
    {
        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let dir = std::fs::File::open(parent)?;
        dir.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = dest;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{IngestDetection, IngestFrame, ProjectDocument, SourceBinding};
    use blurcue_domain::{
        ClassId, ClassMap, FrameIndex, FrameKey, MediaTime, NormalizedRect, ObservationOrigin,
        Orientation, Rational, SourceId, TrackId, TrackOrigin,
    };
    use std::path::PathBuf;

    fn binding() -> SourceBinding {
        SourceBinding {
            path: PathBuf::from("/media/snap.mp4"),
            stream_index: 0,
            fingerprint: "fp-snap".into(),
            bytes: 9,
            duration_seconds: 2.0,
            coded_width: 640,
            coded_height: 360,
            orientation: Orientation::Deg0,
            time_base: Rational::new(1, 30),
            start_pts: 0,
        }
    }

    fn key(index: u32) -> FrameKey {
        FrameKey::new(SourceId(1), FrameIndex(index))
    }

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("blurcue-snapshot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.blurcue"));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// A snapshot at revision A stays frozen while the live document moves to
    /// revision B.
    #[test]
    fn snapshot_is_frozen_across_edits() {
        let path = temp_path("frozen");
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        for i in 0..3u32 {
            doc.ingest_frame(IngestFrame {
                key: key(i),
                time: MediaTime::new(i64::from(i), Rational::new(1, 30)),
                detections: vec![IngestDetection {
                    session_track: 1,
                    class: ClassId(1),
                    rect: NormalizedRect::new(0.1, 0.1, 0.2, 0.2).unwrap(),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.9),
                    anchor: None,
                }],
                track_events: if i == 0 {
                    vec![crate::document::TrackEvent::SessionFirstSeen {
                        session_track: 1,
                        class: ClassId(1),
                        origin: TrackOrigin::Detection,
                    }]
                } else {
                    vec![]
                },
            })
            .unwrap();
        }
        let snap = doc.snapshot().unwrap();
        assert_eq!(snap.head_revision().unwrap(), RevisionId(0));
        assert_eq!(snap.observations_at(key(0)).unwrap().len(), 1);
        assert_eq!(snap.frame_count(SourceId(1)).unwrap(), 3);

        doc.apply_edit(
            blurcue_domain::EditCommand::DeleteTrack { track: TrackId(1) },
            doc.head_revision().unwrap(),
        )
        .unwrap();

        // Live doc has changed; snapshot A is unchanged.
        assert_eq!(doc.tracks().unwrap().len(), 0);
        assert_eq!(snap.head_revision().unwrap(), RevisionId(0));
        assert_eq!(snap.tracks().unwrap().len(), 1);
        assert_eq!(snap.observations_at(key(0)).unwrap().len(), 1);
        assert_eq!(snap.suppressions().unwrap().len(), 0);
        assert_eq!(snap.class_map().unwrap().len(), 5);
        assert_eq!(snap.document_id().unwrap(), doc.document_id().unwrap());
    }

    /// save_as produces a verified copy and never touches the source.
    #[test]
    fn save_as_copies_and_leaves_source_usable() {
        let path = temp_path("src");
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        doc.apply_edit(
            blurcue_domain::EditCommand::SetTrackLabel {
                track: TrackId(1),
                label: "x".into(),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap_err(); // unknown track: rejected, head stays 0

        let dest_parent =
            std::env::temp_dir().join(format!("blurcue-saveas-{}", std::process::id()));
        std::fs::create_dir_all(&dest_parent).unwrap();
        let dest = dest_parent.join("copy.blurcue");
        let _ = std::fs::remove_file(&dest);

        doc.save_as(&dest).unwrap();
        assert!(dest.exists());

        // Source still opens with identical content.
        doc.close().unwrap();
        let mut reopened = ProjectDocument::open(&path).unwrap();
        let mut copy = ProjectDocument::open(&dest).unwrap();
        assert_eq!(reopened.document_id().unwrap(), copy.document_id().unwrap());
        assert_eq!(
            reopened.head_revision().unwrap(),
            copy.head_revision().unwrap()
        );
        assert_eq!(reopened.source().unwrap(), copy.source().unwrap());
        reopened.close().unwrap();
        copy.close().unwrap();
    }
}
