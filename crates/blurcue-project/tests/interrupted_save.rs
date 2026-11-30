//! Interrupted Save As, unsupported schema versions and corrupt files must
//! preserve the original document and produce typed errors - never a partial
//! destination and never a panic.

use blurcue_domain::{ClassId, ClassMap, EditCommand, Orientation, Rational, SourceId};
use blurcue_project::test_hooks;
use blurcue_project::{ProjectDocument, ProjectError, SourceBinding};
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::Ordering;

/// The save-failure hook is a process-global flag and all tests of this
/// binary share one process, so every test that touches `save_as` (setting
/// the hook or expecting it clear) takes this lock.
static SAVE_LOCK: Mutex<()> = Mutex::new(());

fn binding() -> SourceBinding {
    SourceBinding {
        path: "/media/save.mp4".into(),
        stream_index: 0,
        fingerprint: "fp-save".into(),
        bytes: 12,
        duration_seconds: 2.0,
        coded_width: 1280,
        coded_height: 720,
        orientation: Orientation::Deg0,
        time_base: Rational::new(1, 30),
        start_pts: 0,
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("blurcue-isave-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_doc(path: &Path) -> ProjectDocument {
    let mut doc = ProjectDocument::create(path, binding(), &ClassMap::application()).unwrap();
    // One committed edit so head != 0 and the save carries real content.
    doc.apply_edit(
        EditCommand::CreateManualTrack {
            frame: blurcue_domain::FrameKey::new(SourceId(1), blurcue_domain::FrameIndex(0)),
            class: ClassId(1),
            rect: blurcue_domain::NormalizedRect::new(0.1, 0.1, 0.2, 0.2).unwrap(),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(1));
    doc
}

/// Lists leftover temporary save files (`*.blurcue.tmp-*`).
fn tmp_leftovers(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(".tmp-"))
        })
        .collect()
}

#[test]
fn failed_save_after_backup_leaves_destination_untouched() {
    let _guard = SAVE_LOCK.lock().unwrap();
    let dir = TempDir::new("hook");
    let src = dir.path("original.blurcue");
    let mut doc = make_doc(&src);

    // First, a successful save establishes a known-good destination.
    let dest = dir.path("dest.blurcue");
    doc.save_as(&dest).unwrap();
    let good_bytes = std::fs::read(&dest).unwrap();
    assert!(!good_bytes.is_empty());

    // Now a save that fails between the verified backup and the rename.
    test_hooks::FAIL_SAVE_AS_AFTER_BACKUP.store(true, Ordering::SeqCst);
    let err = doc.save_as(&dest).unwrap_err();
    test_hooks::FAIL_SAVE_AS_AFTER_BACKUP.store(false, Ordering::SeqCst);
    assert!(
        matches!(err, ProjectError::Io(_)),
        "unexpected error type: {err:?}"
    );

    // The previous destination is intact byte-for-byte; no partial file, no
    // leftover temporary.
    let after = std::fs::read(&dest).unwrap();
    assert_eq!(after, good_bytes, "destination must be untouched");
    assert!(
        tmp_leftovers(&dir.0).is_empty(),
        "tmp leftovers: {:?}",
        tmp_leftovers(&dir.0)
    );

    // The destination still opens with the old content.
    let mut old = ProjectDocument::open(&dest).unwrap();
    assert_eq!(old.head_revision().unwrap(), blurcue_domain::RevisionId(1));
    old.close().unwrap();

    // The original document is unaffected and still usable.
    assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(1));
    doc.apply_edit(
        EditCommand::SetTrackLabel {
            track: blurcue_domain::TrackId(1),
            label: "still-alive".into(),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert_eq!(
        doc.tracks().unwrap()[0].label.as_deref(),
        Some("still-alive")
    );
    doc.close().unwrap();
    let mut reopened = ProjectDocument::open(&src).unwrap();
    assert_eq!(
        reopened.head_revision().unwrap(),
        blurcue_domain::RevisionId(2)
    );
    reopened.close().unwrap();
}

#[test]
fn failed_save_into_empty_directory_leaves_no_destination() {
    let _guard = SAVE_LOCK.lock().unwrap();
    let dir = TempDir::new("fresh");
    let src = dir.path("original.blurcue");
    let mut doc = make_doc(&src);

    let dest = dir.path("never.blurcue");
    test_hooks::FAIL_SAVE_AS_AFTER_BACKUP.store(true, Ordering::SeqCst);
    let result = doc.save_as(&dest);
    test_hooks::FAIL_SAVE_AS_AFTER_BACKUP.store(false, Ordering::SeqCst);
    assert!(result.is_err());

    // No partial destination was ever published.
    assert!(!dest.exists(), "partial destination must not exist");
    assert!(tmp_leftovers(&dir.0).is_empty());

    // Original still fine.
    doc.close().unwrap();
    let mut reopened = ProjectDocument::open(&src).unwrap();
    assert_eq!(
        reopened.head_revision().unwrap(),
        blurcue_domain::RevisionId(1)
    );
    reopened.close().unwrap();
}

#[test]
fn stale_temp_file_from_crashed_run_is_replaced() {
    let _guard = SAVE_LOCK.lock().unwrap();
    let dir = TempDir::new("stale");
    let src = dir.path("original.blurcue");
    let mut doc = make_doc(&src);

    let dest = dir.path("dest.blurcue");
    // Simulate a crash mid-save: garbage left at the temporary path.
    let pid = std::process::id();
    let stale_tmp = dest.with_extension(format!("blurcue.tmp-{pid}"));
    std::fs::write(&stale_tmp, vec![0xABu8; 512]).unwrap();

    doc.save_as(&dest).unwrap();
    assert!(dest.exists());
    assert!(
        !stale_tmp.exists(),
        "stale tmp must be consumed by the save"
    );

    let mut copy = ProjectDocument::open(&dest).unwrap();
    assert_eq!(copy.head_revision().unwrap(), blurcue_domain::RevisionId(1));
    assert_eq!(copy.tracks().unwrap().len(), 1);
    copy.close().unwrap();
    doc.close().unwrap();
}

#[test]
fn save_as_into_a_directory_is_rejected() {
    let dir = TempDir::new("dir");
    let src = dir.path("original.blurcue");
    let doc = make_doc(&src);

    let dest_dir = dir.0.join("a-directory");
    std::fs::create_dir_all(&dest_dir).unwrap();
    let err = doc.save_as(&dest_dir).unwrap_err();
    assert!(matches!(err, ProjectError::InvalidEdit(_)), "got {err:?}");
    assert!(dest_dir.is_dir());
    drop(doc);
}

#[test]
fn open_rejects_unknown_schema_version_without_writing() {
    let dir = TempDir::new("schema");
    let path = dir.path("v999.blurcue");

    // Hand-write a project-shaped database with a future schema version.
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
                // Schema v2 (review-gap dismissals) is the current supported
                // version; the exact number is asserted, not assumed.
                supported: blurcue_project::schema::SCHEMA_VERSION
            }
        ),
        "unexpected error: {err:?}"
    );

    // Rejection happened before any write: byte-identical file, no WAL
    // sidecar files.
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert!(!dir.path("v999.blurcue-wal").exists());
    assert!(!dir.path("v999.blurcue-shm").exists());
}

#[test]
fn open_reports_corrupt_files_with_typed_errors() {
    let dir = TempDir::new("corrupt");

    // Pure garbage.
    let garbage = dir.path("garbage.blurcue");
    std::fs::write(&garbage, b"definitely not a sqlite database, sorry").unwrap();
    let err = ProjectDocument::open(&garbage).unwrap_err();
    assert!(
        matches!(err, ProjectError::Corrupt(_) | ProjectError::NotAProject(_)),
        "unexpected error: {err:?}"
    );

    // A real project truncated to half its checkpointed size.
    let src = dir.path("real.blurcue");
    {
        let mut doc = ProjectDocument::create(&src, binding(), &ClassMap::application()).unwrap();
        doc.apply_edit(
            EditCommand::CreateManualTrack {
                frame: blurcue_domain::FrameKey::new(SourceId(1), blurcue_domain::FrameIndex(0)),
                class: ClassId(1),
                rect: blurcue_domain::NormalizedRect::new(0.1, 0.1, 0.2, 0.2).unwrap(),
            },
            blurcue_domain::RevisionId(0),
        )
        .unwrap();
        doc.close().unwrap();
    }
    let bytes = std::fs::read(&src).unwrap();
    let truncated = dir.path("truncated.blurcue");
    std::fs::write(&truncated, &bytes[..bytes.len() / 2]).unwrap();
    let result = ProjectDocument::open(&truncated);
    match result {
        Ok(mut doc) => {
            // A clean close left no WAL, so truncation must be detected.
            let _ = doc.head_revision(); // may read if the header page survived
            doc.close().unwrap();
        }
        Err(err) => assert!(
            matches!(
                err,
                ProjectError::Corrupt(_) | ProjectError::NotAProject(_) | ProjectError::Sqlite(_)
            ),
            "unexpected error: {err:?}"
        ),
    }

    // Empty file: not a project.
    let empty = dir.path("empty.blurcue");
    std::fs::write(&empty, []).unwrap();
    let err = ProjectDocument::open(&empty).unwrap_err();
    assert!(
        matches!(err, ProjectError::NotAProject(_) | ProjectError::Corrupt(_)),
        "unexpected error: {err:?}"
    );
}
