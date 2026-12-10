//! Playback indexing integration at the engine boundary: the built index
//! round-trips through the project document (a reopen never rescans), and
//! partial times drive exact seeks WHILE the index is still growing (the
//! desktop's seek-during-indexing behavior).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use blurcue_domain::{FrameIndex, MediaTime, Rational, SourceId};
use blurcue_engine::editor::EditorSession;
use blurcue_engine::media_index::{build_presentation_times, index_reader};
use blurcue_engine::pipeline::CancelFlag;
use blurcue_media::SourceReader;

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
    p
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "blurcue-media-index-{}-{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Index built by a full decode persists into the open document's frame rows
/// and survives close/reopen: the reopened session serves the exact same
/// times and count with NO further indexing (reopen never rescans).
#[test]
fn index_built_then_persisted_round_trips() {
    let work = temp_dir("roundtrip");
    let project = work.join("video.blurcue");
    let mut session = EditorSession::create_from_video(&project, &fixture()).unwrap();
    assert_eq!(session.frame_count(SourceId(1)).unwrap(), 0);
    assert!(session.presentation_times(SourceId(1)).unwrap().is_empty());

    let cancel = CancelFlag::new();
    let times =
        build_presentation_times(&fixture(), &mut |_, _| {}, &cancel).expect("indexing succeeds");
    assert_eq!(times.len(), 90);

    let inserted = session
        .persist_presentation_times(SourceId(1), &times)
        .expect("persist index");
    assert_eq!(inserted, 90);

    drop(session);
    let mut reopened = EditorSession::open(&project).unwrap();
    assert_eq!(reopened.frame_count(SourceId(1)).unwrap(), 90);
    let stored = reopened.presentation_times(SourceId(1)).unwrap();
    assert_eq!(stored.len(), 90);
    for (a, b) in stored.iter().zip(times.iter()) {
        assert_eq!(a, b, "persisted time drifted from the decoded index");
    }
    // Re-persisting is a no-op (first write wins).
    let again = reopened
        .persist_presentation_times(SourceId(1), &times)
        .unwrap();
    assert_eq!(again, 0, "identical re-persist must not duplicate rows");
    let _ = std::fs::remove_dir_all(&work);
}

/// While the index pass is running, the partial times it has published are
/// already exact: a concurrent seek (a second reader, i.e. the desktop's
/// playback cursor) to the last PARTIAL index lands on precisely that PTS.
/// The pass is unaffected and completes with the full index afterwards.
#[test]
fn seek_during_indexing_uses_partial_times() {
    let video = fixture();
    let cancel = CancelFlag::new();
    let reader = SourceReader::open(&video).unwrap();

    // First partial snapshot (>= 10 frames) published by the running pass.
    let partial: Arc<Mutex<Option<Vec<MediaTime>>>> = Arc::new(Mutex::new(None));
    let partial_cb = partial.clone();

    let handle = std::thread::spawn(move || {
        let mut r = reader;
        index_reader(
            &mut r,
            &mut |times, _| {
                let mut slot = partial_cb.lock().unwrap();
                if times.len() >= 10 && slot.is_none() {
                    *slot = Some(times.to_vec());
                }
            },
            &cancel,
        )
        .expect("indexing completes despite the concurrent seek")
    });

    // Wait for the partial snapshot to land.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while partial.lock().unwrap().is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "indexing never published partial times"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    // Concurrent seek (the playback cursor) against the PARTIAL index.
    let partial_times = partial.lock().unwrap().clone().expect("partial times");
    let frontier = partial_times.len() - 1;
    let mut seek_reader = SourceReader::open(&video).unwrap();
    seek_reader
        .seek_presentation(FrameIndex(frontier as u32))
        .expect("partial index supports an exact seek");
    let frame = seek_reader.next_video().unwrap().expect("frame decoded");
    assert_eq!(frame.index.0 as usize, frontier);
    assert_eq!(frame.time, partial_times[frontier]);

    // The indexing pass was unaffected and completes with the full index.
    let times = handle.join().unwrap();
    assert_eq!(times.len(), 90);
    let _ = std::fs::remove_dir_all(temp_dir("unused"));
}

// ---- stored-index validation (the reviewed fix #4) ------------------------

#[test]
fn stored_index_validation_flags_synthetic_timestamps() {
    let clip = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    let cancel = blurcue_engine::pipeline::CancelFlag::new();

    // The REAL demuxed times: the trustworthy index.
    let real =
        blurcue_engine::media_index::build_presentation_times(&clip, &mut |_, _| {}, &cancel)
            .expect("index fixture");

    // An index built from the source matches exactly (CFR fixture).
    let ok = blurcue_engine::media_index::validate_stored_index(&clip, &real, &cancel)
        .expect("validate");
    assert!(ok.matches(), "real times validate: {ok:?}");

    // The reviewed dense-fixture DEFECT: rows written as index*33 @ 1/30
    // (frame 42 stored at 46.2 s of a 3 s clip) must be flagged, with the
    // first divergent index named.
    let wrong: Vec<MediaTime> = (0..85)
        .map(|i| MediaTime::new(i as i64 * 33, Rational::new(1, 30)))
        .collect();
    let check = blurcue_engine::media_index::validate_stored_index(&clip, &wrong, &cancel)
        .expect("validate wrong");
    assert!(!check.matches(), "synthetic times are flagged: {check:?}");
    // The fixture's first PTS carries the container's start offset, so
    // the synthetic row for frame 0 already diverges from the demuxed
    // truth — exactly the kind of silent drift the check exists to name.
    assert_eq!(
        check.first_divergent,
        Some(0),
        "the synthetic rows diverge from the start"
    );
    assert_eq!(check.source_frames, real.len());
    assert_eq!(check.stored_frames, 85);
    assert!(
        check.explanation().contains("disagrees"),
        "explanation names the disagreement: {}",
        check.explanation()
    );
}
