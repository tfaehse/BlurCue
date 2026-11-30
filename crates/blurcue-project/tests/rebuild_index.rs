//! The stored-index repair (the reviewed fix #4 timing defect): frame rows
//! written from a synthetic approximation (index×33 @ 1/30) are corrected
//! to the real demuxed times IN PLACE while every frame-indexed edit keeps
//! its position.

use blurcue_domain::{FrameIndex, MediaTime, Rational, SourceId};
use blurcue_project::document::{IngestFrame, ProjectDocument, SourceBinding};

fn binding(path: &std::path::Path) -> SourceBinding {
    SourceBinding {
        path: path.to_path_buf(),
        stream_index: 0,
        fingerprint: "fp".into(),
        bytes: 1,
        duration_seconds: 3.0,
        coded_width: 640,
        coded_height: 360,
        orientation: blurcue_domain::Orientation::Deg0,
        time_base: Rational::new(1, 15360),
        start_pts: 0,
    }
}

/// A manual box on frame 41 (frame-indexed edit that must survive).
fn seed_frame_41(doc: &mut ProjectDocument) {
    doc.ingest_frame(IngestFrame {
        key: blurcue_domain::FrameKey::new(SourceId(1), FrameIndex(41)),
        time: MediaTime::new(629_760, Rational::new(1, 15360)),
        detections: Vec::new(),
        track_events: Vec::new(),
    })
    .expect("ingest anchor");
    let manual = blurcue_domain::NormalizedRect::new(0.1, 0.1, 0.3, 0.3).expect("rect");
    doc.apply_edit(
        blurcue_domain::EditCommand::CreateManualTrack {
            frame: blurcue_domain::FrameKey::new(SourceId(1), FrameIndex(41)),
            class: blurcue_domain::ClassId(1),
            rect: manual,
        },
        doc.head_revision().expect("head"),
    )
    .expect("manual track");
}

#[test]
fn rebuild_corrects_rows_and_preserves_frame_indexed_edits() {
    let work = std::env::temp_dir().join(format!("blurcue-rebuild-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("workdir");
    let path = work.join("doc.blurcue");
    let _ = std::fs::remove_file(&path);

    let mut doc = ProjectDocument::create(
        &path,
        binding(&path.parent().unwrap().join("clip.mp4")),
        &blurcue_domain::ClassMap::application(),
    )
    .expect("create");
    seed_frame_41(&mut doc);

    // The DEFECT: rows written as index*33 @ 1/30 (the old dense fixture).
    let wrong: Vec<MediaTime> = (0..85)
        .map(|i| MediaTime::new(i as i64 * 33, Rational::new(1, 30)))
        .collect();
    let _ = doc
        .persist_presentation_times(SourceId(1), &wrong)
        .expect("persist wrong");
    let head_before = doc.head_revision().expect("head");

    // The repair: real demuxed times (30 fps CFR: index/30 s in 1/15360).
    let real: Vec<MediaTime> = (0..90)
        .map(|i| MediaTime::new(i as i64 * 512, Rational::new(1, 15360)))
        .collect();
    let changed = doc
        .rebuild_presentation_times(SourceId(1), &real)
        .expect("rebuild");

    let times = doc.presentation_times(SourceId(1)).expect("times");
    assert_eq!(times.len(), 90, "missing rows were inserted");
    assert_eq!(times[42].seconds_f64(), 1.4, "frame 42 is 1.4 s (was 46.2)");
    assert_eq!(times[84].seconds_f64(), 2.8, "frame 84 is 2.8 s (was 92.4)");
    // Rows corrected in place: 85 updates + 5 inserts (changed counts
    // writes; the exact split is asserted via the values above).
    assert!(changed >= 85, "corrected at least the 85 wrong rows");
    // Not an edit: the head revision is untouched.
    assert_eq!(
        doc.head_revision().expect("head"),
        head_before,
        "rebuild is not an edit"
    );
    // Frame-indexed edits survive: the manual track's box is still on 41.
    let tracks = doc.tracks().expect("tracks");
    assert_eq!(tracks.len(), 1, "the manual track still exists");
    let obs = doc
        .observations_for_track(tracks[0].id)
        .expect("observations");
    assert_eq!(obs.len(), 1, "exactly the seeded box");
    assert_eq!(obs[0].frame.index, FrameIndex(41), "box still on frame 41");

    let _ = std::fs::remove_dir_all(&work);
}
