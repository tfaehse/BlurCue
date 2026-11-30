//! A pinned snapshot must stay frozen at revision A while the live document
//! moves to revision B (and back again through undo/redo).

use blurcue_domain::{
    ClassId, ClassMap, EditCommand, FrameIndex, FrameKey, FrameSpan, MediaTime, NormalizedRect,
    ObservationOrigin, Orientation, Rational, SourceId, TrackId, TrackOrigin,
};
use blurcue_project::document::{IngestDetection, IngestFrame, TrackEvent};
use blurcue_project::{ProjectDocument, SourceBinding};

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).unwrap()
}

#[test]
fn snapshot_at_revision_a_is_unchanged_at_revision_b() {
    let dir = std::env::temp_dir().join(format!("blurcue-rev-iso-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("doc.blurcue");
    let _ = std::fs::remove_file(&path);

    let mut doc = ProjectDocument::create(
        &path,
        SourceBinding {
            path: "/media/a.mp4".into(),
            stream_index: 0,
            fingerprint: "fp-iso".into(),
            bytes: 7,
            duration_seconds: 1.0,
            coded_width: 640,
            coded_height: 480,
            orientation: Orientation::Deg0,
            time_base: Rational::new(1, 30),
            start_pts: 0,
        },
        &ClassMap::application(),
    )
    .unwrap();

    // Two session tracks, 10 frames.
    for i in 0..10u32 {
        doc.ingest_frame(IngestFrame {
            key: key(i),
            time: MediaTime::new(i64::from(i), Rational::new(1, 30)),
            detections: vec![
                IngestDetection {
                    session_track: 1,
                    class: ClassId(1),
                    rect: rect(0.1, 0.1, 0.2, 0.2),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.9),
                    anchor: None,
                },
                IngestDetection {
                    session_track: 2,
                    class: ClassId(2),
                    rect: rect(0.6, 0.6, 0.2, 0.2),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.8),
                    anchor: None,
                },
            ],
            track_events: if i == 0 {
                vec![
                    TrackEvent::SessionFirstSeen {
                        session_track: 1,
                        class: ClassId(1),
                        origin: TrackOrigin::Detection,
                    },
                    TrackEvent::SessionFirstSeen {
                        session_track: 2,
                        class: ClassId(2),
                        origin: TrackOrigin::Detection,
                    },
                ]
            } else {
                vec![]
            },
        })
        .unwrap();
    }

    // --- revision A ------------------------------------------------------------
    let snap_a = doc.snapshot().unwrap();
    assert_eq!(
        snap_a.head_revision().unwrap(),
        blurcue_domain::RevisionId(0)
    );

    let a_tracks = snap_a.tracks().unwrap();
    let a_obs_0 = snap_a.observations_at(key(0)).unwrap();
    let a_obs_5 = snap_a.observations_at(key(5)).unwrap();
    let a_suppressions = snap_a.suppressions().unwrap();
    let a_frame_count = snap_a.frame_count(SourceId(1)).unwrap();
    let a_times = snap_a.presentation_times(SourceId(1)).unwrap();

    // --- move the live document to revision B ----------------------------------
    doc.apply_edit(
        EditCommand::CreateManualTrack {
            frame: key(4),
            class: ClassId(3),
            rect: rect(0.3, 0.3, 0.1, 0.1),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track: TrackId(1),
            frame: key(0),
            rect: rect(0.0, 0.0, 0.5, 0.5),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track: TrackId(2),
            span: FrameSpan::new(FrameIndex(2), FrameIndex(7)),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(3));

    // Snapshot A is untouched by any of it.
    assert_eq!(
        snap_a.head_revision().unwrap(),
        blurcue_domain::RevisionId(0)
    );
    assert_eq!(snap_a.tracks().unwrap(), a_tracks);
    assert_eq!(snap_a.observations_at(key(0)).unwrap(), a_obs_0);
    assert_eq!(snap_a.observations_at(key(5)).unwrap(), a_obs_5);
    assert_eq!(snap_a.suppressions().unwrap(), a_suppressions);
    assert_eq!(snap_a.frame_count(SourceId(1)).unwrap(), a_frame_count);
    assert_eq!(snap_a.presentation_times(SourceId(1)).unwrap(), a_times);

    // Pinned queries at A equal the pre-edit live values.
    let pre_tracks = snap_a.tracks().unwrap();
    assert_eq!(pre_tracks.len(), 2);
    assert_eq!(a_obs_0.len(), 2);
    assert!(
        a_obs_0
            .iter()
            .all(|o| o.rect == rect(0.1, 0.1, 0.2, 0.2) || o.rect == rect(0.6, 0.6, 0.2, 0.2))
    );
    assert!(a_suppressions.is_empty());

    // The live document (B) really moved: three tracks, one suppression,
    // edited rect on track 1.
    assert_eq!(doc.tracks().unwrap().len(), 3);
    assert_eq!(doc.suppressions().unwrap().len(), 1);
    let live_obs_0 = doc.observations_at(key(0)).unwrap();
    let edited = live_obs_0.iter().find(|o| o.track == TrackId(1)).unwrap();
    assert_eq!(edited.rect, rect(0.0, 0.0, 0.5, 0.5));

    // A second snapshot pins B.
    let snap_b = doc.snapshot().unwrap();
    assert_eq!(
        snap_b.head_revision().unwrap(),
        blurcue_domain::RevisionId(3)
    );
    assert_eq!(snap_b.tracks().unwrap().len(), 3);

    // Undo everything back below A's revision count; A remains frozen and
    // unchanged while the log grows.
    doc.undo(blurcue_domain::RevisionId(3)).unwrap();
    doc.undo(blurcue_domain::RevisionId(4)).unwrap();
    doc.undo(blurcue_domain::RevisionId(5)).unwrap();
    assert_eq!(doc.head_revision().unwrap(), blurcue_domain::RevisionId(6));
    assert_eq!(
        snap_a.head_revision().unwrap(),
        blurcue_domain::RevisionId(0)
    );
    assert_eq!(snap_a.tracks().unwrap(), a_tracks);
    // Snapshot B is frozen too, at its own revision.
    assert_eq!(
        snap_b.head_revision().unwrap(),
        blurcue_domain::RevisionId(3)
    );
    assert_eq!(snap_b.tracks().unwrap().len(), 3);

    doc.close().unwrap();
}
