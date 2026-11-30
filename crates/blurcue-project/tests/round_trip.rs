//! Round trip: create, ingest a synthetic clip, edit, undo/redo, Save As,
//! reopen fresh, and compare the full logical state exactly.

use blurcue_domain::{
    ClassId, ClassMap, EditCommand, FrameIndex, FrameKey, FrameSpan, MaskId, MediaTime,
    NormalizedRect, ObservationOrigin, Orientation, PixelRect, Rational, SourceId, Suppression,
    TrackEndReason, TrackId, TrackOrigin, TrackStatus,
};
use blurcue_project::document::{IngestDetection, IngestFrame, TrackEvent};
use blurcue_project::{ProjectDocument, SourceBinding};

const FRAMES: u32 = 90;
const TB: Rational = Rational { num: 1, den: 30 };

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).expect("valid rect")
}

fn binding(path: &str) -> SourceBinding {
    SourceBinding {
        path: path.into(),
        stream_index: 0,
        fingerprint: "fp-roundtrip".into(),
        bytes: 1 << 20,
        duration_seconds: 3.0,
        coded_width: 1920,
        coded_height: 1080,
        orientation: Orientation::Deg0,
        time_base: TB,
        start_pts: 0,
    }
}

/// Deterministic 10x2 ROI mask with a few set pixels.
fn test_mask(x: i32, y: i32) -> blurcue_domain::RoiMask {
    let bounds = PixelRect::new(x, y, 10, 2).unwrap();
    let stride = blurcue_domain::RoiMask::stride(10) as usize;
    let mut mask = blurcue_domain::RoiMask::new(bounds, vec![0u8; stride * 2]).unwrap();
    mask.set(0, 0, true);
    mask.set(9, 1, true);
    mask.set(4, 0, true);
    mask
}

/// Ingests the synthetic clip:
/// * session 1: face detections on every frame 0..90,
/// * session 2: plate detections on frames 0..=60, ended there,
/// * session 3: person detections on frames 10..=89, with a flagged review
///   gap for 30..=33 and a suppression target at 45..=50.
fn ingest_clip(doc: &mut ProjectDocument) {
    for i in 0..FRAMES {
        let mut detections = Vec::new();
        detections.push(IngestDetection {
            session_track: 1,
            class: ClassId(1),
            rect: rect(0.10, 0.10, 0.20, 0.20),
            origin: ObservationOrigin::Detection,
            score: Some(0.93),
            anchor: None,
        });
        if i <= 60 {
            detections.push(IngestDetection {
                session_track: 2,
                class: ClassId(3),
                rect: rect(0.50, 0.60, 0.10, 0.08),
                origin: ObservationOrigin::Detection,
                score: Some(0.81),
                anchor: None,
            });
        }
        if i >= 10 {
            detections.push(IngestDetection {
                session_track: 3,
                class: ClassId(2),
                rect: rect(0.70, 0.30, 0.15, 0.40),
                origin: ObservationOrigin::Detection,
                score: Some(0.77),
                anchor: None,
            });
        }

        let mut track_events = Vec::new();
        if i == 0 {
            track_events.push(TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: ClassId(1),
                origin: TrackOrigin::Detection,
            });
        }
        if i == 10 {
            track_events.push(TrackEvent::SessionFirstSeen {
                session_track: 3,
                class: ClassId(2),
                origin: TrackOrigin::Detection,
            });
        }
        if i == 60 {
            track_events.push(TrackEvent::SessionEnded {
                session_track: 2,
                last_frame: FrameIndex(60),
                reason: TrackEndReason::RetiredWindowExpired,
            });
        }

        doc.ingest_frame(IngestFrame {
            key: key(i),
            time: MediaTime::new(3003 * i64::from(i), TB),
            detections,
            track_events,
        })
        .expect("ingest frame");
    }
}

#[test]
fn full_round_trip_preserves_everything() {
    let dir = std::env::temp_dir().join(format!("blurcue-roundtrip-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("original.blurcue");
    let _ = std::fs::remove_file(&path);

    let mut doc =
        ProjectDocument::create(&path, binding("/media/clip.mp4"), &ClassMap::application())
            .expect("create");
    ingest_clip(&mut doc);

    // --- five edits ---------------------------------------------------------
    doc.apply_edit(
        EditCommand::CreateManualTrack {
            frame: key(20),
            class: ClassId(3),
            rect: rect(0.05, 0.05, 0.12, 0.12),
        },
        doc.head_revision().expect("head"),
    )
    .expect("create manual track");

    doc.apply_edit(
        EditCommand::SetObservationRect {
            track: TrackId(1),
            frame: key(10),
            rect: rect(0.11, 0.09, 0.22, 0.21),
        },
        doc.head_revision().expect("head"),
    )
    .expect("set rect");

    doc.apply_edit(
        EditCommand::SuppressSpan {
            track: TrackId(3),
            span: FrameSpan::new(FrameIndex(45), FrameIndex(50)),
        },
        doc.head_revision().expect("head"),
    )
    .expect("suppress span");

    let mask = test_mask(100, 200);
    doc.apply_edit(
        EditCommand::AcceptMask {
            track: TrackId(1),
            frame: key(5),
            mask: mask.clone(),
        },
        doc.head_revision().expect("head"),
    )
    .expect("accept mask");

    doc.apply_edit(
        EditCommand::SplitTrack {
            track: TrackId(1),
            at: FrameIndex(50),
        },
        doc.head_revision().expect("head"),
    )
    .expect("split track");

    assert_eq!(
        doc.head_revision().expect("head"),
        blurcue_domain::RevisionId(5)
    );

    // --- undo 2, redo 1 ------------------------------------------------------
    doc.undo(doc.head_revision().expect("head"))
        .expect("undo split");
    doc.undo(doc.head_revision().expect("head"))
        .expect("undo mask");
    doc.redo(doc.head_revision().expect("head"))
        .expect("redo mask");

    assert_eq!(
        doc.head_revision().expect("head"),
        blurcue_domain::RevisionId(8)
    );

    // Live-state spot checks before Save As.
    assert_eq!(doc.tracks().expect("tracks").len(), 4);
    assert!(doc.mask(MaskId(1)).expect("mask").is_some());
    assert_eq!(doc.suppressions().expect("suppressions").len(), 1);
    let original_doc_id = doc.document_id().expect("doc id");
    let original_source = doc.source().expect("source");

    // --- Save As and reopen the copy with a fresh handle ---------------------
    let copy_path = dir.join("copy.blurcue");
    let _ = std::fs::remove_file(&copy_path);
    doc.save_as(&copy_path).expect("save_as");
    doc.close().expect("close original");

    let mut reopened = ProjectDocument::open(&copy_path).expect("reopen copy");

    // Identity and timeline.
    assert_eq!(reopened.document_id().expect("doc id"), original_doc_id);
    assert_eq!(
        reopened.head_revision().expect("head"),
        blurcue_domain::RevisionId(8)
    );
    assert_eq!(reopened.source().expect("source"), original_source);
    assert_eq!(
        reopened.frame_count(SourceId(1)).expect("frames"),
        u64::from(FRAMES)
    );
    let times = reopened.presentation_times(SourceId(1)).expect("times");
    assert_eq!(times.len(), FRAMES as usize);
    assert_eq!(times[89], MediaTime::new(3003 * 89, TB));

    // Class map survived.
    let map = reopened.class_map().expect("class map");
    assert_eq!(map.len(), 5);
    assert_eq!(map.id_of("face"), Some(ClassId(1)));

    // --- tracks exactly -------------------------------------------------------
    let tracks = reopened.tracks().expect("tracks");
    let ids: Vec<u64> = tracks.iter().map(|t| t.id.0).collect();
    assert_eq!(ids, vec![1, 2, 3, 4]);
    let track1 = &tracks[0];
    assert_eq!(track1.class, ClassId(1));
    assert_eq!(track1.origin, TrackOrigin::Detection);
    assert!(track1.is_active());
    // The undone split is gone: track 1 spans the whole clip again.
    let track1_obs = reopened.observations_for_track(TrackId(1)).expect("obs 1");
    assert_eq!(track1_obs.len(), 90);
    assert_eq!(track1_obs[0].frame.index, FrameIndex(0));
    assert_eq!(track1_obs[89].frame.index, FrameIndex(89));

    let track2 = &tracks[1];
    assert_eq!(
        track2.status,
        TrackStatus::Ended {
            last_frame: FrameIndex(60),
            reason: TrackEndReason::RetiredWindowExpired
        }
    );
    let track2_obs = reopened.observations_for_track(TrackId(2)).expect("obs 2");
    assert_eq!(track2_obs.len(), 61);

    let track3 = &tracks[2];
    assert_eq!(track3.class, ClassId(2));
    assert!(track3.is_active());

    let track4 = &tracks[3];
    assert_eq!(track4.origin, TrackOrigin::Manual);
    assert_eq!(track4.class, ClassId(3));
    let track4_obs = reopened.observations_for_track(TrackId(4)).expect("obs 4");
    assert_eq!(track4_obs.len(), 1);
    assert_eq!(track4_obs[0].frame, key(20));
    assert_eq!(track4_obs[0].rect, rect(0.05, 0.05, 0.12, 0.12));
    assert_eq!(track4_obs[0].origin, ObservationOrigin::Manual);

    // The manual rect adjustment survived (origin flipped to manual_adjust).
    let edited = reopened
        .observations_at(key(10))
        .expect("obs at 10")
        .into_iter()
        .find(|o| o.track == TrackId(1))
        .expect("edited observation");
    assert_eq!(edited.rect, rect(0.11, 0.09, 0.22, 0.21));
    assert_eq!(edited.origin, ObservationOrigin::ManualAdjust);

    // --- masks byte-exact -----------------------------------------------------
    let stored_mask = reopened.mask(MaskId(1)).expect("mask").expect("present");
    assert_eq!(stored_mask, mask);
    let obs5 = reopened
        .observations_at(key(5))
        .expect("obs at 5")
        .into_iter()
        .find(|o| o.track == TrackId(1))
        .expect("masked observation");
    assert_eq!(obs5.mask, Some(MaskId(1)));

    // --- suppressions ---------------------------------------------------------
    assert_eq!(
        reopened.suppressions().expect("suppressions"),
        vec![Suppression {
            id: 1,
            track: TrackId(3),
            from: FrameIndex(45),
            to: FrameIndex(50),
        }]
    );

    // --- undo history still works after reopening ------------------------------
    reopened
        .undo(blurcue_domain::RevisionId(8))
        .expect("undo after reopen");
    assert!(reopened.mask(MaskId(1)).expect("mask").is_none());
    reopened
        .redo(blurcue_domain::RevisionId(9))
        .expect("redo after reopen");
    assert_eq!(
        reopened.mask(MaskId(1)).expect("mask").expect("present"),
        mask
    );

    reopened.close().expect("close copy");
}
