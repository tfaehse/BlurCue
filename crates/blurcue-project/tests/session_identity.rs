//! Cross-generation track identity (architecture review F4, privacy).
//!
//! ByteTrack numbers session tracks in creation order, so a reanalysis
//! (other settings, or one changed borderline detection) can renumber the
//! same objects. A session first seen in a new generation must continue an
//! earlier track only by class and geometry, never by its session number:
//! otherwise a "keep unblurred" suppression moves onto a different object
//! and that object is exported unredacted.

use blurcue_domain::{
    ClassId, ClassMap, EditCommand, FrameIndex, FrameKey, FrameSpan, MediaTime, NormalizedRect,
    ObservationOrigin, Orientation, Rational, SourceId, TrackId, TrackOrigin,
};
use blurcue_project::document::{
    IngestDetection, IngestFrame, ProjectDocument, SourceBinding, TrackEvent,
};

const FACE: ClassId = ClassId(1);
const PLATE: ClassId = ClassId(3);

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32, y: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, 0.1, 0.1).unwrap()
}

fn left() -> NormalizedRect {
    rect(0.1, 0.1)
}

fn right() -> NormalizedRect {
    rect(0.7, 0.1)
}

fn open_doc(name: &str) -> (std::path::PathBuf, ProjectDocument) {
    let path = std::env::temp_dir().join(format!(
        "blurcue-session-identity-{name}-{}.blurcue",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let binding = SourceBinding {
        path: std::path::PathBuf::from("/media/identity.mp4"),
        stream_index: 0,
        fingerprint: "fp-session-identity".into(),
        bytes: 1 << 20,
        duration_seconds: 1.0,
        coded_width: 640,
        coded_height: 360,
        orientation: Orientation::Deg0,
        time_base: Rational::new(1, 30),
        start_pts: 0,
    };
    let doc = ProjectDocument::create(&path, binding, &ClassMap::application()).unwrap();
    (path, doc)
}

/// Ingests one generation: each `(session, class, rect)` is a detection on
/// every frame `0..10`, first seen on frame 0.
fn ingest_run(doc: &mut ProjectDocument, objects: &[(u64, ClassId, NormalizedRect)]) {
    for f in 0..10u32 {
        let detections = objects
            .iter()
            .map(|&(session_track, class, rect)| IngestDetection {
                session_track,
                class,
                rect,
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                anchor: None,
            })
            .collect();
        let track_events = if f == 0 {
            objects
                .iter()
                .map(|&(session_track, class, _)| TrackEvent::SessionFirstSeen {
                    session_track,
                    class,
                    origin: TrackOrigin::Detection,
                })
                .collect()
        } else {
            Vec::new()
        };
        doc.ingest_frame(IngestFrame {
            key: key(f),
            time: MediaTime::new(f as i64, Rational::new(1, 30)),
            detections,
            track_events,
        })
        .unwrap();
    }
    doc.finish_generation().unwrap();
}

fn track_at(doc: &ProjectDocument, frame: u32, r: NormalizedRect) -> TrackId {
    doc.observations_at(key(frame))
        .unwrap()
        .into_iter()
        .find(|o| o.rect == r)
        .unwrap_or_else(|| panic!("no visible box at {r:?} on frame {frame}"))
        .track
}

fn suppress(doc: &mut ProjectDocument, track: TrackId) {
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track,
            span: FrameSpan::new(FrameIndex(0), FrameIndex(9)),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
}

#[test]
fn renumbered_rerun_keeps_suppression_on_the_same_object() {
    let (path, mut doc) = open_doc("swap");
    ingest_run(&mut doc, &[(1, FACE, left()), (2, FACE, right())]);
    let a = track_at(&doc, 5, left());
    let b = track_at(&doc, 5, right());
    suppress(&mut doc, b);

    doc.begin_generation("rerun", "renumbered").unwrap();
    // Same objects, session numbers swapped.
    ingest_run(&mut doc, &[(2, FACE, left()), (1, FACE, right())]);

    let visible = doc.observations_at(key(5)).unwrap();
    assert_eq!(visible.len(), 1, "only the unsuppressed face is visible");
    assert_eq!(visible[0].rect, left(), "A stays redacted");
    assert_eq!(visible[0].track, a, "A keeps its track");
    assert_eq!(doc.tracks().unwrap().len(), 2, "no tracks were added");
    let suppressed = doc.suppressions().unwrap();
    assert_eq!(suppressed.len(), 1);
    assert_eq!(suppressed[0].track, b);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn same_numbering_still_continues_the_track() {
    let (path, mut doc) = open_doc("same");
    ingest_run(&mut doc, &[(1, FACE, left()), (2, FACE, right())]);
    let a = track_at(&doc, 5, left());
    let b = track_at(&doc, 5, right());
    suppress(&mut doc, b);

    doc.begin_generation("rerun", "same numbering").unwrap();
    // Slightly moved boxes, same numbering.
    ingest_run(
        &mut doc,
        &[(1, FACE, rect(0.11, 0.1)), (2, FACE, rect(0.71, 0.1))],
    );

    let visible = doc.observations_at(key(5)).unwrap();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].track, a);
    assert_eq!(visible[0].rect, rect(0.11, 0.1), "generated row replaced");
    assert_eq!(doc.tracks().unwrap().len(), 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn class_mismatch_never_continues_a_track() {
    let (path, mut doc) = open_doc("class");
    ingest_run(&mut doc, &[(1, FACE, left())]);
    let face = track_at(&doc, 5, left());
    suppress(&mut doc, face);

    doc.begin_generation("rerun", "class change").unwrap();
    // Same session number, same place, different class: a new track, and
    // the face suppression does not hide the plate.
    ingest_run(&mut doc, &[(1, PLATE, left())]);

    let visible = doc.observations_at(key(5)).unwrap();
    assert_eq!(visible.len(), 1, "the plate is redacted");
    assert_ne!(visible[0].track, face);
    assert_eq!(doc.tracks().unwrap().len(), 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_new_object_elsewhere_gets_a_new_track() {
    let (path, mut doc) = open_doc("elsewhere");
    ingest_run(&mut doc, &[(1, FACE, left())]);
    let a = track_at(&doc, 5, left());
    suppress(&mut doc, a);

    doc.begin_generation("rerun", "different object").unwrap();
    // Session 1 again, but nowhere near A: it must not inherit A's
    // suppression.
    ingest_run(&mut doc, &[(1, FACE, right())]);

    let visible = doc.observations_at(key(5)).unwrap();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].rect, right());
    assert_ne!(visible[0].track, a);
    let _ = std::fs::remove_file(&path);
}
