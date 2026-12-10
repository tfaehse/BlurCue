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

fn ingest_range(
    doc: &mut ProjectDocument,
    frames: std::ops::Range<u32>,
    objects: &[(u64, ClassId, NormalizedRect)],
) {
    let start = frames.start;
    for f in frames {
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
        let track_events = if f == start {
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

#[test]
fn earlier_first_sight_reconciles_at_finish_generation() {
    let (path, mut doc) = open_doc("earlier-first-sight");
    // Gen 0 only detects the object starting at frame 10.
    ingest_range(&mut doc, 10..20, &[(1, FACE, left())]);
    let orig = track_at(&doc, 15, left());
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track: orig,
            span: FrameSpan::new(FrameIndex(0), FrameIndex(19)),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();

    // Gen 1 detects the SAME object starting at frame 0 (10 frames before gen 0,
    // outside the first-sight +-2 window) with a different session id.
    doc.begin_generation("rerun", "earlier detection").unwrap();
    ingest_range(&mut doc, 0..20, &[(9, FACE, rect(0.11, 0.1))]);

    // Post-ingest trajectory reconciliation merged the new session onto `orig`:
    // no duplicate track, suppression holds on every frame, and removing the
    // suppression reveals all 20 gen-1 frames on `orig`.
    assert_eq!(doc.tracks().unwrap().len(), 1);
    for f in 0..20 {
        assert!(
            doc.observations_at(key(f)).unwrap().is_empty(),
            "frame {f} must stay suppressed"
        );
    }
    let sup = doc.suppressions().unwrap()[0].id;
    doc.apply_edit(
        EditCommand::RemoveSuppression { suppression: sup },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    let rows = doc.observations_for_track(orig).unwrap();
    assert_eq!(rows.len(), 20);
    assert!(rows.iter().all(|o| o.generation == 1));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn stale_generation_observations_pruned_at_finish() {
    use blurcue_domain::{PixelRect, RoiMask};

    let (path, mut doc) = open_doc("stale-prune");
    let mid = rect(0.4, 0.1);
    ingest_run(
        &mut doc,
        &[(1, FACE, left()), (2, FACE, mid), (3, FACE, right())],
    );
    let kept = track_at(&doc, 5, left());
    let dropped_clean = track_at(&doc, 5, mid);
    let dropped_edited = track_at(&doc, 5, right());

    // On `dropped_edited`, user accepts a mask on frame 2 and edits frame 9.
    // (`SetObservationRect` on frame 9 also marks frames 3..8 stale in its
    // inverse, so those rows are referenced by live undo history.)
    let bounds = PixelRect::new(4, 2, 8, 2).unwrap();
    let stride = RoiMask::stride(8) as usize;
    let mask = RoiMask::new(bounds, vec![0xFF; stride * 2]).unwrap();
    doc.apply_edit(
        EditCommand::AcceptMask {
            track: dropped_edited,
            frame: key(2),
            mask,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track: dropped_edited,
            frame: key(9),
            rect: rect(0.72, 0.12),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();

    // Gen 1 (higher threshold): only detects `left()`, drops `mid` and `right`.
    doc.begin_generation("rerun", "higher threshold").unwrap();
    ingest_run(&mut doc, &[(1, FACE, left())]);

    // Every unedited gen-0 row of `dropped_clean` is pruned AND the now-empty
    // unreferenced track is removed from the track list (no ghost lane).
    assert!(
        doc.observations_for_track(dropped_clean)
            .unwrap()
            .is_empty(),
        "unedited dropped track must have all stale gen-0 rows pruned"
    );
    assert!(
        !doc.tracks().unwrap().iter().any(|t| t.id == dropped_clean),
        "empty unreferenced dropped track must be removed from tracks"
    );

    // On `dropped_edited`, unreferenced frames 0 and 1 are pruned while the
    // user-masked frame 2, manual frame 9, and undo-referenced rows survive
    // so Undo of `SetObservationRect(9)` succeeds cleanly.
    let edited_rows = doc.observations_for_track(dropped_edited).unwrap();
    assert!(!edited_rows.iter().any(|o| o.frame.index.0 < 2));
    assert!(
        edited_rows
            .iter()
            .any(|o| o.frame.index.0 == 2 && o.mask.is_some())
    );
    assert!(
        edited_rows
            .iter()
            .any(|o| o.frame.index.0 == 9 && o.origin.is_manual())
    );
    doc.undo(doc.head_revision().unwrap())
        .expect("undo after pruning must succeed cleanly");

    let kept_rows = doc.observations_for_track(kept).unwrap();
    assert_eq!(kept_rows.len(), 10);
    assert!(kept_rows.iter().all(|o| o.generation == 1));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn reanalysis_and_machine_edits_preserve_user_undo_redo() {
    use blurcue_domain::{ObservationAnchor, TrackingPatchBox};

    let (path, mut doc) = open_doc("undo-machine");
    // Gen 0 detects Face A on frames 5..15, with detector anchors at frames 5
    // and 8 so editing frame 7 bounds its stale span to frames 6..=7 and
    // leaves frame 12 completely outside undo history.
    for f in 5..15u32 {
        let mut events = Vec::new();
        if f == 5 {
            events.push(TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: FACE,
                origin: TrackOrigin::Detection,
            });
        }
        doc.ingest_frame(IngestFrame {
            key: key(f),
            time: MediaTime::new(f as i64, Rational::new(1, 30)),
            detections: vec![IngestDetection {
                session_track: 1,
                class: FACE,
                rect: left(),
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                anchor: (f == 5 || f == 8).then(|| (ObservationAnchor::Detector, "test".into())),
            }],
            track_events: events,
        })
        .unwrap();
    }
    doc.finish_generation().unwrap();
    let track = track_at(&doc, 5, left());

    // 1. User deletes frame 10 (live on undo stack).
    doc.apply_edit(
        EditCommand::DeleteObservation {
            track,
            frame: key(10),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    // 2. User moves frame 7 (bounded by anchors at 5 and 8), then undoes it.
    let moved7 = rect(0.25, 0.25);
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(7),
            rect: moved7,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    // 3. User adds manual box at frame 2, then undoes BOTH #3 and #2 so both
    //    live on the redo stack (frame 2 is empty; frame 7 is back to `left()`).
    let added2 = rect(0.12, 0.12);
    doc.apply_edit(
        EditCommand::AddObservation {
            track,
            frame: key(2),
            rect: added2,
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    doc.undo(doc.head_revision().unwrap()).unwrap(); // undo AddObservation(2)
    doc.undo(doc.head_revision().unwrap()).unwrap(); // undo SetObservationRect(7)
    let head_before_reanalysis = doc.head_revision().unwrap();

    // Gen 1 reanalysis (omitting frame 10) + finish_generation + machine edits:
    // backfill tries to write frames 2..5, gap-bridge tries to write frame 10,
    // smoothing tries to smooth frames 7 (protected) and 12 (unprotected).
    doc.begin_generation("rerun", "with machine edits").unwrap();
    for f in (5..15u32).filter(|&f| f != 10) {
        let mut events = Vec::new();
        if f == 5 {
            events.push(TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: FACE,
                origin: TrackOrigin::Detection,
            });
        }
        doc.ingest_frame(IngestFrame {
            key: key(f),
            time: MediaTime::new(f as i64, Rational::new(1, 30)),
            detections: vec![IngestDetection {
                session_track: 1,
                class: FACE,
                rect: left(),
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                anchor: (f == 5 || f == 8).then(|| (ObservationAnchor::Detector, "test".into())),
            }],
            track_events: events,
        })
        .unwrap();
    }
    doc.finish_generation().unwrap();

    // Backfill attempts frames 2, 3, 4; frame 2 is protected by redo stack.
    doc.apply_machine_edits(vec![EditCommand::ApplyTrackingPatch {
        track,
        seed: key(5),
        boxes: vec![
            TrackingPatchBox {
                frame: FrameIndex(4),
                rect: left(),
                confidence: 0.8,
            },
            TrackingPatchBox {
                frame: FrameIndex(3),
                rect: left(),
                confidence: 0.8,
            },
            TrackingPatchBox {
                frame: FrameIndex(2),
                rect: rect(0.4, 0.4),
                confidence: 0.8,
            },
        ],
    }])
    .unwrap();
    // Gap-bridging attempts frame 10 (protected by live undo stack).
    doc.apply_machine_edits(vec![EditCommand::AddObservation {
        track,
        frame: key(10),
        rect: rect(0.5, 0.5),
        origin: ObservationOrigin::Interpolated,
    }])
    .unwrap();
    // Smoothing attempts frames 12 (unprotected) and 7 (protected by redo stack).
    let smoothed = doc
        .smooth_machine_observations(&[
            (track, key(12), rect(0.105, 0.1)),
            (track, key(7), rect(0.105, 0.1)),
        ])
        .unwrap();
    assert_eq!(smoothed, 1, "only unprotected frame 12 should be smoothed");
    assert_eq!(doc.head_revision().unwrap(), head_before_reanalysis);

    // Protected slots were spared; unprotected backfill frames 3, 4 landed.
    assert!(doc.observations_at(key(2)).unwrap().is_empty());
    assert!(doc.observations_at(key(10)).unwrap().is_empty());
    assert_eq!(doc.observations_at(key(3)).unwrap().len(), 1);
    assert_eq!(doc.observations_at(key(4)).unwrap().len(), 1);
    assert_eq!(
        doc.observations_at(key(12)).unwrap()[0].rect,
        rect(0.105, 0.1)
    );
    assert_eq!(doc.observations_at(key(7)).unwrap()[0].rect, left());

    // Redo BOTH undone user edits cleanly (no UNIQUE constraint or missing-row errors).
    doc.redo(doc.head_revision().unwrap()).unwrap(); // redo SetObservationRect(7)
    assert_eq!(doc.observations_at(key(7)).unwrap()[0].rect, moved7);
    doc.redo(doc.head_revision().unwrap()).unwrap(); // redo AddObservation(2)
    assert_eq!(doc.observations_at(key(2)).unwrap()[0].rect, added2);

    // Undo all 3 user edits back to rev 0 (DeleteObservation(10) restores frame 10).
    doc.undo(doc.head_revision().unwrap()).unwrap();
    doc.undo(doc.head_revision().unwrap()).unwrap();
    doc.undo(doc.head_revision().unwrap()).unwrap();
    assert_eq!(doc.observations_at(key(10)).unwrap().len(), 1);
    assert!(doc.observations_at(key(2)).unwrap().is_empty());
    assert_eq!(doc.observations_at(key(7)).unwrap()[0].rect, left());
    let _ = std::fs::remove_file(&path);
}

/// Finish-time matching must not hand a suppression to a different object
/// that only crosses the suppressed object's position. Gen 0: a poster face
/// (kept unblurred). Gen 1, stricter: the poster is no longer detected, and
/// a pedestrian walks across it. The pedestrian must stay redacted on every
/// frame.
#[test]
fn passing_object_never_inherits_a_suppression_at_finish() {
    let (path, mut doc) = open_doc("passer-by");
    ingest_range(&mut doc, 0..30, &[(1, FACE, right())]);
    let poster = track_at(&doc, 0, right());
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track: poster,
            span: FrameSpan::new(FrameIndex(0), FrameIndex(29)),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();

    doc.begin_generation("rerun", "stricter").unwrap();
    for f in 0..30u32 {
        // x walks 0.05 -> ~0.86; overlaps the poster (x = 0.7) for a few frames.
        let walker = rect(0.05 + 0.028 * f as f32, 0.1);
        doc.ingest_frame(IngestFrame {
            key: key(f),
            time: MediaTime::new(f as i64, Rational::new(1, 30)),
            detections: vec![IngestDetection {
                session_track: 1,
                class: FACE,
                rect: walker,
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                anchor: None,
            }],
            track_events: if f == 0 {
                vec![TrackEvent::SessionFirstSeen {
                    session_track: 1,
                    class: FACE,
                    origin: TrackOrigin::Detection,
                }]
            } else {
                Vec::new()
            },
        })
        .unwrap();
    }
    doc.finish_generation().unwrap();

    for f in 0..30 {
        let visible = doc.observations_at(key(f)).unwrap();
        assert_eq!(visible.len(), 1, "pedestrian must be redacted on frame {f}");
        assert_ne!(
            visible[0].track, poster,
            "pedestrian joined the poster track"
        );
    }
    let _ = std::fs::remove_file(&path);
}

/// A different object that ENTERS the clip directly over a suppressed
/// poster on its first frame and then walks away must also stay redacted on
/// every frame (reconciliation waits for `finish_generation` and checks
/// full-trajectory coverage rather than binding eagerly on frame 0).
#[test]
fn passer_by_entering_over_suppressed_poster_stays_redacted() {
    let (path, mut doc) = open_doc("passer-by-entry");
    ingest_range(&mut doc, 0..30, &[(1, FACE, right())]);
    let poster = track_at(&doc, 0, right());
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track: poster,
            span: FrameSpan::new(FrameIndex(0), FrameIndex(29)),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();

    doc.begin_generation("rerun", "stricter").unwrap();
    for f in 0..30u32 {
        // Starts directly on top of the poster (`x = 0.7`) on frame 0 and walks left.
        let walker = rect((0.7 - 0.022 * f as f32).clamp(0.0, 0.9), 0.1);
        doc.ingest_frame(IngestFrame {
            key: key(f),
            time: MediaTime::new(f as i64, Rational::new(1, 30)),
            detections: vec![IngestDetection {
                session_track: 1,
                class: FACE,
                rect: walker,
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                anchor: None,
            }],
            track_events: if f == 0 {
                vec![TrackEvent::SessionFirstSeen {
                    session_track: 1,
                    class: FACE,
                    origin: TrackOrigin::Detection,
                }]
            } else {
                Vec::new()
            },
        })
        .unwrap();
    }
    doc.finish_generation().unwrap();

    for f in 0..30 {
        let visible = doc.observations_at(key(f)).unwrap();
        assert_eq!(visible.len(), 1, "pedestrian must be redacted on frame {f}");
        assert_ne!(
            visible[0].track, poster,
            "pedestrian entering over poster must not join the poster track"
        );
    }
    let _ = std::fs::remove_file(&path);
}

/// Finish-time matching reconciles the track without writing into any empty
/// slot referenced by live undo or redo history: deleted frames stay deleted
/// (and Undo restores them), undone manual additions stay empty (and Redo
/// inserts them cleanly), and no duplicate track is spawned.
#[test]
fn finish_matching_preserves_history_slots_without_duplicating_track() {
    let (path, mut doc) = open_doc("finish-history-slot");
    ingest_range(&mut doc, 10..20, &[(1, FACE, left())]);
    let orig = track_at(&doc, 15, left());
    // Live undo entry: user deleted frame 15.
    doc.apply_edit(
        EditCommand::DeleteObservation {
            track: orig,
            frame: key(15),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    // Redo-stack entry: user added frame 5, then undid it (frame 5 is empty).
    let added5 = rect(0.14, 0.12);
    doc.apply_edit(
        EditCommand::AddObservation {
            track: orig,
            frame: key(5),
            rect: added5,
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    doc.undo(doc.head_revision().unwrap()).unwrap();

    doc.begin_generation("rerun", "earlier detection").unwrap();
    ingest_range(&mut doc, 0..20, &[(9, FACE, rect(0.11, 0.1))]);

    // Reconciled cleanly onto `orig` (no duplicate track), while sparing both
    // empty history-protected slots (5 and 15).
    assert_eq!(doc.tracks().unwrap().len(), 1);
    assert!(doc.observations_at(key(5)).unwrap().is_empty());
    assert!(doc.observations_at(key(15)).unwrap().is_empty());
    assert_eq!(doc.observations_at(key(0)).unwrap()[0].track, orig);

    // Redo restores the undone manual add at frame 5; Undo reverses both edits.
    doc.redo(doc.head_revision().unwrap())
        .expect("redo of AddObservation(5) must succeed");
    assert_eq!(doc.observations_at(key(5)).unwrap()[0].rect, added5);
    doc.undo(doc.head_revision().unwrap()).unwrap();
    doc.undo(doc.head_revision().unwrap())
        .expect("undo of DeleteObservation(15) must succeed");
    assert_eq!(doc.observations_at(key(15)).unwrap().len(), 1);
    let _ = std::fs::remove_file(&path);
}
