//! Export-correctness regressions:
//!
//! * reanalysis replacing generated geometry must invalidate an accepted
//!   mask atomically when the geometry changed, and preserve it when the
//!   box is unchanged (defect: the old pixel mask survived onto a moved
//!   box, redacting the old location and exposing the target);
//! * manually correcting a stale frame must clear THAT frame's stale bit in
//!   the confirming edit, so a reviewed export proceeds once every visible
//!   affected frame is resolved (defect: the corrected frame stayed both
//!   human-confirmed and stale, blocking export forever);
//! * patch materialization enforces the ONE shared eligibility rule per
//!   direction (contiguous existing derived rows, stopping before gaps,
//!   protected anchors, manual rows, accepted masks, suppressions and the
//!   track end), while explicit walks still extend into unseen frames.

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, FrameSpan, MediaTime, NormalizedRect,
    ObservationOrigin, Orientation, PixelRect, Rational, RoiMask, SourceId, TrackId,
    TrackingPatchBox,
};
use blurcue_project::ProjectError;
use blurcue_project::document::{
    IngestDetection, IngestFrame, ProjectDocument, SourceBinding, TrackEvent,
};

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).unwrap()
}

fn binding() -> SourceBinding {
    SourceBinding {
        path: std::path::PathBuf::from("/media/oracle.mp4"),
        stream_index: 0,
        fingerprint: "fp-edit-correctness".into(),
        bytes: 1 << 20,
        duration_seconds: 3.0,
        coded_width: 640,
        coded_height: 360,
        orientation: Orientation::Deg0,
        time_base: Rational::new(1, 30),
        start_pts: 0,
    }
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "blurcue-edit-correctness-{name}-{}.blurcue",
        std::process::id()
    ))
}

fn open_doc(path: &std::path::Path) -> ProjectDocument {
    let _ = std::fs::remove_file(path);
    ProjectDocument::create(path, binding(), &blurcue_domain::ClassMap::application()).unwrap()
}

fn box_at(doc: &mut ProjectDocument, frame: u32, r: NormalizedRect) -> TrackId {
    doc.apply_edit(
        EditCommand::CreateManualTrack {
            frame: key(frame),
            class: ClassId(1),
            rect: r,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap()
    .created_tracks[0]
}

fn obs_at(doc: &ProjectDocument, track: TrackId, frame: u32) -> blurcue_domain::Observation {
    doc.observations_at(key(frame))
        .unwrap()
        .into_iter()
        .find(|o| o.track == track)
        .unwrap_or_else(|| panic!("no observation for {track:?} at {frame}"))
}

fn move_box(doc: &mut ProjectDocument, track: TrackId, frame: u32, r: NormalizedRect) {
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(frame),
            rect: r,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
}

fn patch(
    doc: &mut ProjectDocument,
    track: TrackId,
    seed: u32,
    frames: &[u32],
    r: NormalizedRect,
) -> Result<(), ProjectError> {
    let boxes: Vec<TrackingPatchBox> = frames
        .iter()
        .map(|&f| TrackingPatchBox {
            frame: FrameIndex(f),
            rect: r,
            confidence: 0.9,
        })
        .collect();
    doc.apply_edit(
        EditCommand::ApplyTrackingPatch {
            track,
            seed: key(seed),
            boxes,
        },
        doc.head_revision().unwrap(),
    )
    .map(|_| ())
}

fn add_rows(doc: &mut ProjectDocument, track: TrackId, frames: &[u32], r: NormalizedRect) {
    for &f in frames {
        doc.apply_edit(
            EditCommand::AddObservation {
                track,
                frame: key(f),
                rect: r,
                origin: ObservationOrigin::Propagation,
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
    }
}

fn stale(doc: &ProjectDocument) -> Vec<(u64, u32, u32)> {
    doc.stale_spans()
        .unwrap()
        .into_iter()
        .map(|s| (s.track.0, s.from.0, s.to.0))
        .collect()
}

fn left_half_mask(x: i32, y: i32, w: i32, h: i32) -> RoiMask {
    let half = w / 2;
    let data = vec![0u8; RoiMask::stride(half as u32) as usize * h as usize];
    let mut mask = RoiMask::new(PixelRect::new(x, y, half, h).unwrap(), data).unwrap();
    for yy in 0..h {
        for xx in 0..half {
            mask.set(xx as u32, yy as u32, true);
        }
    }
    mask
}

fn ingest(doc: &mut ProjectDocument, frame: u32, r: NormalizedRect, first: bool) {
    doc.ingest_frame(IngestFrame {
        key: key(frame),
        time: MediaTime::new(i64::from(frame), Rational::new(1, 30)),
        detections: vec![IngestDetection {
            session_track: 1,
            class: ClassId(1),
            rect: r,
            origin: ObservationOrigin::Detection,
            score: Some(0.9),
            anchor: None,
        }],
        track_events: if first {
            vec![TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: ClassId(1),
                origin: blurcue_domain::TrackOrigin::Detection,
            }]
        } else {
            vec![]
        },
    })
    .unwrap();
    doc.finish_generation().unwrap();
}

// ---------------------------------------------------------------------------
// Defect A: reanalysis + accepted mask
// ---------------------------------------------------------------------------

/// An accepted mask survives re-ingest ONLY on unchanged geometry; a moved
/// replacement box invalidates it atomically (the new box supplies
/// coverage). Manual geometry is never touched.
#[test]
fn reingest_invalidates_mask_on_changed_geometry_atomically() {
    let path = tmp("mask-invalidate");
    let mut doc = open_doc(&path);
    let old = rect(0.10, 0.30, 0.25, 0.25);
    // Moved but overlapping (IoU ~0.67): the same object, so reanalysis
    // continues its track (a disjoint box would be a different object).
    let moved = rect(0.15, 0.30, 0.25, 0.25);
    ingest(&mut doc, 5, old, true);
    let track: TrackId = doc.observations_at(key(5)).unwrap().first().unwrap().track;

    // Accept a mask on the generated row.
    doc.apply_edit(
        EditCommand::AcceptMask {
            track,
            frame: key(5),
            mask: left_half_mask(50, 90, 60, 40),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert!(obs_at(&doc, track, 5).mask.is_some());

    // Reanalysis generation: the same object (overlap continuity), same
    // frame, MOVED box — the mask must go, atomically with the replacement.
    doc.begin_generation("hash-1", "reanalysis move").unwrap();
    ingest(&mut doc, 5, moved, false);
    let replaced = obs_at(&doc, track, 5);
    assert_eq!(replaced.rect, moved, "the replacement box wins");
    assert!(
        replaced.mask.is_none(),
        "the accepted mask is invalidated on changed geometry"
    );
    assert!(
        doc.observations_for_track(track)
            .unwrap()
            .iter()
            .all(|o| o.mask.is_none()),
        "no orphaned mask link survives"
    );

    // Unchanged geometry keeps the accepted mask.
    doc.apply_edit(
        EditCommand::AcceptMask {
            track,
            frame: key(5),
            mask: left_half_mask(50, 90, 60, 40),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    doc.begin_generation("hash-2", "reanalysis same").unwrap();
    ingest(&mut doc, 5, moved, false);
    assert!(
        obs_at(&doc, track, 5).mask.is_some(),
        "unchanged geometry preserves the mask"
    );

    // Manual geometry is never touched (preserved with or without masks).
    move_box(&mut doc, track, 5, old);
    doc.begin_generation("hash-3", "reanalysis manual").unwrap();
    ingest(&mut doc, 5, moved, false);
    let manual = obs_at(&doc, track, 5);
    assert_eq!(manual.rect, old, "manual geometry survives reanalysis");
    doc.close().unwrap();

    // Reopen and repeat: continuity keeps the same track; unchanged
    // geometry preserves, moved geometry invalidates.
    let mut doc = ProjectDocument::open(&path).unwrap();
    doc.begin_generation("hash-4", "reopen repeat").unwrap();
    ingest(&mut doc, 5, moved, false);
    assert!(obs_at(&doc, track, 5).mask.is_none());
    doc.begin_generation("hash-5", "reopen repeat same")
        .unwrap();
    ingest(&mut doc, 5, moved, false);
    assert!(obs_at(&doc, track, 5).mask.is_none());
    doc.close().unwrap();
}

// ---------------------------------------------------------------------------
// Defect B: manual correction of a stale frame
// ---------------------------------------------------------------------------

/// Draw a seed on frame 0, propagate to 1 and 2, move the seed, manually
/// correct frame 1, and successfully recompute 2. The corrected frame is a
/// human anchor and NOT stale; the export proceeds when all visible
/// affected frames are resolved. Undo/redo/reopen keep the invariant.
#[test]
fn manual_correction_clears_the_corrected_frames_stale_bit() {
    let path = tmp("stale-correction");
    let mut doc = open_doc(&path);
    let track = box_at(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(&mut doc, track, &[1, 2], rect(0.11, 0.10, 0.20, 0.20));

    // Move the seed: rows 1-2 hold coverage from the old seed geometry.
    move_box(&mut doc, track, 0, rect(0.30, 0.30, 0.20, 0.20));
    assert_eq!(stale(&doc), vec![(track.0, 1, 2)]);

    // Manually correct frame 1: it becomes a human anchor and its stale bit
    // clears in the SAME edit.
    move_box(&mut doc, track, 1, rect(0.29, 0.28, 0.20, 0.20));
    let corrected = obs_at(&doc, track, 1);
    assert!(
        corrected.anchor.is_some(),
        "the correction is a human anchor"
    );
    assert_eq!(
        stale(&doc),
        vec![(track.0, 2, 2)],
        "only the still-unresolved frame stays flagged"
    );

    // Recompute 2 from the corrected seed: succeeds and resolves the tail.
    patch(&mut doc, track, 1, &[2], rect(0.31, 0.29, 0.20, 0.20)).unwrap();
    assert!(
        stale(&doc).is_empty(),
        "every visible affected frame resolved"
    );
    assert_eq!(obs_at(&doc, track, 2).rect, rect(0.31, 0.29, 0.20, 0.20));

    // Undo pops the PATCH first (it landed last), then the correction:
    // the exact pre-edit row comes back - anchor gone, stale flag back.
    doc.undo(doc.head_revision().unwrap()).unwrap(); // undoes the patch
    doc.undo(doc.head_revision().unwrap()).unwrap(); // undoes the correction
    let restored = obs_at(&doc, track, 1);
    assert!(restored.anchor.is_none());
    assert_eq!(
        stale(&doc),
        vec![(track.0, 1, 2)],
        "undo re-flags the corrected row and its dependent"
    );
    // Redo re-applies the correction (anchor back, only row 2 flagged)
    doc.redo(doc.head_revision().unwrap()).unwrap(); // redoes the correction
    assert!(obs_at(&doc, track, 1).anchor.is_some());
    assert_eq!(stale(&doc), vec![(track.0, 2, 2)]);
    doc.redo(doc.head_revision().unwrap()).unwrap(); // redoes the patch
    assert!(stale(&doc).is_empty());
    // The redone state persists across reopen: correction fresh, patch
    // resolved, nothing flagged.
    doc.close().unwrap();
    let mut doc = ProjectDocument::open(&path).unwrap();
    assert_eq!(stale(&doc), Vec::<(u64, u32, u32)>::new());
    assert!(obs_at(&doc, track, 1).anchor.is_some());
    // ConfirmTrackSeed clears the same way: re-flag row 2, confirm it,
    // and the flag is gone in the same edit. (The move targets the
    // corrected anchor at 1: row 0's move stops at that anchor, so the
    // fresh flag must come from editing the anchor row itself.)
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(1),
            rect: rect(0.33, 0.33, 0.20, 0.20),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert_eq!(
        stale(&doc),
        vec![(1, 2, 2)],
        "the fresh move re-flags row 2"
    );
    doc.apply_edit(
        EditCommand::ConfirmTrackSeed {
            track,
            frame: key(2),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert!(stale(&doc).is_empty(), "confirming the stale row clears it");
    doc.close().unwrap();
}

// ---------------------------------------------------------------------------
// Shared retrack boundaries
// ---------------------------------------------------------------------------

/// Patch materialization enforces the shared rule per direction: contiguous
/// frames from the seed, stopping before an accepted mask, a suppression
/// span, a gap (a walk never skips) and the track end; beyond the first
/// violation everything is void. Explicit walks still create rows into
/// unseen frames (contiguously).
#[test]
fn patch_materialization_enforces_the_shared_boundaries() {
    let path = tmp("boundaries");
    let mut doc = open_doc(&path);
    let track = box_at(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(
        &mut doc,
        track,
        &[1, 2, 3, 4, 5, 6],
        rect(0.11, 0.10, 0.20, 0.20),
    );
    let fresh = rect(0.15, 0.12, 0.20, 0.20);

    // An accepted mask on 3 stops the forward walk: boxes 4,5 are void.
    doc.apply_edit(
        EditCommand::AcceptMask {
            track,
            frame: key(3),
            mask: left_half_mask(70, 36, 40, 60),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert!(
        patch(&mut doc, track, 0, &[4, 5], fresh).is_err(),
        "masked 3 voids everything beyond"
    );
    // Contiguous replacement UP TO the mask still lands (1, 2).
    patch(&mut doc, track, 0, &[1, 2], fresh).unwrap();
    assert_eq!(obs_at(&doc, track, 2).rect, fresh);
    assert!(doc.stale_spans().unwrap().is_empty());
    // The masked row is untouched.
    patch(&mut doc, track, 2, &[3], fresh).unwrap_err();

    // A suppression span hides rows from the recompute: the patch stops at
    // the span; inside and beyond it nothing is written. Removing the span
    // surfaces the untouched rows again.
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track,
            span: FrameSpan::new(FrameIndex(5), FrameIndex(6)),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    patch(&mut doc, track, 0, &[1, 2, 3, 4, 5, 6], fresh).unwrap();
    let suppression = doc.suppressions().unwrap().remove(0);
    doc.apply_edit(
        EditCommand::RemoveSuppression {
            suppression: suppression.id,
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    assert_eq!(obs_at(&doc, track, 5).rect, rect(0.11, 0.10, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 6).rect, rect(0.11, 0.10, 0.20, 0.20));

    // A walk never skips: [2] alone from the seed 0 voids at the first
    // missing frame (1).
    patch(&mut doc, track, 0, &[2], fresh).unwrap_err();

    // EXPLICIT walk into unseen frames: a standalone seed at 10 creates the
    // contiguous rows 11 and 12 (contiguous creation is what the walk
    // produced).
    let track2 = box_at(&mut doc, 10, rect(0.40, 0.40, 0.15, 0.15));
    patch(&mut doc, track2, 10, &[11, 12], fresh).unwrap();
    assert_eq!(obs_at(&doc, track2, 12).rect, fresh);
    // Skipping frame 11 is refused: a patch is never disjoint.
    let track3 = box_at(&mut doc, 20, rect(0.50, 0.20, 0.10, 0.10));
    patch(&mut doc, track3, 20, &[22], fresh).unwrap_err();

    // Track end caps creation: an ingest-created track ended at 21 refuses
    // a patch that invents frame 22 beyond the end.
    let ended = ingest_ended(&mut doc, 21, rect(0.45, 0.45, 0.10, 0.10));
    doc.apply_edit(
        EditCommand::ConfirmTrackSeed {
            track: ended,
            frame: key(21),
        },
        doc.head_revision().unwrap(),
    )
    .unwrap();
    patch(&mut doc, ended, 21, &[22], fresh).unwrap_err();
    doc.close().unwrap();
}

/// Ingest one detection with session track 2 and end the track on the same
/// frame; returns the stable project track.
fn ingest_ended(doc: &mut ProjectDocument, frame: u32, r: NormalizedRect) -> TrackId {
    let receipt = doc
        .ingest_frame(IngestFrame {
            key: key(frame),
            time: MediaTime::new(i64::from(frame), Rational::new(1, 30)),
            detections: vec![IngestDetection {
                session_track: 2,
                class: ClassId(1),
                rect: r,
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                anchor: None,
            }],
            track_events: vec![
                TrackEvent::SessionFirstSeen {
                    session_track: 2,
                    class: ClassId(1),
                    origin: blurcue_domain::TrackOrigin::Detection,
                },
                TrackEvent::SessionEnded {
                    session_track: 2,
                    last_frame: FrameIndex(frame),
                    reason: blurcue_domain::TrackEndReason::EndedByUser,
                },
            ],
        })
        .unwrap();
    receipt.new_tracks.first().copied().unwrap_or_else(|| {
        // Continued session: resolve through the observation just ingested.
        doc.observations_at(key(frame))
            .unwrap()
            .first()
            .unwrap()
            .track
    })
}

/// A second edit racing a pending retrack: the walk result arrives against
/// an older base revision and is refused; the flagged coverage stays until
/// a fresh retrack repairs it.
#[test]
fn stale_patch_is_refused_and_flags_survive() {
    let path = tmp("race");
    let mut doc = open_doc(&path);
    let track = box_at(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(&mut doc, track, &[1, 2, 3], rect(0.11, 0.10, 0.20, 0.20));
    move_box(&mut doc, track, 0, rect(0.30, 0.30, 0.20, 0.20));
    let base = doc.head_revision().unwrap();
    move_box(&mut doc, track, 0, rect(0.35, 0.35, 0.20, 0.20));

    let boxes: Vec<TrackingPatchBox> = (1u32..=3)
        .map(|f| TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect(0.31, 0.31, 0.20, 0.20),
            confidence: 0.9,
        })
        .collect();
    let err = doc
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(0),
                boxes,
            },
            base,
        )
        .unwrap_err();
    assert!(matches!(err, ProjectError::StaleEdit { .. }), "got {err:?}");
    // The flags from the LATEST edit survive; the void result changed
    // nothing.
    assert_eq!(stale(&doc), vec![(track.0, 1, 3)]);
    assert_eq!(obs_at(&doc, track, 1).rect, rect(0.11, 0.10, 0.20, 0.20));
    doc.close().unwrap();
}
