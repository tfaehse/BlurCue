//! Stale-coverage spans: a committed human keyframe edit flags exactly the
//! dependent derived rows it invalidates, in the SAME atomic edit (so a
//! cancelled, failed, superseded or never-started retrack can never leave
//! stale coverage in a reviewed export). The flag rides the row-restore undo
//! machinery; a tracking patch clears it on exactly the rows it replaces.
//!
//! Gate scenarios: respect the tracked extent (frame 11 untouched after
//! tracking 0..=10 and editing frame 6); anchors at 10 and 20 with an edit
//! at 15 may update only 11–14 and 16–19; neighboring anchors, accepted
//! masks and suppressions are preserved in both directions.

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, FrameSpan, NormalizedRect, ObservationOrigin,
    Orientation, PixelRect, Rational, SourceId, TrackId, TrackingPatchBox,
};
use blurcue_project::document::{IngestDetection, IngestFrame, TrackEvent};
use blurcue_project::{ProjectDocument, SourceBinding};

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).expect("valid rect")
}

fn binding(path: &std::path::Path) -> SourceBinding {
    SourceBinding {
        path: path.into(),
        stream_index: 0,
        fingerprint: "fp-stale".into(),
        bytes: 1 << 20,
        duration_seconds: 3.0,
        coded_width: 1920,
        coded_height: 1080,
        orientation: Orientation::Deg0,
        time_base: Rational::new(1, 30),
        start_pts: 0,
    }
}

fn open_doc(path: &std::path::Path) -> ProjectDocument {
    let _ = std::fs::remove_file(path);
    ProjectDocument::create(
        path,
        binding(path),
        &blurcue_domain::ClassMap::application(),
    )
    .expect("create doc")
}

fn tmp(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "blurcue-stale-{name}-{}.blurcue",
        std::process::id()
    ));
    p
}

fn draw_box(doc: &mut ProjectDocument, frame: u32, r: NormalizedRect) -> TrackId {
    let outcome = doc
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(frame),
                class: ClassId(1),
                rect: r,
            },
            doc.head_revision().unwrap(),
        )
        .expect("create manual track");
    outcome.created_tracks[0]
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
        .expect("add derived row");
    }
}

fn obs_at(doc: &ProjectDocument, track: TrackId, frame: u32) -> blurcue_domain::Observation {
    doc.observations_at(key(frame))
        .expect("observations_at")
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
    .expect("move box");
}

fn patch(doc: &mut ProjectDocument, track: TrackId, seed: u32, frames: &[u32], r: NormalizedRect) {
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
    .expect("apply tracking patch");
}

fn test_mask(w: u32, h: u32) -> blurcue_domain::RoiMask {
    let bounds = PixelRect::new(0, 0, w as i32, h as i32).expect("bounds");
    let stride = blurcue_domain::RoiMask::stride(w as i32 as u32) as usize;
    let mut mask =
        blurcue_domain::RoiMask::new(bounds, vec![0xFF; stride * h as usize]).expect("mask");
    mask.set(0, 0, true);
    mask
}

fn stale(doc: &ProjectDocument) -> Vec<(u64, u32, u32)> {
    doc.stale_spans()
        .expect("stale spans")
        .into_iter()
        .map(|s| (s.track.0, s.from.0, s.to.0))
        .collect()
}

// ---------------------------------------------------------------------------
// Gate 1: respect the tracked range
// ---------------------------------------------------------------------------

/// Draw on frame 0, track forwards through frame 10, move the box on frame
/// 6: only the EXISTING dependent frames are eligible — frame 11 (never
/// tracked) must remain untouched.
#[test]
fn edit_respects_the_tracked_extent_frame_11_untouched() {
    let path = tmp("extent");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(
        &mut doc,
        track,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        rect(0.11, 0.10, 0.20, 0.20),
    );
    // A later frame with an unrelated row proves the recompute window is
    // not "everything above the seed".
    add_rows(&mut doc, track, &[30], rect(0.40, 0.10, 0.20, 0.20));

    move_box(&mut doc, track, 6, rect(0.16, 0.12, 0.20, 0.20));

    assert_eq!(
        stale(&doc),
        vec![(track.0, 1, 5), (track.0, 7, 10)],
        "the contiguous dependent runs on both sides are flagged"
    );
    // Frame 11 was never tracked: no row, nothing flagged, nothing created.
    assert!(
        doc.observations_at(key(11)).unwrap().is_empty(),
        "frame 11 must remain untouched"
    );
    assert!(doc.stale_spans().unwrap().iter().all(|s| s.to.0 < 11));
    // The far-away row is outside both runs.
    assert_eq!(obs_at(&doc, track, 30).rect, rect(0.40, 0.10, 0.20, 0.20));

    // The recompute from the seed replaces exactly the flagged rows and
    // clears the flags; frame 11 still does not exist.
    patch(
        &mut doc,
        track,
        6,
        &[1, 2, 3, 4, 5, 7, 8, 9, 10],
        rect(0.15, 0.11, 0.20, 0.20),
    );
    assert!(stale(&doc).is_empty(), "patch resolves the flagged rows");
    assert!(doc.observations_at(key(11)).unwrap().is_empty());
    doc.close().unwrap();
}

/// With protected anchors at 10 and 20, editing frame 15 may update only
/// 11–14 and 16–19; the anchors themselves stay exact.
#[test]
fn edit_between_anchors_flags_only_intervening_rows() {
    let path = tmp("between-anchors");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(
        &mut doc,
        track,
        &[11, 12, 13, 14, 15, 16, 17, 18, 19],
        rect(0.11, 0.10, 0.20, 0.20),
    );
    // Protected anchor at 20 on the same track.
    doc.apply_edit(
        EditCommand::AddObservation {
            track,
            frame: key(20),
            rect: rect(0.19, 0.10, 0.20, 0.20),
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .expect("anchor at 20");
    doc.apply_edit(
        EditCommand::CreateManualTrack {
            frame: key(99),
            class: ClassId(1),
            rect: rect(0.80, 0.80, 0.10, 0.10),
        },
        doc.head_revision().unwrap(),
    )
    .expect("unrelated second track");

    move_box(&mut doc, track, 15, rect(0.16, 0.12, 0.20, 0.20));

    assert_eq!(
        stale(&doc),
        vec![(track.0, 11, 14), (track.0, 16, 19)],
        "only the rows between the anchors are flagged"
    );
    // Anchors at 10 and 20 are untouched (and not flagged).
    assert_eq!(obs_at(&doc, track, 10).rect, rect(0.10, 0.10, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 20).rect, rect(0.19, 0.10, 0.20, 0.20));
    assert!(doc.observations_at(key(20)).unwrap()[0].anchor.is_some());
    assert!(doc.observations_at(key(10)).unwrap()[0].anchor.is_some());

    // The recompute from 15 updates exactly 11–14 and 16–19 and clears the
    // flags; the anchors and the unrelated track stay exact.
    patch(
        &mut doc,
        track,
        15,
        &[11, 12, 13, 14, 16, 17, 18, 19],
        rect(0.15, 0.11, 0.20, 0.20),
    );
    assert!(stale(&doc).is_empty());
    assert_eq!(obs_at(&doc, track, 10).rect, rect(0.10, 0.10, 0.20, 0.20));
    assert_eq!(doc.tracks().unwrap().len(), 2, "unrelated track untouched");
    doc.close().unwrap();
}

/// Neighboring anchors, accepted masks and suppressions are preserved in
/// both directions, and they bound the flagged run like a recompute would.
#[test]
fn masks_suppressions_and_anchors_bound_the_flagged_run() {
    let path = tmp("bounded");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(
        &mut doc,
        track,
        &[11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        rect(0.11, 0.10, 0.20, 0.20),
    );
    // Anchor at 20 (protected boundary above), an accepted mask on 13, and
    // a suppression over 17–18.
    doc.apply_edit(
        EditCommand::ConfirmTrackSeed {
            track,
            frame: key(20),
        },
        doc.head_revision().unwrap(),
    )
    .expect("confirm anchor at 20");
    doc.apply_edit(
        EditCommand::AcceptMask {
            track,
            frame: key(13),
            mask: test_mask(70, 50),
        },
        doc.head_revision().unwrap(),
    )
    .expect("mask on row 13");
    doc.apply_edit(
        EditCommand::SuppressSpan {
            track,
            span: FrameSpan::new(FrameIndex(17), FrameIndex(18)),
        },
        doc.head_revision().unwrap(),
    )
    .expect("suppress 17-18");
    let anchors_before = (obs_at(&doc, track, 10).rect, obs_at(&doc, track, 20).rect);
    let mask_before = obs_at(&doc, track, 13).mask;

    move_box(&mut doc, track, 15, rect(0.16, 0.12, 0.20, 0.20));

    // Downward run stops at the masked row 13; upward run stops at the
    // suppressed row 17 (hidden rows are never recomputed).
    assert_eq!(
        stale(&doc),
        vec![(track.0, 14, 14), (track.0, 16, 16)],
        "mask and suppression bound the flagged run"
    );
    // Neighbors preserved in both directions.
    assert_eq!(anchors_before.0, obs_at(&doc, track, 10).rect);
    assert_eq!(anchors_before.1, obs_at(&doc, track, 20).rect);
    assert_eq!(mask_before, obs_at(&doc, track, 13).mask, "mask preserved");
    assert!(doc.observations_at(key(17)).unwrap().is_empty());
    assert_eq!(doc.suppressions().unwrap().len(), 1);
    doc.close().unwrap();
}

// ---------------------------------------------------------------------------
// Gate 2: pending/unresolved ranges and the recompute lifecycle
// ---------------------------------------------------------------------------

/// Undo of the seed edit clears the flags (the restored geometry makes the
/// dependents fresh again); redo re-flags them.
#[test]
fn undo_clears_stale_flags_and_redo_restores_them() {
    let path = tmp("undo");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(&mut doc, track, &[1, 2, 3], rect(0.11, 0.10, 0.20, 0.20));
    let before: Vec<_> = (1..=3).map(|f| obs_at(&doc, track, f).rect).collect();

    move_box(&mut doc, track, 0, rect(0.30, 0.30, 0.20, 0.20));
    assert_eq!(stale(&doc), vec![(track.0, 1, 3)]);

    doc.undo(doc.head_revision().unwrap()).expect("undo");
    assert!(stale(&doc).is_empty(), "undo clears the flags");
    let after: Vec<_> = (1..=3).map(|f| obs_at(&doc, track, f).rect).collect();
    assert_eq!(before, after, "undo restores the pre-edit dependents");

    doc.redo(doc.head_revision().unwrap()).expect("redo");
    assert_eq!(stale(&doc), vec![(track.0, 1, 3)], "redo re-flags");
    assert_eq!(obs_at(&doc, track, 0).rect, rect(0.30, 0.30, 0.20, 0.20));
    doc.close().unwrap();
}

/// A retrack that lands only partially (e.g. a rejected step ends the walk
/// at frame 8 of 10) resolves exactly the rows it replaced; the unresolved
/// tail stays flagged — a reviewed export must name 9–10.
#[test]
fn partial_patch_leaves_the_unresolved_tail_flagged() {
    let path = tmp("tail");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
    add_rows(
        &mut doc,
        track,
        &[1, 2, 3, 4, 5],
        rect(0.11, 0.10, 0.20, 0.20),
    );

    move_box(&mut doc, track, 0, rect(0.30, 0.30, 0.20, 0.20));
    assert_eq!(stale(&doc), vec![(track.0, 1, 5)]);

    // The walk accepted 1..=3 and rejected at 4: the patch carries 1..=3.
    patch(&mut doc, track, 0, &[1, 2, 3], rect(0.31, 0.31, 0.20, 0.20));
    assert_eq!(
        stale(&doc),
        vec![(track.0, 4, 5)],
        "only the unresolved tail stays flagged"
    );
    // Replaced rows carry the fresh geometry.
    assert_eq!(obs_at(&doc, track, 3).rect, rect(0.31, 0.31, 0.20, 0.20));
    // Untouched rows keep their old geometry (and the flag).
    assert_eq!(obs_at(&doc, track, 5).rect, rect(0.11, 0.10, 0.20, 0.20));
    doc.close().unwrap();
}

/// A standalone box (no derived rows) flags nothing: a new box waits for an
/// explicit direction before extending into unseen video.
#[test]
fn standalone_box_edit_flags_nothing() {
    let path = tmp("standalone");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 5, rect(0.10, 0.10, 0.20, 0.20));
    move_box(&mut doc, track, 5, rect(0.30, 0.30, 0.20, 0.20));
    assert!(stale(&doc).is_empty());
    doc.close().unwrap();
}

/// Adjacent anchors: zero intervening frames, nothing flagged.
#[test]
fn adjacent_anchors_flag_nothing() {
    let path = tmp("adjacent");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 5, rect(0.10, 0.10, 0.20, 0.20));
    doc.apply_edit(
        EditCommand::AddObservation {
            track,
            frame: key(6),
            rect: rect(0.11, 0.10, 0.20, 0.20),
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .expect("adjacent manual anchor");
    move_box(&mut doc, track, 5, rect(0.30, 0.30, 0.20, 0.20));
    assert!(stale(&doc).is_empty(), "no eligible frames between anchors");
    doc.close().unwrap();
}

/// The stale flags persist across close/reopen (unlike in-flight job state)
/// so a restart mid-retrack still refuses a stale reviewed export.
#[test]
fn stale_flags_survive_reopen() {
    let path = tmp("reopen");
    {
        let mut doc = open_doc(&path);
        let track = draw_box(&mut doc, 0, rect(0.10, 0.10, 0.20, 0.20));
        add_rows(&mut doc, track, &[1, 2], rect(0.11, 0.10, 0.20, 0.20));
        move_box(&mut doc, track, 0, rect(0.30, 0.30, 0.20, 0.20));
        assert_eq!(stale(&doc), vec![(track.0, 1, 2)]);
        doc.close().unwrap();
    }
    let mut doc = ProjectDocument::open(&path).expect("reopen");
    assert_eq!(stale(&doc), vec![(1, 1, 2)], "flags are persisted state");
    doc.close().unwrap();
}

/// Ingest never touches the stale flag: fresh detector rows are fresh
/// coverage, and manual anchors are never replaceable anyway.
#[test]
fn ingest_rows_are_never_stale() {
    let path = tmp("ingest");
    let mut doc = open_doc(&path);
    doc.ingest_frame(IngestFrame {
        key: key(0),
        time: blurcue_domain::MediaTime::new(0, Rational::new(1, 30)),
        detections: vec![IngestDetection {
            session_track: 1,
            class: ClassId(1),
            rect: rect(0.1, 0.1, 0.2, 0.2),
            origin: ObservationOrigin::Detection,
            score: Some(0.9),
            anchor: None,
        }],
        track_events: vec![TrackEvent::SessionFirstSeen {
            session_track: 1,
            class: ClassId(1),
            origin: blurcue_domain::TrackOrigin::Detection,
        }],
    })
    .expect("ingest");
    assert!(stale(&doc).is_empty());
    doc.close().unwrap();
}
