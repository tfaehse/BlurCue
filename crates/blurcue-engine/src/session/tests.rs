//! Headless tests for the editor result use cases: a real project document,
//! raw worker results fed in by hand (no inference).

use std::path::{Path, PathBuf};

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, NormalizedRect, ObservationOrigin, RevisionId,
    SourceId, TrackId, TrackingPatchBox,
};
use blurcue_project::document::SourceBinding;

use super::*;

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
    p
}

fn source_binding(video: &Path) -> SourceBinding {
    let reader = blurcue_media::SourceReader::open(video).unwrap();
    let probe = reader.probe().clone();
    let v = probe.video.clone().unwrap();
    SourceBinding {
        path: video.to_path_buf(),
        stream_index: v.stream_index,
        fingerprint: probe.fingerprint.content.clone(),
        bytes: probe.fingerprint.bytes,
        duration_seconds: probe.fingerprint.duration_seconds,
        coded_width: v.coded_width,
        coded_height: v.coded_height,
        orientation: v.orientation,
        time_base: v.time_base,
        start_pts: v.start_pts,
    }
}

fn rect(x: f32) -> NormalizedRect {
    NormalizedRect::new(x, 0.1, 0.2, 0.2).unwrap()
}

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn patch_box(frame: u32) -> TrackingPatchBox {
    TrackingPatchBox {
        frame: FrameIndex(frame),
        rect: rect(0.1),
        confidence: 0.9,
    }
}

fn timing() -> ResultTiming {
    ResultTiming {
        inference_ms: 3,
        total_ms: 5,
    }
}

/// A fresh document with one manual track at frame 10 and derived rows
/// on frames 5..=15 (the walks below overwrite them).
fn document(tag: &str) -> (EditorSession, TrackId, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "blurcue-session-{tag}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("doc.blurcue");
    let mut session = EditorSession::create(&path, source_binding(&fixture())).unwrap();
    let track = session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(10),
                class: ClassId(1),
                rect: rect(0.1),
            },
            session.head_revision().unwrap(),
        )
        .unwrap()
        .created_tracks[0];
    for f in (5..=15u32).filter(|f| *f != 10) {
        session
            .apply_edit(
                EditCommand::AddObservation {
                    track,
                    frame: key(f),
                    rect: rect(0.12),
                    origin: ObservationOrigin::Propagation,
                },
                session.head_revision().unwrap(),
            )
            .unwrap();
    }
    (session, track, dir)
}

fn other_edit(session: &mut EditorSession, track: TrackId) {
    session
        .apply_edit(
            EditCommand::SetTrackLabel {
                track,
                label: "moved on".into(),
            },
            session.head_revision().unwrap(),
        )
        .unwrap();
}

fn rect_at(session: &EditorSession, track: TrackId, frame: u32) -> NormalizedRect {
    session
        .observations_at(key(frame))
        .unwrap()
        .into_iter()
        .find(|o| o.track == track)
        .unwrap()
        .rect
}

#[test]
fn both_directions_combine_orders_and_dedups_the_seed() {
    let bwd = vec![patch_box(9), patch_box(10)];
    let fwd = vec![patch_box(10), patch_box(11)];
    let merged = combine_both_directions(&bwd, &fwd);
    let frames: Vec<u32> = merged.iter().map(|b| b.frame.0).collect();
    assert_eq!(frames, vec![9, 10, 11], "ordered, seed frame once");
}

#[test]
fn both_directions_empty_leg_contributes_nothing() {
    let fwd = vec![patch_box(10), patch_box(11)];
    assert_eq!(combine_both_directions(&[], &fwd).len(), 2);
    assert!(combine_both_directions(&[], &[]).is_empty());
}

#[test]
fn walk_result_with_stale_pin_is_dropped_and_commits_nothing() {
    let (mut session, track, dir) = document("stale-walk");
    let mut results = EditorResults::default();
    let pin = ResultPin::of(&session).unwrap();
    results.register_walk(7, pin.clone(), track, key(10), false);
    other_edit(&mut session, track);
    let head = session.head_revision().unwrap();

    let settle = results.on_result(
        7,
        RawJobResult::walk(vec![patch_box(11)], vec!["end".into()], timing()),
        Some(&mut session),
    );
    let event = settle.event.expect("an outcome event");
    assert_eq!(
        event.outcome,
        ResultOutcome::DroppedStale {
            reason: StaleReason::RevisionMoved {
                base: pin.base,
                head
            }
        }
    );
    assert_eq!(session.head_revision().unwrap(), head, "nothing committed");
    assert_eq!(rect_at(&session, track, 11), rect(0.12), "row untouched");

    // A result for another document is dropped as well.
    let other = ResultPin {
        document_id: blurcue_domain::DocumentId("someone-else".into()),
        base: head,
    };
    results.register_walk(8, other, track, key(10), true);
    let event = results
        .on_result(
            8,
            RawJobResult::walk(vec![patch_box(11)], Vec::new(), timing()),
            Some(&mut session),
        )
        .event
        .unwrap();
    assert_eq!(
        event.outcome,
        ResultOutcome::DroppedStale {
            reason: StaleReason::DocumentSwitched
        }
    );
    assert!(event.kind.automatic());
    assert_eq!(session.head_revision().unwrap(), head);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn late_snap_after_another_edit_is_dropped() {
    let (mut session, track, dir) = document("late-snap");
    let mut results = EditorResults::default();
    results.register_snap(3, ResultPin::of(&session).unwrap(), track, key(10));
    other_edit(&mut session, track);
    let head = session.head_revision().unwrap();

    let event = results
        .on_result(
            3,
            RawJobResult::snap(Some(rect(0.3)), timing()),
            Some(&mut session),
        )
        .event
        .unwrap();
    assert!(matches!(
        event.outcome,
        ResultOutcome::DroppedStale {
            reason: StaleReason::RevisionMoved { .. }
        }
    ));
    assert_eq!(session.head_revision().unwrap(), head);
    assert_eq!(rect_at(&session, track, 10), rect(0.1), "drawn box kept");
    // The terminal of a settled snap needs nothing further.
    assert_eq!(
        results.on_terminal(3, true, Some(&mut session)),
        Settle::default()
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn current_snap_applies_one_edit_to_the_keyframe() {
    let (mut session, track, dir) = document("snap");
    let mut results = EditorResults::default();
    let base = session.head_revision().unwrap();
    results.register_snap(3, ResultPin::of(&session).unwrap(), track, key(10));
    let event = results
        .on_result(
            3,
            RawJobResult::snap(Some(rect(0.3)), timing()),
            Some(&mut session),
        )
        .event
        .unwrap();
    let ResultOutcome::Applied(applied) = event.outcome else {
        panic!("snap not applied: {:?}", event.outcome);
    };
    assert_eq!(applied.revision, RevisionId(base.0 + 1));
    assert_eq!(applied.snapped, Some(rect(0.3)));
    assert_eq!(rect_at(&session, track, 10), rect(0.3));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn applied_walk_produces_exactly_one_revision() {
    let (mut session, track, dir) = document("walk");
    let mut results = EditorResults::default();
    let base = session.head_revision().unwrap();
    results.register_walk(5, ResultPin::of(&session).unwrap(), track, key(10), false);
    let boxes: Vec<TrackingPatchBox> = [13u32, 11, 12]
        .iter()
        .map(|&f| TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect(0.2),
            confidence: 0.8,
        })
        .collect();
    let event = results
        .on_result(
            5,
            RawJobResult::walk(boxes, vec!["reached frame 13".into()], timing()),
            Some(&mut session),
        )
        .event
        .unwrap();
    let ResultOutcome::Applied(applied) = event.outcome else {
        panic!("walk not applied: {:?}", event.outcome);
    };
    assert_eq!(applied.revision, RevisionId(base.0 + 1), "one revision");
    assert_eq!(session.head_revision().unwrap(), applied.revision);
    assert_eq!(applied.frames, 3);
    assert_eq!(applied.stop_reasons, vec!["reached frame 13".to_string()]);
    for f in 11..=13 {
        assert_eq!(rect_at(&session, track, f), rect(0.2));
    }
    // One undo step restores every frame (undo itself is a new revision).
    session.undo(applied.revision).unwrap();
    for f in 11..=13 {
        assert_eq!(rect_at(&session, track, f), rect(0.12));
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn empty_walk_changes_nothing_and_says_why() {
    let (mut session, track, dir) = document("empty-walk");
    let mut results = EditorResults::default();
    let base = session.head_revision().unwrap();
    results.register_walk(5, ResultPin::of(&session).unwrap(), track, key(10), false);
    let event = results
        .on_result(
            5,
            RawJobResult::walk(Vec::new(), vec!["object lost".into()], timing()),
            Some(&mut session),
        )
        .event
        .unwrap();
    assert_eq!(
        event.outcome,
        ResultOutcome::NoChange {
            reason: NoChangeReason::NothingAccepted {
                stop_reasons: vec!["object lost".into()]
            }
        }
    );
    assert_eq!(session.head_revision().unwrap(), base);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn pending_both_settles_only_when_every_leg_reported() {
    let (mut session, track, dir) = document("both");
    let mut results = EditorResults::default();
    let base = session.head_revision().unwrap();
    let jobs = BothDirectionsJobs {
        forward: 1,
        backward: 2,
    };
    results
        .register_both(jobs, ResultPin::of(&session).unwrap(), track, key(10))
        .unwrap();
    assert!(jobs.involves(1) && jobs.involves(2) && !jobs.involves(3));
    assert_eq!(
        results.register_both(
            BothDirectionsJobs {
                forward: 8,
                backward: 9
            },
            ResultPin::of(&session).unwrap(),
            track,
            key(10)
        ),
        Err(BothDirectionsBusy),
        "one run at a time"
    );

    // Forward reports first: held, nothing committed.
    let settle = results.on_result(
        1,
        RawJobResult::walk(
            vec![patch_box(10), patch_box(11)],
            vec!["fwd".into()],
            timing(),
        ),
        Some(&mut session),
    );
    assert_eq!(settle, Settle::default(), "held until both legs settle");
    assert_eq!(results.pending_both(), Some(jobs));
    assert_eq!(session.head_revision().unwrap(), base);
    // Its terminal does not settle the operation either.
    assert_eq!(
        results.on_terminal(1, true, Some(&mut session)),
        Settle::default()
    );

    // Backward reports: the combined patch lands as ONE revision.
    let event = results
        .on_result(
            2,
            RawJobResult::walk(
                vec![patch_box(9), patch_box(10)],
                vec!["bwd".into()],
                timing(),
            ),
            Some(&mut session),
        )
        .event
        .unwrap();
    assert_eq!(results.pending_both(), None);
    assert_eq!(
        event.kind,
        EditorJobKind::BothDirections {
            seed: key(10),
            jobs
        }
    );
    assert_eq!(event.timings.len(), 2);
    let ResultOutcome::Applied(applied) = event.outcome else {
        panic!("not applied: {:?}", event.outcome);
    };
    assert_eq!(applied.frames, 3, "seed frame once");
    assert_eq!(applied.revision, RevisionId(base.0 + 1));
    assert_eq!(session.head_revision().unwrap(), applied.revision);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn cancelled_leg_discards_both_directions_and_cancels_the_sibling() {
    let (mut session, track, dir) = document("both-cancel");
    let mut results = EditorResults::default();
    let base = session.head_revision().unwrap();
    let jobs = BothDirectionsJobs {
        forward: 1,
        backward: 2,
    };
    results
        .register_both(jobs, ResultPin::of(&session).unwrap(), track, key(10))
        .unwrap();
    let _ = results.on_result(
        2,
        RawJobResult::walk(vec![patch_box(9)], Vec::new(), timing()),
        Some(&mut session),
    );
    // Backward already reported; forward is cancelled: nothing lands, and
    // the finished backward leg needs no cancel.
    let settle = results.on_terminal(1, false, Some(&mut session));
    assert!(settle.cancel.is_empty());
    let event = settle.event.unwrap();
    assert_eq!(
        event.outcome,
        ResultOutcome::NoChange {
            reason: NoChangeReason::BothDirectionsAborted
        }
    );
    assert_eq!(results.pending_both(), None);
    assert_eq!(session.head_revision().unwrap(), base);

    // A stale first leg discards the run and cancels the running sibling,
    // whose late result is then ignored.
    results
        .register_both(jobs, ResultPin::of(&session).unwrap(), track, key(10))
        .unwrap();
    other_edit(&mut session, track);
    let settle = results.on_result(
        1,
        RawJobResult::walk(vec![patch_box(11)], Vec::new(), timing()),
        Some(&mut session),
    );
    assert_eq!(settle.cancel, vec![2]);
    let event = settle.event.unwrap();
    assert_eq!(event.cancelled_jobs, vec![2]);
    assert!(matches!(event.outcome, ResultOutcome::DroppedStale { .. }));
    assert_eq!(
        results.on_result(
            2,
            RawJobResult::walk(vec![patch_box(9)], Vec::new(), timing()),
            Some(&mut session),
        ),
        Settle::default()
    );
    let _ = std::fs::remove_dir_all(dir);
}
