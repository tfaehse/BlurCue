//! Every committed edit (user edit, grouped edit, undo, redo, machine edit)
//! reports a footprint that covers what it actually changed: a track whose
//! observations, suppressions or row changed is listed, and the track-list /
//! suppression / stale flags are set whenever those reads differ. Read
//! models rely on this to re-read only the affected tracks.
//!
//! Also pins the bulk reads: `observations_for_tracks` equals one
//! `observations_for_track` per track, and the walk's frame-range read
//! equals the whole-video read filtered to the range.

use std::collections::BTreeMap;

use blurcue_domain::{
    ClassId, EditCommand, EditFootprint, FrameIndex, FrameKey, FrameSpan, NormalizedRect,
    Observation, ObservationOrigin, Orientation, PixelRect, Rational, RoiMask, SourceId, StaleSpan,
    Suppression, Track, TrackId, TrackingPatchBox,
};
use blurcue_project::document::{ProjectDocument, SourceBinding};
use blurcue_project::edits::EditOutcome;

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32) -> NormalizedRect {
    NormalizedRect::new(x, 0.3, 0.2, 0.2).unwrap()
}

fn binding() -> SourceBinding {
    SourceBinding {
        path: std::path::PathBuf::from("/media/footprint.mp4"),
        stream_index: 0,
        fingerprint: "fp-footprint".into(),
        bytes: 1 << 20,
        duration_seconds: 3.0,
        coded_width: 640,
        coded_height: 360,
        orientation: Orientation::Deg0,
        time_base: Rational::new(1, 30),
        start_pts: 0,
    }
}

fn open_doc(name: &str) -> (ProjectDocument, std::path::PathBuf) {
    let path = std::env::temp_dir().join(format!(
        "blurcue-footprint-{name}-{}.blurcue",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let doc = ProjectDocument::create(&path, binding(), &blurcue_domain::ClassMap::application())
        .unwrap();
    (doc, path)
}

fn mask() -> RoiMask {
    let (w, h) = (40u32, 30u32);
    let data = vec![0u8; RoiMask::stride(w) as usize * h as usize];
    let mut m = RoiMask::new(PixelRect::new(60, 100, w as i32, h as i32).unwrap(), data).unwrap();
    m.set(3, 3, true);
    m
}

/// Everything a read model shows, read the slow way.
#[derive(Clone, PartialEq, Debug)]
struct State {
    tracks: Vec<Track>,
    suppressions: Vec<Suppression>,
    stale: Vec<StaleSpan>,
    observations: BTreeMap<TrackId, Vec<Observation>>,
}

fn state(doc: &ProjectDocument) -> State {
    let tracks = doc.tracks().unwrap();
    let observations = tracks
        .iter()
        .map(|t| (t.id, doc.observations_for_track(t.id).unwrap()))
        .collect();
    State {
        tracks,
        suppressions: doc.suppressions().unwrap(),
        stale: doc.stale_spans().unwrap(),
        observations,
    }
}

fn track_view(
    s: &State,
    track: TrackId,
) -> (Option<&Track>, Option<&Vec<Observation>>, Vec<&Suppression>) {
    (
        s.tracks.iter().find(|t| t.id == track),
        s.observations.get(&track),
        s.suppressions.iter().filter(|x| x.track == track).collect(),
    )
}

/// The footprint covers every difference between `before` and `after`.
fn assert_covers(what: &str, fp: &EditFootprint, before: &State, after: &State) {
    let mut ids: Vec<TrackId> = before
        .tracks
        .iter()
        .chain(&after.tracks)
        .map(|t| t.id)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        if track_view(before, id) != track_view(after, id) {
            assert!(
                fp.touches(id),
                "{what}: track {id:?} changed but footprint {fp:?}"
            );
        }
    }
    if before.tracks != after.tracks {
        assert!(
            fp.track_rows,
            "{what}: track list changed but footprint {fp:?}"
        );
    }
    if before.suppressions != after.suppressions {
        assert!(
            fp.suppressions,
            "{what}: suppressions changed but footprint {fp:?}"
        );
    }
    if before.stale != after.stale {
        assert!(fp.stale, "{what}: stale spans changed but footprint {fp:?}");
    }
    let mut sorted = fp.tracks.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted, fp.tracks,
        "{what}: footprint tracks sorted + unique"
    );
}

/// Apply one edit, then undo and redo it, checking each step's footprint.
fn step(doc: &mut ProjectDocument, what: &str, cmd: EditCommand) -> EditOutcome {
    let before = state(doc);
    let head = doc.head_revision().unwrap();
    let outcome = doc.apply_edit(cmd, head).unwrap();
    let after = state(doc);
    assert_covers(what, &outcome.footprint, &before, &after);
    assert!(
        !outcome.footprint.is_empty(),
        "{what}: an edit touches something"
    );

    let undone = doc.undo(outcome.revision).unwrap();
    let restored = state(doc);
    assert_covers(
        &format!("undo {what}"),
        &undone.footprint,
        &after,
        &restored,
    );

    let redone = doc.redo(undone.revision).unwrap();
    let again = state(doc);
    assert_covers(
        &format!("redo {what}"),
        &redone.footprint,
        &restored,
        &again,
    );
    outcome
}

fn check_bulk_reads(doc: &ProjectDocument) {
    let all = doc.observations_for_tracks(None).unwrap();
    let per_track: BTreeMap<TrackId, Vec<Observation>> = doc
        .tracks()
        .unwrap()
        .into_iter()
        .map(|t| (t.id, doc.observations_for_track(t.id).unwrap()))
        .filter(|(_, obs)| !obs.is_empty())
        .collect();
    assert_eq!(all, per_track, "bulk read == one read per track");
    let some: Vec<TrackId> = per_track.keys().copied().take(1).collect();
    let subset = doc.observations_for_tracks(Some(&some)).unwrap();
    assert_eq!(
        subset,
        per_track
            .iter()
            .filter(|(t, _)| some.contains(t))
            .map(|(t, o)| (*t, o.clone()))
            .collect::<BTreeMap<_, _>>()
    );
    for t in per_track.keys() {
        let mut expected: Vec<Observation> = per_track
            .iter()
            .filter(|(other, _)| *other != t)
            .flat_map(|(_, obs)| obs.iter().cloned())
            .filter(|o| (3..=9).contains(&o.frame.index.0))
            .collect();
        expected.sort_by_key(|o| (o.frame.index.0, o.track.0));
        let ranged = doc
            .observations_in_frames_except_track(*t, SourceId(1), FrameIndex(3), FrameIndex(9))
            .unwrap();
        assert_eq!(ranged, expected, "range read == filtered full read");
    }
}

#[test]
fn every_edit_reports_what_it_touched() {
    let (mut doc, path) = open_doc("all-kinds");
    let a = step(
        &mut doc,
        "create A",
        EditCommand::CreateManualTrack {
            frame: key(0),
            class: ClassId(1),
            rect: rect(0.1),
        },
    )
    .created_tracks[0];
    let b = step(
        &mut doc,
        "create B",
        EditCommand::CreateManualTrack {
            frame: key(4),
            class: ClassId(1),
            rect: rect(0.5),
        },
    )
    .created_tracks[0];
    for f in 1..=12 {
        step(
            &mut doc,
            "add A row",
            EditCommand::AddObservation {
                track: a,
                frame: key(f),
                rect: rect(0.1),
                origin: ObservationOrigin::Propagation,
            },
        );
    }
    for f in 5..=10 {
        step(
            &mut doc,
            "add B row",
            EditCommand::AddObservation {
                track: b,
                frame: key(f),
                rect: rect(0.5),
                origin: ObservationOrigin::Propagation,
            },
        );
    }
    check_bulk_reads(&doc);
    // A seed edit marks the dependent derived rows stale.
    step(
        &mut doc,
        "move A seed",
        EditCommand::SetObservationRect {
            track: a,
            frame: key(6),
            rect: rect(0.12),
        },
    );
    assert!(!doc.stale_spans().unwrap().is_empty());
    step(
        &mut doc,
        "patch A",
        EditCommand::ApplyTrackingPatch {
            track: a,
            seed: key(6),
            boxes: (7..=9)
                .map(|f| TrackingPatchBox {
                    frame: FrameIndex(f),
                    rect: rect(0.13),
                    confidence: 0.9,
                })
                .collect(),
        },
    );
    step(
        &mut doc,
        "accept mask",
        EditCommand::AcceptMask {
            track: a,
            frame: key(2),
            mask: mask(),
        },
    );
    step(
        &mut doc,
        "revert mask",
        EditCommand::RevertMaskToBox {
            track: a,
            frame: key(2),
        },
    );
    step(
        &mut doc,
        "confirm B seed",
        EditCommand::ConfirmTrackSeed {
            track: b,
            frame: key(8),
        },
    );
    let supp = step(
        &mut doc,
        "suppress A",
        EditCommand::SuppressSpan {
            track: a,
            span: FrameSpan::new(FrameIndex(3), FrameIndex(4)),
        },
    )
    .created_suppressions[0];
    check_bulk_reads(&doc);
    step(
        &mut doc,
        "remove suppression",
        EditCommand::RemoveSuppression { suppression: supp },
    );
    step(
        &mut doc,
        "suppress B",
        EditCommand::SuppressSpan {
            track: b,
            span: FrameSpan::new(FrameIndex(9), FrameIndex(9)),
        },
    );
    step(
        &mut doc,
        "label A",
        EditCommand::SetTrackLabel {
            track: a,
            label: "driver".into(),
        },
    );
    step(
        &mut doc,
        "class B",
        EditCommand::SetTrackClass {
            track: b,
            class: ClassId(3),
        },
    );
    step(
        &mut doc,
        "propagate B",
        EditCommand::PropagateGeometry {
            track: b,
            anchor: key(8),
            span: FrameSpan::new(FrameIndex(8), FrameIndex(13)),
        },
    );
    step(
        &mut doc,
        "delete A row",
        EditCommand::DeleteObservation {
            track: a,
            frame: key(11),
        },
    );
    step(
        &mut doc,
        "trim A",
        EditCommand::TrimTrack {
            track: a,
            from: None,
            to: Some(FrameIndex(10)),
        },
    );
    let c = step(
        &mut doc,
        "split A",
        EditCommand::SplitTrack {
            track: a,
            at: FrameIndex(7),
        },
    )
    .created_tracks[0];
    check_bulk_reads(&doc);
    step(
        &mut doc,
        "merge back",
        EditCommand::MergeTracks {
            target: a,
            source: c,
        },
    );
    step(&mut doc, "delete B", EditCommand::DeleteTrack { track: b });
    check_bulk_reads(&doc);

    // Grouped edit: one revision, union footprint.
    let before = state(&doc);
    let head = doc.head_revision().unwrap();
    let grouped = doc
        .apply_edits_grouped(
            vec![
                EditCommand::SetObservationRect {
                    track: a,
                    frame: key(3),
                    rect: rect(0.2),
                },
                EditCommand::SetTrackLabel {
                    track: a,
                    label: "x".into(),
                },
            ],
            head,
        )
        .unwrap();
    assert_covers("grouped", &grouped.footprint, &before, &state(&doc));
    let before = state(&doc);
    let undone = doc.undo(grouped.revision).unwrap();
    assert_covers("undo grouped", &undone.footprint, &before, &state(&doc));

    // Machine edits report too (head unchanged).
    let before = state(&doc);
    let machine = doc
        .apply_machine_edits(vec![EditCommand::SetTrackLabel {
            track: a,
            label: "machine".into(),
        }])
        .unwrap();
    assert_covers("machine", &machine.footprint, &before, &state(&doc));

    // Untouched tracks are not reported.
    let d = step(
        &mut doc,
        "create D",
        EditCommand::CreateManualTrack {
            frame: key(20),
            class: ClassId(1),
            rect: rect(0.7),
        },
    )
    .created_tracks[0];
    let head = doc.head_revision().unwrap();
    let only_d = doc
        .apply_edit(
            EditCommand::SetObservationRect {
                track: d,
                frame: key(20),
                rect: rect(0.71),
            },
            head,
        )
        .unwrap();
    assert_eq!(only_d.footprint.tracks, vec![d]);
    assert!(!only_d.footprint.track_rows && !only_d.footprint.suppressions);
    let _ = std::fs::remove_file(path);
}
