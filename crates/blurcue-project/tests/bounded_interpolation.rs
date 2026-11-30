//! Regression test for the INSPECTOR's bounded interpolation (the fix for
//! the whole-range write bug): with manual anchors at 30 and 60, "Interpolate
//! anchors" over the gap 42–44 must use those anchors to calculate geometry
//! and write ONLY eligible frames INSIDE 42–44 — never the whole 31–59
//! range. Every observation OUTSIDE the gap must be identical before and
//! after the repair, manual boxes inside the gap are preserved, undo
//! restores the original state exactly, and the general (unbounded)
//! interpolation command keeps its existing whole-range behavior.

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, NormalizedRect, ObservationAnchor,
    ObservationOrigin, SourceId,
};
use blurcue_project::document::{IngestFrame, ProjectDocument, SourceBinding};

fn key(i: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(i))
}

/// Detector rows drift right by 0.001/frame so interpolated values are
/// distinguishable from copies.
fn rect_at(i: u32) -> NormalizedRect {
    NormalizedRect::new(0.10 + i as f32 * 0.001, 0.40, 0.04, 0.06).expect("rect")
}

/// One Observation identity that must not change unless the repair wrote it:
/// (frame, rect, origin, anchor). Rects compared component-wise.
fn fingerprint(
    o: &blurcue_domain::Observation,
) -> (u32, [f32; 4], ObservationOrigin, Option<ObservationAnchor>) {
    (
        o.frame.index.0,
        [o.rect.x, o.rect.y, o.rect.w, o.rect.h],
        o.origin,
        o.anchor,
    )
}

fn lerp(a: &NormalizedRect, b: &NormalizedRect, step: u32, span_len: u32) -> NormalizedRect {
    let t = step as f32 / span_len as f32;
    NormalizedRect::new(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.w + (b.w - a.w) * t,
        a.h + (b.h - a.h) * t,
    )
    .expect("lerp rect")
}

#[test]
fn inspector_interpolation_is_bounded_to_the_gap() {
    let dir = std::env::temp_dir().join(format!("bounded-interp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("bounded.blurcue");
    let _ = std::fs::remove_file(&path);

    let mut doc = ProjectDocument::create(
        &path,
        SourceBinding {
            path: dir.join("clip.mp4"),
            stream_index: 0,
            fingerprint: "fp-bounded".into(),
            bytes: 1,
            duration_seconds: 3.0,
            coded_width: 640,
            coded_height: 360,
            orientation: blurcue_domain::Orientation::Deg0,
            time_base: blurcue_domain::Rational::new(1, 15360),
            start_pts: 0,
        },
        &blurcue_domain::ClassMap::application(),
    )
    .expect("create");

    // Timeline rows for the whole presented sequence (the bounded edit
    // walks THESE rows — frames without one are not part of the clip).
    let times: Vec<blurcue_domain::MediaTime> = (0..=84u32)
        .map(|i| {
            blurcue_domain::MediaTime::new(i as i64 * 512, blurcue_domain::Rational::new(1, 15360))
        })
        .collect();
    doc.persist_presentation_times(SourceId(1), &times)
        .expect("frame rows");

    // The track: detector rows 0..=84 EXCEPT the dropout 42..=44, seeded
    // through the production ingest path (frames 41 and 45 EXIST as
    // detector boxes — the stated regression setup).
    for i in 0..=84u32 {
        let detections = if (42..=44).contains(&i) {
            Vec::new()
        } else {
            vec![blurcue_project::document::IngestDetection {
                session_track: 1,
                class: ClassId(1),
                rect: rect_at(i),
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                // Production parity (build_ingest): rows at or above the
                // high threshold carry the Detector anchor stamp.
                anchor: Some((ObservationAnchor::Detector, "score>=0.35".to_string())),
            }]
        };
        let events = if i == 0 {
            vec![blurcue_project::document::TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: ClassId(1),
                origin: blurcue_domain::TrackOrigin::Detection,
            }]
        } else {
            Vec::new()
        };
        doc.ingest_frame(IngestFrame {
            key: key(i),
            time: times[i as usize],
            detections,
            track_events: events,
        })
        .expect("ingest frame");
    }
    let track = blurcue_domain::TrackId(1);

    // Manual anchors at 30 and 60 (the operator corrected those keyframes:
    // SetObservationRect stamps ManualAdjust + a human anchor).
    let mut head = doc.head_revision().expect("head");
    for f in [30u32, 60] {
        head = doc
            .apply_edit(
                EditCommand::SetObservationRect {
                    track,
                    frame: key(f),
                    rect: rect_at(f),
                },
                head,
            )
            .expect("manual anchor")
            .revision;
    }
    // A MANUAL box INSIDE the gap (the operator filled frame 43 by hand):
    // bounded interpolation must PRESERVE it.
    head = doc
        .apply_edit(
            EditCommand::AddObservation {
                track,
                frame: key(43),
                rect: NormalizedRect::new(0.5, 0.5, 0.05, 0.05).expect("manual 43"),
                origin: ObservationOrigin::Manual,
            },
            head,
        )
        .expect("manual box inside the gap")
        .revision;
    let _ = head;

    // BEFORE: the full observation fingerprint (outside-the-gap comparison
    // baseline).
    let before: Vec<_> = doc
        .observations_for_track(track)
        .expect("obs")
        .iter()
        .map(fingerprint)
        .collect();
    let fp = |doc: &ProjectDocument| -> Vec<_> {
        doc.observations_for_track(track)
            .expect("obs")
            .iter()
            .map(fingerprint)
            .collect()
    };

    // The INSPECTOR's repair, exactly as repair_gap issues it: anchors
    // 30/60, span = the gap 42..=44.
    let rev = doc.head_revision().expect("head");
    doc.apply_edit(
        EditCommand::InterpolateGeometryInSpan {
            track,
            from: key(30),
            to: key(60),
            span: blurcue_domain::FrameSpan::new(FrameIndex(42), FrameIndex(44)),
        },
        rev,
    )
    .expect("bounded interpolate");

    // The write set: frames 42 and 44 only — 43 holds a manual box and is
    // preserved; NOTHING outside the gap changed.
    let after = fp(&doc);
    // 1. Everything outside 42..=44 is byte-identical to before.
    let outside_changed: Vec<u32> = before
        .iter()
        .zip(after.iter())
        .filter(|(b, a)| b.0 == a.0 && b != a)
        .map(|(b, _)| b.0)
        .filter(|f| !(42..=44).contains(f))
        .collect();
    assert!(
        outside_changed.is_empty(),
        "frames outside the gap changed: {outside_changed:?}"
    );
    // No rows added or removed OUTSIDE the gap (the repair's writes are
    // confined to 42..=44; the count inside may grow — empty gap frames
    // gain interpolated rows).
    let outside_before: Vec<_> = before
        .iter()
        .filter(|f| !(42..=44).contains(&f.0))
        .collect();
    let outside_after: Vec<_> = after.iter().filter(|f| !(42..=44).contains(&f.0)).collect();
    assert_eq!(
        outside_before, outside_after,
        "the outside-the-gap observation set must be identical"
    );

    // 2. 42 and 44 carry the INTERPOLATED geometry between the anchors
    //    (anchors at 30/60, each 30 frames apart: steps 12 and 14 of 30).
    let a30 = rect_at(30);
    let a60 = rect_at(60);
    let obs_after = doc.observations_for_track(track).expect("obs");
    let at = |f: u32| -> NormalizedRect {
        obs_after
            .iter()
            .find(|o| o.frame.index.0 == f)
            .unwrap_or_else(|| panic!("frame {f} missing"))
            .rect
    };
    assert_eq!(at(42), lerp(&a30, &a60, 12, 30), "42 interpolated");
    assert_eq!(at(44), lerp(&a30, &a60, 14, 30), "44 interpolated");
    // The written rows carry the Interpolated origin and no anchor.
    for f in [42u32, 44] {
        let o = obs_after
            .iter()
            .find(|o| o.frame.index.0 == f)
            .expect("frame present");
        assert_eq!(o.origin, ObservationOrigin::Interpolated);
        assert_eq!(o.anchor, None);
    }

    // 3. 43 is STILL the manual box, untouched.
    let obs_all = doc.observations_for_track(track).expect("obs");
    let m43 = obs_all.iter().find(|o| o.frame.index.0 == 43).expect("43");
    assert_eq!(m43.origin, ObservationOrigin::Manual, "manual 43 preserved");
    assert_eq!(m43.rect, NormalizedRect::new(0.5, 0.5, 0.05, 0.05).unwrap());
    // 4. 41 and 45 are STILL detector rows with their original boxes.
    for f in [41u32, 45] {
        let o = obs_all
            .iter()
            .find(|o| o.frame.index.0 == f)
            .expect("frame present");
        assert_eq!(
            o.origin,
            ObservationOrigin::Detection,
            "detector {f} intact"
        );
        assert_eq!(o.rect, rect_at(f), "detector box {f} unchanged");
        assert_eq!(
            o.anchor,
            Some(ObservationAnchor::Detector),
            "detector {f} keeps its anchor stamp"
        );
    }

    // Undo restores the ORIGINAL state exactly (every observation).
    let rev = doc.head_revision().expect("head");
    doc.undo(rev).expect("undo");
    let undone = fp(&doc);
    assert_eq!(undone, before, "undo restores the pre-repair state");

    // Redo re-applies the bounded write set.
    let rev = doc.head_revision().expect("head");
    doc.redo(rev).expect("redo");
    let redone = fp(&doc);
    assert_eq!(redone, after, "redo re-applies the bounded write set");

    drop(doc);
    let reopened = ProjectDocument::open(&path).expect("reopen");
    let reopened_obs = reopened.observations_for_track(track).expect("obs");
    assert_eq!(
        reopened_obs.iter().map(fingerprint).collect::<Vec<_>>(),
        redone,
        "the bounded repair persists across save/reopen"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// The GENERAL interpolation command keeps its existing whole-range
/// behavior (writes every frame between the anchors) — the bounded variant
/// must not have changed it.
#[test]
fn general_interpolation_still_writes_the_whole_range() {
    let dir = std::env::temp_dir().join(format!("general-interp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("general.blurcue");
    let _ = std::fs::remove_file(&path);

    let mut doc = ProjectDocument::create(
        &path,
        SourceBinding {
            path: dir.join("clip.mp4"),
            stream_index: 0,
            fingerprint: "fp-general".into(),
            bytes: 1,
            duration_seconds: 3.0,
            coded_width: 640,
            coded_height: 360,
            orientation: blurcue_domain::Orientation::Deg0,
            time_base: blurcue_domain::Rational::new(1, 15360),
            start_pts: 0,
        },
        &blurcue_domain::ClassMap::application(),
    )
    .expect("create");

    let times: Vec<blurcue_domain::MediaTime> = (0..=84u32)
        .map(|i| {
            blurcue_domain::MediaTime::new(i as i64 * 512, blurcue_domain::Rational::new(1, 15360))
        })
        .collect();
    doc.persist_presentation_times(SourceId(1), &times)
        .expect("frame rows");
    for i in 0..=84u32 {
        let detections = if (40..=50).contains(&i) {
            Vec::new()
        } else {
            vec![blurcue_project::document::IngestDetection {
                session_track: 1,
                class: ClassId(1),
                rect: rect_at(i),
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
                // Production parity (build_ingest): rows at or above the
                // high threshold carry the Detector anchor stamp.
                anchor: Some((ObservationAnchor::Detector, "score>=0.35".to_string())),
            }]
        };
        let events = if i == 0 {
            vec![blurcue_project::document::TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: ClassId(1),
                origin: blurcue_domain::TrackOrigin::Detection,
            }]
        } else {
            Vec::new()
        };
        doc.ingest_frame(IngestFrame {
            key: key(i),
            time: times[i as usize],
            detections,
            track_events: events,
        })
        .expect("ingest frame");
    }
    let track = blurcue_domain::TrackId(1);
    let mut head = doc.head_revision().expect("head");
    for f in [39u32, 51] {
        head = doc
            .apply_edit(
                EditCommand::SetObservationRect {
                    track,
                    frame: key(f),
                    rect: rect_at(f),
                },
                head,
            )
            .expect("anchors")
            .revision;
    }
    let _ = head;

    // The GENERAL command: every frame between 39 and 51 is written.
    let rev = doc.head_revision().expect("head");
    doc.apply_edit(
        EditCommand::InterpolateGeometry {
            track,
            from: key(39),
            to: key(51),
        },
        rev,
    )
    .expect("general interpolate");
    let frames: Vec<u32> = doc
        .observations_for_track(track)
        .expect("obs")
        .iter()
        .map(|o| o.frame.index.0)
        .collect();
    let written: Vec<u32> = (40..=50).collect();
    for f in written {
        assert!(
            frames.contains(&f),
            "the general command writes every in-between frame (missing {f})"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
