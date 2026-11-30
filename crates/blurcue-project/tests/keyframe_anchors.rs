//! Keyframe anchor semantics: safe frame edits (mask invalidation on
//! move/resize, Interpolated promotion), confirmed seeds, and the
//! tracker-driven patch (eligible-row replacement, seed extents, exact
//! undo/redo). The anchor vocabulary is the engine's protected-boundary
//! contract: human and qualifying detector keyframes are never overwritten.

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, FrameSpan, NormalizedRect, ObservationAnchor,
    ObservationOrigin, Orientation, PixelRect, Rational, SourceId, TrackId,
};
use blurcue_project::document::{IngestDetection, IngestFrame, TrackEvent};
use blurcue_project::{ProjectDocument, ProjectError, SourceBinding};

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
        fingerprint: "fp-keyframes".into(),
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

/// Draw a manual track with one anchor at `frame`.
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

/// Fill `frames` with derived propagation rows on `track`.
fn add_propagation_rows(
    doc: &mut ProjectDocument,
    track: TrackId,
    frames: &[u32],
    r: NormalizedRect,
) {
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
        .expect("add propagation row");
    }
}

fn obs_at(doc: &ProjectDocument, track: TrackId, frame: u32) -> blurcue_domain::Observation {
    doc.observations_at(key(frame))
        .expect("observations_at")
        .into_iter()
        .find(|o| o.track == track)
        .unwrap_or_else(|| panic!("no observation for {track:?} at {frame}"))
}

fn tmp(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "blurcue-keyframes-{name}-{}.blurcue",
        std::process::id()
    ));
    p
}

// ---------------------------------------------------------------------------
// Safe frame edits: the stale-mask bug
// ---------------------------------------------------------------------------

#[test]
fn move_with_mask_invalidates_it_and_undo_restores_both() {
    let path = tmp("mask-move");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.1, 0.1, 0.2, 0.2));

    // Accept a mask for the drawn box.
    doc.apply_edit(
        EditCommand::AcceptMask {
            track,
            frame: key(10),
            mask: test_mask(50, 40),
        },
        doc.head_revision().unwrap(),
    )
    .expect("accept mask");
    let before = obs_at(&doc, track, 10);
    assert!(before.mask.is_some(), "mask linked");

    // Move the box: the mask must be invalidated in the same edit and the
    // row must become (stay) a human keyframe.
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(10),
            rect: rect(0.4, 0.4, 0.2, 0.2),
        },
        doc.head_revision().unwrap(),
    )
    .expect("move");

    let after = obs_at(&doc, track, 10);
    assert_eq!(after.rect, rect(0.4, 0.4, 0.2, 0.2));
    assert!(after.mask.is_none(), "mask invalidated by the move");
    assert_eq!(after.anchor, Some(ObservationAnchor::Human));
    assert_eq!(after.anchor_criterion.as_deref(), Some("human:adjust"));
    // The mask row itself is gone.
    assert!(
        doc.mask(before.mask.expect("had mask"))
            .expect("query ok")
            .is_none(),
        "mask row deleted"
    );

    // Undo restores geometry AND mask exactly.
    doc.undo(doc.head_revision().unwrap()).expect("undo");
    let restored = obs_at(&doc, track, 10);
    assert_eq!(restored.rect, rect(0.1, 0.1, 0.2, 0.2));
    assert_eq!(restored.mask, before.mask);
    assert!(
        doc.mask(restored.mask.unwrap())
            .expect("mask row back")
            .is_some()
    );

    // Redo re-invalidates.
    doc.redo(doc.head_revision().unwrap()).expect("redo");
    assert!(obs_at(&doc, track, 10).mask.is_none());
    assert!(
        doc.mask(before.mask.unwrap()).expect("query ok").is_none(),
        "mask row deleted again"
    );
}

#[test]
fn moving_interpolated_row_promotes_to_human_anchor() {
    let path = tmp("interp-move");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.1, 0.1, 0.2, 0.2));
    doc.apply_edit(
        EditCommand::AddObservation {
            track,
            frame: key(20),
            rect: rect(0.3, 0.1, 0.2, 0.2),
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .expect("second anchor");
    doc.apply_edit(
        EditCommand::InterpolateGeometry {
            track,
            from: key(10),
            to: key(20),
        },
        doc.head_revision().unwrap(),
    )
    .expect("interpolate");
    assert_eq!(
        obs_at(&doc, track, 15).origin,
        ObservationOrigin::Interpolated
    );

    // Move the interpolated row: promoted (the old is_generated() predicate
    // omitted Interpolated; explicit promotion covers it now).
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(15),
            rect: rect(0.25, 0.2, 0.2, 0.2),
        },
        doc.head_revision().unwrap(),
    )
    .expect("move interpolated");
    let moved = obs_at(&doc, track, 15);
    assert_eq!(moved.origin, ObservationOrigin::ManualAdjust);
    assert_eq!(moved.anchor, Some(ObservationAnchor::Human));

    // Undo restores the derived row exactly.
    doc.undo(doc.head_revision().unwrap()).expect("undo");
    let restored = obs_at(&doc, track, 15);
    assert_eq!(restored.origin, ObservationOrigin::Interpolated);
    assert_eq!(restored.anchor, None);
}

// ---------------------------------------------------------------------------
// Confirmed seeds
// ---------------------------------------------------------------------------

#[test]
fn confirm_seed_promotes_derived_row_and_undo_restores() {
    let path = tmp("confirm-seed");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.1, 0.1, 0.2, 0.2));
    add_propagation_rows(&mut doc, track, &[11, 12], rect(0.11, 0.1, 0.2, 0.2));

    doc.apply_edit(
        EditCommand::ConfirmTrackSeed {
            track,
            frame: key(12),
        },
        doc.head_revision().unwrap(),
    )
    .expect("confirm seed");
    let confirmed = obs_at(&doc, track, 12);
    assert_eq!(confirmed.origin, ObservationOrigin::ManualAdjust);
    assert_eq!(confirmed.anchor, Some(ObservationAnchor::Human));
    assert_eq!(confirmed.anchor_criterion.as_deref(), Some("human:confirm"));
    assert_eq!(
        confirmed.rect,
        rect(0.11, 0.1, 0.2, 0.2),
        "geometry unchanged"
    );

    // Confirming a manual anchor is rejected.
    let err = doc
        .apply_edit(
            EditCommand::ConfirmTrackSeed {
                track,
                frame: key(10),
            },
            doc.head_revision().unwrap(),
        )
        .expect_err("manual seed rejected");
    assert!(matches!(err, ProjectError::InvalidEdit(_)));

    doc.undo(doc.head_revision().unwrap()).expect("undo");
    let restored = obs_at(&doc, track, 12);
    assert_eq!(restored.origin, ObservationOrigin::Propagation);
    assert_eq!(restored.anchor, None);
}

// ---------------------------------------------------------------------------
// The tracking patch: anchors at 10 and 20, edit 15
// ---------------------------------------------------------------------------

/// The deterministic span scenario: anchors at 10 and 20 (human), derived
/// propagation rows 11..=19. The frame-15 edit makes it a human anchor; a
/// patch then covers 11..=19 and must touch exactly 11..=14 and 16..=19.
#[test]
fn patch_between_anchors_touches_only_eligible_rows() {
    let path = tmp("patch-span");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(
        &mut doc,
        track,
        &(11..=19).collect::<Vec<_>>(),
        rect(0.11, 0.10, 0.20, 0.20),
    );
    doc.apply_edit(
        EditCommand::AddObservation {
            track,
            frame: key(20),
            rect: rect(0.20, 0.10, 0.20, 0.20),
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .expect("anchor 20");

    // Human edit of derived frame 15 -> human anchor (protected).
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(15),
            rect: rect(0.16, 0.12, 0.20, 0.20),
        },
        doc.head_revision().unwrap(),
    )
    .expect("edit frame 15");

    // Retrack: boxes proposed for 11..=19 (the walk covered the full span).
    let mut boxes = Vec::new();
    for f in 11..=19 {
        boxes.push(blurcue_domain::TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect(0.10 + 0.005 * f as f32, 0.10, 0.20, 0.20),
            confidence: 0.42,
        });
    }
    doc.apply_edit(
        EditCommand::ApplyTrackingPatch {
            track,
            seed: key(15),
            boxes,
        },
        doc.head_revision().unwrap(),
    )
    .expect("apply patch");

    // Anchors 10, 15, 20 remain exact.
    assert_eq!(obs_at(&doc, track, 10).rect, rect(0.10, 0.10, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 15).rect, rect(0.16, 0.12, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 20).rect, rect(0.20, 0.10, 0.20, 0.20));
    // Eligible rows replaced: new rect, Propagation origin, tracker score.
    for f in 11..=14 {
        let o = obs_at(&doc, track, f);
        assert_eq!(
            o.rect,
            rect(0.10 + 0.005 * f as f32, 0.10, 0.20, 0.20),
            "frame {f}"
        );
        assert_eq!(o.origin, ObservationOrigin::Propagation);
        assert_eq!(o.score, Some(0.42));
        assert_eq!(o.anchor, None);
    }
    for f in 16..=19 {
        let o = obs_at(&doc, track, f);
        assert_eq!(
            o.rect,
            rect(0.10 + 0.005 * f as f32, 0.10, 0.20, 0.20),
            "frame {f}"
        );
        assert_eq!(o.origin, ObservationOrigin::Propagation);
    }
    // The seed records the dependent extent.
    let seed = obs_at(&doc, track, 15);
    assert_eq!(
        seed.extent,
        Some(FrameSpan::new(FrameIndex(11), FrameIndex(19)))
    );

    // Undo restores every replaced row exactly (rects, origins, no scores).
    doc.undo(doc.head_revision().unwrap()).expect("undo");
    for f in [11, 12, 13, 14, 16, 17, 18, 19] {
        let o = obs_at(&doc, track, f);
        assert_eq!(o.rect, rect(0.11, 0.10, 0.20, 0.20), "frame {f}");
        assert_eq!(o.origin, ObservationOrigin::Propagation);
        assert_eq!(o.score, None);
    }
    // The frame-15 human edit survives the patch undo (it is a separate edit).
    assert_eq!(obs_at(&doc, track, 15).rect, rect(0.16, 0.12, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 15).extent, None, "seed extent cleared");

    // Redo re-applies the whole patch coherently.
    doc.redo(doc.head_revision().unwrap()).expect("redo");
    assert_eq!(obs_at(&doc, track, 13).score, Some(0.42));
    assert_eq!(
        obs_at(&doc, track, 15).extent,
        Some(FrameSpan::new(FrameIndex(11), FrameIndex(19)))
    );
}

#[test]
fn patch_truncates_at_protected_rows_and_masks() {
    let path = tmp("patch-truncate");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(
        &mut doc,
        track,
        &[11, 12, 13, 14],
        rect(0.11, 0.10, 0.20, 0.20),
    );
    // A mask accepted on a derived row protects it from replacement.
    doc.apply_edit(
        EditCommand::AcceptMask {
            track,
            frame: key(13),
            mask: test_mask(80, 60),
        },
        doc.head_revision().unwrap(),
    )
    .expect("accept mask on derived row");

    let boxes: Vec<_> = (11..=14)
        .map(|f| blurcue_domain::TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect(0.5, 0.5, 0.2, 0.2),
            confidence: 0.6,
        })
        .collect();
    doc.apply_edit(
        EditCommand::ApplyTrackingPatch {
            track,
            seed: key(10),
            boxes,
        },
        doc.head_revision().unwrap(),
    )
    .expect("apply patch");

    assert_eq!(obs_at(&doc, track, 11).rect, rect(0.5, 0.5, 0.2, 0.2));
    assert_eq!(obs_at(&doc, track, 12).rect, rect(0.5, 0.5, 0.2, 0.2));
    // 13 carries a mask: protected, untouched.
    let masked = obs_at(&doc, track, 13);
    assert_eq!(masked.rect, rect(0.11, 0.10, 0.20, 0.20));
    assert!(masked.mask.is_some());
    // 14 lies beyond the protected row: truncated.
    assert_eq!(obs_at(&doc, track, 14).rect, rect(0.11, 0.10, 0.20, 0.20));
}

#[test]
fn patch_requires_anchor_seed_and_nonempty_writes() {
    let path = tmp("patch-guard");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(&mut doc, track, &[11, 12], rect(0.11, 0.10, 0.20, 0.20));

    // Derived seed without confirmation is rejected.
    let boxes = vec![blurcue_domain::TrackingPatchBox {
        frame: FrameIndex(12),
        rect: rect(0.5, 0.5, 0.2, 0.2),
        confidence: 0.6,
    }];
    let err = doc
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(12),
                boxes: boxes.clone(),
            },
            doc.head_revision().unwrap(),
        )
        .expect_err("derived seed rejected");
    assert!(matches!(err, ProjectError::InvalidEdit(_)));

    // Adjacent anchors: zero eligible frames -> rejected, nothing written.
    // Frame 12 already carries a derived row; a human edit makes it an
    // adjacent anchor.
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(12),
            rect: rect(0.13, 0.10, 0.20, 0.20),
        },
        doc.head_revision().unwrap(),
    )
    .expect("adjacent anchor");
    let err = doc
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(11),
                boxes,
            },
            doc.head_revision().unwrap(),
        )
        .expect_err("no eligible frames");
    assert!(matches!(err, ProjectError::InvalidEdit(_)));
    // The adjacent anchor is untouched by the rejected patch.
    assert_eq!(
        obs_at(&doc, track, 12).origin,
        ObservationOrigin::ManualAdjust
    );
    assert_eq!(obs_at(&doc, track, 12).rect, rect(0.13, 0.10, 0.20, 0.20));
}

#[test]
fn patch_creates_missing_frames_between_anchors() {
    let path = tmp("patch-create");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    doc.apply_edit(
        EditCommand::AddObservation {
            track,
            frame: key(13),
            rect: rect(0.13, 0.10, 0.20, 0.20),
            origin: ObservationOrigin::Manual,
        },
        doc.head_revision().unwrap(),
    )
    .expect("anchor 13");

    // The gap 11-12 has no rows; the patch fills them.
    let boxes: Vec<_> = (11..=12)
        .map(|f| blurcue_domain::TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect(0.10 + 0.01 * (f - 10) as f32, 0.10, 0.20, 0.20),
            confidence: 0.55,
        })
        .collect();
    doc.apply_edit(
        EditCommand::ApplyTrackingPatch {
            track,
            seed: key(10),
            boxes,
        },
        doc.head_revision().unwrap(),
    )
    .expect("apply patch");

    for f in 11..=12 {
        let o = obs_at(&doc, track, f);
        assert_eq!(o.origin, ObservationOrigin::Propagation);
        assert_eq!(o.score, Some(0.55));
    }
    // Undo removes the created rows again.
    doc.undo(doc.head_revision().unwrap()).expect("undo");
    assert!(doc.observations_at(key(11)).unwrap().is_empty());
    assert!(doc.observations_at(key(12)).unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// Detector anchors at ingest
// ---------------------------------------------------------------------------

#[test]
fn ingest_stamps_detector_anchors_and_keeps_derived_rows() {
    let path = tmp("ingest-anchor");
    let mut doc = open_doc(&path);

    for (i, high) in [true, false].iter().enumerate() {
        let score = if *high { 0.9 } else { 0.2 };
        let anchor = high.then(|| {
            (
                ObservationAnchor::Detector,
                "detector:score>=0.35:rfdetr-nano@gen1".to_string(),
            )
        });
        doc.ingest_frame(IngestFrame {
            key: key(i as u32),
            time: blurcue_domain::MediaTime::new(i as i64 * 1001, Rational::new(1, 60000)),
            detections: vec![IngestDetection {
                session_track: 1,
                class: ClassId(1),
                rect: rect(0.2, 0.2, 0.2, 0.2),
                origin: ObservationOrigin::Detection,
                score: Some(score),
                anchor,
            }],
            track_events: if i == 0 {
                vec![TrackEvent::SessionFirstSeen {
                    session_track: 1,
                    class: ClassId(1),
                    origin: blurcue_domain::TrackOrigin::Detection,
                }]
            } else {
                vec![]
            },
        })
        .expect("ingest");
    }

    doc.tracks().expect("tracks");
    let track = doc.tracks().unwrap()[0].id;
    let high_row = obs_at(&doc, track, 0);
    assert_eq!(high_row.anchor, Some(ObservationAnchor::Detector));
    assert_eq!(
        high_row.anchor_criterion.as_deref(),
        Some("detector:score>=0.35:rfdetr-nano@gen1")
    );
    let low_row = obs_at(&doc, track, 1);
    assert_eq!(low_row.anchor, None, "below-threshold row stays derived");
    assert_eq!(low_row.anchor_criterion, None);
}

#[test]
fn anchors_survive_reopen_and_save_as() {
    let path = tmp("anchor-persist");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(&mut doc, track, &[11], rect(0.11, 0.10, 0.20, 0.20));
    doc.apply_edit(
        EditCommand::ApplyTrackingPatch {
            track,
            seed: key(10),
            boxes: vec![blurcue_domain::TrackingPatchBox {
                frame: FrameIndex(11),
                rect: rect(0.12, 0.10, 0.20, 0.20),
                confidence: 0.5,
            }],
        },
        doc.head_revision().unwrap(),
    )
    .expect("patch");

    let copy = tmp("anchor-persist-copy");
    let _ = std::fs::remove_file(&copy);
    doc.save_as(&copy).expect("save as");
    doc.close().expect("close");
    let reopened = ProjectDocument::open(&copy).expect("reopen");
    let anchor_row = reopened
        .observations_at(key(10))
        .unwrap()
        .into_iter()
        .find(|o| o.track == track)
        .unwrap();
    assert_eq!(anchor_row.anchor, Some(ObservationAnchor::Human));
    assert_eq!(anchor_row.anchor_criterion.as_deref(), Some("human:draw"));
    assert_eq!(
        anchor_row.extent,
        Some(FrameSpan::new(FrameIndex(11), FrameIndex(11)))
    );
    let _ = std::fs::remove_file(&copy);
}

fn test_mask(x: i32, y: i32) -> blurcue_domain::RoiMask {
    let bounds = PixelRect::new(x, y, 10, 2).unwrap();
    let stride = blurcue_domain::RoiMask::stride(10) as usize;
    let mut mask = blurcue_domain::RoiMask::new(bounds, vec![0u8; stride * 2]).unwrap();
    mask.set(0, 0, true);
    mask.set(9, 1, true);
    mask
}

// ---------------------------------------------------------------------------
// Mid-job races: a late patch after other edits can never corrupt the doc
// ---------------------------------------------------------------------------

#[test]
fn stale_patch_is_rejected_by_the_revision_check() {
    let path = tmp("patch-stale");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(&mut doc, track, &[11, 12], rect(0.11, 0.10, 0.20, 0.20));

    // The job pinned this base before the walk started.
    let pinned_base = doc.head_revision().unwrap();
    // ...and the user edited while it ran.
    doc.apply_edit(
        EditCommand::SetObservationRect {
            track,
            frame: key(12),
            rect: rect(0.14, 0.10, 0.20, 0.20),
        },
        doc.head_revision().unwrap(),
    )
    .expect("concurrent edit");

    let boxes = vec![blurcue_domain::TrackingPatchBox {
        frame: FrameIndex(11),
        rect: rect(0.5, 0.5, 0.2, 0.2),
        confidence: 0.6,
    }];
    let err = doc
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(10),
                boxes,
            },
            pinned_base,
        )
        .expect_err("stale patch rejected");
    assert!(matches!(err, ProjectError::StaleEdit { .. }), "got {err:?}");
    // Nothing was written: frame 11 still has the old geometry.
    assert_eq!(obs_at(&doc, track, 11).rect, rect(0.11, 0.10, 0.20, 0.20));
}

#[test]
fn patch_on_deleted_track_is_rejected_and_undo_does_not_resurrect() {
    let path = tmp("patch-deleted");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(&mut doc, track, &[11], rect(0.11, 0.10, 0.20, 0.20));
    let base = doc.head_revision().unwrap();

    // The track is deleted while the (hypothetical) walk runs.
    doc.apply_edit(
        EditCommand::DeleteTrack { track },
        doc.head_revision().unwrap(),
    )
    .expect("delete track");

    let boxes = vec![blurcue_domain::TrackingPatchBox {
        frame: FrameIndex(11),
        rect: rect(0.5, 0.5, 0.2, 0.2),
        confidence: 0.6,
    }];
    // Using the CURRENT head: the revision guard passes and the patch
    // reaches the track-existence check, which still refuses.
    let err = doc
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(10),
                boxes,
            },
            doc.head_revision().unwrap(),
        )
        .expect_err("deleted track rejects the patch");
    assert!(matches!(err, ProjectError::InvalidEdit(_)), "got {err:?}");
    let _ = base;

    // Undo restores the track with its ID and rows exactly; the patch never
    // landed in between (no resurrection, no mixed state).
    doc.undo(doc.head_revision().unwrap()).expect("undo");
    assert_eq!(obs_at(&doc, track, 10).rect, rect(0.10, 0.10, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 11).rect, rect(0.11, 0.10, 0.20, 0.20));
    assert_eq!(
        obs_at(&doc, track, 10).anchor,
        Some(ObservationAnchor::Human)
    );
}

#[test]
fn patch_after_seed_undo_hits_the_stale_check_not_the_document() {
    let path = tmp("patch-undo");
    let mut doc = open_doc(&path);
    let track = draw_box(&mut doc, 10, rect(0.10, 0.10, 0.20, 0.20));
    add_propagation_rows(&mut doc, track, &[11, 12], rect(0.11, 0.10, 0.20, 0.20));

    // The user confirms the derived seed (the walk's precondition) ...
    doc.apply_edit(
        EditCommand::ConfirmTrackSeed {
            track,
            frame: key(11),
        },
        doc.head_revision().unwrap(),
    )
    .expect("confirm");
    let base = doc.head_revision().unwrap();
    // ... then undoes it while the walk runs. The seed is no longer an
    // anchor and the revision moved: the patch must be rejected either way.
    doc.undo(doc.head_revision().unwrap()).expect("undo");
    let boxes = vec![blurcue_domain::TrackingPatchBox {
        frame: FrameIndex(12),
        rect: rect(0.5, 0.5, 0.2, 0.2),
        confidence: 0.6,
    }];
    let err = doc
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(11),
                boxes,
            },
            base,
        )
        .expect_err("post-undo patch rejected");
    assert!(matches!(err, ProjectError::StaleEdit { .. }), "got {err:?}");
    // The derived rows are untouched.
    assert_eq!(obs_at(&doc, track, 11).rect, rect(0.11, 0.10, 0.20, 0.20));
    assert_eq!(obs_at(&doc, track, 11).anchor, None);
    assert_eq!(obs_at(&doc, track, 12).rect, rect(0.11, 0.10, 0.20, 0.20));
}
