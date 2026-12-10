//! Golden test of the edit-log payload format.
//!
//! `golden/edit_log_format_v1.json` is a checked-in sample of every
//! [`StoredCommand`] variant (and every [`EditCommand`] variant inside
//! `User`) as format 1 writes it. Users' undo history on disk is made of
//! exactly these payloads, so the file must NEVER be regenerated to follow a
//! code change: a rename or reshape that breaks this test needs a new format
//! version ([`EDIT_FORMAT_VERSION`]) with an upgrade path for format 1 in
//! `decode_stored_json`, and a new golden file for the new format.

use super::*;
use blurcue_domain::{PixelRect, RoiMask, SourceId, TrackingPatchBox};

const GOLDEN_V1: &str = include_str!("golden/edit_log_format_v1.json");

/// Exhaustive on purpose: a new variant fails to compile here until it is
/// named, added to [`STORED_VARIANTS`] and sampled in the golden file.
fn stored_variant(cmd: &StoredCommand) -> &'static str {
    match cmd {
        StoredCommand::CreateManualTrack { .. } => "create_manual_track",
        StoredCommand::AddObservation { .. } => "add_observation",
        StoredCommand::AcceptMask { .. } => "accept_mask",
        StoredCommand::SuppressSpan { .. } => "suppress_span",
        StoredCommand::SplitTrack { .. } => "split_track",
        StoredCommand::PropagateGeometry { .. } => "propagate_geometry",
        StoredCommand::InterpolateGeometry { .. } => "interpolate_geometry",
        StoredCommand::TrackingPatch { .. } => "tracking_patch",
        StoredCommand::User(_) => "user",
        StoredCommand::SetObservationGeometry { .. } => "set_observation_geometry",
        StoredCommand::SetObservationExtent { .. } => "set_observation_extent",
        StoredCommand::RestoreObservations { .. } => "restore_observations",
        StoredCommand::ClearObservations { .. } => "clear_observations",
        StoredCommand::RestoreTrack { .. } => "restore_track",
        StoredCommand::DeleteTrack { .. } => "delete_track",
        StoredCommand::MergeTrack { .. } => "merge_track",
        StoredCommand::SetTrackStatus { .. } => "set_track_status",
        StoredCommand::SetTrackLabel { .. } => "set_track_label",
        StoredCommand::RestoreSuppression { .. } => "restore_suppression",
        StoredCommand::ClearMask { .. } => "clear_mask",
        StoredCommand::RestoreMaskRow { .. } => "restore_mask_row",
        StoredCommand::Batch { .. } => "batch",
    }
}

const STORED_VARIANTS: &[&str] = &[
    "create_manual_track",
    "add_observation",
    "accept_mask",
    "suppress_span",
    "split_track",
    "propagate_geometry",
    "interpolate_geometry",
    "tracking_patch",
    "user",
    "set_observation_geometry",
    "set_observation_extent",
    "restore_observations",
    "clear_observations",
    "restore_track",
    "delete_track",
    "merge_track",
    "set_track_status",
    "set_track_label",
    "restore_suppression",
    "clear_mask",
    "restore_mask_row",
    "batch",
];

/// Exhaustive on purpose (see [`stored_variant`]).
fn user_variant(cmd: &EditCommand) -> &'static str {
    match cmd {
        EditCommand::CreateManualTrack { .. } => "create_manual_track",
        EditCommand::SetObservationRect { .. } => "set_observation_rect",
        EditCommand::AddObservation { .. } => "add_observation",
        EditCommand::DeleteObservation { .. } => "delete_observation",
        EditCommand::AcceptMask { .. } => "accept_mask",
        EditCommand::RevertMaskToBox { .. } => "revert_mask_to_box",
        EditCommand::SplitTrack { .. } => "split_track",
        EditCommand::MergeTracks { .. } => "merge_tracks",
        EditCommand::DeleteTrack { .. } => "delete_track",
        EditCommand::TrimTrack { .. } => "trim_track",
        EditCommand::SuppressSpan { .. } => "suppress_span",
        EditCommand::RemoveSuppression { .. } => "remove_suppression",
        EditCommand::PropagateGeometry { .. } => "propagate_geometry",
        EditCommand::InterpolateGeometry { .. } => "interpolate_geometry",
        EditCommand::InterpolateGeometryInSpan { .. } => "interpolate_geometry_in_span",
        EditCommand::ConfirmTrackSeed { .. } => "confirm_track_seed",
        EditCommand::ApplyTrackingPatch { .. } => "apply_tracking_patch",
        EditCommand::SetTrackLabel { .. } => "set_track_label",
        EditCommand::SetTrackClass { .. } => "set_track_class",
    }
}

const USER_VARIANTS: &[&str] = &[
    "create_manual_track",
    "set_observation_rect",
    "add_observation",
    "delete_observation",
    "accept_mask",
    "revert_mask_to_box",
    "split_track",
    "merge_tracks",
    "delete_track",
    "trim_track",
    "suppress_span",
    "remove_suppression",
    "propagate_geometry",
    "interpolate_geometry",
    "interpolate_geometry_in_span",
    "confirm_track_seed",
    "apply_tracking_patch",
    "set_track_label",
    "set_track_class",
];

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn rect(x: f32) -> NormalizedRect {
    NormalizedRect::new(x, 0.25, 0.125, 0.5).unwrap()
}

fn span(from: u32, to: u32) -> FrameSpan {
    FrameSpan::new(FrameIndex(from), FrameIndex(to))
}

fn roi() -> RoiMask {
    let bounds = PixelRect::new(10, 20, 9, 2).unwrap();
    let stride = RoiMask::stride(9) as usize;
    let mut mask = RoiMask::new(bounds, vec![0u8; stride * 2]).unwrap();
    mask.set(4, 1, true);
    mask
}

fn mask_row(external: bool) -> MaskRow {
    let mut row = MaskRow::from_roi(MaskId(7), 31, &roi(), RevisionId(4)).unwrap();
    if external {
        row.blob = Some("ab".repeat(32));
        row.data = Vec::new();
    }
    row
}

fn obs_row() -> ObsRow {
    ObsRow {
        obs_id: 31,
        track: TrackId(3),
        frame: key(12),
        rect: rect(0.5),
        origin: ObservationOrigin::Detection,
        score: Some(0.75),
        mask_id: Some(MaskId(7)),
        generation: 2,
        revision: RevisionId(4),
        anchor: Some(ObservationAnchor::Detector),
        anchor_criterion: Some("detector:score".into()),
        extent: Some(span(10, 20)),
        stale: true,
    }
}

fn track_row() -> TrackRow {
    TrackRow {
        track_id: TrackId(3),
        class: ClassId(1),
        label: Some("cyclist".into()),
        origin: TrackOrigin::Detection,
        status: TrackStatus::Ended {
            last_frame: FrameIndex(40),
            reason: TrackEndReason::EndedByUser,
        },
        revision: RevisionId(4),
    }
}

fn supp_row() -> SuppRow {
    SuppRow {
        suppression_id: 5,
        track: TrackId(3),
        from: FrameIndex(14),
        to: FrameIndex(18),
        revision: RevisionId(4),
    }
}

fn user_samples() -> Vec<EditCommand> {
    let t = TrackId(3);
    vec![
        EditCommand::CreateManualTrack {
            frame: key(1),
            class: ClassId(0),
            rect: rect(0.1),
        },
        EditCommand::SetObservationRect {
            track: t,
            frame: key(2),
            rect: rect(0.2),
        },
        EditCommand::AddObservation {
            track: t,
            frame: key(3),
            rect: rect(0.3),
            origin: ObservationOrigin::Manual,
        },
        EditCommand::DeleteObservation {
            track: t,
            frame: key(4),
        },
        EditCommand::AcceptMask {
            track: t,
            frame: key(5),
            mask: roi(),
        },
        EditCommand::RevertMaskToBox {
            track: t,
            frame: key(6),
        },
        EditCommand::SplitTrack {
            track: t,
            at: FrameIndex(7),
        },
        EditCommand::MergeTracks {
            target: t,
            source: TrackId(4),
        },
        EditCommand::DeleteTrack { track: t },
        EditCommand::TrimTrack {
            track: t,
            from: Some(FrameIndex(2)),
            to: None,
        },
        EditCommand::SuppressSpan {
            track: t,
            span: span(8, 9),
        },
        EditCommand::RemoveSuppression { suppression: 5 },
        EditCommand::PropagateGeometry {
            track: t,
            anchor: key(10),
            span: span(10, 12),
        },
        EditCommand::InterpolateGeometry {
            track: t,
            from: key(10),
            to: key(14),
        },
        EditCommand::InterpolateGeometryInSpan {
            track: t,
            from: key(10),
            to: key(14),
            span: span(11, 13),
        },
        EditCommand::ConfirmTrackSeed {
            track: t,
            frame: key(15),
        },
        EditCommand::ApplyTrackingPatch {
            track: t,
            seed: key(16),
            boxes: vec![TrackingPatchBox {
                frame: FrameIndex(17),
                rect: rect(0.4),
                confidence: 0.5,
            }],
        },
        EditCommand::SetTrackLabel {
            track: t,
            label: "pedestrian".into(),
        },
        EditCommand::SetTrackClass {
            track: t,
            class: ClassId(1),
        },
    ]
}

fn samples() -> Vec<StoredCommand> {
    let mut out = vec![
        StoredCommand::CreateManualTrack {
            track: 3,
            obs: 30,
            frame: key(1),
            class: ClassId(0),
            rect: rect(0.1),
        },
        StoredCommand::AddObservation {
            track: 3,
            obs: 31,
            frame: key(2),
            rect: rect(0.2),
            origin: ObservationOrigin::Manual,
        },
        StoredCommand::AcceptMask {
            mask: mask_row(true),
        },
        StoredCommand::SuppressSpan {
            track: 3,
            suppression: 5,
            span: span(14, 18),
        },
        StoredCommand::SplitTrack {
            first: 3,
            second: 4,
            at: FrameIndex(9),
        },
        StoredCommand::PropagateGeometry {
            track: 3,
            anchor: key(10),
            rect: rect(0.3),
            writes: vec![
                PropWrite {
                    frame: FrameIndex(11),
                    new_obs_id: None,
                    old_geometry: Some((rect(0.4), ObservationOrigin::Recovery)),
                    new_origin: ObservationOrigin::ManualAdjust,
                    old_stale: true,
                },
                PropWrite {
                    frame: FrameIndex(12),
                    new_obs_id: Some(32),
                    old_geometry: None,
                    new_origin: ObservationOrigin::ManualAdjust,
                    old_stale: false,
                },
            ],
        },
        StoredCommand::InterpolateGeometry {
            track: 3,
            from: key(10),
            writes: vec![InterpWrite {
                frame: 11,
                new_obs_id: Some(33),
                old_geometry: Some((rect(0.4), ObservationOrigin::Detection)),
                new_rect: rect(0.35),
                old_stale: false,
            }],
        },
        StoredCommand::TrackingPatch {
            track: 3,
            seed: key(10),
            extent: Some(span(11, 12)),
            writes: vec![
                PatchWrite {
                    frame: FrameIndex(11),
                    new_obs_id: None,
                    old_row: Some(obs_row()),
                    rect: rect(0.45),
                    confidence: 0.5,
                },
                PatchWrite {
                    frame: FrameIndex(12),
                    new_obs_id: Some(34),
                    old_row: None,
                    rect: rect(0.5),
                    confidence: 0.25,
                },
            ],
        },
    ];
    out.extend(user_samples().into_iter().map(StoredCommand::User));
    out.extend([
        StoredCommand::SetObservationGeometry {
            track: 3,
            frame: key(12),
            rect: rect(0.6),
            origin: ObservationOrigin::Interpolated,
            stale: true,
        },
        StoredCommand::SetObservationExtent {
            track: 3,
            frame: key(12),
            extent: None,
        },
        StoredCommand::RestoreObservations {
            observations: vec![obs_row()],
            masks: vec![mask_row(true)],
        },
        StoredCommand::ClearObservations {
            targets: vec![(3, key(12)), (4, key(13))],
        },
        StoredCommand::RestoreTrack {
            track: track_row(),
            observations: vec![obs_row()],
            masks: vec![mask_row(true)],
            suppressions: vec![supp_row()],
            session_map: vec![(1, 2), (2, 2)],
        },
        StoredCommand::DeleteTrack { track: 3 },
        StoredCommand::MergeTrack {
            first: 3,
            second: 4,
            moved_suppressions: vec![5, 6],
            first_status: TrackStatus::Active,
        },
        StoredCommand::SetTrackStatus {
            track: 3,
            status: TrackStatus::Ended {
                last_frame: FrameIndex(40),
                reason: TrackEndReason::SplitByUser,
            },
        },
        StoredCommand::SetTrackLabel {
            track: 3,
            label: None,
        },
        StoredCommand::RestoreSuppression { row: supp_row() },
        StoredCommand::ClearMask { observation: 31 },
        // Legacy inline mask payload (rows written before schema v2).
        StoredCommand::RestoreMaskRow {
            row: mask_row(false),
        },
        StoredCommand::Batch {
            parts: vec![
                StoredCommand::DeleteTrack { track: 4 },
                StoredCommand::ClearMask { observation: 32 },
            ],
        },
    ]);
    out
}

#[test]
fn edit_log_format_v1_golden_decodes() {
    assert_eq!(EDIT_FORMAT_VERSION, 1, "a new format needs its own golden");
    let golden: Vec<serde_json::Value> =
        serde_json::from_str(GOLDEN_V1).expect("golden file is a JSON array");
    let decoded: Vec<StoredCommand> = golden
        .iter()
        .map(|v| decode_stored_json(&v.to_string(), 1).expect("format-1 payload decodes"))
        .collect();

    // Every variant (and every user command) has a sample.
    let mut stored: Vec<&str> = decoded.iter().map(stored_variant).collect();
    stored.sort_unstable();
    stored.dedup();
    let mut expected = STORED_VARIANTS.to_vec();
    expected.sort_unstable();
    assert_eq!(
        stored, expected,
        "golden covers every StoredCommand variant"
    );
    let mut user: Vec<&str> = decoded
        .iter()
        .filter_map(|c| match c {
            StoredCommand::User(u) => Some(user_variant(u)),
            _ => None,
        })
        .collect();
    user.sort_unstable();
    let mut expected = USER_VARIANTS.to_vec();
    expected.sort_unstable();
    assert_eq!(user, expected, "golden covers every EditCommand variant");

    // The payloads mean exactly what they meant when written...
    assert_eq!(decoded, samples());
    // ...and today's encoder (the string form the log stores; `to_value`
    // would widen f32 fields) still writes format 1.
    let reencoded: Vec<serde_json::Value> = decoded
        .iter()
        .map(|c| serde_json::from_str(&serde_json::to_string(c).unwrap()).unwrap())
        .collect();
    assert_eq!(reencoded, golden);
}

#[test]
fn newer_edit_formats_are_refused_not_misread() {
    let json = serde_json::to_string(&StoredCommand::DeleteTrack { track: 3 }).unwrap();
    let err = decode_stored_json(&json, EDIT_FORMAT_VERSION + 1).unwrap_err();
    assert!(matches!(err, ProjectError::Corrupt(m) if m.contains("newer")));
}
