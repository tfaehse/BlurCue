//! The edit engine: materialized commands, exact inverses, undo/redo.
//!
//! Model (see plan section 4 "Project format"):
//!
//! * Every committed edit - user edit, undo, redo - is a row in `edits` whose
//!   forward command folds onto the previous head. Folding *all* rows therefore
//!   always reproduces the head state, and pinned snapshots are plain SQLite
//!   read snapshots.
//! * Commands that allocate ids (tracks, masks, suppressions, observation
//!   rows) are *materialized* at commit time: the allocated ids are written
//!   into the stored command so undo/redo replay is exact.
//! * Undo pops the top live command and commits its stored inverse as a new
//!   edit; redo re-applies a popped forward command as a new edit. A new user
//!   edit clears the redo stack (the undone branch is discarded).
//! * Ids are allocated monotonically from meta counters, so a restored track
//!   keeps its id and no later row can collide with it.
//!
//! `compute_inverse` reads the pre-edit state inside the same transaction as
//! the forward application; nothing between the two can interleave.

use crate::ProjectError::{self, InvalidEdit};
use crate::ProjectResult;
use crate::mask_store::{self, MASK_COLS, MaskRow};
use crate::observations as store;
use crate::observations::{ObsRow, SuppRow, TrackRow};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::time::SystemTime;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, FrameSpan, MaskId, NormalizedRect,
    ObservationAnchor, ObservationOrigin, RevisionId, TrackEndReason, TrackId, TrackOrigin,
    TrackStatus,
};

/// Result of one committed edit (including undo/redo applications).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditOutcome {
    /// The revision this edit produced (new head).
    pub revision: RevisionId,
    /// Tracks that came into existence through this edit. Restoring a deleted
    /// track (undo of `DeleteTrack`, redo of a create/split) counts: the id is
    /// identical to the original.
    pub created_tracks: Vec<TrackId>,
    /// Suppression ids created by this edit.
    pub created_suppressions: Vec<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Effects {
    pub created_tracks: Vec<TrackId>,
    pub created_suppressions: Vec<u64>,
}

/// One write performed by a propagation: the anchor's rect written onto one
/// frame. `old_geometry` records the replaced row's prior geometry (the frame
/// keeps its obs id and any accepted mask); `new_obs_id` is set when the frame
/// had no observation and one is created.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PropWrite {
    pub frame: FrameIndex,
    pub new_obs_id: Option<i64>,
    pub old_geometry: Option<(NormalizedRect, ObservationOrigin)>,
    pub new_origin: ObservationOrigin,
    /// Pre-write stale flag of a replaced row (undo restores it exactly).
    pub old_stale: bool,
}

/// One materialized write of the interpolation edit: the interpolated rect
/// rides along (unlike PropagateGeometry, where every write gets the
/// anchor's rect).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct InterpWrite {
    pub frame: u32,
    pub new_obs_id: Option<i64>,
    pub old_geometry: Option<(NormalizedRect, ObservationOrigin)>,
    pub new_rect: NormalizedRect,
    /// Pre-write stale flag of a replaced row (undo restores it exactly).
    pub old_stale: bool,
}

/// One write of a tracking patch: replace or create one derived observation.
/// Replaced rows keep their obs id; `old_row` captures the exact pre-patch
/// row (geometry, origin, score, anchor provenance) so undo restores it
/// byte-exactly. Created rows carry the allocated id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PatchWrite {
    pub frame: FrameIndex,
    pub new_obs_id: Option<i64>,
    pub old_row: Option<ObsRow>,
    pub rect: NormalizedRect,
    pub confidence: f32,
}

/// A committed command. User commands that need no id allocation are stored
/// verbatim ([`StoredCommand::User`]); the rest are materialized forms. The
/// `restore_*` variants are internal: they never originate from a user
/// command, only as stored inverses (or as replayed undo/redo payloads).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum StoredCommand {
    // -- materialized user commands --------------------------------------
    CreateManualTrack {
        track: u64,
        obs: i64,
        frame: FrameKey,
        class: ClassId,
        rect: NormalizedRect,
    },
    AddObservation {
        track: u64,
        obs: i64,
        frame: FrameKey,
        rect: NormalizedRect,
        origin: ObservationOrigin,
    },
    AcceptMask {
        mask: MaskRow,
    },
    SuppressSpan {
        track: u64,
        suppression: u64,
        span: FrameSpan,
    },
    SplitTrack {
        first: u64,
        second: u64,
        at: FrameIndex,
    },
    /// Explicit backward/forward propagation, materialized into the exact
    /// write set so replay is deterministic.
    PropagateGeometry {
        track: u64,
        anchor: FrameKey,
        rect: NormalizedRect,
        writes: Vec<PropWrite>,
    },
    InterpolateGeometry {
        track: u64,
        from: FrameKey,
        writes: Vec<InterpWrite>,
    },
    /// Tracker-driven recompute (editor tracking actions and post-edit
    /// span retracks), materialized into the exact write set plus the extent
    /// recorded on the seed row. One journal entry = one undoable patch.
    TrackingPatch {
        track: u64,
        seed: FrameKey,
        /// Span of derived frames this patch wrote (recorded on the seed row).
        extent: Option<FrameSpan>,
        writes: Vec<PatchWrite>,
    },

    // -- id-free user commands -------------------------------------------
    User(EditCommand),

    // -- internal restoration primitives ----------------------------------
    SetObservationGeometry {
        track: u64,
        frame: FrameKey,
        rect: NormalizedRect,
        origin: ObservationOrigin,
        stale: bool,
    },
    /// Set (or clear) the derived-span extent recorded on one observation.
    SetObservationExtent {
        track: u64,
        frame: FrameKey,
        extent: Option<FrameSpan>,
    },
    RestoreObservations {
        observations: Vec<ObsRow>,
        masks: Vec<MaskRow>,
    },
    ClearObservations {
        targets: Vec<(u64, FrameKey)>,
    },
    RestoreTrack {
        track: TrackRow,
        observations: Vec<ObsRow>,
        masks: Vec<MaskRow>,
        suppressions: Vec<SuppRow>,
        /// (generation, session_track) mappings to re-establish.
        session_map: Vec<(i64, i64)>,
    },
    DeleteTrack {
        track: u64,
    },
    MergeTrack {
        first: u64,
        second: u64,
        moved_suppressions: Vec<u64>,
        first_status: TrackStatus,
    },
    SetTrackStatus {
        track: u64,
        status: TrackStatus,
    },
    SetTrackLabel {
        track: u64,
        label: Option<String>,
    },
    RestoreSuppression {
        row: SuppRow,
    },
    ClearMask {
        observation: i64,
    },
    RestoreMaskRow {
        row: MaskRow,
    },
    /// Disjoint-effect command group. Only constructed with commands touching
    /// disjoint rows; inverses are then independent of application order.
    Batch {
        parts: Vec<StoredCommand>,
    },
}

fn invalid(msg: impl Into<String>) -> ProjectError {
    InvalidEdit(msg.into())
}

fn corrupt(msg: impl Into<String>) -> ProjectError {
    ProjectError::Corrupt(msg.into())
}

fn stale(expected: RevisionId, head: RevisionId) -> ProjectError {
    ProjectError::StaleEdit {
        expected: expected.0,
        head: head.0,
    }
}

pub(crate) fn validate_rect(rect: &NormalizedRect) -> ProjectResult<()> {
    NormalizedRect::new(rect.x, rect.y, rect.w, rect.h)
        .map(|_| ())
        .map_err(|e| invalid(format!("invalid rect: {e}")))
}

fn require_track(conn: &Connection, track: TrackId) -> ProjectResult<TrackRow> {
    store::track_row(conn, track)?.ok_or_else(|| invalid(format!("unknown track {track:?}")))
}

// ---- materialization --------------------------------------------------------

/// Resolves a user command into a [`StoredCommand`]: allocates ids for
/// commands that create rows and reads the state a deterministic replay
/// needs. Must run inside the edit transaction *before* the forward
/// application.
pub(crate) fn materialize(
    conn: &Connection,
    cmd: EditCommand,
    rev: RevisionId,
) -> ProjectResult<StoredCommand> {
    Ok(match cmd {
        EditCommand::CreateManualTrack { frame, class, rect } => {
            validate_rect(&rect)?;
            if !store::class_exists(conn, class)? {
                return Err(invalid(format!("unknown class {class:?}")));
            }
            let track = store::bump_counter(conn, store::META_NEXT_TRACK)? as u64;
            let obs = store::bump_counter(conn, store::META_NEXT_OBS)?;
            StoredCommand::CreateManualTrack {
                track,
                obs,
                frame,
                class,
                rect,
            }
        }
        EditCommand::AddObservation {
            track,
            frame,
            rect,
            origin,
        } => {
            validate_rect(&rect)?;
            require_track(conn, track)?;
            if store::observation_row_at(conn, track, frame)?.is_some() {
                return Err(invalid(format!(
                    "track {track:?} already has an observation at {frame:?}; use SetObservationRect"
                )));
            }
            let obs = store::bump_counter(conn, store::META_NEXT_OBS)?;
            StoredCommand::AddObservation {
                track: track.0,
                obs,
                frame,
                rect,
                origin,
            }
        }
        EditCommand::AcceptMask { track, frame, mask } => {
            let obs = store::observation_row_at(conn, track, frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            let mask_id = store::bump_counter(conn, store::META_NEXT_MASK)?;
            let row = MaskRow::from_roi(MaskId(mask_id as u64), obs.obs_id, &mask, rev)?;
            StoredCommand::AcceptMask { mask: row }
        }
        EditCommand::SuppressSpan { track, span } => {
            require_track(conn, track)?;
            if span.to < span.from {
                return Err(invalid("suppression span ends before it starts"));
            }
            let suppression = store::bump_counter(conn, store::META_NEXT_SUPPRESSION)? as u64;
            StoredCommand::SuppressSpan {
                track: track.0,
                suppression,
                span,
            }
        }
        EditCommand::SplitTrack { track, at } => {
            require_track(conn, track)?;
            let all = store::observations_for_track(conn, track)?;
            let has_lower = all.iter().any(|o| o.frame.index < at);
            let has_upper = all.iter().any(|o| o.frame.index >= at);
            if !has_lower || !has_upper {
                return Err(invalid(format!(
                    "split at {at:?} must leave observations on both tracks"
                )));
            }
            let second = store::bump_counter(conn, store::META_NEXT_TRACK)? as u64;
            StoredCommand::SplitTrack {
                first: track.0,
                second,
                at,
            }
        }
        EditCommand::PropagateGeometry {
            track,
            anchor,
            span,
        } => materialize_propagate(conn, track, anchor, span)?,
        EditCommand::InterpolateGeometry { track, from, to } => {
            materialize_interpolate(conn, track, from, to)?
        }
        EditCommand::InterpolateGeometryInSpan {
            track,
            from,
            to,
            span,
        } => materialize_interpolate_bounded(conn, track, from, to, span)?,
        EditCommand::ApplyTrackingPatch { track, seed, boxes } => {
            materialize_tracking_patch(conn, track, seed, &boxes)?
        }
        other => StoredCommand::User(other),
    })
}

/// Materialize a tracker-driven patch into the exact write set against the
/// current state. Protection is enforced here a second time (the walk
/// already stopped at boundaries): an anchor row or a row carrying an
/// accepted mask truncates the patch — everything beyond it is stale and
/// must not be written.
fn materialize_tracking_patch(
    conn: &Connection,
    track: TrackId,
    seed: FrameKey,
    boxes: &[blurcue_domain::TrackingPatchBox],
) -> ProjectResult<StoredCommand> {
    require_track(conn, track)?;
    if boxes.is_empty() {
        return Err(invalid("tracking patch carries no boxes"));
    }
    // The user-defined end caps creation exactly like the walk: no patch
    // may invent coverage beyond the track end.
    let end_cap = match require_track(conn, track)?.status {
        TrackStatus::Ended { last_frame, .. } => Some(last_frame),
        TrackStatus::Active => None,
    };
    let seed_row = store::observation_row_at(conn, track, seed)?
        .ok_or_else(|| invalid(format!("patch seed missing for {track:?} at {seed:?}")))?;
    if seed_row.anchor.is_none() {
        return Err(invalid(format!(
            "patch seed {seed:?} is not a keyframe; confirm it first"
        )));
    }
    // The ONE shared eligibility rule per direction (blurcue_domain::retrack):
    // walk outward from the seed frame-by-frame, replacing only derived
    // unprotected maskless visible rows. A walk never skips a frame, so each
    // side's boxes must continue contiguously; the first gap, protected
    // anchor, manual row, accepted mask, suppressed frame or track end voids
    // everything beyond it. Explicit walks MAY continue past the tracked
    // extent (creating rows in unseen video) — creates are contiguous by
    // construction, which is exactly what the walk produced.
    let suppressions_here: Vec<(u32, u32)> = store::suppressions(conn)?
        .into_iter()
        .filter(|s| s.track == track)
        .map(|s| (s.from.0, s.to.0))
        .collect();
    let is_suppressed = |f: u32| {
        suppressions_here
            .iter()
            .any(|(from, to)| f >= *from && f <= *to)
    };
    let row_at = |f: u32| -> ProjectResult<Option<ObsRow>> {
        store::observation_row_at(conn, track, FrameKey::new(seed.source, FrameIndex(f)))
    };

    let mut writes = Vec::new();
    let mut sides: [(bool, Vec<&blurcue_domain::TrackingPatchBox>); 2] =
        [(true, Vec::new()), (false, Vec::new())];
    for b in boxes {
        validate_rect(&b.rect)?;
        if b.frame == seed.index {
            continue;
        }
        let side = if b.frame.0 > seed.index.0 { 0 } else { 1 };
        sides[side].1.push(b);
    }
    sides[0].1.sort_by_key(|b| b.frame.0); // ascending away from the seed
    sides[1].1.sort_by_key(|b| std::cmp::Reverse(b.frame.0)); // nearest first

    for (forward, side) in sides.iter() {
        let mut expected = if *forward {
            seed.index.0.saturating_add(1)
        } else {
            match seed.index.0.checked_sub(1) {
                Some(f) => f,
                None => continue, // seed at frame 0: no backward walk
            }
        };
        for b in side {
            // Beyond the user-defined end the track has no coverage.
            if end_cap.is_some_and(|end| b.frame > end) {
                break;
            }
            if b.frame.0 != expected {
                break; // a walk never skips a frame: the rest is void
            }
            match row_at(b.frame.0)? {
                Some(row) if is_suppressed(b.frame.0) => break,
                // Replaceable derived row: replace it.
                Some(row)
                    if row.anchor.is_none() && !row.origin.is_manual() && row.mask_id.is_none() =>
                {
                    writes.push(PatchWrite {
                        frame: b.frame,
                        new_obs_id: None,
                        old_row: Some(row),
                        rect: b.rect,
                        confidence: b.confidence,
                    });
                }
                // Protected boundary: everything beyond is void.
                Some(_) => break,
                // Unseen video (explicit walk extension): create the row.
                None => {
                    writes.push(PatchWrite {
                        frame: b.frame,
                        new_obs_id: Some(store::bump_counter(conn, store::META_NEXT_OBS)?),
                        old_row: None,
                        rect: b.rect,
                        confidence: b.confidence,
                    });
                }
            }
            expected = if *forward {
                expected.saturating_add(1)
            } else {
                expected.saturating_sub(1)
            };
        }
    }
    if writes.is_empty() {
        return Err(invalid(
            "tracking patch has no eligible frames (seed abuts a protected keyframe)",
        ));
    }
    let from = writes.iter().map(|w| w.frame.0).min().expect("non-empty");
    let to = writes.iter().map(|w| w.frame.0).max().expect("non-empty");
    Ok(StoredCommand::TrackingPatch {
        track: track.0,
        seed,
        extent: Some(FrameSpan::new(FrameIndex(from), FrameIndex(to))),
        writes,
    })
}

/// Linear interpolation between two manual anchors on the same track,
/// materialized into an exact write set (deterministic replay + exact
/// inverse). User anchors between the endpoints are protected; generated
/// rows are replaced with `Interpolated` geometry.
fn materialize_interpolate(
    conn: &Connection,
    track: TrackId,
    from: FrameKey,
    to: FrameKey,
) -> ProjectResult<StoredCommand> {
    require_track(conn, track)?;
    let start = store::observation_row_at(conn, track, from)?
        .ok_or_else(|| invalid(format!("no anchor for {track:?} at {from:?}")))?;
    let end = store::observation_row_at(conn, track, to)?
        .ok_or_else(|| invalid(format!("no anchor for {track:?} at {to:?}")))?;
    if from.source != to.source || to.index.0 <= from.index.0 {
        return Err(invalid(
            "interpolation endpoints must share a source with `from` before `to`",
        ));
    }
    if !start.origin.is_manual() || !end.origin.is_manual() {
        return Err(invalid(
            "interpolation anchors must be manual boxes on the selected track",
        ));
    }
    let (a, b) = (start.rect, end.rect);
    let span_len = to.index.0 - from.index.0;
    let mut writes = Vec::new();
    for step in 1..span_len {
        let index = FrameIndex(from.index.0 + step);
        let t = step as f32 / span_len as f32;
        let rect = NormalizedRect::new(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.w + (b.w - a.w) * t,
            a.h + (b.h - a.h) * t,
        )
        .map_err(|e| invalid(format!("interpolated rect invalid: {e}")))?;
        let frame = FrameKey::new(from.source, index);
        match store::observation_row_at(conn, track, frame)? {
            // User anchors between the endpoints are protected as-is.
            Some(row) if row.origin.is_manual() => continue,
            Some(row) => writes.push(InterpWrite {
                frame: index.0,
                new_obs_id: None,
                old_geometry: Some((row.rect, row.origin)),
                new_rect: rect,
                old_stale: row.stale,
            }),
            None => {
                let obs = store::bump_counter(conn, store::META_NEXT_OBS)? as i64;
                writes.push(InterpWrite {
                    frame: index.0,
                    new_obs_id: Some(obs),
                    old_geometry: None,
                    new_rect: rect,
                    old_stale: false,
                })
            }
        }
    }
    Ok(StoredCommand::InterpolateGeometry {
        track: track.0,
        from,
        writes,
    })
}

/// Bounded interpolation for ONE review gap: the anchors shape the geometry
/// (same math as [`materialize_interpolate`]) but only ELIGIBLE frames
/// INSIDE `span` are written. Eligibility follows the ONE shared retrack
/// rule (blurcue_domain::retrack): a manual row, a protected anchor, an
/// accepted mask or a suppression span is preserved, never overwritten.
/// Frames outside `span` are never touched — the write set is the gap
/// itself, which is exactly what the inspector offered.
fn materialize_interpolate_bounded(
    conn: &Connection,
    track: TrackId,
    from: FrameKey,
    to: FrameKey,
    span: blurcue_domain::FrameSpan,
) -> ProjectResult<StoredCommand> {
    require_track(conn, track)?;
    let start = store::observation_row_at(conn, track, from)?
        .ok_or_else(|| invalid(format!("no anchor for {track:?} at {from:?}")))?;
    let end = store::observation_row_at(conn, track, to)?
        .ok_or_else(|| invalid(format!("no anchor for {track:?} at {to:?}")))?;
    if from.source != to.source || to.index.0 <= from.index.0 {
        return Err(invalid(
            "interpolation endpoints must share a source with `from` before `to`",
        ));
    }
    if !start.origin.is_manual() || !end.origin.is_manual() {
        return Err(invalid(
            "interpolation anchors must be manual boxes on the selected track",
        ));
    }
    let source = from.source;
    // Timeline rows in the span (the span walks the ACTUAL presentation
    // timeline; frames without a stored row cannot be interpolated — they
    // are not part of the presented sequence).
    let indices = store::frame_indices_in_span(conn, source, span.from, span.to)?;
    // Suppressions on this track (visibility spans): rows inside them are
    // preserved per the shared eligibility rule.
    let suppressions_here: Vec<(u32, u32)> = store::suppressions(conn)?
        .into_iter()
        .filter(|s| s.track == track)
        .map(|s| (s.from.0, s.to.0))
        .collect();
    let is_suppressed = |f: u32| {
        suppressions_here
            .iter()
            .any(|(from, to)| f >= *from && f <= *to)
    };
    let (a, b) = (start.rect, end.rect);
    let span_len = to.index.0 - from.index.0;
    let mut writes = Vec::new();
    for index in indices {
        // The write set is bounded by BOTH the anchors and the span: the
        // anchors shape the geometry, the span bounds the writes.
        if index.0 <= from.index.0 || index.0 >= to.index.0 {
            continue;
        }
        let step = index.0 - from.index.0;
        let t = step as f32 / span_len as f32;
        let rect = NormalizedRect::new(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.w + (b.w - a.w) * t,
            a.h + (b.h - a.h) * t,
        )
        .map_err(|e| invalid(format!("interpolated rect invalid: {e}")))?;
        let frame = FrameKey::new(source, index);
        match store::observation_row_at(conn, track, frame)? {
            // The ONE eligibility rule: manual rows, protected anchors,
            // accepted masks and suppressed spans are preserved as-is.
            Some(row) => {
                let eligible = !row.origin.is_manual()
                    && row.anchor.is_none()
                    && row.mask_id.is_none()
                    && !is_suppressed(index.0);
                if !eligible {
                    continue;
                }
                writes.push(InterpWrite {
                    frame: index.0,
                    new_obs_id: None,
                    old_geometry: Some((row.rect, row.origin)),
                    new_rect: rect,
                    old_stale: row.stale,
                });
            }
            None => {
                let obs = store::bump_counter(conn, store::META_NEXT_OBS)? as i64;
                writes.push(InterpWrite {
                    frame: index.0,
                    new_obs_id: Some(obs),
                    old_geometry: None,
                    new_rect: rect,
                    old_stale: false,
                });
            }
        }
    }
    // The stored form is the SAME as the general interpolation: it carries
    // the exact write set, so apply/undo/redo are shared unchanged.
    Ok(StoredCommand::InterpolateGeometry {
        track: track.0,
        from,
        writes,
    })
}

fn materialize_propagate(
    conn: &Connection,
    track: TrackId,
    anchor: FrameKey,
    span: FrameSpan,
) -> ProjectResult<StoredCommand> {
    let track_row = require_track(conn, track)?;
    let anchor_obs = store::observation_row_at(conn, track, anchor)?
        .ok_or_else(|| invalid(format!("no anchor observation for {track:?} at {anchor:?}")))?;
    if span.to < span.from {
        return Err(invalid("propagation span ends before it starts"));
    }
    let source = anchor_obs.frame.source;
    let mut forward_side = Vec::new();
    let mut backward_side = Vec::new();
    for index in store::frame_indices_in_span(conn, source, span.from, span.to)? {
        if index == anchor.index {
            continue;
        }
        if index > anchor.index {
            forward_side.push(index);
        } else {
            backward_side.push(index);
        }
    }
    backward_side.reverse(); // nearest-first

    let end_cap = match track_row.status {
        TrackStatus::Ended { last_frame, .. } => Some(last_frame),
        TrackStatus::Active => None,
    };

    let mut writes = Vec::new();
    for side in [forward_side, backward_side] {
        for index in side {
            if end_cap.is_some_and(|end| index > end) {
                continue; // track ends cap propagation
            }
            let frame = FrameKey::new(source, index);
            match store::observation_row_at(conn, track, frame)? {
                // A user anchor caps the walk in this direction; it is never
                // overwritten.
                Some(row) if row.origin.is_manual() => break,
                Some(row) => writes.push(PropWrite {
                    frame: index,
                    new_obs_id: None,
                    old_geometry: Some((row.rect, row.origin)),
                    new_origin: ObservationOrigin::Interpolated,
                    old_stale: row.stale,
                }),
                None => {
                    let obs = store::bump_counter(conn, store::META_NEXT_OBS)?;
                    writes.push(PropWrite {
                        frame: index,
                        new_obs_id: Some(obs),
                        old_geometry: None,
                        new_origin: ObservationOrigin::Interpolated,
                        old_stale: false,
                    });
                }
            }
        }
    }
    Ok(StoredCommand::PropagateGeometry {
        track: track.0,
        anchor,
        rect: anchor_obs.rect,
        writes,
    })
}

// ---- inverse computation ----------------------------------------------------

/// Computes the exact inverse of a freshly materialized command against the
/// current (pre-forward) state. Runs inside the edit transaction before the
/// forward application. Internal restoration variants never need this: their
/// inverse is the stored forward command.
pub(crate) fn compute_inverse(
    conn: &Connection,
    cmd: &StoredCommand,
) -> ProjectResult<StoredCommand> {
    Ok(match cmd {
        StoredCommand::CreateManualTrack { track, .. } => {
            StoredCommand::DeleteTrack { track: *track }
        }
        StoredCommand::AddObservation { track, frame, .. } => StoredCommand::ClearObservations {
            targets: vec![(*track, *frame)],
        },
        StoredCommand::AcceptMask { mask } => {
            let obs = store::observation_row_by_id(conn, mask.obs_id)?.ok_or_else(|| {
                corrupt(format!(
                    "observation {} vanished before inverse",
                    mask.obs_id
                ))
            })?;
            match obs.mask_id {
                Some(old) => {
                    let row = mask_store::mask_row(conn, old)?
                        .ok_or_else(|| corrupt(format!("mask {old:?} missing before inverse")))?;
                    StoredCommand::RestoreMaskRow { row }
                }
                None => StoredCommand::ClearMask {
                    observation: mask.obs_id,
                },
            }
        }
        StoredCommand::SuppressSpan { suppression, .. } => {
            // Rows were never deleted; dropping the suppression row restores
            // visibility (and therefore the original geometry) exactly.
            StoredCommand::User(EditCommand::RemoveSuppression {
                suppression: *suppression,
            })
        }
        StoredCommand::SplitTrack { first, second, at } => {
            let first_row = require_track(conn, TrackId(*first))?;
            let moved_suppressions = suppression_ids_from(conn, TrackId(*first), Some(*at))?;
            StoredCommand::MergeTrack {
                first: *first,
                second: *second,
                moved_suppressions,
                first_status: first_row.status,
            }
        }
        StoredCommand::PropagateGeometry {
            track,
            anchor,
            writes,
            ..
        } => {
            let source = anchor.source;
            let mut parts = Vec::new();
            for w in writes {
                let frame = FrameKey::new(source, w.frame);
                match &w.old_geometry {
                    Some((rect, origin)) => parts.push(StoredCommand::SetObservationGeometry {
                        track: *track,
                        frame,
                        rect: *rect,
                        origin: *origin,
                        stale: w.old_stale,
                    }),
                    None => parts.push(StoredCommand::ClearObservations {
                        targets: vec![(*track, frame)],
                    }),
                }
            }
            StoredCommand::Batch { parts }
        }
        StoredCommand::InterpolateGeometry {
            track,
            from,
            writes,
        } => {
            let source = from.source;
            let mut parts = Vec::new();
            for w in writes {
                let frame = FrameKey::new(source, FrameIndex(w.frame));
                match &w.old_geometry {
                    Some((rect, origin)) => parts.push(StoredCommand::SetObservationGeometry {
                        track: *track,
                        frame,
                        rect: *rect,
                        origin: *origin,
                        stale: w.old_stale,
                    }),
                    None => parts.push(StoredCommand::ClearObservations {
                        targets: vec![(*track, frame)],
                    }),
                }
            }
            StoredCommand::Batch { parts }
        }
        StoredCommand::User(EditCommand::SetObservationRect { track, frame, .. }) => {
            // Restore the exact pre-edit row: geometry, origin, score, anchor
            // stamp and the accepted mask the edit invalidated — plus the
            // dependent rows the edit flags stale, so undo also clears the
            // marks atomically (the restored geometry makes them fresh
            // again).
            let obs = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            let dependents = stale_dependents(conn, *track, *frame)?;
            let mut observations = vec![obs];
            let obs_ids: Vec<i64> = observations.iter().map(|o| o.obs_id).collect();
            let masks = mask_rows_for_obs(conn, &obs_ids)?;
            observations.extend(dependents);
            StoredCommand::RestoreObservations {
                observations,
                masks,
            }
        }
        StoredCommand::User(EditCommand::ConfirmTrackSeed { track, frame }) => {
            let obs = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            StoredCommand::RestoreObservations {
                observations: vec![obs],
                masks: Vec::new(),
            }
        }
        StoredCommand::TrackingPatch {
            track,
            seed,
            writes,
            ..
        } => {
            let mut restored = Vec::new();
            let mut created = Vec::new();
            for w in writes {
                match &w.old_row {
                    Some(row) => restored.push(row.clone()),
                    None => created.push((*track, FrameKey::new(seed.source, w.frame))),
                }
            }
            let mut parts = Vec::new();
            if !restored.is_empty() {
                parts.push(StoredCommand::RestoreObservations {
                    observations: restored,
                    masks: Vec::new(),
                });
            }
            if !created.is_empty() {
                parts.push(StoredCommand::ClearObservations { targets: created });
            }
            // The extent stamped on the seed row by the patch.
            let seed_row = store::observation_row_at(conn, TrackId(*track), *seed)?
                .ok_or_else(|| corrupt(format!("patch seed missing at {seed:?}")))?;
            parts.push(StoredCommand::SetObservationExtent {
                track: *track,
                frame: *seed,
                extent: seed_row.extent,
            });
            StoredCommand::Batch { parts }
        }
        StoredCommand::User(EditCommand::DeleteObservation { track, frame }) => {
            let obs = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            let masks = mask_rows_for_obs(conn, &[obs.obs_id])?;
            StoredCommand::RestoreObservations {
                observations: vec![obs],
                masks,
            }
        }
        StoredCommand::User(EditCommand::RevertMaskToBox { track, frame }) => {
            let obs = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            let mask = obs
                .mask_id
                .ok_or_else(|| invalid(format!("no accepted mask for {track:?} at {frame:?}")))?;
            let row = mask_store::mask_row(conn, mask)?
                .ok_or_else(|| corrupt(format!("mask {mask:?} missing")))?;
            StoredCommand::RestoreMaskRow { row }
        }
        StoredCommand::User(EditCommand::DeleteTrack { track }) => capture_track(conn, *track)?
            .ok_or_else(|| invalid(format!("unknown track {track:?}")))?,
        StoredCommand::User(EditCommand::MergeTracks { target, source }) => {
            if target == source {
                return Err(invalid("cannot merge a track into itself"));
            }
            let target_row = require_track(conn, *target)?;
            let restored_source = capture_track(conn, *source)?
                .ok_or_else(|| invalid(format!("unknown track {source:?}")))?;
            let source_obs = track_obs_rows(conn, *source)?;
            let mut moved_frames = Vec::new();
            for row in &source_obs {
                if store::observation_row_at(conn, *target, row.frame)?.is_none() {
                    moved_frames.push((target.0, row.frame));
                }
            }
            let mut parts = Vec::new();
            if !moved_frames.is_empty() {
                parts.push(StoredCommand::ClearObservations {
                    targets: moved_frames,
                });
            }
            parts.push(restored_source);
            parts.push(StoredCommand::SetTrackStatus {
                track: target.0,
                status: target_row.status,
            });
            StoredCommand::Batch { parts }
        }
        StoredCommand::User(EditCommand::TrimTrack { track, from, to }) => {
            let all = track_obs_rows(conn, *track)?;
            let removed: Vec<ObsRow> = all
                .into_iter()
                .filter(|o| {
                    from.is_some_and(|f| o.frame.index < f) || to.is_some_and(|t| o.frame.index > t)
                })
                .collect();
            let masks =
                mask_rows_for_obs(conn, &removed.iter().map(|o| o.obs_id).collect::<Vec<_>>())?;
            let status = require_track(conn, *track)?.status;
            StoredCommand::Batch {
                parts: vec![
                    StoredCommand::RestoreObservations {
                        observations: removed,
                        masks,
                    },
                    StoredCommand::SetTrackStatus {
                        track: track.0,
                        status,
                    },
                ],
            }
        }
        StoredCommand::User(EditCommand::RemoveSuppression { suppression }) => {
            let row = store::suppression_row(conn, *suppression)?
                .ok_or_else(|| invalid(format!("unknown suppression {suppression}")))?;
            StoredCommand::RestoreSuppression { row }
        }
        StoredCommand::User(EditCommand::SetTrackLabel { track, .. }) => {
            let row = require_track(conn, *track)?;
            StoredCommand::SetTrackLabel {
                track: track.0,
                label: row.label,
            }
        }
        StoredCommand::User(EditCommand::SetTrackClass { track, .. }) => {
            let row = require_track(conn, *track)?;
            StoredCommand::User(EditCommand::SetTrackClass {
                track: *track,
                class: row.class,
            })
        }
        StoredCommand::User(EditCommand::PropagateGeometry { .. }) => {
            return Err(corrupt("propagation must be materialized before inversion"));
        }
        StoredCommand::User(EditCommand::InterpolateGeometry { .. }) => {
            return Err(corrupt(
                "interpolation must be materialized before inversion",
            ));
        }
        StoredCommand::User(
            EditCommand::CreateManualTrack { .. }
            | EditCommand::AddObservation { .. }
            | EditCommand::AcceptMask { .. }
            | EditCommand::SuppressSpan { .. }
            | EditCommand::SplitTrack { .. }
            | EditCommand::ApplyTrackingPatch { .. },
        ) => {
            return Err(corrupt(
                "allocating command must be materialized before inversion",
            ));
        }
        StoredCommand::Batch { parts } => {
            // Disjoint-effect contract: element inverses computed against the
            // shared pre-state compose correctly in reverse order.
            let mut inverses = Vec::with_capacity(parts.len());
            for part in parts.iter().rev() {
                inverses.push(compute_inverse(conn, part)?);
            }
            StoredCommand::Batch { parts: inverses }
        }
        internal => {
            return Err(corrupt(format!(
                "internal command {internal:?} cannot be inverted from state"
            )));
        }
    })
}

fn suppression_ids_from(
    conn: &Connection,
    track: TrackId,
    at: Option<FrameIndex>,
) -> ProjectResult<Vec<u64>> {
    let mut stmt = conn.prepare(
        "SELECT suppression_id FROM suppressions
         WHERE track_id = ?1 AND (?2 IS NULL OR from_frame >= ?2)
         ORDER BY suppression_id",
    )?;
    let ids = stmt
        .query_map(params![track.0 as i64, at.map(|a| a.0 as i64)], |r| {
            Ok(r.get::<_, i64>(0)? as u64)
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ids)
}

fn mask_rows_for_obs(conn: &Connection, obs_ids: &[i64]) -> ProjectResult<Vec<MaskRow>> {
    let mut rows = Vec::new();
    for id in obs_ids {
        if let Some(row) = conn
            .query_row(
                &format!("SELECT {MASK_COLS} FROM masks WHERE obs_id = ?1"),
                params![id],
                mask_store::read_mask_row,
            )
            .optional()?
        {
            rows.push(row);
        }
    }
    Ok(rows)
}

/// Captures everything a `DeleteTrack` removes so the exact track can be
/// restored. Returns `None` when the track does not exist.
fn capture_track(conn: &Connection, track: TrackId) -> ProjectResult<Option<StoredCommand>> {
    let Some(track_row) = store::track_row(conn, track)? else {
        return Ok(None);
    };
    let observations = track_obs_rows(conn, track)?;
    let masks = mask_rows_for_obs(
        conn,
        &observations.iter().map(|o| o.obs_id).collect::<Vec<_>>(),
    )?;
    let suppressions = track_suppression_rows(conn, track)?;
    let session_map = track_session_rows(conn, track)?;
    Ok(Some(StoredCommand::RestoreTrack {
        track: track_row,
        observations,
        masks,
        suppressions,
        session_map,
    }))
}

fn track_obs_rows(conn: &Connection, track: TrackId) -> ProjectResult<Vec<ObsRow>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {} FROM observations WHERE track_id = ?1 ORDER BY frame_index",
        store::OBS_COLS
    ))?;
    let rows = stmt
        .query_map(params![track.0 as i64], store::read_obs_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn track_suppression_rows(conn: &Connection, track: TrackId) -> ProjectResult<Vec<SuppRow>> {
    let mut stmt = conn.prepare(
        "SELECT suppression_id, track_id, from_frame, to_frame, revision
         FROM suppressions WHERE track_id = ?1 ORDER BY suppression_id",
    )?;
    let rows = stmt
        .query_map(params![track.0 as i64], |r| {
            Ok(SuppRow {
                suppression_id: r.get::<_, i64>(0)? as u64,
                track: TrackId(r.get::<_, i64>(1)? as u64),
                from: FrameIndex(r.get::<_, i64>(2)? as u32),
                to: FrameIndex(r.get::<_, i64>(3)? as u32),
                revision: RevisionId(r.get::<_, i64>(4)? as u64),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn track_session_rows(conn: &Connection, track: TrackId) -> ProjectResult<Vec<(i64, i64)>> {
    let mut stmt = conn.prepare(
        "SELECT generation, session_track FROM session_map WHERE track_id = ?1
         ORDER BY generation, session_track",
    )?;
    let rows = stmt
        .query_map(params![track.0 as i64], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

// ---- execution -------------------------------------------------------------

/// Applies a stored command to the document, stamping every row it touches
/// with `rev`. Never called outside an edit transaction.
pub(crate) fn execute(
    conn: &Connection,
    cmd: &StoredCommand,
    rev: RevisionId,
) -> ProjectResult<Effects> {
    let mut effects = Effects::default();
    match cmd {
        StoredCommand::CreateManualTrack {
            track,
            obs,
            frame,
            class,
            rect,
        } => {
            validate_rect(rect)?;
            if !store::class_exists(conn, *class)? {
                return Err(invalid(format!("unknown class {class:?}")));
            }
            store::insert_track(
                conn,
                &TrackRow {
                    track_id: TrackId(*track),
                    class: *class,
                    label: None,
                    origin: TrackOrigin::Manual,
                    status: TrackStatus::Active,
                    revision: rev,
                },
            )?;
            store::insert_observation(
                conn,
                &ObsRow {
                    obs_id: *obs,
                    track: TrackId(*track),
                    frame: *frame,
                    rect: *rect,
                    origin: ObservationOrigin::Manual,
                    score: None,
                    mask_id: None,
                    generation: 0,
                    revision: rev,
                    anchor: Some(ObservationAnchor::Human),
                    anchor_criterion: Some("human:draw".into()),
                    extent: None,
                    stale: false,
                },
            )?;
            effects.created_tracks.push(TrackId(*track));
        }
        StoredCommand::AddObservation {
            track,
            obs,
            frame,
            rect,
            origin,
        } => {
            validate_rect(rect)?;
            require_track(conn, TrackId(*track))?;
            // A manual anchor added by hand is a human keyframe; derived
            // origins propagate with no anchor stamp.
            let (anchor, criterion) = if origin.is_manual() {
                (
                    Some(ObservationAnchor::Human),
                    Some("human:anchor".to_string()),
                )
            } else {
                (None, None)
            };
            store::insert_observation(
                conn,
                &ObsRow {
                    obs_id: *obs,
                    track: TrackId(*track),
                    frame: *frame,
                    rect: *rect,
                    origin: *origin,
                    score: None,
                    mask_id: None,
                    generation: 0,
                    revision: rev,
                    anchor,
                    anchor_criterion: criterion,
                    extent: None,
                    stale: false,
                },
            )?;
        }
        StoredCommand::AcceptMask { mask } => {
            let obs = store::observation_row_by_id(conn, mask.obs_id)?
                .ok_or_else(|| invalid(format!("observation {} missing", mask.obs_id)))?;
            // One mask per observation: unlink then drop a previous mask row.
            if let Some(old) = obs.mask_id {
                store::set_observation_mask(conn, mask.obs_id, None, rev)?;
                mask_store::delete_mask(conn, old)?;
            }
            mask_store::insert_mask(conn, mask)?;
            store::set_observation_mask(conn, mask.obs_id, Some(mask.mask_id), rev)?;
        }
        StoredCommand::SuppressSpan {
            track,
            suppression,
            span,
        } => {
            require_track(conn, TrackId(*track))?;
            store::insert_suppression(
                conn,
                &SuppRow {
                    suppression_id: *suppression,
                    track: TrackId(*track),
                    from: span.from,
                    to: span.to,
                    revision: rev,
                },
            )?;
            // Suppression is a VISIBILITY span: observation rows stay in the
            // database and read queries filter generated rows inside the
            // span. Removing the suppression therefore restores the original
            // geometry exactly — nothing was deleted. Manual anchors inside
            // the span are hidden from rendering too (suppress = no
            // redaction) and reappear when the span is removed.
            effects.created_suppressions.push(*suppression);
        }
        StoredCommand::SplitTrack { first, second, at } => {
            let first_row = require_track(conn, TrackId(*first))?;
            let lower = store::observations_for_track(conn, TrackId(*first))?;
            let last_below = lower
                .iter()
                .filter(|o| o.frame.index < *at)
                .map(|o| o.frame.index)
                .max();
            let has_upper = lower.iter().any(|o| o.frame.index >= *at);
            if last_below.is_none() || !has_upper {
                return Err(invalid(format!(
                    "split at {at:?} must leave observations on both tracks"
                )));
            }
            // The second track inherits the original lifecycle if it reached
            // past the split point; otherwise it is still open.
            let second_status = match first_row.status {
                TrackStatus::Ended { last_frame, reason } if last_frame >= *at => {
                    TrackStatus::Ended { last_frame, reason }
                }
                _ => TrackStatus::Active,
            };
            store::insert_track(
                conn,
                &TrackRow {
                    track_id: TrackId(*second),
                    class: first_row.class,
                    label: None,
                    origin: first_row.origin,
                    status: second_status,
                    revision: rev,
                },
            )?;
            // First part now ends where the split happened.
            store::set_track_status(
                conn,
                TrackId(*first),
                TrackStatus::Ended {
                    last_frame: last_below.expect("checked above"),
                    reason: TrackEndReason::SplitByUser,
                },
                rev,
            )?;
            conn.execute(
                "UPDATE observations SET track_id = ?1, revision = ?2
                 WHERE track_id = ?3 AND frame_index >= ?4",
                params![second, rev.0 as i64, first, at.0 as i64],
            )?;
            conn.execute(
                "UPDATE suppressions SET track_id = ?1, revision = ?2
                 WHERE track_id = ?3 AND from_frame >= ?4",
                params![second, rev.0 as i64, first, at.0 as i64],
            )?;
            effects.created_tracks.push(TrackId(*second));
        }
        StoredCommand::PropagateGeometry {
            track,
            anchor,
            rect,
            writes,
        } => {
            validate_rect(rect)?;
            require_track(conn, TrackId(*track))?;
            let _ = anchor; // anchor observation is left untouched
            for w in writes {
                validate_rect(rect)?;
                let frame = FrameKey::new(anchor.source, w.frame);
                match w.new_obs_id {
                    Some(obs_id) => store::insert_observation(
                        conn,
                        &ObsRow {
                            obs_id,
                            track: TrackId(*track),
                            frame,
                            rect: *rect,
                            origin: w.new_origin,
                            score: None,
                            mask_id: None,
                            generation: 0,
                            revision: rev,
                            anchor: None,
                            anchor_criterion: None,
                            extent: None,
                            stale: false,
                        },
                    )?,
                    None => {
                        let row = store::observation_row_at(conn, TrackId(*track), frame)?
                            .ok_or_else(|| {
                                corrupt(format!("propagation target row missing at {frame:?}"))
                            })?;
                        store::set_observation_geometry(
                            conn,
                            row.obs_id,
                            *rect,
                            w.new_origin,
                            rev,
                        )?;
                        // The row's coverage is fresh again (derived from the
                        // anchor as of now).
                        store::set_observation_stale(conn, row.obs_id, false, rev)?;
                    }
                }
            }
        }
        StoredCommand::InterpolateGeometry {
            track,
            from,
            writes,
        } => {
            require_track(conn, TrackId(*track))?;
            let _ = from; // endpoint anchors are left untouched
            for w in writes {
                validate_rect(&w.new_rect)?;
                let frame = FrameKey::new(from.source, FrameIndex(w.frame));
                match w.new_obs_id {
                    Some(obs_id) => store::insert_observation(
                        conn,
                        &ObsRow {
                            obs_id,
                            track: TrackId(*track),
                            frame,
                            rect: w.new_rect,
                            origin: ObservationOrigin::Interpolated,
                            score: None,
                            mask_id: None,
                            generation: 0,
                            revision: rev,
                            anchor: None,
                            anchor_criterion: None,
                            extent: None,
                            stale: false,
                        },
                    )?,
                    None => {
                        let row = store::observation_row_at(conn, TrackId(*track), frame)?
                            .ok_or_else(|| {
                                corrupt(format!("interpolation target row missing at {frame:?}"))
                            })?;
                        store::set_observation_geometry(
                            conn,
                            row.obs_id,
                            w.new_rect,
                            ObservationOrigin::Interpolated,
                            rev,
                        )?;
                        // The row's coverage is fresh again (interpolated
                        // from the endpoints as of now).
                        store::set_observation_stale(conn, row.obs_id, false, rev)?;
                    }
                }
            }
        }
        StoredCommand::TrackingPatch {
            track,
            seed,
            extent,
            writes,
        } => {
            require_track(conn, TrackId(*track))?;
            for w in writes {
                validate_rect(&w.rect)?;
                let frame = FrameKey::new(seed.source, w.frame);
                match w.new_obs_id {
                    Some(obs_id) => store::insert_observation(
                        conn,
                        &ObsRow {
                            obs_id,
                            track: TrackId(*track),
                            frame,
                            rect: w.rect,
                            origin: ObservationOrigin::Propagation,
                            score: Some(w.confidence),
                            mask_id: None,
                            // Editor-driven recompute: not an analysis
                            // generation, not an anchor.
                            generation: 0,
                            revision: rev,
                            anchor: None,
                            anchor_criterion: None,
                            extent: None,
                            stale: false,
                        },
                    )?,
                    None => {
                        let row = store::observation_row_at(conn, TrackId(*track), frame)?
                            .ok_or_else(|| {
                                corrupt(format!("tracking patch target missing at {frame:?}"))
                            })?;
                        // Replace the derived row in place (obs id kept, so
                        // nothing else can reference it — masked rows are
                        // excluded at materialization). The replacement is a
                        // fresh recompute: the stale-coverage flag clears.
                        let mut updated = row.clone();
                        updated.rect = w.rect;
                        updated.origin = ObservationOrigin::Propagation;
                        updated.score = Some(w.confidence);
                        updated.generation = 0;
                        updated.anchor = None;
                        updated.anchor_criterion = None;
                        updated.extent = None;
                        updated.stale = false;
                        store::update_observation_content(conn, &updated)?;
                    }
                }
            }
            if let Some(span) = extent {
                let seed_row = store::observation_row_at(conn, TrackId(*track), *seed)?
                    .ok_or_else(|| corrupt(format!("patch seed missing at {seed:?}")))?;
                store::set_observation_extent(conn, seed_row.obs_id, Some(*span), rev)?;
            }
        }
        StoredCommand::SetObservationExtent {
            track,
            frame,
            extent,
        } => {
            let row =
                store::observation_row_at(conn, TrackId(*track), *frame)?.ok_or_else(|| {
                    corrupt(format!("extent target missing for {track:?} at {frame:?}"))
                })?;
            store::set_observation_extent(conn, row.obs_id, *extent, rev)?;
        }
        StoredCommand::User(cmd) => {
            let sub = execute_user(conn, cmd, rev)?;
            effects.created_tracks.extend(sub.created_tracks);
            effects
                .created_suppressions
                .extend(sub.created_suppressions);
        }
        StoredCommand::SetObservationGeometry {
            track,
            frame,
            rect,
            origin,
            stale,
        } => {
            validate_rect(rect)?;
            let row =
                store::observation_row_at(conn, TrackId(*track), *frame)?.ok_or_else(|| {
                    corrupt(format!("observation for {track:?} at {frame:?} missing"))
                })?;
            store::set_observation_geometry(conn, row.obs_id, *rect, *origin, rev)?;
            store::set_observation_stale(conn, row.obs_id, *stale, rev)?;
        }
        StoredCommand::RestoreObservations {
            observations,
            masks,
        } => {
            restore_observation_rows(conn, observations, masks, rev)?;
        }
        StoredCommand::ClearObservations { targets } => {
            for (track, frame) in targets {
                store::delete_observation_at(conn, TrackId(*track), *frame)?;
            }
        }
        StoredCommand::RestoreTrack {
            track,
            observations,
            masks,
            suppressions,
            session_map,
        } => {
            store::insert_track(conn, track)?;
            effects.created_tracks.push(track.track_id);
            restore_observation_rows(conn, observations, masks, rev)?;
            for supp in suppressions {
                let mut row = supp.clone();
                row.revision = rev;
                conn.execute(
                    "DELETE FROM suppressions WHERE suppression_id = ?1",
                    params![row.suppression_id as i64],
                )?;
                store::insert_suppression(conn, &row)?;
            }
            for (generation, session_track) in session_map {
                conn.execute(
                    "INSERT OR REPLACE INTO session_map (generation, session_track, track_id)
                     VALUES (?1, ?2, ?3)",
                    params![generation, session_track, track.track_id.0 as i64],
                )?;
            }
        }
        StoredCommand::DeleteTrack { track } => {
            let n = store::delete_track_rows(conn, TrackId(*track))?;
            if n == 0 {
                return Err(invalid(format!("unknown track {track}")));
            }
        }
        StoredCommand::MergeTrack {
            first,
            second,
            moved_suppressions,
            first_status,
        } => {
            require_track(conn, TrackId(*first))?;
            // Move the second track's observations back. If the first track
            // meanwhile gained a row at the same frame (only possible outside
            // a well-formed undo sequence), the newer first-track row wins.
            let seconds = track_obs_rows(conn, TrackId(*second))?;
            for row in seconds {
                if store::observation_row_at(conn, TrackId(*first), row.frame)?.is_some() {
                    store::delete_observation_by_id(conn, row.obs_id)?;
                } else {
                    conn.execute(
                        "UPDATE observations SET track_id = ?1, revision = ?2 WHERE obs_id = ?3",
                        params![first, rev.0 as i64, row.obs_id],
                    )?;
                }
            }
            for id in moved_suppressions {
                conn.execute(
                    "UPDATE suppressions SET track_id = ?1, revision = ?2 WHERE suppression_id = ?3",
                    params![first, rev.0 as i64, *id as i64],
                )?;
            }
            store::set_track_status(conn, TrackId(*first), *first_status, rev)?;
            store::delete_track_rows(conn, TrackId(*second))?;
        }
        StoredCommand::SetTrackStatus { track, status } => {
            store::set_track_status(conn, TrackId(*track), *status, rev)?;
        }
        StoredCommand::SetTrackLabel { track, label } => {
            store::set_track_label(conn, TrackId(*track), label.as_deref(), rev)?;
        }
        StoredCommand::RestoreSuppression { row } => {
            let mut restored = row.clone();
            restored.revision = rev;
            store::insert_suppression(conn, &restored)?;
        }
        StoredCommand::ClearMask { observation } => {
            if let Some(obs) = store::observation_row_by_id(conn, *observation)? {
                if let Some(mask) = obs.mask_id {
                    store::set_observation_mask(conn, obs.obs_id, None, rev)?;
                    mask_store::delete_mask(conn, mask)?;
                }
            }
        }
        StoredCommand::RestoreMaskRow { row } => {
            let obs = store::observation_row_by_id(conn, row.obs_id)?.ok_or_else(|| {
                corrupt(format!(
                    "observation {} missing for mask restore",
                    row.obs_id
                ))
            })?;
            // One mask per observation: unlink, replace whatever is linked now.
            if let Some(old) = obs.mask_id {
                store::set_observation_mask(conn, obs.obs_id, None, rev)?;
                mask_store::delete_mask(conn, old)?;
            }
            let mut restored = row.clone();
            restored.revision = rev;
            mask_store::insert_mask(conn, &restored)?;
            store::set_observation_mask(conn, row.obs_id, Some(restored.mask_id), rev)?;
        }
        StoredCommand::Batch { parts } => {
            for part in parts {
                let sub = execute(conn, part, rev)?;
                effects.created_tracks.extend(sub.created_tracks);
                effects
                    .created_suppressions
                    .extend(sub.created_suppressions);
            }
        }
    }
    Ok(effects)
}

/// The derived rows whose committed coverage is invalidated by a seed edit
/// at `seed`: the contiguous runs of replaceable rows adjacent to the seed
/// on both sides, per the ONE shared eligibility rule
/// ([`blurcue_domain::retrack`]). Suppressed rows are invisible here (a
/// hidden row is a gap), so a suppression ends a run exactly like the walk
/// and the patch materialization do.
fn stale_dependents(
    conn: &Connection,
    track: TrackId,
    seed: FrameKey,
) -> ProjectResult<Vec<ObsRow>> {
    let rows = store::visible_obs_rows_for_track(conn, track)?;
    let Some(seed_row) = rows.iter().find(|r| r.frame == seed) else {
        // The seed is invisible (suppressed) or already gone: no visible
        // dependent run starts here.
        return Ok(Vec::new());
    };
    let candidates: Vec<blurcue_domain::RetrackRow> = rows
        .iter()
        .map(|r| blurcue_domain::RetrackRow {
            frame: r.frame.index.0,
            protected: r.anchor.is_some(),
            manual: r.origin.is_manual(),
            masked: r.mask_id.is_some(),
            suppressed: false, // hidden rows are absent (a gap), not flagged
        })
        .collect();
    let (forward, backward) =
        blurcue_domain::retrack::eligible_retrack_frames(&candidates, seed_row.frame.index.0);
    let by_frame: std::collections::HashMap<u32, &ObsRow> =
        rows.iter().map(|r| (r.frame.index.0, r)).collect();
    let mut deps = Vec::new();
    for frames in [forward, backward] {
        for f in frames {
            deps.push(by_frame[&f].clone());
        }
    }
    Ok(deps)
}

fn execute_user(conn: &Connection, cmd: &EditCommand, rev: RevisionId) -> ProjectResult<Effects> {
    let effects = Effects::default();
    match cmd {
        EditCommand::SetObservationRect { track, frame, rect } => {
            validate_rect(rect)?;
            let row = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            // Editing generated OR interpolated geometry turns it into a
            // user adjustment; manual rows stay manual.
            let origin = if row.origin.is_manual() {
                row.origin
            } else {
                ObservationOrigin::ManualAdjust
            };
            store::set_observation_geometry(conn, row.obs_id, *rect, origin, rev)?;
            // A human keyframe at a new location invalidates the accepted
            // mask in the SAME edit: masks live in the pixel coordinates of
            // the geometry they refined, so keeping the link would redact
            // the old location and expose the corrected object. Undo
            // restores geometry and mask exactly (see compute_inverse).
            if let Some(mask) = row.mask_id {
                store::set_observation_mask(conn, row.obs_id, None, rev)?;
                mask_store::delete_mask(conn, mask)?;
            }
            // Persist the human keyframe stamp.
            store::set_observation_anchor(
                conn,
                row.obs_id,
                Some(ObservationAnchor::Human),
                Some("human:adjust"),
                rev,
            )?;
            // The human just confirmed THIS frame's geometry in this edit:
            // its own coverage is fresh as of now. Clear the stale bit in the
            // same transaction (a stale human-confirmed row would block a
            // reviewed export forever — nothing else clears it). Undo
            // restores the exact pre-edit row (including the flag) via
            // compute_inverse; redo re-clears it.
            store::set_observation_stale(conn, row.obs_id, false, rev)?;
            // The dependent derived rows now hold coverage computed from the
            // OLD seed geometry. Flag them stale in the SAME atomic edit so
            // a cancelled, failed or never-started retrack can never leave
            // them silently in a reviewed export. Undo restores their exact
            // pre-edit rows (including this flag) via compute_inverse.
            for dep in stale_dependents(conn, *track, *frame)? {
                store::set_observation_stale(conn, dep.obs_id, true, rev)?;
            }
        }
        EditCommand::ConfirmTrackSeed { track, frame } => {
            let row = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            if row.origin.is_manual() {
                return Err(invalid(format!(
                    "the box for {track:?} at {frame:?} is already a human keyframe"
                )));
            }
            // Geometry is unchanged; the row becomes a human-confirmed seed
            // (protected boundary for tracker recompute).
            store::set_observation_geometry(
                conn,
                row.obs_id,
                row.rect,
                ObservationOrigin::ManualAdjust,
                rev,
            )?;
            store::set_observation_anchor(
                conn,
                row.obs_id,
                Some(ObservationAnchor::Human),
                Some("human:confirm"),
                rev,
            )?;
            // Confirming the frame clears ITS OWN stale coverage in the same
            // transaction: the human has just vouched for this frame, so a
            // flag left over from an earlier seed edit must not keep a
            // reviewed export blocked (undo restores the pre-edit row with
            // its flag via compute_inverse; redo re-clears).
            store::set_observation_stale(conn, row.obs_id, false, rev)?;
        }
        EditCommand::DeleteObservation { track, frame } => {
            let deleted = store::delete_observation_at(conn, *track, *frame)?;
            if deleted.is_none() {
                return Err(invalid(format!(
                    "no observation for {track:?} at {frame:?}"
                )));
            }
        }
        EditCommand::RevertMaskToBox { track, frame } => {
            let row = store::observation_row_at(conn, *track, *frame)?
                .ok_or_else(|| invalid(format!("no observation for {track:?} at {frame:?}")))?;
            let mask = row
                .mask_id
                .ok_or_else(|| invalid(format!("no accepted mask for {track:?} at {frame:?}")))?;
            store::set_observation_mask(conn, row.obs_id, None, rev)?;
            mask_store::delete_mask(conn, mask)?;
        }
        EditCommand::DeleteTrack { track } => {
            let n = store::delete_track_rows(conn, *track)?;
            if n == 0 {
                return Err(invalid(format!("unknown track {track:?}")));
            }
        }
        EditCommand::MergeTracks { target, source } => {
            if target == source {
                return Err(invalid("cannot merge a track into itself"));
            }
            let target_row = require_track(conn, *target)?;
            let source_row = require_track(conn, *source)?;
            let source_obs = track_obs_rows(conn, *source)?;
            let mut max_moved = None;
            for row in source_obs {
                if store::observation_row_at(conn, *target, row.frame)?.is_some() {
                    store::delete_observation_by_id(conn, row.obs_id)?;
                } else {
                    max_moved = Some(
                        max_moved.map_or(row.frame.index, |m: FrameIndex| m.max(row.frame.index)),
                    );
                    conn.execute(
                        "UPDATE observations SET track_id = ?1, revision = ?2 WHERE obs_id = ?3",
                        params![target.0 as i64, rev.0 as i64, row.obs_id],
                    )?;
                }
            }
            conn.execute(
                "UPDATE suppressions SET track_id = ?1, revision = ?2 WHERE track_id = ?3",
                params![target.0 as i64, rev.0 as i64, source.0 as i64],
            )?;
            // If the merged track extends past `target`'s ended frame, adopt
            // `source`'s status (Active or later end frame).
            if let TrackStatus::Ended { last_frame, .. } = target_row.status {
                if max_moved.is_some_and(|m| m > last_frame) {
                    store::set_track_status(conn, *target, source_row.status, rev)?;
                }
            }
            store::delete_track_rows(conn, *source)?;
        }
        EditCommand::TrimTrack { track, from, to } => {
            require_track(conn, *track)?;
            let all = store::observations_for_track(conn, *track)?;
            for row in all {
                let before = from.is_some_and(|f| row.frame.index < f);
                let after = to.is_some_and(|t| row.frame.index > t);
                if before || after {
                    store::delete_observation_at(conn, row.track, row.frame)?;
                }
            }
            // Clamp a recorded end that the trim removed.
            let track_row = require_track(conn, *track)?;
            if let TrackStatus::Ended { last_frame, reason } = track_row.status {
                if let Some(to) = to {
                    if *to < last_frame {
                        store::set_track_status(
                            conn,
                            *track,
                            TrackStatus::Ended {
                                last_frame: *to,
                                reason,
                            },
                            rev,
                        )?;
                    }
                }
            }
        }
        EditCommand::RemoveSuppression { suppression } => {
            let deleted = store::delete_suppression(conn, *suppression)?;
            if deleted.is_none() {
                return Err(invalid(format!("unknown suppression {suppression}")));
            }
        }
        EditCommand::SetTrackLabel { track, label } => {
            require_track(conn, *track)?;
            store::set_track_label(conn, *track, Some(label), rev)?;
        }
        EditCommand::SetTrackClass { track, class } => {
            require_track(conn, *track)?;
            if !store::class_exists(conn, *class)? {
                return Err(invalid(format!("unknown class {class:?}")));
            }
            store::set_track_class(conn, *track, *class, rev)?;
        }
        EditCommand::PropagateGeometry { .. } => {
            return Err(corrupt("propagation must be materialized before execution"));
        }
        EditCommand::InterpolateGeometry { .. } => {
            return Err(corrupt(
                "interpolation must be materialized before execution",
            ));
        }
        EditCommand::InterpolateGeometryInSpan { .. } => {
            return Err(corrupt(
                "bounded interpolation must be materialized before execution",
            ));
        }
        EditCommand::ApplyTrackingPatch { .. } => {
            return Err(corrupt(
                "tracking patches must be materialized before execution",
            ));
        }
        EditCommand::CreateManualTrack { .. }
        | EditCommand::AddObservation { .. }
        | EditCommand::AcceptMask { .. }
        | EditCommand::SuppressSpan { .. }
        | EditCommand::SplitTrack { .. } => {
            return Err(corrupt(
                "allocating command must be materialized before execution",
            ));
        }
    }
    Ok(effects)
}

/// Restores exact observation rows (dropping whatever currently occupies the
/// same track/frame slot), then their mask blobs, then the obs->mask links.
fn restore_observation_rows(
    conn: &Connection,
    observations: &[ObsRow],
    masks: &[MaskRow],
    rev: RevisionId,
) -> ProjectResult<()> {
    for row in observations {
        validate_rect(&row.rect)?;
        store::delete_observation_at(conn, row.track, row.frame)?;
        let mut clean = row.clone();
        clean.mask_id = None;
        clean.revision = rev;
        store::insert_observation(conn, &clean)?;
    }
    for mask in masks {
        let mut restored = mask.clone();
        restored.revision = rev;
        mask_store::insert_mask(conn, &restored)?;
    }
    for row in observations {
        if let Some(mask) = row.mask_id {
            store::set_observation_mask(conn, row.obs_id, Some(mask), rev)?;
        }
    }
    Ok(())
}

// ---- transaction drivers ----------------------------------------------------

#[derive(Clone, Debug)]
struct EditLogRow {
    command_json: String,
    base_revision: i64,
    inverse_json: String,
    prev_live_top: i64,
}

const EDIT_COLS: &str = "seq, command_json, base_revision, resulting_revision, applied_at_ms, inverse_json, prev_live_top";

fn load_edit_row(conn: &Connection, seq: i64) -> ProjectResult<EditLogRow> {
    conn.query_row(
        &format!("SELECT {EDIT_COLS} FROM edits WHERE seq = ?1"),
        params![seq],
        |r| {
            Ok(EditLogRow {
                command_json: r.get(1)?,
                base_revision: r.get(2)?,
                inverse_json: r.get(5)?,
                prev_live_top: r.get(6)?,
            })
        },
    )
    .optional()?
    .ok_or_else(|| corrupt(format!("edit log row {seq} missing")))
}

fn parse_stored(json: &str) -> ProjectResult<StoredCommand> {
    serde_json::from_str(json).map_err(|e| corrupt(format!("bad stored command: {e}")))
}

/// Appends the committed edit row, moves the head and the live-chain top, and
/// (for plain user edits) clears the redo stack.
///
/// `prev_live_top` is the live-chain top *before* this edit; it is stored on
/// the row as its link backwards through the live chain. When
/// `row_becomes_top` (user edit, redo), the freshly appended row itself
/// becomes the chain top; otherwise (undo) the chain top moves back to
/// `prev_live_top`, the popped row's predecessor.
/// The row to append for one committed edit.
struct PendingEdit<'a> {
    forward: &'a StoredCommand,
    inverse: &'a StoredCommand,
    base: RevisionId,
    resulting: RevisionId,
    /// Live-chain top before this edit; stored on the row as its backward
    /// link through the live chain.
    prev_live_top: i64,
    /// When set (user edit, redo), the freshly appended row becomes the new
    /// chain top; otherwise (undo) the chain top moves back to `prev_live_top`.
    row_becomes_top: bool,
}

fn record_and_finish(
    conn: &Connection,
    edit: &PendingEdit<'_>,
    clear_redo: bool,
) -> ProjectResult<i64> {
    let seq = store::bump_counter(conn, store::META_NEXT_SEQ)?;
    let now_ms = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    conn.execute(
        &format!("INSERT INTO edits ({EDIT_COLS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)"),
        params![
            seq,
            serde_json::to_string(edit.forward)
                .map_err(|e| corrupt(format!("serialize forward: {e}")))?,
            edit.base.0 as i64,
            edit.resulting.0 as i64,
            now_ms,
            serde_json::to_string(edit.inverse)
                .map_err(|e| corrupt(format!("serialize inverse: {e}")))?,
            edit.prev_live_top,
        ],
    )?;
    let new_live_top = if edit.row_becomes_top {
        seq
    } else {
        edit.prev_live_top
    };
    store::meta_set(
        conn,
        store::META_HEAD_REVISION,
        &edit.resulting.0.to_string(),
    )?;
    store::meta_set(conn, store::META_LIVE_TOP, &new_live_top.to_string())?;
    if clear_redo {
        conn.execute("DELETE FROM redo_stack", [])?;
    }
    Ok(seq)
}

fn apply_one_user_edit(
    tx: &Connection,
    cmd: EditCommand,
    head: RevisionId,
) -> ProjectResult<EditOutcome> {
    let rev = RevisionId(head.0 + 1);
    let live_top_before = store::live_top(tx)?;
    let materialized = materialize(tx, cmd, rev)?;
    let inverse = compute_inverse(tx, &materialized)?;
    let effects = execute(tx, &materialized, rev)?;
    record_and_finish(
        tx,
        &PendingEdit {
            forward: &materialized,
            inverse: &inverse,
            base: head,
            resulting: rev,
            prev_live_top: live_top_before,
            row_becomes_top: true,
        },
        true,
    )?;
    Ok(EditOutcome {
        revision: rev,
        created_tracks: effects.created_tracks,
        created_suppressions: effects.created_suppressions,
    })
}

pub(crate) fn apply_user_edit(
    conn: &mut Connection,
    cmd: EditCommand,
    expected: RevisionId,
) -> ProjectResult<EditOutcome> {
    let tx = begin(conn)?;
    let head = store::head_revision(&tx)?;
    if head != expected {
        return Err(stale(expected, head));
    }
    let outcome = apply_one_user_edit(&tx, cmd, head)?;
    tx.commit()?;
    Ok(outcome)
}

pub(crate) fn apply_user_edits_batch(
    conn: &mut Connection,
    cmds: Vec<EditCommand>,
    expected: RevisionId,
) -> ProjectResult<EditOutcome> {
    let tx = begin(conn)?;
    let mut head = store::head_revision(&tx)?;
    if head != expected {
        return Err(stale(expected, head));
    }
    let mut created_tracks = Vec::new();
    let mut created_suppressions = Vec::new();
    for cmd in cmds {
        let outcome = apply_one_user_edit(&tx, cmd, head)?;
        head = outcome.revision;
        created_tracks.extend(outcome.created_tracks);
        created_suppressions.extend(outcome.created_suppressions);
    }
    tx.commit()?;
    Ok(EditOutcome {
        revision: head,
        created_tracks,
        created_suppressions,
    })
}

pub(crate) fn undo(conn: &mut Connection, expected: RevisionId) -> ProjectResult<EditOutcome> {
    let tx = begin(conn)?;
    let head = store::head_revision(&tx)?;
    if head != expected {
        return Err(stale(expected, head));
    }
    let top = store::live_top(&tx)?;
    if top <= 0 {
        return Err(invalid("nothing to undo"));
    }
    // The live-chain top's forward command produced the current logical
    // state; its inverse therefore applies exactly. (head is a monotonic
    // counter of committed edits - undo/redo applications bump it too - so no
    // numeric relation to row.resulting_revision holds here.)
    let row = load_edit_row(&tx, top)?;
    let forward = parse_stored(&row.inverse_json)?;
    let inverse = parse_stored(&row.command_json)?;
    let rev = RevisionId(head.0 + 1);
    let effects = execute(&tx, &forward, rev)?;
    record_and_finish(
        &tx,
        &PendingEdit {
            forward: &forward,
            inverse: &inverse,
            base: head,
            resulting: rev,
            prev_live_top: row.prev_live_top,
            row_becomes_top: false,
        },
        false,
    )?;
    tx.execute(
        "INSERT INTO redo_stack (command_json, inverse_json, base_revision) VALUES (?1, ?2, ?3)",
        params![row.command_json, row.inverse_json, row.base_revision],
    )?;
    tx.commit()?;
    Ok(EditOutcome {
        revision: rev,
        created_tracks: effects.created_tracks,
        created_suppressions: effects.created_suppressions,
    })
}

pub(crate) fn redo(conn: &mut Connection, expected: RevisionId) -> ProjectResult<EditOutcome> {
    let tx = begin(conn)?;
    let head = store::head_revision(&tx)?;
    if head != expected {
        return Err(stale(expected, head));
    }
    let entry = tx
        .query_row(
            "SELECT entry_id, command_json, inverse_json, base_revision FROM redo_stack
             ORDER BY entry_id DESC LIMIT 1",
            [],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            },
        )
        .optional()?
        .ok_or_else(|| invalid("nothing to redo"))?;
    let (entry_id, command_json, inverse_json, _original_base) = entry;
    let forward = parse_stored(&command_json)?;
    let inverse = parse_stored(&inverse_json)?;
    let rev = RevisionId(head.0 + 1);
    let live_top_before = store::live_top(&tx)?;
    let effects = execute(&tx, &forward, rev)?;
    record_and_finish(
        &tx,
        &PendingEdit {
            forward: &forward,
            inverse: &inverse,
            base: head,
            resulting: rev,
            prev_live_top: live_top_before,
            row_becomes_top: true,
        },
        false,
    )?;
    tx.execute(
        "DELETE FROM redo_stack WHERE entry_id = ?1",
        params![entry_id],
    )?;
    tx.commit()?;
    Ok(EditOutcome {
        revision: rev,
        created_tracks: effects.created_tracks,
        created_suppressions: effects.created_suppressions,
    })
}

fn begin(conn: &mut Connection) -> ProjectResult<Transaction<'_>> {
    Ok(conn.transaction_with_behavior(TransactionBehavior::Immediate)?)
}

// ---- test support -----------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// Full logical state for exactness assertions in unit tests. Revision
    /// columns are normalized to 0: every committed edit bumps the revision
    /// of the rows it touches (including restores), so revisions are
    /// bookkeeping, not part of the compared logical state.
    #[derive(Clone, Debug, PartialEq)]
    pub struct StateDump {
        pub head: RevisionId,
        pub tracks: Vec<TrackRow>,
        pub observations: Vec<ObsRow>,
        pub masks: Vec<MaskRow>,
        pub suppressions: Vec<SuppRow>,
    }

    /// A copy with the head revision normalized: undo/redo applications bump
    /// the head counter monotonically, so exactness is asserted over the
    /// logical state only.
    pub fn logical(state: &StateDump) -> StateDump {
        let mut copy = state.clone();
        copy.head = RevisionId(0);
        copy
    }

    pub fn dump_state(conn: &Connection) -> ProjectResult<StateDump> {
        let zero = || RevisionId(0);

        let mut stmt = conn.prepare(&format!(
            "SELECT {} FROM observations ORDER BY obs_id",
            store::OBS_COLS
        ))?;
        let mut observations: Vec<ObsRow> = stmt
            .query_map([], store::read_obs_row)?
            .collect::<Result<Vec<_>, _>>()?;
        for row in &mut observations {
            row.revision = zero();
        }

        let mut stmt = conn.prepare(&format!("SELECT {MASK_COLS} FROM masks ORDER BY mask_id"))?;
        let mut masks: Vec<MaskRow> = stmt
            .query_map([], mask_store::read_mask_row)?
            .collect::<Result<Vec<_>, _>>()?;
        for row in &mut masks {
            row.revision = zero();
        }

        let mut stmt = conn.prepare(
            "SELECT suppression_id, track_id, from_frame, to_frame, revision
             FROM suppressions ORDER BY suppression_id",
        )?;
        let mut suppressions: Vec<SuppRow> = stmt
            .query_map([], |r| {
                Ok(SuppRow {
                    suppression_id: r.get::<_, i64>(0)? as u64,
                    track: TrackId(r.get::<_, i64>(1)? as u64),
                    from: FrameIndex(r.get::<_, i64>(2)? as u32),
                    to: FrameIndex(r.get::<_, i64>(3)? as u32),
                    revision: RevisionId(r.get::<_, i64>(4)? as u64),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        for row in &mut suppressions {
            row.revision = zero();
        }

        let mut tracks: Vec<TrackRow> = {
            let mut stmt = conn.prepare(
                "SELECT track_id, class_id, label, origin, status, end_frame, end_reason, revision
                 FROM tracks ORDER BY track_id",
            )?;
            stmt.query_map([], store::read_track_row)?
                .collect::<Result<Vec<_>, _>>()?
        };
        for row in &mut tracks {
            row.revision = zero();
        }

        Ok(StateDump {
            head: store::head_revision(conn)?,
            tracks,
            observations,
            masks,
            suppressions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{StateDump, dump_state, logical};
    use super::*;
    use crate::document::{IngestDetection, IngestFrame, ProjectDocument, SourceBinding};
    use blurcue_domain::{
        ClassMap, MediaTime, Orientation, PixelRect, Rational, RoiMask, SourceId,
    };
    use std::path::PathBuf;

    fn binding() -> SourceBinding {
        SourceBinding {
            path: PathBuf::from("/media/unit.mp4"),
            stream_index: 0,
            fingerprint: "fp-edits".into(),
            bytes: 1,
            duration_seconds: 10.0,
            coded_width: 640,
            coded_height: 480,
            orientation: Orientation::Deg0,
            time_base: Rational::new(1, 30),
            start_pts: 0,
        }
    }

    fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
        NormalizedRect::new(x, y, w, h).unwrap()
    }

    fn key(index: u32) -> FrameKey {
        FrameKey::new(SourceId(1), FrameIndex(index))
    }

    fn test_mask() -> RoiMask {
        let bounds = PixelRect::new(10, 20, 9, 2).unwrap();
        let stride = RoiMask::stride(9) as usize;
        let mut mask = RoiMask::new(bounds, vec![0u8; stride * 2]).unwrap();
        mask.set(4, 1, true);
        mask
    }

    struct DocGuard {
        doc: ProjectDocument,
        _dir: PathBuf,
    }

    impl Drop for DocGuard {
        fn drop(&mut self) {
            let _ = self.doc.close();
        }
    }

    fn make_doc(name: &str) -> DocGuard {
        let dir = std::env::temp_dir().join(format!("blurcue-edits-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.blurcue"));
        let _ = std::fs::remove_file(&path);
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        // One session track with detections on frames 0..5.
        for i in 0..5u32 {
            doc.ingest_frame(IngestFrame {
                key: key(i),
                time: MediaTime::new(i64::from(i), Rational::new(1, 30)),
                detections: vec![IngestDetection {
                    session_track: 1,
                    class: ClassId(1),
                    rect: rect(0.1, 0.1, 0.2, 0.2),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.9),
                    anchor: None,
                }],
                track_events: if i == 0 {
                    vec![crate::document::TrackEvent::SessionFirstSeen {
                        session_track: 1,
                        class: ClassId(1),
                        origin: TrackOrigin::Detection,
                    }]
                } else {
                    vec![]
                },
            })
            .unwrap();
        }
        DocGuard { doc, _dir: dir }
    }

    fn state(doc: &ProjectDocument) -> StateDump {
        doc.with_connection(dump_state).unwrap()
    }

    /// Undo must restore the exact previous logical state and redo the exact
    /// post-edit state, across every command kind: materialized allocations,
    /// mask blobs, suppressions, splits and propagation.
    #[test]
    fn undo_redo_is_exact_across_command_kinds() {
        let mut guard = make_doc("exact");
        let doc = &mut guard.doc;
        let base = state(doc);
        assert_eq!(base.head, RevisionId(0));

        let mut snapshots: Vec<StateDump> = vec![base];
        let commands = vec![
            EditCommand::CreateManualTrack {
                frame: key(7),
                class: ClassId(3),
                rect: rect(0.4, 0.4, 0.1, 0.1),
            },
            EditCommand::SetObservationRect {
                track: TrackId(1),
                frame: key(2),
                rect: rect(0.3, 0.3, 0.2, 0.2),
            },
            EditCommand::AcceptMask {
                track: TrackId(1),
                frame: key(1),
                mask: test_mask(),
            },
            EditCommand::SuppressSpan {
                track: TrackId(1),
                span: FrameSpan::new(FrameIndex(4), FrameIndex(4)),
            },
            EditCommand::SplitTrack {
                track: TrackId(1),
                at: FrameIndex(3),
            },
            EditCommand::PropagateGeometry {
                track: TrackId(1),
                anchor: key(0),
                span: FrameSpan::new(FrameIndex(0), FrameIndex(1)),
            },
            EditCommand::TrimTrack {
                track: TrackId(1),
                from: None,
                to: Some(FrameIndex(1)),
            },
        ];
        for cmd in commands {
            doc.apply_edit(cmd, doc.head_revision().unwrap()).unwrap();
            snapshots.push(state(doc));
        }
        assert_eq!(doc.head_revision().unwrap(), RevisionId(7));

        // Undo one step at a time: each step must reproduce the exact state
        // captured before the corresponding edit...
        for expected in snapshots.iter().rev().skip(1) {
            doc.undo(doc.head_revision().unwrap()).unwrap();
            assert_eq!(
                logical(&state(doc)),
                logical(expected),
                "undo step must be exact"
            );
        }
        // ...and redo must walk back up with identical ids, geometry, mask
        // bytes and lifecycle.
        for expected in snapshots.iter().skip(1) {
            doc.redo(doc.head_revision().unwrap()).unwrap();
            assert_eq!(
                logical(&state(doc)),
                logical(expected),
                "redo step must be exact"
            );
        }
        // Now undo all seven edits again and verify we are back at the base
        // state (with 7 additional committed undo applications on the log).
        for _ in 0..7 {
            doc.undo(doc.head_revision().unwrap()).unwrap();
        }
        let final_state = state(doc);
        assert_eq!(final_state.head, RevisionId(28));
        assert_eq!(final_state.tracks.len(), 1);
        assert_eq!(final_state.tracks[0].track_id, TrackId(1));
        assert!(matches!(final_state.tracks[0].status, TrackStatus::Active));
        assert_eq!(final_state.observations.len(), 5);
        assert!(final_state.masks.is_empty());
        assert!(final_state.suppressions.is_empty());
        // The second undo loop re-populates the redo branch; verify it still
        // replays exactly, then confirm it is drained.
        doc.redo(doc.head_revision().unwrap()).unwrap();
        assert_eq!(
            logical(&state(doc)),
            logical(&snapshots[1]),
            "redo after final undo is exact"
        );
        for _ in 1..7 {
            doc.redo(doc.head_revision().unwrap()).unwrap();
        }
        assert_eq!(logical(&state(doc)), logical(&snapshots[7]));
        assert!(doc.redo(doc.head_revision().unwrap()).is_err());
    }

    /// Edits target the head; a stale expectation must change nothing.
    #[test]
    fn stale_edit_leaves_state_untouched() {
        let mut guard = make_doc("stale");
        let doc = &mut guard.doc;
        let before = state(doc);
        let err = doc
            .apply_edit(
                EditCommand::DeleteTrack { track: TrackId(1) },
                RevisionId(5),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            ProjectError::StaleEdit {
                expected: 5,
                head: 0
            }
        ));
        assert_eq!(state(doc), before);
    }

    /// Undo of DeleteTrack restores ids, observations and the exact mask blob.
    #[test]
    fn delete_track_undo_restores_ids_and_masks() {
        let mut guard = make_doc("delete");
        let doc = &mut guard.doc;
        doc.apply_edit(
            EditCommand::AcceptMask {
                track: TrackId(1),
                frame: key(3),
                mask: test_mask(),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let after_mask = state(doc);
        assert_eq!(after_mask.masks.len(), 1);

        doc.apply_edit(
            EditCommand::DeleteTrack { track: TrackId(1) },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let after_delete = state(doc);
        assert!(after_delete.tracks.is_empty());
        assert!(after_delete.observations.is_empty());
        assert!(after_delete.masks.is_empty());

        doc.undo(doc.head_revision().unwrap()).unwrap();
        let restored = state(doc);
        assert_eq!(restored.tracks.len(), 1);
        assert_eq!(restored.tracks[0].track_id, TrackId(1));
        assert_eq!(restored.observations.len(), 5);
        assert_eq!(restored.masks, after_mask.masks);
    }

    /// A new edit after undo discards the redo branch permanently.
    #[test]
    fn new_edit_discards_redo_branch() {
        let mut guard = make_doc("branch");
        let doc = &mut guard.doc;
        doc.apply_edit(
            EditCommand::SetTrackLabel {
                track: TrackId(1),
                label: "one".into(),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        doc.undo(doc.head_revision().unwrap()).unwrap();
        assert!(doc.redo(doc.head_revision().unwrap()).is_ok());
        doc.undo(doc.head_revision().unwrap()).unwrap();
        doc.apply_edit(
            EditCommand::SetTrackLabel {
                track: TrackId(1),
                label: "two".into(),
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        assert!(doc.redo(doc.head_revision().unwrap()).is_err());
        assert_eq!(doc.tracks().unwrap()[0].label.as_deref(), Some("two"));
    }

    #[test]
    fn merge_tracks_moves_observations_and_undoes_cleanly() {
        let mut guard = make_doc("merge");
        let doc = &mut guard.doc;
        // Split track 1 at frame 3 to get two tracks, then merge back with MergeTracks.
        let split = doc
            .apply_edit(
                EditCommand::SplitTrack {
                    track: TrackId(1),
                    at: FrameIndex(3),
                },
                doc.head_revision().unwrap(),
            )
            .unwrap();
        let second = split.created_tracks[0];
        let before_merge = state(doc);
        assert_eq!(before_merge.tracks.len(), 2);

        doc.apply_edit(
            EditCommand::MergeTracks {
                target: TrackId(1),
                source: second,
            },
            doc.head_revision().unwrap(),
        )
        .unwrap();
        let merged = state(doc);
        assert_eq!(merged.tracks.len(), 1);
        assert_eq!(merged.observations.len(), 5);

        doc.undo(doc.head_revision().unwrap()).unwrap();
        let undone = state(doc);
        assert_eq!(undone.tracks.len(), 2);
        assert_eq!(undone.observations.len(), 5);
    }
}
