use super::inverse::track_obs_rows;
use super::*;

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
pub(super) fn stale_dependents(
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
