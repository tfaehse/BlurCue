use super::execute::stale_dependents;
use super::*;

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

pub(super) fn track_obs_rows(conn: &Connection, track: TrackId) -> ProjectResult<Vec<ObsRow>> {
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
