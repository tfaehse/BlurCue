use super::*;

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
