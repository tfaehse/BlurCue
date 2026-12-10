//! Storage layer shared by the live document and read snapshots.
//!
//! Contains meta/counter bookkeeping, row<->domain mappers, and every read
//! query. All SQL of the project store lives in this crate; the functions
//! here are `pub(crate)` and take a [`rusqlite::Connection`] so
//! `document::ProjectDocument` and `snapshot::Snapshot` share one exact
//! implementation per query.

use crate::ProjectResult;
use crate::document::SourceBinding;
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

use blurcue_domain::{
    ClassId, ClassMap, DocumentId, FrameIndex, FrameKey, FrameSpan, MaskId, MediaTime,
    NormalizedRect, Observation, ObservationAnchor, ObservationOrigin, Orientation, Rational,
    RevisionId, SourceId, Suppression, Track, TrackEndReason, TrackId, TrackOrigin, TrackStatus,
};

// ---- meta keys -------------------------------------------------------------

pub(crate) const META_SCHEMA_VERSION: &str = "schema_version";
pub(crate) const META_DOCUMENT_ID: &str = "document_id";
pub(crate) const META_HEAD_REVISION: &str = "head_revision";
pub(crate) const META_LIVE_TOP: &str = "live_top";
pub(crate) const META_NEXT_TRACK: &str = "next_track_id";
pub(crate) const META_NEXT_MASK: &str = "next_mask_id";
pub(crate) const META_NEXT_OBS: &str = "next_obs_id";
pub(crate) const META_NEXT_SUPPRESSION: &str = "next_suppression_id";
pub(crate) const META_NEXT_SEQ: &str = "next_edit_seq";
pub(crate) const META_CURRENT_GENERATION: &str = "current_generation";

// ---- meta / counters -------------------------------------------------------

pub(crate) fn meta_get(conn: &Connection, key: &str) -> ProjectResult<Option<String>> {
    let sql = "SELECT value FROM meta WHERE key = ?1";
    Ok(conn
        .query_row(sql, params![key], |r| r.get::<_, String>(0))
        .optional()?)
}

pub(crate) fn meta_get_required(conn: &Connection, key: &str) -> ProjectResult<String> {
    meta_get(conn, key)?
        .ok_or_else(|| crate::ProjectError::Corrupt(format!("meta key {key:?} missing")))
}

pub(crate) fn meta_set(conn: &Connection, key: &str, value: &str) -> ProjectResult<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

pub(crate) fn head_revision(conn: &Connection) -> ProjectResult<RevisionId> {
    let v: String = meta_get_required(conn, META_HEAD_REVISION)?;
    Ok(RevisionId(v.parse::<u64>().map_err(|e| {
        crate::ProjectError::Corrupt(format!("bad head_revision {v:?}: {e}"))
    })?))
}

pub(crate) fn document_id(conn: &Connection) -> ProjectResult<DocumentId> {
    Ok(DocumentId(meta_get_required(conn, META_DOCUMENT_ID)?))
}

pub(crate) fn current_generation(conn: &Connection) -> ProjectResult<u32> {
    let v: String = meta_get_required(conn, META_CURRENT_GENERATION)?;
    v.parse::<u32>()
        .map_err(|e| crate::ProjectError::Corrupt(format!("bad current_generation {v:?}: {e}")))
}

pub(crate) fn live_top(conn: &Connection) -> ProjectResult<i64> {
    let v: String = meta_get_required(conn, META_LIVE_TOP)?;
    v.parse::<i64>()
        .map_err(|e| crate::ProjectError::Corrupt(format!("bad live_top {v:?}: {e}")))
}

/// Returns the current counter value and increments it. Monotonic across
/// sessions; deleted rows' ids are never handed out again.
pub(crate) fn bump_counter(conn: &Connection, key: &str) -> ProjectResult<i64> {
    let v: String = meta_get_required(conn, key)?;
    let current: i64 = v
        .parse()
        .map_err(|e| crate::ProjectError::Corrupt(format!("bad counter {key}={v:?}: {e}")))?;
    meta_set(conn, key, &(current + 1).to_string())?;
    Ok(current)
}

// ---- source ----------------------------------------------------------------

/// The single source of a document together with its id.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SourceRow {
    pub id: SourceId,
    pub binding: SourceBinding,
    /// Container-reported duration in stream time-base units (0 when the
    /// container did not declare one at binding time).
    pub duration_pts: i64,
}

pub(crate) fn source_row(conn: &Connection) -> ProjectResult<SourceRow> {
    conn.query_row(
        "SELECT source_id, path, stream_index, fingerprint, bytes, duration_seconds,
                coded_width, coded_height, orientation, time_base_num, time_base_den,
                start_pts, duration_pts
         FROM sources ORDER BY source_id LIMIT 1",
        [],
        |r| {
            let id: i64 = r.get(0)?;
            let path: String = r.get(1)?;
            let orientation: String = r.get(8)?;
            let tb_num: i32 = r.get(9)?;
            let tb_den: i32 = r.get(10)?;
            let orientation = orientation_from_text(&orientation)
                .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
            Ok(SourceRow {
                id: SourceId(id as u32),
                binding: SourceBinding {
                    path: PathBuf::from(path),
                    stream_index: r.get::<_, i64>(2)? as usize,
                    fingerprint: r.get(3)?,
                    bytes: r.get::<_, i64>(4)? as u64,
                    duration_seconds: r.get(5)?,
                    coded_width: r.get::<_, i64>(6)? as u32,
                    coded_height: r.get::<_, i64>(7)? as u32,
                    orientation,
                    time_base: Rational::new(tb_num, tb_den),
                    start_pts: r.get(11)?,
                },
                duration_pts: r.get(12)?,
            })
        },
    )
    .optional()?
    .ok_or_else(|| crate::ProjectError::Corrupt("no source row".into()))
}

pub(crate) fn update_source_path(
    conn: &Connection,
    source: SourceId,
    path: &std::path::Path,
    fingerprint: Option<&str>,
) -> ProjectResult<()> {
    let n = if let Some(fp) = fingerprint {
        conn.execute(
            "UPDATE sources SET path = ?1, fingerprint = ?2 WHERE source_id = ?3",
            params![path.to_string_lossy(), fp, source.0 as i64],
        )?
    } else {
        conn.execute(
            "UPDATE sources SET path = ?1 WHERE source_id = ?2",
            params![path.to_string_lossy(), source.0 as i64],
        )?
    };
    if n == 0 {
        return Err(crate::ProjectError::Corrupt(format!(
            "source {source:?} missing on relink"
        )));
    }
    Ok(())
}

// ---- class map -------------------------------------------------------------

pub(crate) fn class_map(conn: &Connection) -> ProjectResult<ClassMap> {
    let mut stmt = conn.prepare("SELECT name FROM class_map ORDER BY class_id")?;
    let names = stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ClassMap::new(names))
}

// ---- enum <-> text mappers -------------------------------------------------

pub(crate) fn orientation_text(o: Orientation) -> &'static str {
    match o {
        Orientation::Deg0 => "deg0",
        Orientation::Deg90 => "deg90",
        Orientation::Deg180 => "deg180",
        Orientation::Deg270 => "deg270",
    }
}

pub(crate) fn orientation_from_text(s: &str) -> ProjectResult<Orientation> {
    Ok(match s {
        "deg0" => Orientation::Deg0,
        "deg90" => Orientation::Deg90,
        "deg180" => Orientation::Deg180,
        "deg270" => Orientation::Deg270,
        other => return Err(corrupt(format!("unknown orientation {other:?}"))),
    })
}

pub(crate) fn obs_origin_text(o: ObservationOrigin) -> &'static str {
    match o {
        ObservationOrigin::Detection => "detection",
        ObservationOrigin::Recovery => "recovery",
        ObservationOrigin::Manual => "manual",
        ObservationOrigin::ManualAdjust => "manual_adjust",
        ObservationOrigin::Interpolated => "interpolated",
        ObservationOrigin::Propagation => "propagation",
    }
}

pub(crate) fn obs_origin_from_text(s: &str) -> ProjectResult<ObservationOrigin> {
    Ok(match s {
        "detection" => ObservationOrigin::Detection,
        "recovery" => ObservationOrigin::Recovery,
        "manual" => ObservationOrigin::Manual,
        "manual_adjust" => ObservationOrigin::ManualAdjust,
        "interpolated" => ObservationOrigin::Interpolated,
        "propagation" => ObservationOrigin::Propagation,
        other => return Err(corrupt(format!("unknown observation origin {other:?}"))),
    })
}

pub(crate) fn obs_anchor_text(a: ObservationAnchor) -> &'static str {
    match a {
        ObservationAnchor::Human => "human",
        ObservationAnchor::Detector => "detector",
    }
}

pub(crate) fn obs_anchor_from_text(s: &str) -> ProjectResult<ObservationAnchor> {
    Ok(match s {
        "human" => ObservationAnchor::Human,
        "detector" => ObservationAnchor::Detector,
        other => return Err(corrupt(format!("unknown observation anchor {other:?}"))),
    })
}

pub(crate) fn track_origin_text(o: TrackOrigin) -> &'static str {
    match o {
        TrackOrigin::Detection => "detection",
        TrackOrigin::Manual => "manual",
    }
}

pub(crate) fn track_origin_from_text(s: &str) -> ProjectResult<TrackOrigin> {
    Ok(match s {
        "detection" => TrackOrigin::Detection,
        "manual" => TrackOrigin::Manual,
        other => return Err(corrupt(format!("unknown track origin {other:?}"))),
    })
}

pub(crate) fn end_reason_text(r: TrackEndReason) -> &'static str {
    match r {
        TrackEndReason::RetiredWindowExpired => "retired_window_expired",
        TrackEndReason::RetiredRecoveryFailed => "retired_recovery_failed",
        TrackEndReason::RetiredBoxOnly => "retired_box_only",
        TrackEndReason::EndedByUser => "ended_by_user",
        TrackEndReason::SplitByUser => "split_by_user",
    }
}

pub(crate) fn end_reason_from_text(s: &str) -> ProjectResult<TrackEndReason> {
    Ok(match s {
        "retired_window_expired" => TrackEndReason::RetiredWindowExpired,
        "retired_recovery_failed" => TrackEndReason::RetiredRecoveryFailed,
        "retired_box_only" => TrackEndReason::RetiredBoxOnly,
        "ended_by_user" => TrackEndReason::EndedByUser,
        "split_by_user" => TrackEndReason::SplitByUser,
        other => return Err(corrupt(format!("unknown track end reason {other:?}"))),
    })
}

fn corrupt(msg: String) -> crate::ProjectError {
    crate::ProjectError::Corrupt(msg)
}

// ---- track rows ------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TrackRow {
    pub track_id: TrackId,
    pub class: ClassId,
    pub label: Option<String>,
    pub origin: TrackOrigin,
    pub status: TrackStatus,
    pub revision: RevisionId,
}

pub(crate) fn read_track_row(r: &Row<'_>) -> rusqlite::Result<TrackRow> {
    let track_id: i64 = r.get(0)?;
    let class: i64 = r.get(1)?;
    let label: Option<String> = r.get(2)?;
    let origin: String = r.get(3)?;
    let status: String = r.get(4)?;
    let end_frame: Option<i64> = r.get(5)?;
    let end_reason: Option<String> = r.get(6)?;
    let revision: i64 = r.get(7)?;

    let origin = track_origin_from_text(&origin)
        .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
    let status = match status.as_str() {
        "active" => TrackStatus::Active,
        "ended" => TrackStatus::Ended {
            last_frame: FrameIndex(end_frame.ok_or(rusqlite::Error::InvalidColumnType(
                5,
                "end_frame".into(),
                rusqlite::types::Type::Null,
            ))? as u32),
            reason: end_reason_from_text(&end_reason.unwrap_or_default())
                .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        },
        other => {
            return Err(rusqlite::Error::ToSqlConversionFailure(Box::new(corrupt(
                format!("unknown track status {other:?}"),
            ))));
        }
    };
    Ok(TrackRow {
        track_id: TrackId(track_id as u64),
        class: ClassId(class as u8),
        label,
        origin,
        status,
        revision: RevisionId(revision as u64),
    })
}

impl TrackRow {
    pub(crate) fn into_domain(self) -> Track {
        Track {
            id: self.track_id,
            class: self.class,
            label: self.label,
            origin: self.origin,
            status: self.status,
            revision: self.revision,
        }
    }
}

pub(crate) fn tracks(conn: &Connection) -> ProjectResult<Vec<Track>> {
    let mut stmt = conn.prepare(
        "SELECT track_id, class_id, label, origin, status, end_frame, end_reason, revision
         FROM tracks ORDER BY track_id",
    )?;
    let rows = stmt
        .query_map([], read_track_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows.into_iter().map(|t| t.into_domain()).collect())
}

pub(crate) fn track_row(conn: &Connection, track: TrackId) -> ProjectResult<Option<TrackRow>> {
    conn.query_row(
        "SELECT track_id, class_id, label, origin, status, end_frame, end_reason, revision
         FROM tracks WHERE track_id = ?1",
        params![track.0 as i64],
        read_track_row,
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn insert_track(conn: &Connection, row: &TrackRow) -> ProjectResult<()> {
    let (status, end_frame, end_reason) = match row.status {
        TrackStatus::Active => ("active", None, None),
        TrackStatus::Ended { last_frame, reason } => (
            "ended",
            Some(last_frame.0 as i64),
            Some(end_reason_text(reason).to_string()),
        ),
    };
    conn.execute(
        "INSERT INTO tracks (track_id, class_id, label, origin, status, end_frame, end_reason, revision)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            row.track_id.0 as i64,
            row.class.0 as i64,
            row.label,
            track_origin_text(row.origin),
            status,
            end_frame,
            end_reason,
            row.revision.0 as i64,
        ],
    )?;
    Ok(())
}

pub(crate) fn set_track_status(
    conn: &Connection,
    track: TrackId,
    status: TrackStatus,
    revision: RevisionId,
) -> ProjectResult<()> {
    let (status_text, end_frame, end_reason) = match status {
        TrackStatus::Active => ("active", None, None),
        TrackStatus::Ended { last_frame, reason } => (
            "ended",
            Some(last_frame.0 as i64),
            Some(end_reason_text(reason).to_string()),
        ),
    };
    conn.execute(
        "UPDATE tracks SET status = ?1, end_frame = ?2, end_reason = ?3, revision = ?4
         WHERE track_id = ?5",
        params![
            status_text,
            end_frame,
            end_reason,
            revision.0 as i64,
            track.0 as i64
        ],
    )?;
    Ok(())
}

pub(crate) fn set_track_label(
    conn: &Connection,
    track: TrackId,
    label: Option<&str>,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE tracks SET label = ?1, revision = ?2 WHERE track_id = ?3",
        params![label, revision.0 as i64, track.0 as i64],
    )?;
    Ok(())
}

pub(crate) fn set_track_class(
    conn: &Connection,
    track: TrackId,
    class: ClassId,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE tracks SET class_id = ?1, revision = ?2 WHERE track_id = ?3",
        params![class.0 as i64, revision.0 as i64, track.0 as i64],
    )?;
    Ok(())
}

pub(crate) fn delete_track_rows(conn: &Connection, track: TrackId) -> ProjectResult<usize> {
    // Unlink mask references first (observations.mask_id references
    // masks.mask_id), then children, then the track itself.
    conn.execute(
        "UPDATE observations SET mask_id = NULL WHERE track_id = ?1",
        params![track.0 as i64],
    )?;
    conn.execute(
        "DELETE FROM masks WHERE obs_id IN
         (SELECT obs_id FROM observations WHERE track_id = ?1)",
        params![track.0 as i64],
    )?;
    conn.execute(
        "DELETE FROM observations WHERE track_id = ?1",
        params![track.0 as i64],
    )?;
    conn.execute(
        "DELETE FROM suppressions WHERE track_id = ?1",
        params![track.0 as i64],
    )?;
    conn.execute(
        "DELETE FROM session_map WHERE track_id = ?1",
        params![track.0 as i64],
    )?;
    let n = conn.execute(
        "DELETE FROM tracks WHERE track_id = ?1",
        params![track.0 as i64],
    )?;
    Ok(n)
}

// ---- observation rows ------------------------------------------------------

/// Full persisted observation row (a strict superset of the domain
/// `Observation`: it additionally carries the row id and generation).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ObsRow {
    pub obs_id: i64,
    pub track: TrackId,
    pub frame: FrameKey,
    pub rect: NormalizedRect,
    pub origin: ObservationOrigin,
    pub score: Option<f32>,
    pub mask_id: Option<MaskId>,
    pub generation: u32,
    pub revision: RevisionId,
    pub anchor: Option<ObservationAnchor>,
    pub anchor_criterion: Option<String>,
    pub extent: Option<FrameSpan>,
    /// Coverage of this derived row predates the seed edit it depends on
    /// (set in the same atomic edit that moved the seed; cleared by the
    /// retrack that replaces the row). Never set on anchors.
    pub stale: bool,
}

pub(crate) const OBS_COLS: &str = "obs_id, track_id, source_id, frame_index, x, y, w, h, origin, score, mask_id, generation, revision, anchor, anchor_criterion, extent_from, extent_to, stale";

pub(crate) fn read_obs_row(r: &Row<'_>) -> rusqlite::Result<ObsRow> {
    let track_id: i64 = r.get(1)?;
    let source_id: i64 = r.get(2)?;
    let frame_index: i64 = r.get(3)?;
    let origin: String = r.get(8)?;
    let anchor: Option<String> = r.get(13)?;
    let extent_from: Option<i64> = r.get(15)?;
    let extent_to: Option<i64> = r.get(16)?;
    let stale: i64 = r.get(17)?;
    Ok(ObsRow {
        obs_id: r.get(0)?,
        track: TrackId(track_id as u64),
        frame: FrameKey::new(SourceId(source_id as u32), FrameIndex(frame_index as u32)),
        rect: NormalizedRect::new(r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        origin: obs_origin_from_text(&origin)
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        score: r.get(9)?,
        mask_id: r.get::<_, Option<i64>>(10)?.map(|v| MaskId(v as u64)),
        generation: r.get::<_, i64>(11)? as u32,
        revision: RevisionId(r.get::<_, i64>(12)? as u64),
        anchor: anchor
            .as_deref()
            .map(obs_anchor_from_text)
            .transpose()
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?,
        anchor_criterion: r.get(14)?,
        extent: match (extent_from, extent_to) {
            (Some(from), Some(to)) => Some(FrameSpan::new(
                FrameIndex(from as u32),
                FrameIndex(to as u32),
            )),
            _ => None,
        },
        stale: stale != 0,
    })
}

impl ObsRow {
    pub(crate) fn into_domain(self) -> Observation {
        Observation {
            track: self.track,
            frame: self.frame,
            rect: self.rect,
            origin: self.origin,
            score: self.score,
            mask: self.mask_id,
            generation: self.generation,
            revision: self.revision,
            anchor: self.anchor,
            anchor_criterion: self.anchor_criterion,
            extent: self.extent,
        }
    }
}

pub(crate) fn insert_observation(conn: &Connection, row: &ObsRow) -> ProjectResult<()> {
    conn.execute(
        &format!(
            "INSERT INTO observations ({OBS_COLS})
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)"
        ),
        params![
            row.obs_id,
            row.track.0 as i64,
            row.frame.source.0 as i64,
            row.frame.index.0 as i64,
            row.rect.x,
            row.rect.y,
            row.rect.w,
            row.rect.h,
            obs_origin_text(row.origin),
            row.score,
            row.mask_id.map(|m| m.0 as i64),
            row.generation as i64,
            row.revision.0 as i64,
            row.anchor.map(obs_anchor_text),
            row.anchor_criterion,
            row.extent.as_ref().map(|s| s.from.0 as i64),
            row.extent.as_ref().map(|s| s.to.0 as i64),
            row.stale as i64,
        ],
    )?;
    Ok(())
}

pub(crate) fn set_observation_mask(
    conn: &Connection,
    obs_id: i64,
    mask_id: Option<MaskId>,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE observations SET mask_id = ?1, revision = ?2 WHERE obs_id = ?3",
        params![mask_id.map(|m| m.0 as i64), revision.0 as i64, obs_id],
    )?;
    Ok(())
}

pub(crate) fn set_observation_geometry(
    conn: &Connection,
    obs_id: i64,
    rect: NormalizedRect,
    origin: ObservationOrigin,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE observations SET x = ?1, y = ?2, w = ?3, h = ?4, origin = ?5, revision = ?6
         WHERE obs_id = ?7",
        params![
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            obs_origin_text(origin),
            revision.0 as i64,
            obs_id
        ],
    )?;
    Ok(())
}

/// Stamp (or clear) the persisted keyframe status and its criterion.
pub(crate) fn set_observation_anchor(
    conn: &Connection,
    obs_id: i64,
    anchor: Option<ObservationAnchor>,
    criterion: Option<&str>,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE observations SET anchor = ?1, anchor_criterion = ?2, revision = ?3
         WHERE obs_id = ?4",
        params![
            anchor.map(obs_anchor_text),
            criterion,
            revision.0 as i64,
            obs_id
        ],
    )?;
    Ok(())
}

/// Record (or clear) the span of derived frames seeded from this anchor row.
pub(crate) fn set_observation_extent(
    conn: &Connection,
    obs_id: i64,
    extent: Option<FrameSpan>,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE observations SET extent_from = ?1, extent_to = ?2, revision = ?3
         WHERE obs_id = ?4",
        params![
            extent.as_ref().map(|s| s.from.0 as i64),
            extent.as_ref().map(|s| s.to.0 as i64),
            revision.0 as i64,
            obs_id
        ],
    )?;
    Ok(())
}

/// Set (or clear) the stale-coverage flag on one derived row.
pub(crate) fn set_observation_stale(
    conn: &Connection,
    obs_id: i64,
    stale: bool,
    revision: RevisionId,
) -> ProjectResult<()> {
    conn.execute(
        "UPDATE observations SET stale = ?1, revision = ?2 WHERE obs_id = ?3",
        params![stale as i64, revision.0 as i64, obs_id],
    )?;
    Ok(())
}

/// The raw rows a tracker recompute could replace: suppressed rows are
/// invisible to every consumer (and never rewritten by a retrack), so they
/// are excluded here exactly as in `observations_for_track`.
pub(crate) fn visible_obs_rows_for_track(
    conn: &Connection,
    track: TrackId,
) -> ProjectResult<Vec<ObsRow>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {OBS_COLS} FROM observations
         WHERE track_id = ?1
           AND NOT EXISTS (
               SELECT 1 FROM suppressions s
               WHERE s.track_id = observations.track_id
                 AND observations.frame_index BETWEEN s.from_frame AND s.to_frame)
         ORDER BY frame_index"
    ))?;
    let rows = stmt
        .query_map(params![track.0 as i64], read_obs_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Contiguous stale ranges per track (ascending by track, then frame). A
/// reviewed export refuses exactly these ranges.
pub(crate) fn stale_ranges(conn: &Connection) -> ProjectResult<Vec<blurcue_domain::StaleSpan>> {
    let mut stmt = conn.prepare(
        "SELECT track_id, frame_index FROM observations
         WHERE stale = 1 ORDER BY track_id, frame_index",
    )?;
    let mut result: Vec<blurcue_domain::StaleSpan> = Vec::new();
    let mut rows = stmt.query([])?;
    while let Some(r) = rows.next()? {
        let track = TrackId(r.get::<_, i64>(0)? as u64);
        let frame = r.get::<_, i64>(1)? as u32;
        match result.last_mut() {
            Some(span) if span.track == track && span.to.0 + 1 == frame => {
                span.to = FrameIndex(frame)
            }
            _ => result.push(blurcue_domain::StaleSpan {
                track,
                from: FrameIndex(frame),
                to: FrameIndex(frame),
            }),
        }
    }
    Ok(result)
}

/// Replace one observation row wholesale, preserving its id (used by the
/// tracking patch: the row keeps its slot and identity, only geometry,
/// origin, score and anchor provenance change).
pub(crate) fn update_observation_content(conn: &Connection, row: &ObsRow) -> ProjectResult<()> {
    conn.execute(
        "UPDATE observations SET x = ?1, y = ?2, w = ?3, h = ?4, origin = ?5, score = ?6,
         generation = ?7, anchor = ?8, anchor_criterion = ?9, extent_from = ?10, extent_to = ?11,
         stale = ?12
         WHERE obs_id = ?13",
        params![
            row.rect.x,
            row.rect.y,
            row.rect.w,
            row.rect.h,
            obs_origin_text(row.origin),
            row.score,
            row.generation as i64,
            row.anchor.map(obs_anchor_text),
            row.anchor_criterion,
            row.extent.as_ref().map(|s| s.from.0 as i64),
            row.extent.as_ref().map(|s| s.to.0 as i64),
            row.stale as i64,
            row.obs_id
        ],
    )?;
    Ok(())
}

/// Deletes the observation at (track, frame) together with its mask rows and
/// returns the deleted row so an edit inverse can restore it exactly.
pub(crate) fn delete_observation_at(
    conn: &Connection,
    track: TrackId,
    frame: FrameKey,
) -> ProjectResult<Option<ObsRow>> {
    let row = observation_row_at(conn, track, frame)?;
    if let Some(row) = &row {
        // Unlink the mask before removing rows (observations.mask_id
        // references masks.mask_id).
        conn.execute(
            "UPDATE observations SET mask_id = NULL WHERE obs_id = ?1",
            params![row.obs_id],
        )?;
        conn.execute("DELETE FROM masks WHERE obs_id = ?1", params![row.obs_id])?;
        conn.execute(
            "DELETE FROM observations WHERE obs_id = ?1",
            params![row.obs_id],
        )?;
    }
    Ok(row)
}

pub(crate) fn delete_observation_by_id(conn: &Connection, obs_id: i64) -> ProjectResult<()> {
    // Unlink first: observations.mask_id references masks(mask_id), so the
    // mask row can only be removed once no observation points at it.
    conn.execute(
        "UPDATE observations SET mask_id = NULL WHERE obs_id = ?1",
        params![obs_id],
    )?;
    conn.execute("DELETE FROM masks WHERE obs_id = ?1", params![obs_id])?;
    conn.execute(
        "DELETE FROM observations WHERE obs_id = ?1",
        params![obs_id],
    )?;
    Ok(())
}

pub(crate) fn observation_row_at(
    conn: &Connection,
    track: TrackId,
    frame: FrameKey,
) -> ProjectResult<Option<ObsRow>> {
    conn.query_row(
        &format!("SELECT {OBS_COLS} FROM observations WHERE track_id = ?1 AND source_id = ?2 AND frame_index = ?3"),
        params![track.0 as i64, frame.source.0 as i64, frame.index.0 as i64],
        read_obs_row,
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn observation_row_by_id(
    conn: &Connection,
    obs_id: i64,
) -> ProjectResult<Option<ObsRow>> {
    conn.query_row(
        &format!("SELECT {OBS_COLS} FROM observations WHERE obs_id = ?1"),
        params![obs_id],
        read_obs_row,
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn observations_at(
    conn: &Connection,
    frame: FrameKey,
) -> ProjectResult<Vec<Observation>> {
    // Suppression is a visibility span: rows inside a suppressed span of
    // their track are hidden from every consumer (render, review, export)
    // and reappear exactly when the suppression is removed.
    let mut stmt = conn.prepare(&format!(
        "SELECT {OBS_COLS} FROM observations
         WHERE source_id = ?1 AND frame_index = ?2
           AND NOT EXISTS (
               SELECT 1 FROM suppressions s
               WHERE s.track_id = observations.track_id
                 AND observations.frame_index BETWEEN s.from_frame AND s.to_frame)
         ORDER BY track_id"
    ))?;
    let rows = stmt
        .query_map(
            params![frame.source.0 as i64, frame.index.0 as i64],
            read_obs_row,
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows.into_iter().map(ObsRow::into_domain).collect())
}

pub(crate) fn observations_for_track(
    conn: &Connection,
    track: TrackId,
) -> ProjectResult<Vec<Observation>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {OBS_COLS} FROM observations
         WHERE track_id = ?1
           AND NOT EXISTS (
               SELECT 1 FROM suppressions s
               WHERE s.track_id = observations.track_id
                 AND observations.frame_index BETWEEN s.from_frame AND s.to_frame)
         ORDER BY frame_index"
    ))?;
    let rows = stmt
        .query_map(params![track.0 as i64], read_obs_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows.into_iter().map(ObsRow::into_domain).collect())
}

/// Visible (non-suppressed) observations of several tracks in ONE SQL pass,
/// grouped by track and ordered by frame exactly like
/// [`observations_for_track`]. `tracks = None` reads every track. Tracks
/// without visible observations are absent from the map.
pub(crate) fn observations_for_tracks(
    conn: &Connection,
    tracks: Option<&[TrackId]>,
) -> ProjectResult<BTreeMap<TrackId, Vec<Observation>>> {
    const VISIBLE: &str = "NOT EXISTS (
               SELECT 1 FROM suppressions s
               WHERE s.track_id = observations.track_id
                 AND observations.frame_index BETWEEN s.from_frame AND s.to_frame)";
    let mut out: BTreeMap<TrackId, Vec<Observation>> = BTreeMap::new();
    let mut push = |row: ObsRow| out.entry(row.track).or_default().push(row.into_domain());
    match tracks {
        None => {
            let mut stmt = conn.prepare(&format!(
                "SELECT {OBS_COLS} FROM observations WHERE {VISIBLE}
                 ORDER BY track_id, frame_index"
            ))?;
            for row in stmt.query_map([], read_obs_row)? {
                push(row?);
            }
        }
        Some(tracks) => {
            // Bounded parameter lists (SQLite caps bound parameters).
            for chunk in tracks.chunks(500) {
                let placeholders = vec!["?"; chunk.len()].join(", ");
                let mut stmt = conn.prepare(&format!(
                    "SELECT {OBS_COLS} FROM observations
                     WHERE track_id IN ({placeholders}) AND {VISIBLE}
                     ORDER BY track_id, frame_index"
                ))?;
                let ids = chunk.iter().map(|t| t.0 as i64);
                for row in stmt.query_map(rusqlite::params_from_iter(ids), read_obs_row)? {
                    push(row?);
                }
            }
        }
    }
    Ok(out)
}

/// Visible observations of every track other than `exclude` on frames
/// `from..=to` of `source`, in one SQL pass (frame, then track order). A
/// walk plans with exactly the frames it can visit instead of the whole
/// video.
pub(crate) fn observations_in_frames_except_track(
    conn: &Connection,
    exclude: TrackId,
    source: SourceId,
    from: FrameIndex,
    to: FrameIndex,
) -> ProjectResult<Vec<Observation>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {OBS_COLS} FROM observations
         WHERE source_id = ?2 AND frame_index BETWEEN ?3 AND ?4
           AND track_id != ?1
           AND NOT EXISTS (
               SELECT 1 FROM suppressions s
               WHERE s.track_id = observations.track_id
                 AND observations.frame_index BETWEEN s.from_frame AND s.to_frame)
         ORDER BY frame_index, track_id"
    ))?;
    let rows = stmt
        .query_map(
            params![
                exclude.0 as i64,
                source.0 as i64,
                from.0 as i64,
                to.0 as i64
            ],
            read_obs_row,
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows.into_iter().map(ObsRow::into_domain).collect())
}

/// True when the track has a user anchor (manual origin) strictly after
/// `frame_index`. Used by SessionEnded handling: a later manual anchor keeps
/// the track active.
pub(crate) fn has_manual_anchor_after(
    conn: &Connection,
    track: TrackId,
    frame_index: FrameIndex,
) -> ProjectResult<bool> {
    let n: i64 = conn.query_row(
        "SELECT COUNT(*) FROM observations
         WHERE track_id = ?1 AND frame_index > ?2 AND origin IN ('manual', 'manual_adjust')",
        params![track.0 as i64, frame_index.0 as i64],
        |r| r.get(0),
    )?;
    Ok(n > 0)
}

// ---- suppressions ----------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SuppRow {
    pub suppression_id: u64,
    pub track: TrackId,
    pub from: FrameIndex,
    pub to: FrameIndex,
    pub revision: RevisionId,
}

impl SuppRow {}

pub(crate) fn insert_suppression(conn: &Connection, row: &SuppRow) -> ProjectResult<()> {
    conn.execute(
        "INSERT INTO suppressions (suppression_id, track_id, from_frame, to_frame, revision)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            row.suppression_id as i64,
            row.track.0 as i64,
            row.from.0 as i64,
            row.to.0 as i64,
            row.revision.0 as i64,
        ],
    )?;
    Ok(())
}

pub(crate) fn suppression_row(conn: &Connection, id: u64) -> ProjectResult<Option<SuppRow>> {
    conn.query_row(
        "SELECT suppression_id, track_id, from_frame, to_frame, revision
         FROM suppressions WHERE suppression_id = ?1",
        params![id as i64],
        |r| {
            Ok(SuppRow {
                suppression_id: r.get::<_, i64>(0)? as u64,
                track: TrackId(r.get::<_, i64>(1)? as u64),
                from: FrameIndex(r.get::<_, i64>(2)? as u32),
                to: FrameIndex(r.get::<_, i64>(3)? as u32),
                revision: RevisionId(r.get::<_, i64>(4)? as u64),
            })
        },
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn delete_suppression(conn: &Connection, id: u64) -> ProjectResult<Option<SuppRow>> {
    let row = conn
        .query_row(
            "SELECT suppression_id, track_id, from_frame, to_frame, revision
             FROM suppressions WHERE suppression_id = ?1",
            params![id as i64],
            |r| {
                Ok(SuppRow {
                    suppression_id: r.get::<_, i64>(0)? as u64,
                    track: TrackId(r.get::<_, i64>(1)? as u64),
                    from: FrameIndex(r.get::<_, i64>(2)? as u32),
                    to: FrameIndex(r.get::<_, i64>(3)? as u32),
                    revision: RevisionId(r.get::<_, i64>(4)? as u64),
                })
            },
        )
        .optional()?;
    if row.is_some() {
        conn.execute(
            "DELETE FROM suppressions WHERE suppression_id = ?1",
            params![id as i64],
        )?;
    }
    Ok(row)
}

pub(crate) fn suppressions(conn: &Connection) -> ProjectResult<Vec<Suppression>> {
    let mut stmt = conn.prepare(
        "SELECT suppression_id, track_id, from_frame, to_frame FROM suppressions
         ORDER BY suppression_id",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok(Suppression {
                id: r.get::<_, i64>(0)? as u64,
                track: TrackId(r.get::<_, i64>(1)? as u64),
                from: FrameIndex(r.get::<_, i64>(2)? as u32),
                to: FrameIndex(r.get::<_, i64>(3)? as u32),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

// ---- frames / timeline -----------------------------------------------------

/// Inserts one timeline frame row; a duplicate (source, presentation_index)
/// is ignored. Returns 1 when the row was newly written, 0 when an identical
/// or existing row was already present.
pub(crate) fn insert_frame(
    conn: &Connection,
    source: SourceId,
    index: FrameIndex,
    time: MediaTime,
) -> ProjectResult<usize> {
    Ok(conn.execute(
        "INSERT OR IGNORE INTO frames (source_id, presentation_index, pts, tb_num, tb_den)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            source.0 as i64,
            index.0 as i64,
            time.pts,
            time.time_base.num as i64,
            time.time_base.den as i64,
        ],
    )?)
}

pub(crate) fn frame_count(conn: &Connection, source: SourceId) -> ProjectResult<u64> {
    let n: i64 = conn.query_row(
        "SELECT COUNT(*) FROM frames WHERE source_id = ?1",
        params![source.0 as i64],
        |r| r.get(0),
    )?;
    Ok(n as u64)
}

/// INSERT or UPDATE one frame row (the index rebuild path: a stored row
/// with different times is corrected; a missing row is inserted).
pub(crate) fn upsert_frame(
    conn: &Connection,
    source: SourceId,
    index: FrameIndex,
    time: MediaTime,
) -> ProjectResult<usize> {
    Ok(conn.execute(
        "INSERT INTO frames (source_id, presentation_index, pts, tb_num, tb_den)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(source_id, presentation_index)
         DO UPDATE SET pts = ?3, tb_num = ?4, tb_den = ?5
         WHERE frames.pts != ?3 OR frames.tb_num != ?4 OR frames.tb_den != ?5",
        params![
            source.0 as i64,
            index.0 as i64,
            time.pts,
            time.time_base.num,
            time.time_base.den,
        ],
    )?)
}

/// Presentation-ordered media times, index-aligned: element `i` is the time of
/// presentation index `i`.
pub(crate) fn presentation_times(
    conn: &Connection,
    source: SourceId,
) -> ProjectResult<Vec<MediaTime>> {
    let mut stmt = conn.prepare(
        "SELECT pts, tb_num, tb_den FROM frames WHERE source_id = ?1 ORDER BY presentation_index",
    )?;
    let rows = stmt
        .query_map(params![source.0 as i64], |r| {
            let num: i32 = r.get(1)?;
            let den: i32 = r.get(2)?;
            Ok(MediaTime::new(r.get::<_, i64>(0)?, Rational::new(num, den)))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Presentation indices of frames in `span` (inclusive), ascending. Used by
/// span edits to walk the actual timeline instead of assuming nominal fps.
pub(crate) fn frame_indices_in_span(
    conn: &Connection,
    source: SourceId,
    from: FrameIndex,
    to: FrameIndex,
) -> ProjectResult<Vec<FrameIndex>> {
    let mut stmt = conn.prepare(
        "SELECT presentation_index FROM frames
         WHERE source_id = ?1 AND presentation_index >= ?2 AND presentation_index <= ?3
         ORDER BY presentation_index",
    )?;
    let rows = stmt
        .query_map(params![source.0 as i64, from.0 as i64, to.0 as i64], |r| {
            Ok(FrameIndex(r.get::<_, i64>(0)? as u32))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

// ---- class validation ------------------------------------------------------

pub(crate) fn class_exists(conn: &Connection, class: ClassId) -> ProjectResult<bool> {
    let n: i64 = conn.query_row(
        "SELECT COUNT(*) FROM class_map WHERE class_id = ?1",
        params![class.0 as i64],
        |r| r.get(0),
    )?;
    Ok(n > 0)
}
