//! The edit engine: materialized commands, exact inverses, undo/redo.
//!
//! Model:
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
use std::collections::HashSet;
use std::time::SystemTime;

use blurcue_domain::{
    ClassId, EditCommand, EditFootprint, FrameIndex, FrameKey, FrameSpan, MaskId, NormalizedRect,
    ObservationAnchor, ObservationOrigin, RevisionId, TrackEndReason, TrackId, TrackOrigin,
    TrackStatus,
};

mod execute;
mod footprint;
#[cfg(test)]
mod golden;
mod inverse;
mod materialize;

pub(crate) use execute::execute;
use footprint::FootprintCollector;
pub(crate) use inverse::compute_inverse;
pub(crate) use materialize::materialize;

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
    /// What the edit touched (tracks, track list, suppressions, stale
    /// spans): read models re-read only this.
    pub footprint: EditFootprint,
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

// ---- edit-log payload format -------------------------------------------------

/// Payload format of `command_json` / `inverse_json` written by this build.
///
/// The payloads are serde JSON of [`StoredCommand`], tagged by variant and
/// field names. Every row records the format it was written in
/// (`format_version` column, schema v3; older rows default to 1), and
/// [`decode_stored_json`] decodes each row by ITS format. Renaming or
/// reshaping a variant or field (in [`StoredCommand`], or in a type it
/// embeds such as [`EditCommand`] or the row snapshots) changes the format:
/// bump this constant and teach `decode_stored_json` to upgrade the older
/// format, so existing undo history keeps decoding. The golden test
/// `edit_log_format_v1_golden_decodes` pins format 1 and fails on such a
/// change.
pub(crate) const EDIT_FORMAT_VERSION: i64 = 1;

/// Decodes one edit-log payload written in `format` (mask payloads still
/// externalized; [`parse_stored`] resolves them).
fn decode_stored_json(json: &str, format: i64) -> ProjectResult<StoredCommand> {
    match format {
        1 => serde_json::from_str(json).map_err(|e| corrupt(format!("bad stored command: {e}"))),
        f if f > EDIT_FORMAT_VERSION => Err(corrupt(format!(
            "edit history format {f} was written by a newer BlurCue (this build reads up to {EDIT_FORMAT_VERSION})"
        ))),
        f => Err(corrupt(format!("unknown edit history format {f}"))),
    }
}

// ---- transaction drivers ----------------------------------------------------

#[derive(Clone, Debug)]
struct EditLogRow {
    command_json: String,
    base_revision: i64,
    inverse_json: String,
    prev_live_top: i64,
    format_version: i64,
}

const EDIT_COLS: &str = "seq, command_json, base_revision, resulting_revision, applied_at_ms, inverse_json, prev_live_top, format_version";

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
                format_version: r.get(7)?,
            })
        },
    )
    .optional()?
    .ok_or_else(|| corrupt(format!("edit log row {seq} missing")))
}

fn parse_stored(conn: &Connection, json: &str, format: i64) -> ProjectResult<StoredCommand> {
    let mut cmd = decode_stored_json(json, format)?;
    let mut missing: Option<ProjectError> = None;
    for_each_mask_row(&mut cmd, &mut |row| {
        if let Some(key) = row.blob.take() {
            match mask_store::get_edit_blob(conn, &key) {
                Ok(data) => row.data = data,
                Err(e) => missing = Some(e),
            }
        }
    });
    match missing {
        Some(e) => Err(e),
        None => Ok(cmd),
    }
}

/// Edit-log form of a command: every mask payload moves into
/// `edit_mask_blobs` and the row names it by hash, so the JSON stays small.
fn externalize_masks(conn: &Connection, cmd: &StoredCommand) -> ProjectResult<StoredCommand> {
    let mut out = cmd.clone();
    let mut failed: Option<ProjectError> = None;
    for_each_mask_row(&mut out, &mut |row| {
        if row.data.is_empty() || failed.is_some() {
            return;
        }
        match mask_store::put_edit_blob(conn, &row.data) {
            Ok(key) => {
                row.blob = Some(key);
                row.data = Vec::new();
            }
            Err(e) => failed = Some(e),
        }
    });
    match failed {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Visit every mask row a stored command carries.
fn for_each_mask_row(cmd: &mut StoredCommand, f: &mut dyn FnMut(&mut MaskRow)) {
    match cmd {
        StoredCommand::AcceptMask { mask } => f(mask),
        StoredCommand::RestoreMaskRow { row } => f(row),
        StoredCommand::RestoreObservations { masks, .. }
        | StoredCommand::RestoreTrack { masks, .. } => masks.iter_mut().for_each(&mut *f),
        StoredCommand::Batch { parts } => {
            for part in parts {
                for_each_mask_row(part, f);
            }
        }
        _ => {}
    }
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
        &format!("INSERT INTO edits ({EDIT_COLS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)"),
        params![
            seq,
            serde_json::to_string(&externalize_masks(conn, edit.forward)?)
                .map_err(|e| corrupt(format!("serialize forward: {e}")))?,
            edit.base.0 as i64,
            edit.resulting.0 as i64,
            now_ms,
            serde_json::to_string(&externalize_masks(conn, edit.inverse)?)
                .map_err(|e| corrupt(format!("serialize inverse: {e}")))?,
            edit.prev_live_top,
            EDIT_FORMAT_VERSION,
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

/// Executes `forward`, recording what it (and its `inverse`, when given)
/// touches into `footprint`. Ids named without their track resolve against
/// the state before AND after execution.
fn execute_tracked(
    tx: &Connection,
    forward: &StoredCommand,
    inverse: Option<&StoredCommand>,
    rev: RevisionId,
    footprint: &mut FootprintCollector,
) -> ProjectResult<Effects> {
    footprint.collect(forward);
    if let Some(inverse) = inverse {
        footprint.collect(inverse);
    }
    footprint.resolve(tx)?;
    let effects = execute(tx, forward, rev)?;
    footprint.resolve(tx)?;
    footprint.settle();
    Ok(effects)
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
    let mut footprint = FootprintCollector::default();
    let effects = execute_tracked(tx, &materialized, Some(&inverse), rev, &mut footprint)?;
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
        footprint: footprint.finish(),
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
    let mut footprint = EditFootprint::default();
    for cmd in cmds {
        let outcome = apply_one_user_edit(&tx, cmd, head)?;
        head = outcome.revision;
        created_tracks.extend(outcome.created_tracks);
        created_suppressions.extend(outcome.created_suppressions);
        footprint.merge(&outcome.footprint);
    }
    tx.commit()?;
    Ok(EditOutcome {
        revision: head,
        created_tracks,
        created_suppressions,
        footprint,
    })
}

/// Applies `cmds` as ONE edit: one revision, one edit-log row, one undo
/// step. Parts are materialized, inverted and executed in order against the
/// state the previous parts left, and the stored inverse replays the part
/// inverses in reverse order, so undo is exact even when parts touch the
/// same rows.
pub(crate) fn apply_user_edits_grouped(
    conn: &mut Connection,
    cmds: Vec<EditCommand>,
    expected: RevisionId,
) -> ProjectResult<EditOutcome> {
    let tx = begin(conn)?;
    let head = store::head_revision(&tx)?;
    if head != expected {
        return Err(stale(expected, head));
    }
    if cmds.is_empty() {
        return Ok(EditOutcome {
            revision: head,
            created_tracks: Vec::new(),
            created_suppressions: Vec::new(),
            footprint: EditFootprint::default(),
        });
    }
    let rev = RevisionId(head.0 + 1);
    let live_top_before = store::live_top(&tx)?;
    let mut forwards = Vec::with_capacity(cmds.len());
    let mut inverses = Vec::with_capacity(cmds.len());
    let mut created_tracks = Vec::new();
    let mut created_suppressions = Vec::new();
    let mut footprint = FootprintCollector::default();
    for cmd in cmds {
        let materialized = materialize(&tx, cmd, rev)?;
        let inverse = compute_inverse(&tx, &materialized)?;
        let effects = execute_tracked(&tx, &materialized, Some(&inverse), rev, &mut footprint)?;
        inverses.push(inverse);
        created_tracks.extend(effects.created_tracks);
        created_suppressions.extend(effects.created_suppressions);
        forwards.push(materialized);
    }
    inverses.reverse();
    record_and_finish(
        &tx,
        &PendingEdit {
            forward: &StoredCommand::Batch { parts: forwards },
            inverse: &StoredCommand::Batch { parts: inverses },
            base: head,
            resulting: rev,
            prev_live_top: live_top_before,
            row_becomes_top: true,
        },
        true,
    )?;
    tx.commit()?;
    Ok(EditOutcome {
        revision: rev,
        created_tracks,
        created_suppressions,
        footprint: footprint.finish(),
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
    let forward = parse_stored(&tx, &row.inverse_json, row.format_version)?;
    let inverse = parse_stored(&tx, &row.command_json, row.format_version)?;
    let rev = RevisionId(head.0 + 1);
    let mut footprint = FootprintCollector::default();
    let effects = execute_tracked(&tx, &forward, Some(&inverse), rev, &mut footprint)?;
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
        "INSERT INTO redo_stack (command_json, inverse_json, base_revision, format_version)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            row.command_json,
            row.inverse_json,
            row.base_revision,
            row.format_version
        ],
    )?;
    tx.commit()?;
    Ok(EditOutcome {
        revision: rev,
        created_tracks: effects.created_tracks,
        created_suppressions: effects.created_suppressions,
        footprint: footprint.finish(),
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
            "SELECT entry_id, command_json, inverse_json, format_version FROM redo_stack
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
    let (entry_id, command_json, inverse_json, format) = entry;
    let forward = parse_stored(&tx, &command_json, format)?;
    let inverse = parse_stored(&tx, &inverse_json, format)?;
    let rev = RevisionId(head.0 + 1);
    let live_top_before = store::live_top(&tx)?;
    let mut footprint = FootprintCollector::default();
    let effects = execute_tracked(&tx, &forward, Some(&inverse), rev, &mut footprint)?;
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
        footprint: footprint.finish(),
    })
}

// ---- machine (analysis-internal) edits -------------------------------------

/// Applies `cmds` as analysis-internal changes in ONE transaction: each
/// command is materialized and executed exactly like the user edit of the
/// same kind (identical row effects), but nothing is recorded in the edit
/// log. The head revision, the live undo chain and the redo stack are left
/// untouched, and rows are stamped at the current head - the same contract
/// as analysis ingest. A person's undo therefore never reverts (or steps
/// through) automatic analysis results.
///
/// Any machine write targeting a `(track, frame)` slot referenced by the
/// live undo chain or the redo stack is skipped so stored inverses and
/// redo commands can never collide with machine-written rows. All-or-nothing
/// for the remaining commands: the first failing command rolls the whole
/// group back.
pub(crate) fn apply_machine_edits(
    conn: &mut Connection,
    cmds: Vec<EditCommand>,
) -> ProjectResult<EditOutcome> {
    let tx = begin(conn)?;
    let head = store::head_revision(&tx)?;
    let protected = history_protected(&tx)?;
    let mut created_tracks = Vec::new();
    let mut created_suppressions = Vec::new();
    let mut footprint = FootprintCollector::default();
    for cmd in cmds {
        let cmd = match cmd {
            EditCommand::AddObservation { track, frame, .. }
                if protected.frames.contains(&(track, frame)) =>
            {
                continue;
            }
            EditCommand::ApplyTrackingPatch {
                track,
                seed,
                mut boxes,
            } => {
                boxes.retain(|b| {
                    !protected
                        .frames
                        .contains(&(track, FrameKey::new(seed.source, b.frame)))
                });
                if boxes.is_empty() {
                    continue;
                }
                EditCommand::ApplyTrackingPatch { track, seed, boxes }
            }
            other => other,
        };
        let materialized = materialize(&tx, cmd, head)?;
        let effects = execute_tracked(&tx, &materialized, None, head, &mut footprint)?;
        created_tracks.extend(effects.created_tracks);
        created_suppressions.extend(effects.created_suppressions);
    }
    tx.commit()?;
    Ok(EditOutcome {
        revision: head,
        created_tracks,
        created_suppressions,
        footprint: footprint.finish(),
    })
}

/// Analysis-internal [`EditCommand::MergeTracks`]: identical row effects
/// (observations, suppressions, session map, end status), applied as a
/// machine edit (see [`apply_machine_edits`]).
///
/// A machine change is not on the undo stack, so every inverse already
/// recorded there must keep applying afterwards. A merge deletes `source`
/// and moves rows onto `target`, which would void recorded inverses that
/// touch either track; it is therefore refused with
/// [`ProjectError::InvalidEdit`] when the live undo chain or the redo stack
/// refers to `target` or `source` (a track the person has worked on stays
/// their call to merge).
pub(crate) fn merge_machine_tracks(
    conn: &mut Connection,
    target: TrackId,
    source: TrackId,
) -> ProjectResult<()> {
    let tx = begin(conn)?;
    let head = store::head_revision(&tx)?;
    let referenced = history_protected(&tx)?.tracks;
    for track in [target, source] {
        if referenced.contains(&track.0) {
            return Err(invalid(format!(
                "track {} is referenced by the undo/redo history",
                track.0
            )));
        }
    }
    let materialized = materialize(&tx, EditCommand::MergeTracks { target, source }, head)?;
    execute(&tx, &materialized, head)?;
    tx.commit()?;
    Ok(())
}

/// Rows and `(track, frame)` slots referenced by the live undo chain or the
/// redo stack. Machine-only operations (reanalysis pruning, tracklet merges,
/// backfill, gap bridging, smoothing) must leave these untouched so user
/// undo/redo always replays cleanly.
#[derive(Default)]
pub(crate) struct HistoryProtected {
    pub(crate) tracks: HashSet<u64>,
    pub(crate) observations: HashSet<i64>,
    pub(crate) frames: HashSet<(TrackId, FrameKey)>,
}

/// Rows a stored command refers to, by kind. Observation and suppression ids
/// are resolved to their current track/frame by [`history_protected`].
#[derive(Default)]
struct HistoryRefs {
    tracks: HashSet<u64>,
    observations: HashSet<i64>,
    suppressions: HashSet<u64>,
    frames: HashSet<(TrackId, FrameKey)>,
}

impl HistoryRefs {
    fn collect(&mut self, cmd: &StoredCommand) {
        match cmd {
            StoredCommand::CreateManualTrack {
                track, obs, frame, ..
            }
            | StoredCommand::AddObservation {
                track, obs, frame, ..
            } => {
                self.tracks.insert(*track);
                self.observations.insert(*obs);
                self.frames.insert((TrackId(*track), *frame));
            }
            StoredCommand::AcceptMask { mask } | StoredCommand::RestoreMaskRow { row: mask } => {
                self.observations.insert(mask.obs_id);
            }
            StoredCommand::SuppressSpan {
                track, suppression, ..
            } => {
                self.tracks.insert(*track);
                self.suppressions.insert(*suppression);
            }
            StoredCommand::SplitTrack { first, second, .. }
            | StoredCommand::MergeTrack { first, second, .. } => {
                self.tracks.insert(*first);
                self.tracks.insert(*second);
            }
            StoredCommand::PropagateGeometry {
                track,
                anchor,
                writes,
                ..
            } => {
                self.tracks.insert(*track);
                self.frames.insert((TrackId(*track), *anchor));
                for w in writes {
                    self.frames
                        .insert((TrackId(*track), FrameKey::new(anchor.source, w.frame)));
                    if let Some(id) = w.new_obs_id {
                        self.observations.insert(id);
                    }
                }
            }
            StoredCommand::InterpolateGeometry {
                track,
                from,
                writes,
            } => {
                self.tracks.insert(*track);
                self.frames.insert((TrackId(*track), *from));
                for w in writes {
                    self.frames.insert((
                        TrackId(*track),
                        FrameKey::new(from.source, FrameIndex(w.frame)),
                    ));
                    if let Some(id) = w.new_obs_id {
                        self.observations.insert(id);
                    }
                }
            }
            StoredCommand::TrackingPatch {
                track,
                seed,
                writes,
                ..
            } => {
                self.tracks.insert(*track);
                self.frames.insert((TrackId(*track), *seed));
                for w in writes {
                    self.frames
                        .insert((TrackId(*track), FrameKey::new(seed.source, w.frame)));
                    if let Some(id) = w.new_obs_id {
                        self.observations.insert(id);
                    }
                }
            }
            StoredCommand::SetObservationGeometry { track, frame, .. }
            | StoredCommand::SetObservationExtent { track, frame, .. } => {
                self.tracks.insert(*track);
                self.frames.insert((TrackId(*track), *frame));
            }
            StoredCommand::DeleteTrack { track }
            | StoredCommand::SetTrackStatus { track, .. }
            | StoredCommand::SetTrackLabel { track, .. } => {
                self.tracks.insert(*track);
            }
            StoredCommand::User(user) => self.collect_user(user),
            StoredCommand::RestoreObservations {
                observations,
                masks,
            } => self.collect_rows(observations, masks),
            StoredCommand::ClearObservations { targets } => {
                for (track, frame) in targets {
                    self.tracks.insert(*track);
                    self.frames.insert((TrackId(*track), *frame));
                }
            }
            StoredCommand::RestoreTrack {
                track,
                observations,
                masks,
                suppressions,
                ..
            } => {
                self.tracks.insert(track.track_id.0);
                self.collect_rows(observations, masks);
                for row in suppressions {
                    self.tracks.insert(row.track.0);
                    self.suppressions.insert(row.suppression_id);
                }
            }
            StoredCommand::RestoreSuppression { row } => {
                self.tracks.insert(row.track.0);
                self.suppressions.insert(row.suppression_id);
            }
            StoredCommand::ClearMask { observation } => {
                self.observations.insert(*observation);
            }
            StoredCommand::Batch { parts } => parts.iter().for_each(|part| self.collect(part)),
        }
    }

    fn collect_rows(&mut self, observations: &[ObsRow], masks: &[MaskRow]) {
        for row in observations {
            self.tracks.insert(row.track.0);
            self.observations.insert(row.obs_id);
            self.frames.insert((row.track, row.frame));
        }
        self.observations.extend(masks.iter().map(|m| m.obs_id));
    }

    fn collect_user(&mut self, cmd: &EditCommand) {
        match cmd {
            EditCommand::CreateManualTrack { .. } => {}
            EditCommand::SetObservationRect { track, frame, .. }
            | EditCommand::AddObservation { track, frame, .. }
            | EditCommand::DeleteObservation { track, frame }
            | EditCommand::AcceptMask { track, frame, .. }
            | EditCommand::RevertMaskToBox { track, frame }
            | EditCommand::ConfirmTrackSeed { track, frame } => {
                self.tracks.insert(track.0);
                self.frames.insert((*track, *frame));
            }
            EditCommand::PropagateGeometry { track, anchor, .. } => {
                self.tracks.insert(track.0);
                self.frames.insert((*track, *anchor));
            }
            EditCommand::InterpolateGeometry { track, from, to }
            | EditCommand::InterpolateGeometryInSpan {
                track, from, to, ..
            } => {
                self.tracks.insert(track.0);
                self.frames.insert((*track, *from));
                self.frames.insert((*track, *to));
            }
            EditCommand::ApplyTrackingPatch { track, seed, boxes } => {
                self.tracks.insert(track.0);
                self.frames.insert((*track, *seed));
                for b in boxes {
                    self.frames
                        .insert((*track, FrameKey::new(seed.source, b.frame)));
                }
            }
            EditCommand::SplitTrack { track, .. }
            | EditCommand::DeleteTrack { track }
            | EditCommand::TrimTrack { track, .. }
            | EditCommand::SuppressSpan { track, .. }
            | EditCommand::SetTrackLabel { track, .. }
            | EditCommand::SetTrackClass { track, .. } => {
                self.tracks.insert(track.0);
            }
            EditCommand::MergeTracks { target, source } => {
                self.tracks.insert(target.0);
                self.tracks.insert(source.0);
            }
            EditCommand::RemoveSuppression { suppression } => {
                self.suppressions.insert(*suppression);
            }
        }
    }
}

/// Every track, observation id, and `(track, frame)` slot the live undo
/// chain or the redo stack refers to, directly or through an observation /
/// suppression it names (resolved against the current state). Mask payloads
/// are not loaded.
pub(crate) fn history_protected(conn: &Connection) -> ProjectResult<HistoryProtected> {
    let mut refs = HistoryRefs::default();
    let mut seq = store::live_top(conn)?;
    while seq > 0 {
        let row = load_edit_row(conn, seq)?;
        refs.collect(&decode_stored_json(&row.command_json, row.format_version)?);
        refs.collect(&decode_stored_json(&row.inverse_json, row.format_version)?);
        seq = row.prev_live_top;
    }
    let mut stmt =
        conn.prepare("SELECT command_json, inverse_json, format_version FROM redo_stack")?;
    let redo = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    for (command, inverse, format) in redo {
        refs.collect(&decode_stored_json(&command, format)?);
        refs.collect(&decode_stored_json(&inverse, format)?);
    }
    let mut tracks = refs.tracks;
    let mut frames = refs.frames;
    for &obs in &refs.observations {
        let owner: Option<(i64, i64, i64)> = conn
            .query_row(
                "SELECT track_id, source_id, frame_index FROM observations WHERE obs_id = ?1",
                params![obs],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        if let Some((track_id, source_id, frame_index)) = owner {
            let tid = TrackId(track_id as u64);
            tracks.insert(tid.0);
            frames.insert((
                tid,
                FrameKey::new(
                    blurcue_domain::SourceId(source_id as u32),
                    FrameIndex(frame_index as u32),
                ),
            ));
        }
    }
    for supp in refs.suppressions {
        let owner: Option<i64> = conn
            .query_row(
                "SELECT track_id FROM suppressions WHERE suppression_id = ?1",
                params![supp as i64],
                |r| r.get(0),
            )
            .optional()?;
        tracks.extend(owner.map(|t| t as u64));
    }
    Ok(HistoryProtected {
        tracks,
        observations: refs.observations,
        frames,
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

    /// A grouped edit is ONE revision and ONE undo step, undo/redo are
    /// exact, and the edit log names mask payloads by hash instead of
    /// carrying them inline.
    #[test]
    fn grouped_masks_undo_in_one_step_and_log_masks_by_reference() {
        let mut guard = make_doc("grouped");
        let doc = &mut guard.doc;
        let base = state(doc);
        let cmds: Vec<EditCommand> = (0..5u32)
            .map(|i| EditCommand::AcceptMask {
                track: TrackId(1),
                frame: key(i),
                mask: test_mask(),
            })
            .collect();
        let outcome = doc.apply_edits_grouped(cmds, base.head).unwrap();
        assert_eq!(
            outcome.revision,
            RevisionId(base.head.0 + 1),
            "one revision"
        );
        let after = state(doc);
        assert_eq!(after.masks.len(), 5);

        // The log row carries no inline mask bytes, only blob keys; the
        // identical payload is stored once.
        let (json, blobs): (String, i64) = doc
            .with_connection(|c| {
                let json: String = c.query_row(
                    "SELECT command_json FROM edits ORDER BY seq DESC LIMIT 1",
                    [],
                    |r| r.get(0),
                )?;
                let blobs: i64 =
                    c.query_row("SELECT COUNT(*) FROM edit_mask_blobs", [], |r| r.get(0))?;
                Ok((json, blobs))
            })
            .unwrap();
        assert!(json.contains("\"blob\""), "{json}");
        assert!(!json.contains("\"data\""), "inline mask data in {json}");
        assert_eq!(blobs, 1, "identical payloads deduplicate");

        doc.undo(doc.head_revision().unwrap()).unwrap();
        assert_eq!(logical(&state(doc)), logical(&base), "one undo removes all");
        doc.redo(doc.head_revision().unwrap()).unwrap();
        assert_eq!(logical(&state(doc)), logical(&after), "redo restores all");
    }

    /// "Refine all boxes to masks" commits thousands of masks as one grouped
    /// edit. The commit must scale linearly: footprint ids resolve once per
    /// part, not once per part for every id collected so far.
    #[test]
    fn grouped_commit_of_thousands_of_masks_is_linear() {
        const FRAMES: u32 = 3000;
        let dir = std::env::temp_dir().join(format!("blurcue-edits-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grouped-many.blurcue");
        let _ = std::fs::remove_file(&path);
        let mut doc = ProjectDocument::create(&path, binding(), &ClassMap::application()).unwrap();
        for i in 0..FRAMES {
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
        let head = doc.head_revision().unwrap();
        let cmds: Vec<EditCommand> = (0..FRAMES)
            .map(|i| EditCommand::AcceptMask {
                track: TrackId(1),
                frame: key(i),
                mask: test_mask(),
            })
            .collect();
        let started = std::time::Instant::now();
        let outcome = doc.apply_edits_grouped(cmds, head).unwrap();
        let elapsed = started.elapsed();
        assert_eq!(outcome.revision, RevisionId(head.0 + 1));
        assert_eq!(outcome.footprint.tracks, vec![TrackId(1)]);
        assert_eq!(state(&doc).masks.len(), FRAMES as usize);
        // Quadratic resolution took tens of seconds here; linear is well
        // under one. Generous bound for slow CI machines.
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "grouped commit of {FRAMES} masks took {elapsed:?}"
        );

        doc.undo(doc.head_revision().unwrap()).unwrap();
        assert!(state(&doc).masks.is_empty(), "one undo removes every mask");
        drop(doc);
        let _ = std::fs::remove_file(&path);
    }

    /// Edit-log rows written before schema v2 carry mask bytes inline and
    /// must keep replaying.
    #[test]
    fn legacy_inline_mask_rows_still_parse() {
        let guard = make_doc("legacy");
        let row = MaskRow::from_roi(MaskId(7), 1, &test_mask(), RevisionId(1)).unwrap();
        let mut legacy =
            serde_json::to_value(StoredCommand::AcceptMask { mask: row.clone() }).unwrap();
        // Old builds always wrote `data`, never `blob`.
        legacy["mask"]["data"] = serde_json::to_value(&row.data).unwrap();
        let parsed = guard
            .doc
            .with_connection(|c| Ok(parse_stored(c, &legacy.to_string(), 1).unwrap()))
            .unwrap();
        assert_eq!(parsed, StoredCommand::AcceptMask { mask: row });
    }
}
