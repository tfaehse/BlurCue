//! What a stored command touches: the [`EditFootprint`] every committed
//! edit (user edit, undo, redo, machine edit) reports, so read models can
//! re-read only the affected tracks.
//!
//! The footprint is derived from the materialized command itself. Undo and
//! redo carry the forward AND inverse payloads, so collecting both covers the
//! pre- and post-edit state. Observation and suppression ids that a command
//! names without their track (mask commands, `RemoveSuppression`) are
//! resolved against the document before and after execution.

use super::*;
use blurcue_domain::EditFootprint;
use std::collections::BTreeSet;

/// Collects the tracks and change kinds of one or more stored commands.
#[derive(Default)]
pub(crate) struct FootprintCollector {
    tracks: BTreeSet<TrackId>,
    observations: BTreeSet<i64>,
    suppression_ids: BTreeSet<u64>,
    track_rows: bool,
    suppressions: bool,
    stale: bool,
}

impl FootprintCollector {
    pub(crate) fn collect(&mut self, cmd: &StoredCommand) {
        match cmd {
            StoredCommand::CreateManualTrack { track, .. } => {
                self.track(*track);
                self.track_rows = true;
            }
            StoredCommand::AddObservation { track, .. }
            | StoredCommand::SetObservationExtent { track, .. } => self.track(*track),
            StoredCommand::AcceptMask { mask } | StoredCommand::RestoreMaskRow { row: mask } => {
                self.observations.insert(mask.obs_id);
            }
            StoredCommand::ClearMask { observation } => {
                self.observations.insert(*observation);
            }
            StoredCommand::SuppressSpan { track, .. } => {
                self.track(*track);
                self.suppressions = true;
            }
            StoredCommand::SplitTrack { first, second, .. }
            | StoredCommand::MergeTrack { first, second, .. } => {
                // Rows, suppressions (incl. stale rows) move between the two.
                self.track(*first);
                self.track(*second);
                self.track_rows = true;
                self.suppressions = true;
                self.stale = true;
            }
            StoredCommand::PropagateGeometry { track, .. }
            | StoredCommand::InterpolateGeometry { track, .. }
            | StoredCommand::TrackingPatch { track, .. }
            | StoredCommand::SetObservationGeometry { track, .. } => {
                self.track(*track);
                self.stale = true;
            }
            StoredCommand::DeleteTrack { track } => {
                self.track(*track);
                self.track_rows = true;
                self.suppressions = true;
                self.stale = true;
            }
            StoredCommand::SetTrackStatus { track, .. }
            | StoredCommand::SetTrackLabel { track, .. } => {
                self.track(*track);
                self.track_rows = true;
            }
            StoredCommand::User(user) => self.collect_user(user),
            StoredCommand::RestoreObservations {
                observations,
                masks,
            } => {
                self.rows(observations, masks);
                self.stale = true;
            }
            StoredCommand::ClearObservations { targets } => {
                for (track, _) in targets {
                    self.track(*track);
                }
                self.stale = true;
            }
            StoredCommand::RestoreTrack {
                track,
                observations,
                masks,
                suppressions,
                ..
            } => {
                self.tracks.insert(track.track_id);
                self.rows(observations, masks);
                for row in suppressions {
                    self.tracks.insert(row.track);
                }
                self.track_rows = true;
                self.suppressions = true;
                self.stale = true;
            }
            StoredCommand::RestoreSuppression { row } => {
                self.tracks.insert(row.track);
                self.suppressions = true;
            }
            StoredCommand::Batch { parts } => parts.iter().for_each(|part| self.collect(part)),
        }
    }

    fn collect_user(&mut self, cmd: &EditCommand) {
        match cmd {
            // Allocating commands are always materialized; listed for
            // exhaustiveness (they name their track where they have one).
            EditCommand::CreateManualTrack { .. } => self.track_rows = true,
            EditCommand::AddObservation { track, .. }
            | EditCommand::AcceptMask { track, .. }
            | EditCommand::RevertMaskToBox { track, .. } => {
                self.tracks.insert(*track);
            }
            EditCommand::SuppressSpan { track, .. } => {
                self.tracks.insert(*track);
                self.suppressions = true;
            }
            EditCommand::SetObservationRect { track, .. }
            | EditCommand::ConfirmTrackSeed { track, .. }
            | EditCommand::DeleteObservation { track, .. }
            | EditCommand::PropagateGeometry { track, .. }
            | EditCommand::InterpolateGeometry { track, .. }
            | EditCommand::InterpolateGeometryInSpan { track, .. }
            | EditCommand::ApplyTrackingPatch { track, .. } => {
                self.tracks.insert(*track);
                self.stale = true;
            }
            EditCommand::TrimTrack { track, .. } => {
                self.tracks.insert(*track);
                self.track_rows = true;
                self.stale = true;
            }
            EditCommand::SetTrackLabel { track, .. } | EditCommand::SetTrackClass { track, .. } => {
                self.tracks.insert(*track);
                self.track_rows = true;
            }
            EditCommand::DeleteTrack { track } | EditCommand::SplitTrack { track, .. } => {
                self.tracks.insert(*track);
                self.track_rows = true;
                self.suppressions = true;
                self.stale = true;
            }
            EditCommand::MergeTracks { target, source } => {
                self.tracks.insert(*target);
                self.tracks.insert(*source);
                self.track_rows = true;
                self.suppressions = true;
                self.stale = true;
            }
            EditCommand::RemoveSuppression { suppression } => {
                self.suppression_ids.insert(*suppression);
                self.suppressions = true;
            }
        }
    }

    fn track(&mut self, track: u64) {
        self.tracks.insert(TrackId(track));
    }

    fn rows(&mut self, observations: &[ObsRow], masks: &[MaskRow]) {
        let restored: BTreeSet<i64> = observations.iter().map(|r| r.obs_id).collect();
        self.tracks.extend(observations.iter().map(|r| r.track));
        // A mask row restored onto an observation the command does not carry
        // names only the observation id.
        self.observations.extend(
            masks
                .iter()
                .map(|m| m.obs_id)
                .filter(|id| !restored.contains(id)),
        );
    }

    /// Resolve the observation and suppression ids collected so far to their
    /// current tracks. Called before AND after execution: an id that exists
    /// on only one side of the edit is still attributed.
    pub(crate) fn resolve(&mut self, conn: &Connection) -> ProjectResult<()> {
        for obs in &self.observations {
            if let Some(row) = store::observation_row_by_id(conn, *obs)? {
                self.tracks.insert(row.track);
            }
        }
        for id in &self.suppression_ids {
            if let Some(row) = store::suppression_row(conn, *id)? {
                self.tracks.insert(row.track);
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> EditFootprint {
        EditFootprint {
            tracks: self.tracks.into_iter().collect(),
            track_rows: self.track_rows,
            suppressions: self.suppressions,
            stale: self.stale,
        }
    }
}
