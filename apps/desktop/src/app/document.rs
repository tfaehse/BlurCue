//! `DocumentView`: the UI's read cache of the open document (project info,
//! tracks, timeline lanes, spans, keyframes, stale coverage, suppressions,
//! presentation times) plus the per-frame caches derived from it.
//!
//! It owns `refresh()` — the one place the cache is re-read from the
//! engine — and the queries that read only this cache (plus the engine for
//! uncached lookups). It never touches playback, selection or dialogs; the
//! app applies the view-side consequences a refresh reports.
//!
//! The cache is incremental: per-track derived data (lane segments, span,
//! keyframes, counts) is kept per track, and a refresh after edits re-reads
//! only the tracks the edits touched (`EngineRuntime::take_document_changes`)
//! in one bulk query. Everything is re-read when the document was opened or
//! reloaded, the analysis generation moved, or the head moved in a way the
//! recorded edits do not explain. A failed query keeps the previous cache
//! and is reported; the next refresh then re-reads everything.

use std::collections::BTreeMap;

use blurcue_domain::{
    ClassId, ClassMap, EditFootprint, MediaTime, NormalizedRect, Observation, ObservationAnchor,
    ObservationOrigin, RevisionId, StaleSpan, Suppression, Track, TrackId,
};
use blurcue_engine::runtime::{
    BridgeResult, DocumentChanges, EngineRuntime, ProjectInfo, SourceInfo, frame_key_at,
};

use crate::ui::mask_inspector::{MaskInspect, MaskQuality};
use crate::ui::models::{LaneSegment, build_lane_segments, track_span};
use crate::ui::timeline::{KeyframeKind, KeyframeMark, TrackLane};

/// Observations of the frame edits bind to, keyed by frame + revision +
/// document so a selection held across UI frames never re-queries SQLite.
struct PlayheadObsCache {
    playhead: u32,
    revision: Option<RevisionId>,
    document_id: Option<String>,
    observations: Vec<Observation>,
}

/// One box the canvas paints: (track, class, rect, has mask, origin).
pub(super) type CanvasBox = (TrackId, ClassId, NormalizedRect, bool, ObservationOrigin);

/// What a `DocumentView::refresh` found; the app applies the view-side
/// consequences (thumbnails, texture, playhead clamp).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Refreshed {
    /// No document is open: the cache was cleared.
    Closed,
    /// The cache was re-read.
    Loaded {
        /// The head revision moved since the last refresh (geometry under
        /// the playhead may have changed).
        revision_changed: bool,
        /// The engine's current frame count (None when unknown).
        frame_count: Option<u64>,
    },
    /// A query failed: the previous cache is kept (never shown as an empty
    /// project) and the next refresh re-reads everything.
    Failed(String),
}

/// What one track contributes to the view, derived from its visible
/// observations.
#[derive(Clone, Debug, Default, PartialEq)]
struct TrackDerived {
    span: Option<(u32, u32)>,
    segments: Vec<LaneSegment>,
    keyframes: Vec<KeyframeMark>,
    obs_count: u32,
    mask_count: u32,
}

impl TrackDerived {
    fn of(obs: &[Observation]) -> Self {
        Self {
            span: track_span(obs),
            segments: build_lane_segments(obs),
            keyframes: obs
                .iter()
                .filter_map(|o| {
                    o.anchor.map(|a| KeyframeMark {
                        frame: o.frame.index.0,
                        kind: match a {
                            ObservationAnchor::Human => KeyframeKind::Human,
                            ObservationAnchor::Detector => KeyframeKind::Detector,
                        },
                    })
                })
                .collect(),
            obs_count: obs.len() as u32,
            mask_count: obs.iter().filter(|o| o.mask.is_some()).count() as u32,
        }
    }
}

/// How much a refresh re-reads.
enum Plan {
    /// Everything (tracks, observations of every track, stale, suppressions,
    /// class map, times).
    Full,
    /// Only what the recorded edits touched.
    Partial(EditFootprint),
    /// Nothing changed since the last refresh.
    Unchanged,
}

/// The document data a refresh read, applied to the view only when every
/// query succeeded.
struct Loaded {
    times: Option<Vec<MediaTime>>,
    tracks: Option<Vec<Track>>,
    stale: Option<Vec<StaleSpan>>,
    suppressions: Option<Vec<Suppression>>,
    class_map: Option<ClassMap>,
    /// Fresh derived data for the re-read tracks; `full` replaces the map.
    derived: BTreeMap<TrackId, TrackDerived>,
    full: bool,
}

pub(super) struct DocumentView {
    pub(super) project: Option<ProjectInfo>,
    pub(super) tracks: Vec<Track>,
    /// Stale-coverage ranges: derived frames whose committed geometry
    /// predates the seed edit they depend on (persisted — survives restart;
    /// a reviewed export refuses them until retrack or undo resolves them).
    pub(super) stale: Vec<StaleSpan>,
    pub(super) suppressions: Vec<Suppression>,
    pub(super) times: Vec<MediaTime>,
    pub(super) class_map: ClassMap,
    pub(super) lanes: Vec<TrackLane>,
    pub(super) spans: Vec<(TrackId, Option<(u32, u32)>)>,
    pub(super) geometry_obs_count: u32,
    pub(super) geometry_mask_count: u32,
    pub(super) cached_revision: Option<RevisionId>,
    cached_playhead_obs: Option<PlayheadObsCache>,
    cached_mask_inspect: Option<(blurcue_domain::MaskId, MaskInspect)>,
    /// Published analysis generations for the open document (0 = Auto-
    /// annotate never ran). Distinguishes "analysis hasn't run" from
    /// "analysis finished with no flagged spans" and picks the export
    /// route default.
    pub(super) analysis_generation: u64,
    /// Keyframe marks per track (refreshed with the document cache): the
    /// timeline lane and prev/next navigation read these.
    pub(super) keyframes: Vec<(TrackId, Vec<KeyframeMark>)>,
    /// Per-track derived data the public vectors are assembled from.
    derived: BTreeMap<TrackId, TrackDerived>,
    /// Document the cache was read from.
    loaded_document: Option<String>,
    /// A refresh failed after draining the runtime's change record: the
    /// next refresh re-reads everything.
    needs_full: bool,
    /// Full re-reads so far (tests prove refreshes stay incremental).
    full_reads: u64,
}

impl Default for DocumentView {
    fn default() -> Self {
        Self {
            project: None,
            tracks: Vec::new(),
            stale: Vec::new(),
            suppressions: Vec::new(),
            times: Vec::new(),
            class_map: ClassMap::application(),
            lanes: Vec::new(),
            spans: Vec::new(),
            geometry_obs_count: 0,
            geometry_mask_count: 0,
            cached_revision: None,
            cached_playhead_obs: None,
            cached_mask_inspect: None,
            analysis_generation: 0,
            keyframes: Vec::new(),
            derived: BTreeMap::new(),
            loaded_document: None,
            needs_full: false,
            full_reads: 0,
        }
    }
}

impl DocumentView {
    /// Bring the cache up to date with the engine: re-read only what the
    /// edits since the last refresh touched, or everything when the
    /// document changed in a way they do not explain.
    pub(super) fn refresh(&mut self, bridge: &mut EngineRuntime) -> Refreshed {
        let Ok(rev) = bridge.head_revision() else {
            self.project = None;
            self.tracks.clear();
            self.lanes.clear();
            self.spans.clear();
            self.keyframes.clear();
            self.derived.clear();
            self.stale.clear();
            self.suppressions.clear();
            self.times.clear();
            self.cached_revision = None;
            self.loaded_document = None;
            self.needs_full = false;
            // Drop whatever was recorded for the closed document.
            bridge.take_document_changes();
            return Refreshed::Closed;
        };
        let changes = bridge.take_document_changes();
        let bridge = &*bridge;
        let project = bridge.project().cloned();
        let document = project.as_ref().map(|p| p.document_id.clone());
        // Frame count may grow while the background index runs or when
        // analysis ingests.
        let frame_count = bridge.frame_count().ok();
        let revision_changed = self.cached_revision != Some(rev);
        let loaded = bridge.analysis_generation().and_then(|generation| {
            let plan = self.plan(rev, document.as_deref(), generation, changes);
            self.load(bridge, plan, frame_count)
                .map(|loaded| (generation, loaded))
        });
        let (generation, loaded) = match loaded {
            Ok(ok) => ok,
            Err(e) => {
                self.needs_full = true;
                return Refreshed::Failed(e.to_string());
            }
        };
        self.apply(loaded);
        self.project = project;
        if let (Some(info), Some(count)) = (self.project.as_mut(), frame_count) {
            info.frame_count = count;
        }
        self.loaded_document = document;
        self.needs_full = false;
        self.cached_revision = Some(rev);
        self.analysis_generation = generation;
        // Geometry may have changed under the playhead: the per-frame cache
        // is re-read — but only when the revision actually moved.
        if revision_changed {
            self.cached_playhead_obs = None;
        }
        Refreshed::Loaded {
            revision_changed,
            frame_count,
        }
    }

    /// How much to re-read: incremental only when the recorded edits take
    /// the cached revision of the same document exactly to `head`.
    fn plan(
        &self,
        head: RevisionId,
        document: Option<&str>,
        generation: u64,
        changes: DocumentChanges,
    ) -> Plan {
        let same_document = self.cached_revision.is_some()
            && !self.needs_full
            && self.loaded_document.as_deref() == document
            && self.analysis_generation == generation;
        if !same_document {
            return Plan::Full;
        }
        match changes {
            DocumentChanges::Everything => Plan::Full,
            DocumentChanges::Nothing if self.cached_revision == Some(head) => Plan::Unchanged,
            DocumentChanges::Edits {
                base,
                head: last,
                footprint,
            } if self.cached_revision == Some(base) && last == head => Plan::Partial(footprint),
            // The head moved without (or beyond) recorded edits: another
            // writer committed (e.g. a batch job's own session).
            _ => Plan::Full,
        }
    }

    /// Run the queries a plan needs. Nothing is applied here, so a failure
    /// leaves the previous cache intact.
    fn load(
        &self,
        bridge: &EngineRuntime,
        plan: Plan,
        frame_count: Option<u64>,
    ) -> BridgeResult<Loaded> {
        // Times only change with the index (growth, rebuild) or a reload.
        let times_stale = frame_count.is_some_and(|c| c != self.times.len() as u64);
        let mut loaded = Loaded {
            times: None,
            tracks: None,
            stale: None,
            suppressions: None,
            class_map: None,
            derived: BTreeMap::new(),
            full: false,
        };
        match plan {
            Plan::Full => {
                loaded.times = Some(bridge.presentation_times()?);
                let tracks = bridge.tracks()?;
                loaded.stale = Some(bridge.stale_spans()?);
                loaded.suppressions = Some(bridge.suppressions()?);
                loaded.class_map = Some(bridge.class_map()?);
                let all = bridge.observations_for_tracks(None)?;
                loaded.derived = tracks
                    .iter()
                    .map(|t| {
                        let obs = all.get(&t.id).map(Vec::as_slice).unwrap_or(&[]);
                        (t.id, TrackDerived::of(obs))
                    })
                    .collect();
                loaded.tracks = Some(tracks);
                loaded.full = true;
                return Ok(loaded);
            }
            Plan::Unchanged => {}
            Plan::Partial(footprint) => {
                if footprint.track_rows {
                    loaded.tracks = Some(bridge.tracks()?);
                }
                if footprint.stale {
                    loaded.stale = Some(bridge.stale_spans()?);
                }
                if footprint.suppressions {
                    loaded.suppressions = Some(bridge.suppressions()?);
                }
                let tracks = loaded.tracks.as_ref().unwrap_or(&self.tracks);
                // Touched tracks, plus any listed track never derived.
                let mut affected: Vec<TrackId> = tracks
                    .iter()
                    .map(|t| t.id)
                    .filter(|id| footprint.touches(*id) || !self.derived.contains_key(id))
                    .collect();
                affected.sort_unstable();
                if !affected.is_empty() {
                    let fresh = bridge.observations_for_tracks(Some(&affected))?;
                    loaded.derived = affected
                        .into_iter()
                        .map(|id| {
                            let obs = fresh.get(&id).map(Vec::as_slice).unwrap_or(&[]);
                            (id, TrackDerived::of(obs))
                        })
                        .collect();
                }
            }
        }
        if times_stale {
            loaded.times = Some(bridge.presentation_times()?);
        }
        Ok(loaded)
    }

    /// Store what a refresh read and re-assemble the per-track vectors.
    fn apply(&mut self, loaded: Loaded) {
        if let Some(times) = loaded.times {
            self.times = times;
        }
        if let Some(tracks) = loaded.tracks {
            self.tracks = tracks;
        }
        if let Some(stale) = loaded.stale {
            self.stale = stale;
        }
        if let Some(suppressions) = loaded.suppressions {
            self.suppressions = suppressions;
        }
        if let Some(class_map) = loaded.class_map {
            self.class_map = class_map;
        }
        if loaded.full {
            self.full_reads += 1;
            self.derived = loaded.derived;
        } else {
            self.derived.extend(loaded.derived);
            let live: std::collections::BTreeSet<TrackId> =
                self.tracks.iter().map(|t| t.id).collect();
            self.derived.retain(|id, _| live.contains(id));
        }
        self.rebuild_track_views();
    }

    /// Lanes, spans, keyframes and counts in track order, from `derived`.
    fn rebuild_track_views(&mut self) {
        let empty = TrackDerived::default();
        let mut spans = Vec::with_capacity(self.tracks.len());
        let mut lanes = Vec::with_capacity(self.tracks.len());
        let mut keyframes = Vec::with_capacity(self.tracks.len());
        let mut obs_count = 0u32;
        let mut mask_count = 0u32;
        for t in &self.tracks {
            let d = self.derived.get(&t.id).unwrap_or(&empty);
            obs_count = obs_count.saturating_add(d.obs_count);
            mask_count = mask_count.saturating_add(d.mask_count);
            spans.push((t.id, d.span));
            lanes.push(TrackLane {
                track_id: t.id,
                class_name: self.class_map.name(t.class).unwrap_or("unknown").to_owned(),
                origin: t.origin,
                active: t.is_active(),
                segments: d.segments.clone(),
            });
            keyframes.push((t.id, d.keyframes.clone()));
        }
        self.spans = spans;
        self.lanes = lanes;
        self.keyframes = keyframes;
        self.geometry_obs_count = obs_count;
        self.geometry_mask_count = mask_count;
    }

    /// Lightweight update for `IndexPoll::Grew`: re-reads the presentation
    /// times and frame count only (no track/observation queries). Returns
    /// the new frame count, or None when no document is open.
    pub(super) fn refresh_index_only(&mut self, bridge: &EngineRuntime) -> Option<u64> {
        let project = self.project.as_mut()?;
        match bridge.presentation_times() {
            Ok(times) => self.times = times,
            // Keep the times already shown; the next beat retries.
            Err(e) => log::warn!("re-reading presentation times failed: {e}"),
        }
        let count = bridge
            .frame_count()
            .unwrap_or(self.times.len() as u64)
            .max(self.times.len() as u64);
        project.frame_count = count;
        Some(count)
    }

    pub(super) fn frame_count(&self) -> u64 {
        self.project.as_ref().map(|p| p.frame_count).unwrap_or(0)
    }

    pub(super) fn frame_count_u32(&self) -> u32 {
        self.frame_count().min(u32::MAX as u64) as u32
    }

    pub(super) fn source_info(&self) -> Option<&SourceInfo> {
        self.project.as_ref().map(|p| &p.source)
    }

    pub(super) fn media_time_at(&self, index: u32) -> Option<MediaTime> {
        self.times.get(index as usize).copied()
    }

    /// The open document's id (None when nothing is open).
    pub(super) fn document_id(&self) -> Option<&str> {
        self.project.as_ref().map(|p| p.document_id.as_str())
    }

    /// Whether an async job result's pin still matches: the same document
    /// is open AND the head revision is exactly the base the job started
    /// from. Any edit, undo/redo, deletion or project switch in between
    /// makes the result stale — it is dropped, never applied.
    pub(super) fn result_pin_matches(&self, document_id: &str, base_revision: u64) -> bool {
        let Some(project) = self.project.as_ref() else {
            return false;
        };
        project.document_id == document_id && project.head_revision.0 == base_revision
    }

    /// Display label of the currently open project (job history + receipts
    /// attribute finished work to THIS, captured at job start).
    pub(super) fn project_label(&self) -> Option<String> {
        self.project.as_ref().map(|p| {
            p.path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| p.path.display().to_string())
        })
    }

    /// Observations on `frame` (the frame edits bind to), cached per frame,
    /// revision and document.
    pub(super) fn observations_at(&mut self, bridge: &EngineRuntime, frame: u32) -> &[Observation] {
        let rev = self.cached_revision;
        let doc_id = self.document_id();
        let hit = self.cached_playhead_obs.as_ref().is_some_and(|c| {
            c.playhead == frame && c.revision == rev && c.document_id.as_deref() == doc_id
        });
        if !hit {
            let obs = bridge
                .observations_at(frame_key_at(frame))
                .unwrap_or_default();
            self.cached_playhead_obs = Some(PlayheadObsCache {
                playhead: frame,
                revision: rev,
                document_id: doc_id.map(str::to_owned),
                observations: obs,
            });
        }
        self.cached_playhead_obs
            .as_ref()
            .map(|c| c.observations.as_slice())
            .unwrap_or(&[])
    }

    /// Mask-inspector payload for `track` on `frame`: cached by immutable
    /// `MaskId` so holding a selection never queries SQLite on every UI
    /// frame.
    pub(super) fn mask_inspector_payload(
        &mut self,
        bridge: &EngineRuntime,
        track: TrackId,
        frame: u32,
    ) -> Option<MaskInspect> {
        let (id, score) = {
            let o = self
                .observations_at(bridge, frame)
                .iter()
                .find(|o| o.track == track)?;
            (o.mask?, o.score)
        };
        if let Some((cached_id, inspect)) = &self.cached_mask_inspect {
            if *cached_id == id {
                return Some(inspect.clone());
            }
        }
        let mask = bridge.mask(id).ok().flatten()?;
        let inspect = MaskInspect {
            mask,
            quality: match score {
                Some(s) => MaskQuality::Verified(s),
                None => MaskQuality::Unknown,
            },
        };
        self.cached_mask_inspect = Some((id, inspect.clone()));
        Some(inspect)
    }

    /// The boxes the canvas paints on `frame`: hidden tracks skipped, each
    /// box classed by its track (`fallback_class` for an unknown track).
    pub(super) fn canvas_observations(
        &mut self,
        bridge: &EngineRuntime,
        frame: u32,
        hidden: &[TrackId],
        fallback_class: ClassId,
    ) -> Vec<CanvasBox> {
        self.observations_at(bridge, frame);
        let obs = self
            .cached_playhead_obs
            .as_ref()
            .map(|c| c.observations.as_slice())
            .unwrap_or(&[]);
        obs.iter()
            .filter(|o| !hidden.contains(&o.track))
            .map(|o| {
                let class = self
                    .tracks
                    .iter()
                    .find(|t| t.id == o.track)
                    .map(|t| t.class)
                    .unwrap_or(fallback_class);
                (o.track, class, o.rect, o.mask.is_some(), o.origin)
            })
            .collect()
    }

    /// Manual anchor frames of a track (derived from cached `keyframes` so
    /// opening the Propagate dialog never queries SQLite every UI frame).
    pub(super) fn manual_anchor_frames(&self, track: TrackId) -> Vec<u32> {
        self.keyframes
            .iter()
            .find(|(t, _)| *t == track)
            .map(|(_, marks)| {
                marks
                    .iter()
                    .filter(|m| m.kind == KeyframeKind::Human)
                    .map(|m| m.frame)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The track's last geometry frame (default end-frame extent for the
    /// propagate dialog): the ended cap or the newest observation, else
    /// `fallback`.
    pub(super) fn track_last_frame(&self, track: TrackId, fallback: u32) -> u32 {
        let end = self
            .tracks
            .iter()
            .find(|t| t.id == track)
            .and_then(|t| t.end_frame())
            .map(|f| f.0);
        // The cached span's upper end is the newest visible observation.
        let last_obs = self.span_of(track).map(|(_, last)| last);
        end.max(last_obs).unwrap_or(fallback)
    }

    /// Nearest observation frame of `track` to `target` (propagation
    /// anchor: exact hit preferred, else the closest below).
    pub(super) fn nearest_anchor_frame(
        &self,
        bridge: &EngineRuntime,
        track: TrackId,
        target: u32,
    ) -> Option<u32> {
        match bridge.observations_for_track(track) {
            Ok(rows) => nearest_obs_frame(&rows, target),
            Err(e) => {
                log::warn!("nearest anchor lookup for track {} failed: {e:?}", track.0);
                None
            }
        }
    }

    /// The previous/next protected keyframe from `playhead`: scoped to
    /// `track` when one is given, otherwise across every track.
    pub(super) fn keyframe_target(
        &self,
        track: Option<TrackId>,
        playhead: u32,
        forward: bool,
    ) -> Option<u32> {
        let mut frames: Vec<u32> = match track {
            Some(track) => self
                .keyframes
                .iter()
                .find(|(t, _)| *t == track)
                .map(|(_, marks)| marks.iter().map(|m| m.frame).collect())
                .unwrap_or_default(),
            None => self
                .keyframes
                .iter()
                .flat_map(|(_, marks)| marks.iter().map(|m| m.frame))
                .collect(),
        };
        frames.sort_unstable();
        frames.dedup();
        if forward {
            frames.iter().copied().find(|f| *f > playhead)
        } else {
            frames.iter().rev().copied().find(|f| *f < playhead)
        }
    }

    /// The next/previous stale-coverage span from `playhead` (wrapping),
    /// falling back to the next/previous track entrance when no stale spans
    /// exist. None when there is nothing to jump to.
    pub(super) fn issue_target(&self, playhead: u32, forward: bool) -> Option<(u32, TrackId)> {
        if !self.stale.is_empty() {
            let mut entries: Vec<(u32, TrackId)> =
                self.stale.iter().map(|s| (s.from.0, s.track)).collect();
            entries.sort_by_key(|(f, t)| (*f, t.0));
            entries.dedup();
            let chosen = wrap_pick(&entries, playhead, forward);
            if chosen.is_some() {
                return chosen;
            }
        }
        // Fallback: next/previous track entrance across all tracks.
        let mut entrances: Vec<(u32, TrackId)> = self
            .spans
            .iter()
            .filter_map(|(t, span)| span.map(|(lo, _)| (lo, *t)))
            .collect();
        entrances.sort_by_key(|(f, t)| (*f, t.0));
        wrap_pick(&entrances, playhead, forward)
    }

    /// The span (first, last) of `track`, if it has geometry.
    pub(super) fn span_of(&self, track: TrackId) -> Option<(u32, u32)> {
        self.spans
            .iter()
            .find(|(t, _)| *t == track)
            .and_then(|(_, s)| *s)
    }

    /// Document switch: the next refresh counts as a revision change and
    /// the mask-inspector cache is dropped.
    pub(super) fn forget_revision(&mut self) {
        self.cached_revision = None;
        self.cached_mask_inspect = None;
    }
}

/// The first entry strictly after (forward) / before (backward) `playhead`,
/// wrapping to the first / last entry. `entries` must be sorted by frame.
fn wrap_pick(entries: &[(u32, TrackId)], playhead: u32, forward: bool) -> Option<(u32, TrackId)> {
    if forward {
        entries
            .iter()
            .copied()
            .find(|(f, _)| *f > playhead)
            .or_else(|| entries.first().copied())
    } else {
        entries
            .iter()
            .rev()
            .copied()
            .find(|(f, _)| *f < playhead)
            .or_else(|| entries.last().copied())
    }
}

/// Nearest observation frame to `target`: the exact frame, else the closest
/// observation below it, else the closest above.
pub fn nearest_obs_frame(observations: &[Observation], target: u32) -> Option<u32> {
    let mut below: Option<u32> = None;
    let mut above: Option<u32> = None;
    for o in observations {
        let i = o.frame.index.0;
        if i == target {
            return Some(i);
        }
        if i < target {
            below = Some(match below {
                Some(b) => b.max(i),
                None => i,
            });
        } else {
            above = Some(match above {
                Some(a) => a.min(i),
                None => i,
            });
        }
    }
    below.or(above)
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)] // tests tweak one field at a time
mod tests {
    use super::*;
    use blurcue_domain::{FrameIndex, FrameKey, SourceId};

    fn obs_at(i: u32) -> Observation {
        Observation {
            track: TrackId(1),
            frame: FrameKey::new(SourceId(1), FrameIndex(i)),
            rect: Default::default(),
            origin: ObservationOrigin::Detection,
            score: None,
            mask: None,
            generation: 1,
            revision: RevisionId(0),
            anchor: None,
            anchor_criterion: None,
            extent: None,
        }
    }

    fn mark(frame: u32, kind: KeyframeKind) -> KeyframeMark {
        KeyframeMark { frame, kind }
    }

    #[test]
    fn nearest_anchor_prefers_exact_then_below_then_above() {
        let obs = vec![obs_at(10), obs_at(20), obs_at(30)];
        assert_eq!(nearest_obs_frame(&obs, 20), Some(20));
        assert_eq!(nearest_obs_frame(&obs, 25), Some(20));
        assert_eq!(nearest_obs_frame(&obs, 5), Some(10));
        assert_eq!(nearest_obs_frame(&obs, 100), Some(30));
        assert_eq!(nearest_obs_frame(&[], 5), None);
    }

    #[test]
    fn keyframe_target_is_scoped_to_the_track_and_never_wraps() {
        let mut doc = DocumentView::default();
        doc.keyframes = vec![
            (
                TrackId(1),
                vec![
                    mark(10, KeyframeKind::Human),
                    mark(30, KeyframeKind::Detector),
                ],
            ),
            (TrackId(2), vec![mark(20, KeyframeKind::Human)]),
        ];
        assert_eq!(doc.keyframe_target(None, 10, true), Some(20));
        assert_eq!(doc.keyframe_target(Some(TrackId(1)), 10, true), Some(30));
        assert_eq!(doc.keyframe_target(Some(TrackId(1)), 30, true), None);
        assert_eq!(doc.keyframe_target(None, 25, false), Some(20));
        assert_eq!(doc.keyframe_target(Some(TrackId(3)), 0, true), None);
        assert_eq!(doc.manual_anchor_frames(TrackId(1)), vec![10]);
    }

    #[test]
    fn issue_target_prefers_stale_spans_then_track_entrances_and_wraps() {
        let mut doc = DocumentView::default();
        doc.spans = vec![
            (TrackId(1), Some((5, 50))),
            (TrackId(2), Some((40, 90))),
            (TrackId(3), None),
        ];
        // No stale spans: track entrances, wrapping at either end.
        assert_eq!(doc.issue_target(10, true), Some((40, TrackId(2))));
        assert_eq!(doc.issue_target(40, true), Some((5, TrackId(1))));
        assert_eq!(doc.issue_target(5, false), Some((40, TrackId(2))));
        // Stale spans win over entrances.
        doc.stale = vec![StaleSpan {
            track: TrackId(1),
            from: blurcue_domain::FrameIndex(60),
            to: blurcue_domain::FrameIndex(70),
        }];
        assert_eq!(doc.issue_target(10, true), Some((60, TrackId(1))));
        assert_eq!(doc.issue_target(80, true), Some((60, TrackId(1))));
        // Nothing at all.
        let empty = DocumentView::default();
        assert_eq!(empty.issue_target(0, true), None);
    }
    // ---- incremental refresh ----------------------------------------------

    use blurcue_domain::{EditCommand, FrameSpan, TrackingPatchBox};
    use blurcue_engine::runtime::IndexPoll;

    fn fixture() -> std::path::PathBuf {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/clips/cfr30_silent.mp4");
        assert!(p.is_file(), "fixture missing: {}", p.display());
        p
    }

    fn rect(x: f32) -> NormalizedRect {
        NormalizedRect::new(x, 0.3, 0.2, 0.2).unwrap()
    }

    fn key(i: u32) -> FrameKey {
        FrameKey::new(SourceId(1), FrameIndex(i))
    }

    /// Everything a refresh shows.
    fn shown(doc: &DocumentView) -> impl PartialEq + std::fmt::Debug {
        (
            (
                doc.project.clone(),
                doc.tracks.clone(),
                doc.stale.clone(),
                doc.suppressions.clone(),
                doc.times.clone(),
            ),
            (
                doc.lanes.clone(),
                doc.spans.clone(),
                doc.keyframes.clone(),
                doc.geometry_obs_count,
                doc.geometry_mask_count,
                doc.cached_revision,
                doc.analysis_generation,
                doc.class_map.names().to_vec(),
            ),
        )
    }

    /// After every edit, undo and redo, the incrementally refreshed view
    /// equals a view read from scratch; untouched tracks are never re-read
    /// (their derived data is carried over, not recomputed).
    #[test]
    fn incremental_refresh_equals_full_refresh() {
        let work = std::env::temp_dir().join(format!("blurcue-readmodel-{}", std::process::id()));
        std::fs::create_dir_all(&work).unwrap();
        let project = work.join("readmodel.blurcue");
        let _ = std::fs::remove_file(&project);
        let mut bridge = EngineRuntime::with_user_dirs(blurcue_engine::resources::UserDirs::at(
            work.join("user-root"),
        ));
        bridge
            .create_project_for_video(&fixture(), &project)
            .expect("open video");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while bridge.poll_index() != IndexPoll::Completed {
            assert!(std::time::Instant::now() < deadline, "indexing timed out");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let mut live = DocumentView::default();
        assert!(matches!(
            live.refresh(&mut bridge),
            Refreshed::Loaded { .. }
        ));
        assert!(!live.times.is_empty(), "index read");
        assert_eq!(live.full_reads, 1, "opening reads everything once");

        let check = |live: &mut DocumentView, bridge: &mut EngineRuntime, what: &str| {
            assert!(
                matches!(live.refresh(bridge), Refreshed::Loaded { .. }),
                "{what}"
            );
            let mut full = DocumentView::default();
            assert!(matches!(full.refresh(bridge), Refreshed::Loaded { .. }));
            assert_eq!(shown(live), shown(&full), "{what}: incremental == full");
        };
        let edit = |bridge: &mut EngineRuntime, cmd: EditCommand| {
            let head = bridge.head_revision().unwrap();
            bridge.apply_edit(cmd, head).expect("edit")
        };

        let a = edit(
            &mut bridge,
            EditCommand::CreateManualTrack {
                frame: key(0),
                class: ClassId(1),
                rect: rect(0.1),
            },
        )
        .created_tracks[0];
        check(&mut live, &mut bridge, "create A");
        let b = edit(
            &mut bridge,
            EditCommand::CreateManualTrack {
                frame: key(2),
                class: ClassId(3),
                rect: rect(0.5),
            },
        )
        .created_tracks[0];
        check(&mut live, &mut bridge, "create B");
        // Several edits between refreshes (one merged change record).
        for f in 1..=8 {
            edit(
                &mut bridge,
                EditCommand::AddObservation {
                    track: a,
                    frame: key(f),
                    rect: rect(0.1),
                    origin: ObservationOrigin::Propagation,
                },
            );
        }
        check(&mut live, &mut bridge, "rows on A");
        // Untouched B keeps its carried-over derived data.
        let b_before = live.derived.get(&b).cloned();
        edit(
            &mut bridge,
            EditCommand::SetObservationRect {
                track: a,
                frame: key(4),
                rect: rect(0.12),
            },
        );
        check(&mut live, &mut bridge, "seed edit (stale)");
        assert_eq!(live.derived.get(&b).cloned(), b_before);
        assert!(!live.stale.is_empty(), "the seed edit left stale coverage");
        edit(
            &mut bridge,
            EditCommand::ApplyTrackingPatch {
                track: a,
                seed: key(4),
                boxes: (5..=6)
                    .map(|f| TrackingPatchBox {
                        frame: FrameIndex(f),
                        rect: rect(0.13),
                        confidence: 0.9,
                    })
                    .collect(),
            },
        );
        check(&mut live, &mut bridge, "patch");
        let supp = edit(
            &mut bridge,
            EditCommand::SuppressSpan {
                track: a,
                span: FrameSpan::new(FrameIndex(2), FrameIndex(3)),
            },
        )
        .created_suppressions[0];
        check(&mut live, &mut bridge, "suppress");
        edit(
            &mut bridge,
            EditCommand::SetTrackLabel {
                track: b,
                label: "plate".into(),
            },
        );
        check(&mut live, &mut bridge, "label");
        let head = bridge.head_revision().unwrap();
        let undone = bridge.undo(head).expect("undo");
        assert!(undone.footprint.touches(b));
        check(&mut live, &mut bridge, "undo label");
        bridge.redo(undone.revision).expect("redo");
        check(&mut live, &mut bridge, "redo label");
        edit(
            &mut bridge,
            EditCommand::RemoveSuppression { suppression: supp },
        );
        check(&mut live, &mut bridge, "remove suppression");
        let c = edit(
            &mut bridge,
            EditCommand::SplitTrack {
                track: a,
                at: FrameIndex(5),
            },
        )
        .created_tracks[0];
        check(&mut live, &mut bridge, "split");
        edit(
            &mut bridge,
            EditCommand::MergeTracks {
                target: a,
                source: c,
            },
        );
        check(&mut live, &mut bridge, "merge");
        edit(&mut bridge, EditCommand::DeleteTrack { track: b });
        check(&mut live, &mut bridge, "delete");
        for _ in 0..3 {
            let head = bridge.head_revision().unwrap();
            bridge.undo(head).expect("undo");
        }
        check(&mut live, &mut bridge, "three undos");
        // Nothing changed: an unchanged refresh keeps the view as is.
        check(&mut live, &mut bridge, "no change");
        assert_eq!(
            live.full_reads, 1,
            "every refresh after opening was incremental"
        );
        // A head move the runtime did not record (another writer) or a
        // reload falls back to a full read.
        live.cached_revision = Some(RevisionId(0));
        check(&mut live, &mut bridge, "unexplained head");
        assert_eq!(live.full_reads, 2);
        let _ = std::fs::remove_dir_all(&work);
    }
}
