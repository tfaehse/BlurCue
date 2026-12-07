//! Automatic backward backfill: fill missed track beginnings after the
//! forward pass.
//!
//! Auto-annotate schedules forward detection/association and backward
//! refinement as ONE job: after the forward generation is ingested, every
//! track whose earliest observation sits after frame 0 gets its missing
//! prefix walked with the existing reverse tracker walk
//! ([`run_tracking_walk`], `WalkDirection::Backward`).
//!
//! Seed policy (well-supported clear seeds only): the earliest observation
//! of the track that carries a detector/human anchor AND enough pixels to
//! seed a reliable template. Suppressions, masks, track ends, other tracks'
//! boxes (identity-merge guard), scene cuts (protected boundaries) and the
//! source start bound the walk — the shared walk machinery already enforces
//! all of these and never writes the document; the accepted prefix comes
//! back and is committed as ONE revision-checked patch per track (the patch
//! materialization re-verifies eligibility, so a stale or racy patch can
//! never overwrite a human edit).
//!
//! Uncertain prefixes are verified, never trusted: a walk that stopped for
//! a suspicious reason (rejected step, view exit, identity merge) is
//! re-tracked FORWARD from its earliest box back to the known anchor, and
//! only frames the verification reproduces (geometry match) are kept. The
//! rest is dropped and reported as a flagged range with the stop reason —
//! uncertain coverage is surfaced, not guessed.
//!
//! Cancellation is checked between tracks and inside every walk; a
//! cancelled job leaves the staging document consistent (patches committed
//! so far stay; the rest of the prefix stays unbackfilled and is reported
//! as cancelled). Memory stays bounded: each walk holds exactly one decoded
//! frame at a time inside `run_tracking_walk`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use blurcue_domain::{
    EditCommand, FrameIndex, FrameKey, NormalizedRect, Observation, ObservationOrigin, SourceId,
    Track, TrackId, TrackingPatchBox,
};
use blurcue_inference::DeviceChoice;
use blurcue_media::SourceReader;
use blurcue_project::ProjectDocument;

use crate::EngineError;
use crate::pipeline::CancelFlag;
use crate::pipeline::retrack::{
    ObservationInfo, OtherTrackBox, TrackSnapshot, WalkDirection, WalkPlan, WalkStop,
    run_tracking_walk_with_reader,
};
use crate::settings::Settings;
use crate::tracking::RecoveryPolicy;

/// Backfill policy, frozen at job start.
#[derive(Clone, Debug)]
pub struct BackfillOptions {
    pub enabled: bool,
    /// Upper bound on walked frames per track. The missing prefix is also
    /// naturally bounded by the source start and the walk's stop rules;
    /// this budget exists so a pathological track cannot dominate a long
    /// job. 0 = no extra bound (walk to the source start).
    pub max_frames_per_track: u32,
    /// Minimum seed box side in source pixels: a smaller box cannot seed a
    /// reliable template (the seed crop would be dominated by context).
    pub min_seed_side_px: f32,
}

impl Default for BackfillOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            max_frames_per_track: 0,
            min_seed_side_px: 8.0,
        }
    }
}

/// Per-track backfill outcome (surfaced in the job report / UI).
#[derive(Clone, Debug)]
pub struct TrackBackfill {
    pub track: TrackId,
    /// The anchored frame the backward walk started from.
    pub seed_frame: u32,
    /// Frames accepted by the backward walk (before verification flagging).
    pub walked: u32,
    /// Frames actually committed (verification may drop an uncertain tail).
    pub committed: u32,
    /// Earliest committed frame (None = nothing backfilled).
    pub first_frame: Option<u32>,
    /// Why the walk stopped.
    pub stop: WalkStop,
    /// Whether the committed prefix was verified by an independent forward
    /// re-track (always true when the walk itself ran to a clean boundary).
    pub verified: bool,
    /// Frames dropped by verification (uncertain coverage), when any.
    pub flagged_range: Option<(u32, u32)>,
    /// Total walk cost including decode, ms.
    pub total_ms: u64,
}

impl TrackBackfill {
    /// Short human-readable reason the backfill stopped where it did.
    pub fn stop_reason_text(&self) -> String {
        match &self.stop {
            WalkStop::MediaBoundary => "reached the start of the video".into(),
            WalkStop::SpanLimit => "frame budget reached".into(),
            WalkStop::NoFrames => "nothing to backfill (seed at frame 0)".into(),
            WalkStop::Cancelled => "cancelled".into(),
            WalkStop::Rejected { frame, reason } => {
                format!("stopped at frame {}: {reason}", frame.0)
            }
            WalkStop::ProtectedKeyframe { frame } => {
                format!("protected keyframe at frame {} kept", frame.0)
            }
            WalkStop::Suppression { frame } => {
                format!("suppressed span starts at frame {}", frame.0)
            }
            WalkStop::TrackEnd { frame } => format!("track ends at frame {}", frame.0),
            WalkStop::MaskedRow { frame } => format!("accepted mask at frame {} kept", frame.0),
            WalkStop::OutOfView { frame } => {
                format!("object left the view at frame {}", frame.0)
            }
            WalkStop::MergedWithTrack { frame, track, iou } => format!(
                "merged with track {} at frame {} (IoU {iou:.2})",
                track.0, frame.0
            ),
            WalkStop::TooSmall { frame } => {
                format!("box below the useful-size floor at frame {}", frame.0)
            }
        }
    }
}

/// Whole-job backfill report.
#[derive(Clone, Debug, Default)]
pub struct BackfillReport {
    pub tracks: Vec<TrackBackfill>,
    pub total_ms: u64,
}

impl BackfillReport {
    pub fn committed_frames(&self) -> u64 {
        self.tracks.iter().map(|t| u64::from(t.committed)).sum()
    }
}

/// Progress callback: (tracks completed, tracks total).
pub type BackfillProgress<'a> = &'a dyn Fn(u64, u64);

/// One track's frozen backfill plan.
struct TrackPlan {
    track: TrackId,
    source_id: SourceId,
    seed_frame: u32,
    seed_rect: NormalizedRect,
    snapshot: TrackSnapshot,
}

/// Run the backward backfill against a staging document (the forward
/// generation is already ingested). Commits one `ApplyTrackingPatch` per
/// track into the SAME document.
///
/// Each track's plan is built FRESH immediately before its walk, so a walk
/// sees every previously committed prefix as other-track geometry and stops
/// at the identity-merge boundary instead of overlapping it (forward and
/// backward claims reconcile through the document, in commit order).
pub fn run_backward_backfill(
    project_path: &Path,
    settings: &Settings,
    options: &BackfillOptions,
    device: DeviceChoice,
    cancel: CancelFlag,
    progress: Option<&BackfillProgress<'_>>,
    trace: Option<&Arc<crate::pipeline::PipelineTrace>>,
) -> Result<BackfillReport, EngineError> {
    let started = Instant::now();
    if !options.enabled {
        return Ok(BackfillReport::default());
    }
    // Box-only mode is a supported state: without a tracking pack there is
    // nothing to walk — skip the pass (the forward generation stands) the
    // same way recovery degrades, instead of failing the job.
    if crate::resources::preferred_tracking_pack().is_none() {
        log::info!("no tracking pack installed; backward backfill skipped (box-only mode)");
        return Ok(BackfillReport::default());
    }
    let mut doc = ProjectDocument::open(project_path)?;
    let source = doc.source()?.clone();
    let presentation_times = doc.presentation_times(SourceId(1))?;
    let tracks = doc.tracks().map_err(EngineError::from)?;
    let (dw, dh) = blurcue_domain::DisplayTransform::new(
        source.orientation,
        source.coded_width,
        source.coded_height,
    )
    .display_size();
    let suppressions: BTreeMap<TrackId, Vec<(u32, u32)>> = doc
        .suppressions()
        .map_err(EngineError::from)?
        .into_iter()
        .fold(BTreeMap::new(), |mut m, s| {
            m.entry(s.track).or_default().push((s.from.0, s.to.0));
            m
        });

    let mut obs_by_track: BTreeMap<TrackId, Vec<Observation>> = BTreeMap::new();
    let mut all_boxes: BTreeMap<u32, Vec<OtherTrackBox>> = BTreeMap::new();
    let mut track_by_id: BTreeMap<TrackId, Track> = BTreeMap::new();
    for track in &tracks {
        let observations = doc.observations_for_track(track.id)?;
        for obs in &observations {
            all_boxes
                .entry(obs.frame.index.0)
                .or_default()
                .push(OtherTrackBox {
                    track: track.id,
                    class: track.class,
                    rect: obs.rect,
                    anchored: obs.anchor.is_some(),
                });
        }
        obs_by_track.insert(track.id, observations);
        track_by_id.insert(track.id, track.clone());
    }

    let candidates =
        find_backfill_candidates(&tracks, &obs_by_track, &suppressions, dw, dh, options);
    let total = candidates.len() as u64;
    if let Some(t) = trace {
        t.backfill_tracks_total.store(total, Ordering::SeqCst);
    }

    let mut report = BackfillReport::default();
    if candidates.is_empty() {
        report.total_ms = started.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let mut reader = SourceReader::open(&source.path)?;
    if !presentation_times.is_empty() {
        let _ = reader.preload_presentation_index(&presentation_times);
    }

    // ONE warm tracker session shared by every walk (and verification walk):
    // opening a verified session costs ~0.7 s (whole-pack digest + ORT
    // init), which dominated the phase when small walks outnumber long
    // ones.
    let mut tracker: Option<blurcue_inference::tracking::UeTrackGraph> = None;

    for (done, track_id) in candidates.iter().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        let Some(track) = track_by_id.get(track_id) else {
            continue;
        };
        let Some(observations) = obs_by_track.get(track_id) else {
            continue;
        };
        let track_supps = suppressions.get(track_id).map(Vec::as_slice).unwrap_or(&[]);
        // Fresh plan from in-memory state + incrementally maintained `all_boxes`
        // so overlapping claims still resolve in walk order without O(K^2) SQL.
        let Some(plan) = build_track_plan(
            track,
            observations,
            track_supps,
            &all_boxes,
            dw,
            dh,
            options,
        ) else {
            continue;
        };
        let receipt = backfill_one_track(
            &mut doc,
            &mut reader,
            &source.path,
            &plan,
            settings,
            options,
            device,
            &mut tracker,
            &mut all_boxes,
            cancel.clone(),
            trace,
        )?;
        log::info!(
            "backfill track {}: {} walked, {} committed, {}",
            plan.track.0,
            receipt.walked,
            receipt.committed,
            receipt.stop_reason_text()
        );
        report.tracks.push(receipt);
        let d = done as u64 + 1;
        if let Some(p) = progress {
            p(d, total);
        }
        if let Some(t) = trace {
            t.backfill_tracks_done.store(d, Ordering::SeqCst);
        }
    }
    report.total_ms = started.elapsed().as_millis() as u64;
    Ok(report)
}

fn is_suppressed_at(suppressions: &[(u32, u32)], frame: u32) -> bool {
    suppressions
        .iter()
        .any(|(from, to)| frame >= *from && frame <= *to)
}

/// Tracks whose earliest anchored, unsuppressed, unmasked observation is
/// big enough to seed a template and sits after frame 0.
fn find_backfill_candidates(
    tracks: &[Track],
    obs_by_track: &BTreeMap<TrackId, Vec<Observation>>,
    suppressions: &BTreeMap<TrackId, Vec<(u32, u32)>>,
    dw: u32,
    dh: u32,
    options: &BackfillOptions,
) -> Vec<TrackId> {
    let side_px = |r: &NormalizedRect| r.w.max(r.h) * dw.max(dh) as f32;
    let mut ids = Vec::new();
    for track in tracks {
        let Some(observations) = obs_by_track.get(&track.id) else {
            continue;
        };
        let supps = suppressions
            .get(&track.id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let seed = observations.iter().find(|obs| {
            obs.anchor.is_some()
                && obs.mask.is_none()
                && !is_suppressed_at(supps, obs.frame.index.0)
                && side_px(&obs.rect) >= options.min_seed_side_px
        });
        if let Some(seed) = seed {
            if seed.frame.index.0 > 0 {
                ids.push(track.id);
            }
        }
    }
    ids
}

/// Build one track's backfill plan from the current in-memory state: own
/// observations, suppressions, end, and every OTHER track's boxes (this
/// includes prefixes committed by earlier walks in this job).
fn build_track_plan(
    track: &Track,
    observations: &[Observation],
    suppressions: &[(u32, u32)],
    all_boxes: &BTreeMap<u32, Vec<OtherTrackBox>>,
    dw: u32,
    dh: u32,
    options: &BackfillOptions,
) -> Option<TrackPlan> {
    if observations.is_empty() {
        return None;
    }
    let source_id = SourceId(1);
    let side_px = |r: &NormalizedRect| r.w.max(r.h) * dw.max(dh) as f32;

    // Seed: the earliest anchored observation with enough pixels; masked or
    // suppressed frames never seed.
    let (seed_frame, seed_rect) = observations.iter().find_map(|obs| {
        let f = obs.frame.index.0;
        (obs.anchor.is_some()
            && obs.mask.is_none()
            && !is_suppressed_at(suppressions, f)
            && side_px(&obs.rect) >= options.min_seed_side_px)
            .then_some((f, obs.rect))
    })?;
    if seed_frame == 0 {
        return None; // beginning already covered
    }

    // Only copy other-track boxes within the candidate's backward window
    // (0..=seed_frame, or capped by max_frames_per_track) instead of cloning
    // the entire video's boxes for every track.
    let min_frame = if options.max_frames_per_track > 0 {
        seed_frame.saturating_sub(options.max_frames_per_track)
    } else {
        0
    };
    let mut others: BTreeMap<u32, Vec<OtherTrackBox>> = BTreeMap::new();
    for (&frame, boxes) in all_boxes.range(min_frame..=seed_frame) {
        let filtered: Vec<OtherTrackBox> = boxes
            .iter()
            .filter(|b| b.track != track.id)
            .cloned()
            .collect();
        if !filtered.is_empty() {
            others.insert(frame, filtered);
        }
    }

    let mut obs_map: BTreeMap<u32, ObservationInfo> = BTreeMap::new();
    for obs in observations {
        obs_map.insert(
            obs.frame.index.0,
            ObservationInfo {
                rect: obs.rect,
                origin: obs.origin,
                anchor: obs.anchor,
                masked: obs.mask.is_some(),
            },
        );
    }
    Some(TrackPlan {
        track: track.id,
        source_id,
        seed_frame,
        seed_rect,
        snapshot: TrackSnapshot {
            track: track.id,
            source: source_id,
            class: track.class,
            observations: obs_map,
            suppressions: suppressions.to_vec(),
            end_frame: track.end_frame().map(|f| f.0),
            others,
        },
    })
}

/// Backward-walk one track's missing prefix, verify an uncertain prefix,
/// and commit the result as one revision-checked patch.
#[allow(clippy::too_many_arguments)]
fn backfill_one_track(
    doc: &mut ProjectDocument,
    reader: &mut SourceReader,
    source_path: &Path,
    plan: &TrackPlan,
    settings: &Settings,
    options: &BackfillOptions,
    device: DeviceChoice,
    tracker: &mut Option<blurcue_inference::tracking::UeTrackGraph>,
    all_boxes: &mut BTreeMap<u32, Vec<OtherTrackBox>>,
    cancel: CancelFlag,
    trace: Option<&Arc<crate::pipeline::PipelineTrace>>,
) -> Result<TrackBackfill, EngineError> {
    let started = Instant::now();
    let budget = match options.max_frames_per_track {
        0 => plan.seed_frame, // at most: walk to the source start
        n => plan.seed_frame.min(n),
    };
    if budget == 0 {
        return Ok(TrackBackfill {
            track: plan.track,
            seed_frame: plan.seed_frame,
            walked: 0,
            committed: 0,
            first_frame: None,
            stop: WalkStop::NoFrames,
            verified: false,
            flagged_range: None,
            total_ms: 0,
        });
    }
    let receipt = run_tracking_walk_with_reader(
        &WalkPlan {
            source: source_path.to_path_buf(),
            track: plan.track,
            source_id: plan.source_id,
            seed_frame: FrameIndex(plan.seed_frame),
            seed_rect: plan.seed_rect,
            direction: WalkDirection::Backward { max_frames: budget },
            snapshot: plan.snapshot.clone(),
            policy: RecoveryPolicy::from_settings(&settings.recovery),
            device,
            // Align acceptance floor with min_seed_side_px so valid small
            // seeded tracks (8–15 px) are not aborted on their very first step.
            min_accept_side_px: Some(options.min_seed_side_px),
            presentation_times: Vec::new(),
        },
        reader,
        warm_tracker(tracker, device)?,
        cancel.clone(),
        trace.map(|t| Arc::clone(&t.backfill_frames)),
    )?;

    // Suspicious stops get an independent forward verification: re-track
    // from the earliest accepted box back to the anchor; keep only frames
    // the verification reproduces.
    let suspicious = matches!(
        receipt.stop,
        WalkStop::Rejected { .. } | WalkStop::OutOfView { .. } | WalkStop::MergedWithTrack { .. }
    );
    let mut accepted: Vec<TrackingPatchBox> = receipt.accepted.clone();
    let mut verified = !suspicious && !accepted.is_empty();
    let mut flagged = None;
    if suspicious && !accepted.is_empty() {
        let earliest = accepted.last().expect("non-empty").clone();
        let span = plan.seed_frame.saturating_sub(earliest.frame.0);
        if span > 0 {
            let mut verify_snapshot = plan.snapshot.clone();
            for b in &accepted {
                verify_snapshot.observations.insert(
                    b.frame.0,
                    ObservationInfo {
                        rect: b.rect,
                        origin: ObservationOrigin::Propagation,
                        anchor: None,
                        masked: false,
                    },
                );
            }
            let verification = run_tracking_walk_with_reader(
                &WalkPlan {
                    source: source_path.to_path_buf(),
                    track: plan.track,
                    source_id: plan.source_id,
                    seed_frame: earliest.frame,
                    seed_rect: earliest.rect,
                    direction: WalkDirection::Forward { max_frames: span },
                    snapshot: verify_snapshot,
                    policy: RecoveryPolicy::from_settings(&settings.recovery),
                    device,
                    min_accept_side_px: Some(options.min_seed_side_px),
                    presentation_times: Vec::new(),
                },
                reader,
                warm_tracker(tracker, device)?,
                cancel.clone(),
                None,
            )?;
            let reached_anchor = matches!(
                verification.stop,
                WalkStop::ProtectedKeyframe { .. } | WalkStop::MediaBoundary
            ) || verification
                .accepted
                .last()
                .is_some_and(|b| b.frame.0 + 1 >= plan.seed_frame);
            let limit = consistency_limit(&accepted, &verification.accepted);
            if reached_anchor && limit == earliest.frame.0 {
                verified = true;
            } else if limit <= earliest.frame.0 {
                flagged = Some((earliest.frame.0, accepted[0].frame.0));
                accepted.clear();
            } else {
                let dropped: Vec<u32> = accepted
                    .iter()
                    .filter(|b| b.frame.0 < limit)
                    .map(|b| b.frame.0)
                    .collect();
                if let (Some(first), Some(last)) = (dropped.first(), dropped.last()) {
                    flagged = Some((*first.min(last), *first.max(last)));
                }
                accepted.retain(|b| b.frame.0 >= limit);
            }
        }
    }

    let first_frame = accepted.last().map(|b| b.frame.0);
    let committed = accepted.len() as u32;
    let stop = receipt.stop.clone();
    let track = plan.track;
    let seed_frame = plan.seed_frame;
    let walked = receipt.walked_frames;

    if cancel.is_cancelled() {
        // The prefix stays unbackfilled; the report says so. The document
        // keeps every patch committed so far — a consistent prior state.
        return Ok(TrackBackfill {
            track,
            seed_frame,
            walked,
            committed: 0,
            first_frame: None,
            stop: WalkStop::Cancelled,
            verified: false,
            flagged_range: flagged,
            total_ms: started.elapsed().as_millis() as u64,
        });
    }
    if !accepted.is_empty() {
        // The patch lands as an edit; unverified prefix frames beyond
        // consistency_limit are left out of `accepted`.
        let head = doc.head_revision().map_err(EngineError::from)?;
        doc.apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: FrameKey::new(plan.source_id, FrameIndex(seed_frame)),
                boxes: accepted.clone(),
            },
            head,
        )?;
        for b in &accepted {
            all_boxes.entry(b.frame.0).or_default().push(OtherTrackBox {
                track,
                class: plan.snapshot.class,
                rect: b.rect,
                anchored: false,
            });
        }
    }

    Ok(TrackBackfill {
        track,
        seed_frame,
        walked,
        committed,
        first_frame,
        stop,
        verified,
        flagged_range: flagged,
        total_ms: started.elapsed().as_millis() as u64,
    })
}

/// The walk produced boxes nearest-the-seed-first; the verification walks
/// forward from the earliest box. Return the earliest frame F such that the
/// CONTIGUOUS run of backfilled boxes from F up to the seed was all
/// reproduced by the verification (IoU >= 0.3) — frames below F are the
/// uncertain tail (a re-track that loses the object early cannot vouch for
/// anything it had to walk through to reach the anchor).
fn consistency_limit(backfilled: &[TrackingPatchBox], verification: &[TrackingPatchBox]) -> u32 {
    let seed_side = backfilled.first().map(|b| b.frame.0 + 1).unwrap_or(0);
    if verification.is_empty() {
        return seed_side;
    }
    let vmap: BTreeMap<u32, NormalizedRect> =
        verification.iter().map(|b| (b.frame.0, b.rect)).collect();
    let mut limit = seed_side;
    for b in backfilled {
        match vmap.get(&b.frame.0) {
            Some(v) if v.iou(&b.rect) >= 0.3 => limit = b.frame.0,
            _ => break,
        }
    }
    limit
}

/// The shared warm tracker session for backfill walks (opened lazily on the
/// first walk; same variant preference as the pipeline: Base preferred,
/// Small fallback). Re-opening the verified session per walk cost ~0.7 s
/// each (whole-pack digest + ORT init) and dominated the phase when short
/// walks outnumbered long ones.
fn warm_tracker(
    tracker: &mut Option<blurcue_inference::tracking::UeTrackGraph>,
    device: DeviceChoice,
) -> Result<&mut blurcue_inference::tracking::UeTrackGraph, EngineError> {
    if tracker.is_none() {
        let (_kind, pack_dir) = crate::resources::preferred_tracking_pack()
            .ok_or_else(|| EngineError::Config("backfill requires a tracking model pack".into()))?;
        *tracker = Some(
            blurcue_inference::tracking::UeTrackGraph::open_verified(&pack_dir, device)
                .map_err(EngineError::from)?,
        );
    }
    Ok(tracker.as_mut().expect("just opened"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_at(frame: u32, x: f32) -> TrackingPatchBox {
        TrackingPatchBox {
            frame: FrameIndex(frame),
            rect: NormalizedRect::new(x, 0.5, 0.05, 0.02).unwrap(),
            confidence: 0.6,
        }
    }

    #[test]
    fn consistency_limit_accepts_verified_prefixes() {
        // Backfilled 10..=19 (walk order: 19 first). Verification reproduced
        // every box: limit = earliest frame.
        let backfilled: Vec<TrackingPatchBox> = (10..=19).rev().map(|f| box_at(f, 0.3)).collect();
        let verification: Vec<TrackingPatchBox> = (10..=19).map(|f| box_at(f, 0.3)).collect();
        assert_eq!(consistency_limit(&backfilled, &verification), 10);
    }

    #[test]
    fn consistency_limit_bounds_the_uncertain_tail() {
        // Verification reproduced only frames >= 14: the tail 10..=13 is
        // uncertain.
        let backfilled: Vec<TrackingPatchBox> = (10..=19).rev().map(|f| box_at(f, 0.3)).collect();
        let verification: Vec<TrackingPatchBox> = (14..=19).map(|f| box_at(f, 0.3)).collect();
        assert_eq!(consistency_limit(&backfilled, &verification), 14);
    }

    #[test]
    fn consistency_limit_flags_everything_when_verification_diverges() {
        let backfilled: Vec<TrackingPatchBox> = (10..=19).rev().map(|f| box_at(f, 0.3)).collect();
        let verification: Vec<TrackingPatchBox> = (14..=19).map(|f| box_at(f, 0.9)).collect();
        assert_eq!(consistency_limit(&backfilled, &verification), 20);
    }
}
