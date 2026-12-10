//! Offline post-analysis refinement: tracklet linking and interior gap
//! bridging.
//!
//! Runs after the forward detection/tracking pass and backward backfill on the
//! staged project document. Because the full video's tracklets are already on
//! disk, we can exploit global temporal context that an online tracker cannot:
//!
//! 1. **Tracklet linking**: same-class tracklets split by a brief occlusion,
//!    motion blur, or recovery retirement (`1..=MAX_LINK_GAP_FRAMES`) whose
//!    extrapolated motion and scale agree are merged with the row effects of
//!    [`EditCommand::MergeTracks`] as a machine change
//!    ([`ProjectDocument::merge_machine_tracks`]: not on the undo stack). A
//!    track a person created is never
//!    linked: it stays its own stable track however closely a machine
//!    tracklet follows it, and bridging or merging it is the person's call.
//! 2. **Interior gap bridging**: short missing interior spans within any track
//!    (including gaps created by tracklet linking) are linearly interpolated
//!    and committed in a single transaction as machine changes via
//!    [`ProjectDocument::apply_machine_edits`], respecting suppressions and
//!    existing anchors/masks.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, NormalizedRect, Observation, SourceId, Track,
    TrackEndReason, TrackId, TrackOrigin, TrackStatus,
};
use blurcue_project::ProjectDocument;

use crate::EngineError;
use crate::pipeline::CancelFlag;

/// Maximum frame gap between two same-class tracklets eligible for offline
/// motion-based linking.
pub const MAX_LINK_GAP_FRAMES: u32 = 30;

/// Maximum interior missing span (frames between bounding observations) to
/// linearly bridge.
pub const MAX_BRIDGE_GAP_FRAMES: u32 = 30;

#[derive(Clone, Debug, Default)]
pub struct OfflineRefineReport {
    pub merged_pairs: usize,
    pub bridged_gaps: usize,
    pub bridged_frames: u32,
    pub smoothed_frames: u32,
}

#[derive(Clone, Debug)]
struct TrackletSummary {
    id: TrackId,
    class: ClassId,
    first_frame: u32,
    last_frame: u32,
    first_rect: NormalizedRect,
    last_rect: NormalizedRect,
    /// Estimated per-frame center velocity at the start of the tracklet.
    start_vel: (f32, f32),
    /// Estimated per-frame center velocity at the end of the tracklet.
    end_vel: (f32, f32),
    user_ended: bool,
}

impl TrackletSummary {
    fn from_obs(track: &Track, obs: &[Observation]) -> Option<Self> {
        // Manual tracks are a person's work: never a linking candidate, as
        // source or target (a backfilled manual track easily qualifies on
        // geometry alone).
        if track.origin == TrackOrigin::Manual || obs.len() < 2 {
            return None;
        }
        let first = obs.first()?;
        let last = obs.last()?;
        let start_vel = estimate_velocity(obs, true);
        let end_vel = estimate_velocity(obs, false);
        let user_ended = matches!(
            track.status,
            TrackStatus::Ended {
                reason: TrackEndReason::EndedByUser | TrackEndReason::SplitByUser,
                ..
            }
        );
        Some(Self {
            id: track.id,
            class: track.class,
            first_frame: first.frame.index.0,
            last_frame: last.frame.index.0,
            first_rect: first.rect,
            last_rect: last.rect,
            start_vel,
            end_vel,
            user_ended,
        })
    }
}

/// Estimate center velocity (dx/frame, dy/frame) over the first or last few
/// observations of a tracklet, clamped so noisy 1-frame jumps cannot explode
/// extrapolation.
fn estimate_velocity(obs: &[Observation], at_start: bool) -> (f32, f32) {
    let window = obs.len().min(5);
    let (a, b) = if at_start {
        (&obs[0], &obs[window - 1])
    } else {
        (&obs[obs.len() - window], &obs[obs.len() - 1])
    };
    let dt = b.frame.index.0.saturating_sub(a.frame.index.0) as f32;
    if dt <= 0.0 {
        return (0.0, 0.0);
    }
    let (acx, acy) = a.rect.center();
    let (bcx, bcy) = b.rect.center();
    let vx = ((bcx - acx) / dt).clamp(-0.08, 0.08);
    let vy = ((bcy - acy) / dt).clamp(-0.08, 0.08);
    (vx, vy)
}

/// Score a candidate link `a -> b` (lower is better; `None` = incompatible).
fn link_cost(a: &TrackletSummary, b: &TrackletSummary) -> Option<f32> {
    if a.class != b.class || a.id == b.id || a.user_ended {
        return None;
    }
    if b.first_frame <= a.last_frame {
        return None;
    }
    let gap = b.first_frame - a.last_frame;
    if gap > MAX_LINK_GAP_FRAMES {
        return None;
    }
    let area_a = a.last_rect.area().max(1e-6);
    let area_b = b.first_rect.area().max(1e-6);
    let area_ratio = area_b / area_a;
    if !(0.4..=2.5).contains(&area_ratio) {
        return None;
    }

    // Damped extrapolation: velocity confidence decays over longer gaps so a
    // noisy velocity vector cannot overshoot.
    let damp = (gap as f32).min(10.0) + 0.35 * (gap as f32 - 10.0).max(0.0);
    let (acx, acy) = a.last_rect.center();
    let (bcx, bcy) = b.first_rect.center();

    let pred_b_cx = (acx + a.end_vel.0 * damp).clamp(0.0, 1.0);
    let pred_b_cy = (acy + a.end_vel.1 * damp).clamp(0.0, 1.0);
    let fwd_err = ((pred_b_cx - bcx).powi(2) + (pred_b_cy - bcy).powi(2)).sqrt();

    let pred_a_cx = (bcx - b.start_vel.0 * damp).clamp(0.0, 1.0);
    let pred_a_cy = (bcy - b.start_vel.1 * damp).clamp(0.0, 1.0);
    let bwd_err = ((pred_a_cx - acx).powi(2) + (pred_a_cy - acy).powi(2)).sqrt();

    let sym_err = 0.5 * (fwd_err + bwd_err);
    let max_side = a
        .last_rect
        .w
        .max(a.last_rect.h)
        .max(b.first_rect.w.max(b.first_rect.h))
        .max(0.01);

    let pred_rect = NormalizedRect::new(
        (pred_b_cx - 0.5 * a.last_rect.w).clamp(0.0, (1.0 - a.last_rect.w).max(0.0)),
        (pred_b_cy - 0.5 * a.last_rect.h).clamp(0.0, (1.0 - a.last_rect.h).max(0.0)),
        a.last_rect.w,
        a.last_rect.h,
    )
    .ok();
    let iou = pred_rect.map(|r| r.iou(&b.first_rect)).unwrap_or(0.0);

    let dist_gate = (2.0 + 0.12 * gap as f32) * max_side;
    if iou < 0.15 && sym_err > dist_gate {
        return None;
    }

    // Combined normalized cost (lower = stronger match).
    let norm_dist = sym_err / max_side;
    let scale_pen = (area_ratio.ln()).abs();
    Some(norm_dist + 0.5 * scale_pen + 0.02 * gap as f32)
}

/// Select greedy mutually-best tracklet links `(earlier, later)`.
fn plan_tracklet_links(summaries: &[TrackletSummary]) -> Vec<(TrackId, TrackId)> {
    let mut candidates: Vec<(f32, TrackId, TrackId)> = Vec::new();
    for a in summaries {
        for b in summaries {
            if let Some(cost) = link_cost(a, b) {
                candidates.push((cost, a.id, b.id));
            }
        }
    }
    candidates.sort_by(|x, y| {
        x.0.partial_cmp(&y.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.1.0.cmp(&y.1.0))
            .then_with(|| x.2.0.cmp(&y.2.0))
    });

    let mut used_out = std::collections::HashSet::new();
    let mut used_in = std::collections::HashSet::new();
    let mut links = Vec::new();
    for (_, a, b) in candidates {
        if used_out.contains(&a) || used_in.contains(&b) {
            continue;
        }
        used_out.insert(a);
        used_in.insert(b);
        links.push((a, b));
    }
    links
}

/// Run offline tracklet linking + interior gap bridging + smoothing on
/// `project_path`.
pub fn run_offline_refine(
    project_path: &Path,
    cancel: &CancelFlag,
) -> Result<OfflineRefineReport, EngineError> {
    let merged_pairs = run_tracklet_linking(project_path, cancel.clone())?;
    let mut report = run_bridge_and_smooth(project_path, cancel.clone())?;
    report.merged_pairs = merged_pairs;
    Ok(report)
}

/// Pass 1 of offline refinement: merge fragmented machine tracklets across
/// short occlusions. Run this BEFORE backward backfill so backfill does not
/// burn UETrack walks on interior tracklet fragments or block merges.
pub fn run_tracklet_linking(project_path: &Path, cancel: CancelFlag) -> Result<usize, EngineError> {
    if cancel.is_cancelled() {
        return Ok(0);
    }
    let mut doc = ProjectDocument::open(project_path)?;
    let tracks = doc.tracks()?;
    let mut summaries = Vec::new();
    for track in &tracks {
        let mut obs = doc.observations_for_track(track.id)?;
        obs.sort_by_key(|o| o.frame.index.0);
        if let Some(summary) = TrackletSummary::from_obs(track, &obs) {
            summaries.push(summary);
        }
    }
    let links = plan_tracklet_links(&summaries);
    // Resolve chains A -> B -> C so B merges into A, then C merges into A.
    let mut canonical: HashMap<TrackId, TrackId> = HashMap::new();
    let mut merged_pairs = 0usize;
    for (a, b) in links {
        if cancel.is_cancelled() {
            return Ok(merged_pairs);
        }
        let mut target = a;
        while let Some(&parent) = canonical.get(&target) {
            target = parent;
        }
        let mut source = b;
        while let Some(&parent) = canonical.get(&source) {
            source = parent;
        }
        if target == source {
            continue;
        }
        // A machine merge, not an edit: the person's undo must never
        // un-merge an automatic link (and refuses tracks their history
        // still refers to).
        match doc.merge_machine_tracks(target, source) {
            Ok(()) => {
                canonical.insert(source, target);
                merged_pairs += 1;
            }
            Err(e) => {
                log::debug!(
                    "offline link merge {} <- {} skipped: {e}",
                    target.0,
                    source.0
                );
            }
        }
    }
    Ok(merged_pairs)
}

/// Pass 2 of offline refinement: interior gap bridging + zero-phase RTS Kalman
/// smoothing over machine-origin spans (including backfilled prefixes).
pub fn run_bridge_and_smooth(
    project_path: &Path,
    cancel: CancelFlag,
) -> Result<OfflineRefineReport, EngineError> {
    if cancel.is_cancelled() {
        return Ok(OfflineRefineReport::default());
    }
    let mut doc = ProjectDocument::open(project_path)?;
    let mut report = OfflineRefineReport::default();

    // --- 2. Interior gap bridging -------------------------------------------
    let suppressions = doc.suppressions()?;
    let supp_by_track: BTreeMap<TrackId, Vec<(u32, u32)>> = {
        let mut m: BTreeMap<TrackId, Vec<(u32, u32)>> = BTreeMap::new();
        for s in suppressions {
            m.entry(s.track).or_default().push((s.from.0, s.to.0));
        }
        m
    };

    let mut batch = Vec::new();
    for track in doc.tracks()? {
        if cancel.is_cancelled() {
            return Ok(report);
        }
        let mut obs = doc.observations_for_track(track.id)?;
        obs.sort_by_key(|o| o.frame.index.0);
        if obs.len() < 2 {
            continue;
        }
        let supps = supp_by_track.get(&track.id);
        for pair in obs.windows(2) {
            let prev = &pair[0];
            let next = &pair[1];
            let gap = next.frame.index.0.saturating_sub(prev.frame.index.0);
            if gap <= 1 || gap > MAX_BRIDGE_GAP_FRAMES {
                continue;
            }
            let from_missing = prev.frame.index.0 + 1;
            let to_missing = next.frame.index.0 - 1;
            // Do not bridge across user-suppressed spans.
            if let Some(list) = supps {
                if list
                    .iter()
                    .any(|&(sf, st)| !(to_missing < sf || from_missing > st))
                {
                    continue;
                }
            }
            let mut filled = 0u32;
            let total_steps = (next.frame.index.0 - prev.frame.index.0) as f32;
            for f in from_missing..=to_missing {
                let t = (f - prev.frame.index.0) as f32 / total_steps;
                let lerp = |a: f32, b: f32| a + (b - a) * t;
                let Ok(rect) = NormalizedRect::new(
                    lerp(prev.rect.x, next.rect.x),
                    lerp(prev.rect.y, next.rect.y),
                    lerp(prev.rect.w, next.rect.w),
                    lerp(prev.rect.h, next.rect.h),
                ) else {
                    continue;
                };
                batch.push(EditCommand::AddObservation {
                    track: track.id,
                    frame: FrameKey::new(SourceId(1), FrameIndex(f)),
                    rect,
                    origin: blurcue_domain::ObservationOrigin::Interpolated,
                });
                filled += 1;
            }
            if filled > 0 {
                report.bridged_gaps += 1;
                report.bridged_frames += filled;
            }
        }
    }
    if !batch.is_empty() {
        // Analysis-internal: no undo steps (one per bridged frame otherwise).
        doc.apply_machine_edits(batch)?;
    }

    // --- 3. Zero-phase RTS Kalman smoothing over machine-origin spans -------
    // Smooths frame-to-frame detector jitter (position + box size breathing)
    // with zero lag, while leaving manual anchors and accepted masks untouched.
    let mut smooth_batch = Vec::new();
    for track in doc.tracks()? {
        if cancel.is_cancelled() {
            return Ok(report);
        }
        if track.origin == TrackOrigin::Manual {
            continue;
        }
        let mut obs = doc.observations_for_track(track.id)?;
        obs.sort_by_key(|o| o.frame.index.0);
        if obs.len() < 3 {
            continue;
        }
        // Split into contiguous frame spans of machine-origin box observations.
        let mut span_start = 0usize;
        while span_start < obs.len() {
            let is_smoothable = |o: &Observation| {
                o.mask.is_none()
                    && matches!(
                        o.origin,
                        blurcue_domain::ObservationOrigin::Detection
                            | blurcue_domain::ObservationOrigin::Recovery
                            | blurcue_domain::ObservationOrigin::Interpolated
                            | blurcue_domain::ObservationOrigin::Propagation
                    )
            };
            if !is_smoothable(&obs[span_start]) {
                span_start += 1;
                continue;
            }
            let mut span_end = span_start + 1;
            while span_end < obs.len()
                && is_smoothable(&obs[span_end])
                && obs[span_end].frame.index.0 == obs[span_end - 1].frame.index.0 + 1
            {
                span_end += 1;
            }
            let span = &obs[span_start..span_end];
            if span.len() >= 3 {
                let raw_rects: Vec<NormalizedRect> = span.iter().map(|o| o.rect).collect();
                let smoothed = rts_smooth_rects(&raw_rects);
                for (o, srect) in span.iter().zip(smoothed) {
                    let delta = (o.rect.x - srect.x)
                        .abs()
                        .max((o.rect.y - srect.y).abs())
                        .max((o.rect.w - srect.w).abs())
                        .max((o.rect.h - srect.h).abs());
                    if delta > 1e-4 {
                        smooth_batch.push((track.id, o.frame, srect));
                    }
                }
            }
            span_start = span_end;
        }
    }
    if !smooth_batch.is_empty() {
        report.smoothed_frames = doc.smooth_machine_observations(&smooth_batch)? as u32;
    }

    if report.merged_pairs > 0 || report.bridged_gaps > 0 || report.smoothed_frames > 0 {
        log::info!(
            "offline refine: merged {} tracklet pair(s), bridged {} interior gap(s) ({} frames), \
             RTS-smoothed {} frame(s)",
            report.merged_pairs,
            report.bridged_gaps,
            report.bridged_frames,
            report.smoothed_frames,
        );
    }

    Ok(report)
}

/// 1D constant-velocity Rauch–Tung–Striebel (RTS) fixed-interval Kalman
/// smoother. Zero phase lag: forward Kalman filter followed by backward RTS
/// smoothing pass over `[position, velocity]`.
fn rts_smooth_1d(values: &[f32], process_var: f32, meas_var: f32) -> Vec<f32> {
    let n = values.len();
    if n < 3 {
        return values.to_vec();
    }

    // Forward pass: 2×2 symmetric covariance stored as (p00, p01, p11).
    let mut x_filt = vec![[0.0f64; 2]; n];
    let mut p_filt = vec![[0.0f64; 3]; n];
    let mut x_pred = vec![[0.0f64; 2]; n];
    let mut p_pred = vec![[0.0f64; 3]; n];

    let q = process_var as f64;
    let r = meas_var as f64;
    // Constant-velocity process noise Q = q * [[1/4, 1/2], [1/2, 1]].
    let q00 = 0.25 * q;
    let q01 = 0.5 * q;
    let q11 = q;

    x_filt[0] = [values[0] as f64, (values[1] - values[0]) as f64];
    p_filt[0] = [r, 0.0, r];

    for k in 1..n {
        // Predict: F = [[1, 1], [0, 1]].
        let xp0 = x_filt[k - 1][0] + x_filt[k - 1][1];
        let xp1 = x_filt[k - 1][1];
        let [a, b, d] = p_filt[k - 1];
        let pp00 = a + 2.0 * b + d + q00;
        let pp01 = b + d + q01;
        let pp11 = d + q11;
        x_pred[k] = [xp0, xp1];
        p_pred[k] = [pp00, pp01, pp11];

        // Update with measurement z = values[k], H = [1, 0].
        let s = pp00 + r;
        let k0 = pp00 / s;
        let k1 = pp01 / s;
        let innov = (values[k] as f64) - xp0;
        x_filt[k] = [xp0 + k0 * innov, xp1 + k1 * innov];
        p_filt[k] = [
            (1.0 - k0) * pp00,
            (1.0 - k0) * pp01,
            (pp11 - k1 * pp01).max(1e-12),
        ];
    }

    // Backward RTS pass: G_k = P_filt[k] * F^T * P_pred[k+1]^{-1}.
    let mut x_smooth = x_filt;
    for k in (0..n - 1).rev() {
        let [pf00, pf01, pf11] = p_filt[k];
        let [pp00, pp01, pp11] = p_pred[k + 1];
        let det = pp00 * pp11 - pp01 * pp01;
        if det.abs() < 1e-18 {
            continue;
        }
        let inv00 = pp11 / det;
        let inv01 = -pp01 / det;
        let inv11 = pp00 / det;

        // M = P_filt[k] * F^T = [[pf00 + pf01, pf01], [pf01 + pf11, pf11]].
        let m00 = pf00 + pf01;
        let m01 = pf01;
        let m10 = pf01 + pf11;
        let m11 = pf11;

        // G = M * P_pred^{-1}.
        let g00 = m00 * inv00 + m01 * inv01;
        let g01 = m00 * inv01 + m01 * inv11;
        let g10 = m10 * inv00 + m11 * inv01;
        let g11 = m10 * inv01 + m11 * inv11;

        let dx0 = x_smooth[k + 1][0] - x_pred[k + 1][0];
        let dx1 = x_smooth[k + 1][1] - x_pred[k + 1][1];
        x_smooth[k][0] += g00 * dx0 + g01 * dx1;
        x_smooth[k][1] += g10 * dx0 + g11 * dx1;
    }

    x_smooth.into_iter().map(|s| s[0] as f32).collect()
}

/// Zero-phase RTS Kalman smoothing over a contiguous sequence of normalized
/// bounding boxes `(cx, cy, w, h)`. Size (`w, h`) is smoothed slightly more
/// strongly than position (`cx, cy`) to eliminate box-size breathing while
/// keeping fast motion responsive.
pub fn rts_smooth_rects(rects: &[NormalizedRect]) -> Vec<NormalizedRect> {
    if rects.len() < 3 {
        return rects.to_vec();
    }
    let cxs: Vec<f32> = rects.iter().map(|r| r.center().0).collect();
    let cys: Vec<f32> = rects.iter().map(|r| r.center().1).collect();
    let ws: Vec<f32> = rects.iter().map(|r| r.w).collect();
    let hs: Vec<f32> = rects.iter().map(|r| r.h).collect();

    // Position: responsive to real acceleration; Size: steadier to suppress breathing.
    let scx = rts_smooth_1d(&cxs, 2e-5, 6e-5);
    let scy = rts_smooth_1d(&cys, 2e-5, 6e-5);
    let sw = rts_smooth_1d(&ws, 5e-6, 8e-5);
    let sh = rts_smooth_1d(&hs, 5e-6, 8e-5);

    (0..rects.len())
        .map(|i| {
            let w = sw[i].clamp(1e-4, 1.0);
            let h = sh[i].clamp(1e-4, 1.0);
            NormalizedRect::from_cxcywh(scx[i], scy[i], w, h)
                .map(|r| r.clamp_to_unit())
                .unwrap_or(rects[i])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_domain::{
        ClassMap, MediaTime, ObservationOrigin, Orientation, Rational, RevisionId, TrackOrigin,
    };
    use blurcue_project::document::{IngestDetection, IngestFrame, SourceBinding, TrackEvent};

    fn temp_project(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("blurcue-offline-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("test.blurcue")
    }

    fn make_doc(path: &Path, frames: u32) -> ProjectDocument {
        let mut doc = ProjectDocument::create(
            path,
            SourceBinding {
                path: Path::new("/tmp/fake.mp4").to_path_buf(),
                stream_index: 0,
                fingerprint: "fp".into(),
                bytes: 1000,
                duration_seconds: frames as f64 / 30.0,
                coded_width: 1920,
                coded_height: 1080,
                orientation: Orientation::Deg0,
                time_base: Rational::new(1, 30),
                start_pts: 0,
            },
            &ClassMap::application(),
        )
        .unwrap();
        for f in 0..frames {
            doc.ingest_frame(IngestFrame {
                key: FrameKey::new(SourceId(1), FrameIndex(f)),
                time: MediaTime {
                    pts: f as i64,
                    time_base: Rational::new(1, 30),
                },
                detections: Vec::new(),
                track_events: Vec::new(),
            })
            .unwrap();
        }
        doc
    }

    /// Two same-class tracklets along one trajectory: session 1 on frames
    /// 0..10, a 5-frame occlusion, session 2 on frames 15..25.
    fn ingest_fragmented_tracklets(doc: &mut ProjectDocument) {
        // Session track 1 moves right from x=0.10 at frame 0 to x=0.19 at frame 9.
        for f in 0..10u32 {
            let x = 0.10 + 0.01 * f as f32;
            let track_events = if f == 0 {
                vec![TrackEvent::SessionFirstSeen {
                    session_track: 1,
                    class: ClassId(1),
                    origin: TrackOrigin::Detection,
                }]
            } else {
                Vec::new()
            };
            doc.ingest_frame(IngestFrame {
                key: FrameKey::new(SourceId(1), FrameIndex(f)),
                time: MediaTime {
                    pts: f as i64,
                    time_base: Rational::new(1, 30),
                },
                detections: vec![IngestDetection {
                    session_track: 1,
                    class: ClassId(1),
                    rect: NormalizedRect::new(x, 0.40, 0.08, 0.08).unwrap(),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.85),
                    anchor: None,
                }],
                track_events,
            })
            .unwrap();
        }
        // 5-frame occlusion (frames 10..=14), then session track 2 reappears
        // along the same trajectory at frames 15..24.
        for f in 15..25u32 {
            let x = 0.10 + 0.01 * f as f32;
            let track_events = if f == 15 {
                vec![TrackEvent::SessionFirstSeen {
                    session_track: 2,
                    class: ClassId(1),
                    origin: TrackOrigin::Detection,
                }]
            } else {
                Vec::new()
            };
            doc.ingest_frame(IngestFrame {
                key: FrameKey::new(SourceId(1), FrameIndex(f)),
                time: MediaTime {
                    pts: f as i64,
                    time_base: Rational::new(1, 30),
                },
                detections: vec![IngestDetection {
                    session_track: 2,
                    class: ClassId(1),
                    rect: NormalizedRect::new(x, 0.40, 0.08, 0.08).unwrap(),
                    origin: ObservationOrigin::Detection,
                    score: Some(0.85),
                    anchor: None,
                }],
                track_events,
            })
            .unwrap();
        }
    }

    #[test]
    fn links_fragmented_tracklets_and_bridges_interior_gap() {
        let path = temp_project("link");
        let mut doc = make_doc(&path, 30);
        ingest_fragmented_tracklets(&mut doc);
        doc.finish_generation().unwrap();
        doc.close().unwrap();
        drop(doc);

        let report = run_offline_refine(&path, &CancelFlag::new()).expect("refine");
        assert_eq!(report.merged_pairs, 1);
        assert_eq!(report.bridged_gaps, 1);
        assert_eq!(report.bridged_frames, 5);

        let doc = ProjectDocument::open(&path).unwrap();
        let tracks = doc.tracks().unwrap();
        assert_eq!(tracks.len(), 1, "fragmented tracklets merged into one");
        let obs = doc.observations_for_track(tracks[0].id).unwrap();
        assert_eq!(obs.len(), 25, "frames 0..25 continuously covered");
        let mid = obs.iter().find(|o| o.frame.index.0 == 12).unwrap();
        assert_eq!(mid.origin, ObservationOrigin::Interpolated);
        assert!((mid.rect.x - 0.22).abs() < 0.005);
    }

    /// Auto-annotate's linking, bridging and smoothing are machine changes:
    /// after them the person's first undo reverts THEIR last edit (here the
    /// manual track drawn before analysis), never an automatic merge or a
    /// bridged frame, and the head revision does not move.
    #[test]
    fn analysis_refinement_never_lands_on_the_undo_stack() {
        let path = temp_project("undo");
        let mut doc = make_doc(&path, 30);
        ingest_fragmented_tracklets(&mut doc);
        doc.finish_generation().unwrap();
        let head = doc.head_revision().unwrap();
        let manual = doc
            .apply_edit(
                EditCommand::CreateManualTrack {
                    frame: FrameKey::new(SourceId(1), FrameIndex(3)),
                    class: ClassId(0),
                    rect: NormalizedRect::new(0.70, 0.70, 0.05, 0.05).unwrap(),
                },
                head,
            )
            .unwrap()
            .created_tracks[0];
        let base = doc.head_revision().unwrap();
        doc.close().unwrap();
        drop(doc);

        let report = run_offline_refine(&path, &CancelFlag::new()).expect("refine");
        assert_eq!(report.merged_pairs, 1);
        assert_eq!(report.bridged_frames, 5);

        let mut doc = ProjectDocument::open(&path).unwrap();
        assert_eq!(
            doc.head_revision().unwrap(),
            base,
            "machine changes keep the head"
        );
        doc.undo(base).expect("undo the person's edit");
        let tracks = doc.tracks().unwrap();
        assert!(
            tracks.iter().all(|t| t.id != manual),
            "undo removed the manual track"
        );
        assert_eq!(tracks.len(), 1, "the automatic merge survives the undo");
        assert_eq!(doc.observations_for_track(tracks[0].id).unwrap().len(), 25);
        let head = doc.head_revision().unwrap();
        assert!(
            matches!(
                doc.undo(head),
                Err(blurcue_project::ProjectError::InvalidEdit(_))
            ),
            "nothing else to undo"
        );
    }

    /// A machine merge never consumes a track the person's history refers
    /// to: the recorded inverse must keep applying.
    #[test]
    fn tracks_in_the_undo_history_are_not_auto_merged() {
        let path = temp_project("undo-ref");
        let mut doc = make_doc(&path, 30);
        ingest_fragmented_tracklets(&mut doc);
        doc.finish_generation().unwrap();
        let later = doc
            .tracks()
            .unwrap()
            .into_iter()
            .max_by_key(|t| t.id)
            .unwrap()
            .id;
        let head = doc.head_revision().unwrap();
        doc.apply_edit(
            EditCommand::SetTrackLabel {
                track: later,
                label: "cyclist".into(),
            },
            head,
        )
        .unwrap();
        let base = doc.head_revision().unwrap();
        doc.close().unwrap();
        drop(doc);

        let report = run_offline_refine(&path, &CancelFlag::new()).expect("refine");
        assert_eq!(report.merged_pairs, 0);

        let mut doc = ProjectDocument::open(&path).unwrap();
        doc.undo(base).expect("the label edit still undoes");
        let track = doc.tracks().unwrap().into_iter().find(|t| t.id == later);
        assert_eq!(track.and_then(|t| t.label), None);
    }

    #[test]
    fn unrelated_distant_tracks_are_not_linked() {
        let a = TrackletSummary {
            id: TrackId(1),
            class: ClassId(1),
            first_frame: 0,
            last_frame: 9,
            first_rect: NormalizedRect::new(0.05, 0.10, 0.05, 0.05).unwrap(),
            last_rect: NormalizedRect::new(0.06, 0.10, 0.05, 0.05).unwrap(),
            start_vel: (0.001, 0.0),
            end_vel: (0.001, 0.0),
            user_ended: false,
        };
        let b = TrackletSummary {
            id: TrackId(2),
            class: ClassId(1),
            first_frame: 14,
            last_frame: 24,
            first_rect: NormalizedRect::new(0.80, 0.80, 0.05, 0.05).unwrap(),
            last_rect: NormalizedRect::new(0.81, 0.80, 0.05, 0.05).unwrap(),
            start_vel: (0.001, 0.0),
            end_vel: (0.001, 0.0),
            user_ended: false,
        };
        assert!(link_cost(&a, &b).is_none());
        let _ = RevisionId(0);
    }

    #[test]
    fn a_manual_track_is_never_linked_into_a_machine_tracklet() {
        // The editor scenario: a person draws an object the detector missed;
        // the detector picks the same object up a couple of frames later.
        // However well the geometry agrees, the two stay separate tracks.
        let path = temp_project("manual");
        let mut doc = make_doc(&path, 45);
        let place = NormalizedRect::new(0.30, 0.40, 0.10, 0.10).unwrap();
        for f in 30..40u32 {
            let track_events = if f == 30 {
                vec![TrackEvent::SessionFirstSeen {
                    session_track: 1,
                    class: ClassId(1),
                    origin: TrackOrigin::Detection,
                }]
            } else {
                Vec::new()
            };
            doc.ingest_frame(IngestFrame {
                key: FrameKey::new(SourceId(1), FrameIndex(f)),
                time: MediaTime {
                    pts: f as i64,
                    time_base: Rational::new(1, 30),
                },
                detections: vec![IngestDetection {
                    session_track: 1,
                    class: ClassId(1),
                    rect: place,
                    origin: ObservationOrigin::Detection,
                    score: Some(0.9),
                    anchor: None,
                }],
                track_events,
            })
            .unwrap();
        }
        doc.finish_generation().unwrap();
        // Two hand-placed boxes right before the tracklet: enough observations
        // to qualify as a tracklet on geometry alone.
        let head = doc.head_revision().unwrap();
        let manual = doc
            .apply_edit(
                EditCommand::CreateManualTrack {
                    frame: FrameKey::new(SourceId(1), FrameIndex(20)),
                    class: ClassId(1),
                    rect: place,
                },
                head,
            )
            .unwrap()
            .created_tracks[0];
        let head = doc.head_revision().unwrap();
        doc.apply_edit(
            EditCommand::AddObservation {
                track: manual,
                frame: FrameKey::new(SourceId(1), FrameIndex(24)),
                rect: place,
                origin: ObservationOrigin::Manual,
            },
            head,
        )
        .unwrap();
        doc.close().unwrap();
        drop(doc);

        let report = run_offline_refine(&path, &CancelFlag::new()).expect("refine");
        assert_eq!(report.merged_pairs, 0, "a person's track is not merged");

        let doc = ProjectDocument::open(&path).unwrap();
        let tracks = doc.tracks().unwrap();
        assert_eq!(tracks.len(), 2, "manual and detected tracks stay separate");
        assert!(
            tracks
                .iter()
                .any(|t| t.id == manual && t.origin == TrackOrigin::Manual)
        );
        assert!(
            tracks
                .iter()
                .any(|t| t.id != manual && t.origin == TrackOrigin::Detection)
        );
    }

    #[test]
    fn rts_smoother_reduces_jitter_without_lag() {
        let raw: Vec<NormalizedRect> = (0..12)
            .map(|i| {
                let jitter = if i % 2 == 0 { 0.01 } else { -0.01 };
                let x = 0.1 + i as f32 * 0.02 + jitter;
                NormalizedRect::new(x, 0.3, 0.1, 0.1).unwrap()
            })
            .collect();
        let smoothed = rts_smooth_rects(&raw);
        assert_eq!(smoothed.len(), raw.len());
        let raw_err: f32 = raw
            .iter()
            .enumerate()
            .map(|(i, r)| (r.x - (0.1 + i as f32 * 0.02)).abs())
            .sum();
        let smooth_err: f32 = smoothed
            .iter()
            .enumerate()
            .map(|(i, r)| (r.x - (0.1 + i as f32 * 0.02)).abs())
            .sum();
        assert!(
            smooth_err < raw_err * 0.6,
            "expected RTS smoother to cut jitter: raw_err={raw_err}, smooth_err={smooth_err}"
        );
    }
}
