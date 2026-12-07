//! ByteTrack: two-stage association over one policy.
//!
//! Stage 1 associates confirmed+tentative tracks with high-score detections.
//! Stage 2 offers the remaining tracks the low-score detections. New tracks
//! spawn only from unmatched high-score detections. The tracker ticks exactly
//! once per presented source frame — including frames with zero detections.
//! Ties are deterministic (stable ordering + deterministic assignment).

use blurcue_domain::{ClassId, FrameIndex, NormalizedRect, ObservationOrigin};

use super::association::CostMatrix;
use super::motion::MotionModel;

#[derive(Clone, Debug)]
pub struct TrackerConfig {
    /// High-score threshold (association stage 1 / spawn pool).
    pub high_score_threshold: f32,
    /// Low-score floor for the stage-2 pool.
    pub low_score_threshold: f32,
    /// Optional per-class `(class_id, high_score, low_score)` threshold
    /// overrides. Classes not listed fall back to `high_score_threshold` /
    /// `low_score_threshold`.
    pub class_thresholds: Vec<(ClassId, f32, f32)>,
    /// Maximum association cost (1 - IoU) for stage 1.
    pub high_gate_distance: f32,
    /// Maximum association cost for stage 2.
    pub low_gate_distance: f32,
    /// Frames an unmatched track survives before retirement.
    pub max_age_frames: u32,
    /// High-score matches needed to confirm a tentative track.
    pub min_hits: u32,
    /// Boxes with max side at or below this (normalized) count as SMALL for
    /// association: tiny fast-moving plates can have zero IoU between
    /// adjacent frames, so their cost mixes in motion-predicted center
    /// distance instead of IoU alone.
    pub small_box_max_dim: f32,
    /// For small boxes, a center separation of `factor × predicted size`
    /// costs 1.0 (fully gated). 2.5 keeps the association generous for
    /// fast movers while still excluding unrelated objects.
    pub small_box_distance_factor: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        // Gate distances are association-cost thresholds (cost = 1 - IoU),
        // following upstream ByteTrack: first stage 0.8, second stage 0.5.
        Self {
            high_score_threshold: 0.35,
            low_score_threshold: 0.10,
            class_thresholds: Vec::new(),
            high_gate_distance: 0.8,
            low_gate_distance: 0.5,
            max_age_frames: 30,
            min_hits: 3,
            small_box_max_dim: 0.02,
            small_box_distance_factor: 2.5,
        }
    }
}

/// One detection handed to the tracker for a frame.
#[derive(Clone, Debug)]
pub struct TrackedDetection {
    pub rect: NormalizedRect,
    pub class: ClassId,
    pub score: f32,
}

/// Where a this-frame update came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchSource {
    HighScore,
    LowScore,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackUpdate {
    pub session_track: u64,
    pub rect: NormalizedRect,
    pub class: ClassId,
    pub score: f32,
    pub source: MatchSource,
    pub confirmed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackSpawn {
    pub session_track: u64,
    pub rect: NormalizedRect,
    pub class: ClassId,
    pub score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// Association window expired without recovery.
    WindowExpired,
    /// Retired on engine instruction (e.g. failed SAM recovery).
    RecoveryFailed,
    /// Ended explicitly by the user.
    User,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackEnd {
    pub session_track: u64,
    pub last_frame: FrameIndex,
    pub reason: EndReason,
}

/// One frame's tracker output.
pub struct TrackerTick {
    pub frame: FrameIndex,
    /// Ticks performed (always exactly 1 per source frame).
    pub updates: Vec<TrackUpdate>,
    pub spawns: Vec<TrackSpawn>,
    pub ends: Vec<TrackEnd>,
    /// Recovery acceptances on this frame. The missed frame itself MUST be
    /// redacted: these are consumed like updates (observation with origin
    /// Recovery + render shape) and precede the next tick's association.
    pub recovered: Vec<TrackUpdate>,
}

/// Last reliable high-score confirmed geometry of a track — the recovery
/// seed. Raw prompt geometry is kept separate from padded redaction boxes;
/// the anchor is the raw accepted geometry. Only DETECTOR/HUMAN evidence
/// refreshes it: recovery updates rolling geometry but must never reset its
/// own evidence horizon (a tracker-only acceptance is not independent
/// confirmation).
#[derive(Clone, Debug)]
pub struct ReliableAnchor {
    pub frame: FrameIndex,
    pub rect: NormalizedRect,
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct TrackState {
    pub id: u64,
    pub class: ClassId,
    pub confirmed: bool,
    pub last_frame: FrameIndex,
    pub last_rect: NormalizedRect,
    pub time_since_update: u32,
    pub anchor: Option<ReliableAnchor>,
    /// Score of the most recent accepted observation.
    pub last_score: f32,
    /// The motion model's prediction for the CURRENT frame (valid after
    /// `tick`'s predict pass). Recovery and plausibility gates consume this
    /// instead of the stale last-known rect.
    pub predicted: NormalizedRect,
}

struct Trk {
    id: u64,
    class: ClassId,
    motion: MotionModel,
    hits: u32,
    time_since_update: u32,
    confirmed: bool,
    last_frame: FrameIndex,
    last_rect: NormalizedRect,
    last_score: f32,
    anchor: Option<ReliableAnchor>,
    /// True only during the tick in which this track was spawned, so
    /// same-class claim resolution can cancel suppressed spawns (including
    /// promoted low-score chains that already carry an anchor and `hits > 1`).
    fresh_spawn: bool,
}

/// ByteTrack engine instance. Session-local track IDs are allocated by the
/// tracker and mapped to stable project IDs by the project layer.
/// A low-score candidate chain: unmatched detections in
/// `[low_score_threshold, high_score_threshold)` that persist across
/// consecutive frames are promoted into real tracks (huge recall gain on
/// faint/distant faces and plates without admitting single-frame noise).
struct LowCandidate {
    class: ClassId,
    motion: MotionModel,
    last_rect: NormalizedRect,
    last_frame: FrameIndex,
    hits: u32,
    score_sum: f32,
}

const LOW_PROMOTE_MIN_HITS: u32 = 4;
const LOW_PROMOTE_MIN_MEAN_SCORE: f32 = 0.18;

pub struct ByteTracker {
    config: TrackerConfig,
    tracks: Vec<Trk>,
    low_candidates: Vec<LowCandidate>,
    next_id: u64,
}

impl ByteTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            tracks: Vec::new(),
            low_candidates: Vec::new(),
            next_id: 1,
        }
    }

    pub fn config(&self) -> &TrackerConfig {
        &self.config
    }

    pub fn states(&self) -> Vec<TrackState> {
        self.tracks
            .iter()
            .map(|t| TrackState {
                id: t.id,
                class: t.class,
                confirmed: t.confirmed,
                last_frame: t.last_frame,
                last_rect: t.last_rect,
                time_since_update: t.time_since_update,
                anchor: t.anchor.clone(),
                last_score: t.last_score,
                predicted: t.motion.predicted_rect(),
            })
            .collect()
    }

    /// Advance exactly one frame with zero camera shift.
    pub fn tick(&mut self, frame: FrameIndex, dets: &[TrackedDetection]) -> TrackerTick {
        self.tick_with_camera_shift(frame, dets, (0.0, 0.0))
    }

    /// Advance exactly one frame, compensating every active track's predicted
    /// position for global camera translation `(dx, dy)` before association.
    pub fn tick_with_camera_shift(
        &mut self,
        frame: FrameIndex,
        dets: &[TrackedDetection],
        camera_shift: (f32, f32),
    ) -> TrackerTick {
        // 1. Predict motion for every track (clearing fresh_spawn from prior
        //    ticks) and apply camera motion compensation.
        let has_shift = camera_shift.0.abs() > 1e-6 || camera_shift.1.abs() > 1e-6;
        for t in &mut self.tracks {
            t.fresh_spawn = false;
            t.motion.predict();
            if has_shift {
                t.motion.apply_camera_shift(camera_shift.0, camera_shift.1);
            }
        }

        // 2. Split pools deterministically (score desc, then position),
        //    honoring per-class thresholds when configured.
        let high_for = |class: ClassId| -> f32 {
            self.config
                .class_thresholds
                .iter()
                .find(|(c, _, _)| *c == class)
                .map(|(_, hi, _)| *hi)
                .unwrap_or(self.config.high_score_threshold)
        };
        let low_for = |class: ClassId| -> f32 {
            self.config
                .class_thresholds
                .iter()
                .find(|(c, _, _)| *c == class)
                .map(|(_, _, lo)| *lo)
                .unwrap_or(self.config.low_score_threshold)
        };
        let mut high: Vec<&TrackedDetection> = dets
            .iter()
            .filter(|d| d.score >= high_for(d.class))
            .collect();
        let mut low: Vec<&TrackedDetection> = dets
            .iter()
            .filter(|d| d.score >= low_for(d.class) && d.score < high_for(d.class))
            .collect();
        high.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.rect.x.total_cmp(&b.rect.x))
                .then(a.rect.y.total_cmp(&b.rect.y))
        });
        low.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.rect.x.total_cmp(&b.rect.x))
                .then(a.rect.y.total_cmp(&b.rect.y))
        });

        // 3. Stage 1: all tracks vs high-score detections.
        let mut matched: Vec<Option<usize>> = vec![None; self.tracks.len()]; // det index per track
        self.associate(frame, &high, &mut matched, self.config.high_gate_distance);

        // 4. Stage 2: unmatched tracks vs low-score detections. Low-score
        // detections never spawn new tracks and never confirm tentatives.
        let stage2_high: Vec<&TrackedDetection> = Vec::new();
        let _ = &stage2_high;
        let unmatched_low: Vec<&TrackedDetection> = low.clone();
        let mut low_matches: Vec<Option<usize>> = vec![None; self.tracks.len()];
        let mut available: Vec<usize> = Vec::new();
        let mut det_taken = vec![false; unmatched_low.len()];
        for (ti, m) in matched.iter().enumerate() {
            if m.is_none() {
                available.push(ti);
            }
        }
        // Build the cost matrix over available tracks × low dets.
        let mut cm = CostMatrix::new(available.len(), unmatched_low.len());
        for (ri, &ti) in available.iter().enumerate() {
            let t = &self.tracks[ti];
            let pred = t.motion.predicted_rect();
            for (ci, d) in unmatched_low.iter().enumerate() {
                if det_taken[ci] {
                    continue;
                }
                if d.class != t.class {
                    continue;
                }
                let cost = self.pair_cost(&pred, &d.rect) as f64;
                if cost <= self.config.low_gate_distance as f64 {
                    cm.set(ri, ci, cost);
                }
            }
        }
        for (ri, ci) in cm.solve() {
            low_matches[available[ri]] = Some(ci);
            det_taken[ci] = true;
        }

        let mut updates = Vec::new();
        let mut ends = Vec::new();

        // 5. Apply matches.
        for ti in 0..self.tracks.len() {
            if let Some(hi) = matched[ti] {
                let d = high[hi];
                self.apply_match(ti, frame, d, true);
                let t = &self.tracks[ti];
                updates.push(TrackUpdate {
                    session_track: t.id,
                    rect: d.rect,
                    class: t.class,
                    score: d.score,
                    source: MatchSource::HighScore,
                    confirmed: t.confirmed,
                });
            } else if let Some(ci) = low_matches[ti] {
                let d = unmatched_low[ci];
                self.apply_match(ti, frame, d, false);
                let t = &self.tracks[ti];
                updates.push(TrackUpdate {
                    session_track: t.id,
                    rect: d.rect,
                    class: t.class,
                    score: d.score,
                    source: MatchSource::LowScore,
                    confirmed: t.confirmed,
                });
            }
        }

        // 6. Age out unmatched tracks: unconfirmed tentative spawns retire
        //    after 2 missed frames so transient noise cannot linger and steal
        //    later detections; confirmed tracks keep the full recovery window.
        const UNCONFIRMED_MAX_AGE: u32 = 2;
        let max_age = self.config.max_age_frames;
        let mut i = 0;
        while i < self.tracks.len() {
            if matched[i].is_none() && low_matches[i].is_none() {
                // predict already advanced; count the miss
                let trk = &mut self.tracks[i];
                trk.time_since_update += 1;
                let limit = if trk.confirmed {
                    max_age
                } else {
                    max_age.min(UNCONFIRMED_MAX_AGE)
                };
                if trk.time_since_update > limit {
                    let end = TrackEnd {
                        session_track: trk.id,
                        last_frame: trk.last_frame,
                        reason: EndReason::WindowExpired,
                    };
                    self.tracks.remove(i);
                    ends.push(end);
                    matched.remove(i);
                    low_matches.remove(i);
                    continue;
                }
            }
            i += 1;
        }

        // 7. Spawn from unmatched high-score detections only.
        let mut spawns = Vec::new();
        for (hi, d) in high.iter().enumerate() {
            if matched.contains(&Some(hi)) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.tracks.push(Trk {
                id,
                class: d.class,
                motion: MotionModel::from_rect(&d.rect),
                hits: 1,
                time_since_update: 0,
                confirmed: self.config.min_hits <= 1,
                last_frame: frame,
                last_rect: d.rect,
                last_score: d.score,
                anchor: None,
                fresh_spawn: true,
            });
            spawns.push(TrackSpawn {
                session_track: id,
                rect: d.rect,
                class: d.class,
                score: d.score,
            });
        }

        // 8. Multi-frame low-score tracklet promotion: unmatched low-score
        // detections that persist smoothly across LOW_PROMOTE_MIN_HITS frames
        // with sufficient mean score promote into real tracks (recovering
        // faint/distant faces & plates without admitting 1-frame noise).
        for cand in &mut self.low_candidates {
            cand.motion.predict();
            if camera_shift.0 != 0.0 || camera_shift.1 != 0.0 {
                cand.motion
                    .apply_camera_shift(camera_shift.0, camera_shift.1);
            }
        }
        let mut cand_matched = vec![false; self.low_candidates.len()];
        let mut new_candidates = Vec::new();
        for (ci, d) in unmatched_low.iter().enumerate() {
            if det_taken[ci] {
                continue;
            }
            // Skip low detections that overlap an already-spawned high track.
            if spawns
                .iter()
                .any(|s| s.class == d.class && s.rect.iou(&d.rect) >= 0.3)
            {
                continue;
            }
            let mut best: Option<(usize, f32)> = None;
            for (idx, cand) in self.low_candidates.iter().enumerate() {
                if cand_matched[idx] || cand.class != d.class {
                    continue;
                }
                let pred = cand.motion.predicted_rect();
                let cost = self.pair_cost(&pred, &d.rect);
                if cost <= 0.7 && best.is_none_or(|(_, bc)| cost < bc) {
                    best = Some((idx, cost));
                }
            }
            if let Some((idx, _)) = best {
                cand_matched[idx] = true;
                let cand = &mut self.low_candidates[idx];
                cand.motion.update(&d.rect);
                cand.last_rect = d.rect;
                cand.last_frame = frame;
                cand.hits += 1;
                cand.score_sum += d.score;
            } else if d.score >= LOW_PROMOTE_MIN_MEAN_SCORE {
                new_candidates.push(LowCandidate {
                    class: d.class,
                    motion: MotionModel::from_rect(&d.rect),
                    last_rect: d.rect,
                    last_frame: frame,
                    hits: 1,
                    score_sum: d.score,
                });
            }
        }
        let mut surviving = Vec::new();
        for (idx, cand) in self.low_candidates.drain(..).enumerate() {
            if !cand_matched[idx] {
                continue; // 1 missed frame drops unpromoted low candidate
            }
            let mean = cand.score_sum / cand.hits as f32;
            if cand.hits >= LOW_PROMOTE_MIN_HITS && mean >= LOW_PROMOTE_MIN_MEAN_SCORE {
                let id = self.next_id;
                self.next_id += 1;
                self.tracks.push(Trk {
                    id,
                    class: cand.class,
                    motion: cand.motion,
                    hits: cand.hits,
                    time_since_update: 0,
                    confirmed: cand.hits >= self.config.min_hits,
                    last_frame: cand.last_frame,
                    last_rect: cand.last_rect,
                    last_score: mean,
                    anchor: Some(ReliableAnchor {
                        frame: cand.last_frame,
                        rect: cand.last_rect,
                        score: self.config.high_score_threshold,
                    }),
                    fresh_spawn: true,
                });
                spawns.push(TrackSpawn {
                    session_track: id,
                    rect: cand.last_rect,
                    class: cand.class,
                    score: mean,
                });
            } else {
                surviving.push(cand);
            }
        }
        surviving.extend(new_candidates);
        self.low_candidates = surviving;

        TrackerTick {
            frame,
            updates,
            spawns,
            ends,
            recovered: Vec::new(),
        }
    }

    fn associate(
        &mut self,
        frame: FrameIndex,
        dets: &[&TrackedDetection],
        matched: &mut [Option<usize>],
        gate: f32,
    ) {
        let mut cm = CostMatrix::new(self.tracks.len(), dets.len());
        for (ti, t) in self.tracks.iter().enumerate() {
            let pred = t.motion.predicted_rect();
            for (di, d) in dets.iter().enumerate() {
                if d.class != t.class {
                    continue;
                }
                let cost = self.pair_cost(&pred, &d.rect) as f64;
                if cost <= gate as f64 {
                    cm.set(ti, di, cost);
                }
            }
        }
        for (ti, di) in cm.solve() {
            matched[ti] = Some(di);
        }

        // Bootstrap velocity for an isolated fast mover. Ordinary assignments
        // have priority; an ambiguous second sighting cannot establish motion.
        let mut candidates = vec![Vec::new(); self.tracks.len()];
        let mut claimants = vec![0usize; dets.len()];
        let mut assigned = vec![false; dets.len()];
        for &di in matched.iter().flatten() {
            assigned[di] = true;
        }
        for (ti, t) in self.tracks.iter().enumerate() {
            if matched[ti].is_some() || frame.0.checked_sub(t.last_frame.0) != Some(1) {
                continue;
            }
            for (di, d) in dets.iter().enumerate() {
                if t.class != d.class || assigned[di] {
                    continue;
                }
                let a = t.last_rect;
                let b = d.rect;
                let (x, y) = t.motion.predicted_rect().center();
                let tolerance = if t.hits == 1 { 3.0 } else { 1.5 };
                let (u, v) = b.center();
                if a.w.max(a.h) <= 0.05
                    && (0.7..=1.4).contains(&(b.w / a.w))
                    && (0.7..=1.4).contains(&(b.h / a.h))
                    && ((u - x) / a.w).hypot((v - y) / a.h) <= tolerance
                {
                    candidates[ti].push(di);
                    claimants[di] += 1;
                }
            }
        }
        for (ti, options) in candidates.iter().enumerate() {
            if let [di] = options.as_slice()
                && claimants[*di] == 1
            {
                matched[ti] = Some(*di);
            }
        }
    }

    /// Association cost for one (predicted, detected) pair: `1 - IoU`, with
    /// a center-distance term mixed in when either box is SMALL. Tiny
    /// fast-moving objects (remote plates) routinely have zero IoU between
    /// adjacent frames while their centers stay within a couple of box
    /// sizes — IoU alone would drop the match and spawn a fresh ID per
    /// frame. The distance term is normalized by the predicted SIZE so the
    /// gate scales with the object, and IoU still wins when it is
    /// informative (large boxes never take the distance term).
    fn pair_cost(&self, pred: &NormalizedRect, det: &NormalizedRect) -> f32 {
        let iou_cost = 1.0 - pred.iou(det);
        let small = pred.w.max(pred.h) <= self.config.small_box_max_dim
            || det.w.max(det.h) <= self.config.small_box_max_dim;
        if !small {
            return iou_cost;
        }
        let (pcx, pcy) = pred.center();
        let (dcx, dcy) = det.center();
        let dist = ((pcx - dcx).powi(2) + (pcy - dcy).powi(2)).sqrt();
        let scale = self.config.small_box_distance_factor * pred.w.max(pred.h).max(1e-4);
        let dist_cost = (dist / scale).min(1.0);
        // The size term guards identity: a distance-only match must not
        // jump onto an object of a very different scale.
        let size_ratio = (pred.w * pred.h).max(1e-8) / (det.w * det.h).max(1e-8);
        let size_ok = (0.2..=5.0).contains(&size_ratio);
        if size_ok {
            iou_cost.min(dist_cost)
        } else {
            iou_cost
        }
    }

    /// Apply a matched detection. High-score matches count toward
    /// confirmation and refresh the reliable anchor; low-score matches only
    /// refresh geometry and keep the track alive.
    fn apply_match(&mut self, ti: usize, frame: FrameIndex, d: &TrackedDetection, high: bool) {
        let t = &mut self.tracks[ti];
        t.motion.update(&d.rect);
        t.last_frame = frame;
        t.last_rect = d.rect;
        t.last_score = d.score;
        t.time_since_update = 0;
        if high {
            t.hits += 1;
            if !t.confirmed && t.hits >= self.config.min_hits {
                t.confirmed = true;
            }
            t.anchor = Some(ReliableAnchor {
                frame,
                rect: d.rect,
                score: d.score,
            });
        }
    }

    /// Engine-initiated retirement (failed recovery, user action). The ID is
    /// removed; no automatic relinking ever happens afterwards. Returns the
    /// [`TrackEnd`] event so the caller can persist `SessionEnded`.
    pub fn end_track(
        &mut self,
        session_track: u64,
        frame: FrameIndex,
        reason: EndReason,
    ) -> Option<TrackEnd> {
        if let Some(pos) = self.tracks.iter().position(|t| t.id == session_track) {
            let t = &self.tracks[pos];
            let end = TrackEnd {
                session_track,
                last_frame: t.last_frame.max(frame),
                reason,
            };
            self.tracks.remove(pos);
            return Some(end);
        }
        None
    }

    /// Remove a track created THIS frame whose spawn was suppressed by
    /// claim resolution (an established detection-backed claim already owns
    /// the geometry). Covers both tentative high-score spawns and promoted
    /// low-score candidate chains — tracks from earlier frames retire through
    /// `end_track`.
    pub fn cancel_spawn(&mut self, session_track: u64) -> bool {
        if let Some(pos) = self.tracks.iter().position(|t| t.id == session_track) {
            if self.tracks[pos].fresh_spawn {
                self.tracks.remove(pos);
                return true;
            }
        }
        false
    }

    /// Recovery acceptance: re-acquire an unmatched existing track under the
    /// SAME ID with recovered geometry. Rolling geometry and the miss
    /// counter advance, but the RELIABLE ANCHOR IS LEFT UNTOUCHED: a
    /// tracker-only acceptance is not independent confirmation, so recovery
    /// may update rolling geometry yet cannot reset its own evidence
    /// horizon. The bounded gap is always measured from the last
    /// detector/human-confirmed observation.
    pub fn reacquire(
        &mut self,
        session_track: u64,
        frame: FrameIndex,
        rect: NormalizedRect,
    ) -> bool {
        let Some(t) = self.tracks.iter_mut().find(|t| t.id == session_track) else {
            return false;
        };
        t.motion.update(&rect);
        t.last_frame = frame;
        t.last_rect = rect;
        t.time_since_update = 0;
        true
    }

    pub fn find(&self, session_track: u64) -> Option<TrackState> {
        self.tracks
            .iter()
            .find(|t| t.id == session_track)
            .map(|t| TrackState {
                id: t.id,
                class: t.class,
                confirmed: t.confirmed,
                last_frame: t.last_frame,
                last_rect: t.last_rect,
                time_since_update: t.time_since_update,
                anchor: t.anchor.clone(),
                last_score: t.last_score,
                predicted: t.motion.predicted_rect(),
            })
    }
}

pub const OBSERVATION_ORIGIN_DETECTION: ObservationOrigin = ObservationOrigin::Detection;

#[cfg(test)]
mod tests {
    use super::*;

    fn det(class: u8, x: f32, y: f32, score: f32) -> TrackedDetection {
        TrackedDetection {
            rect: NormalizedRect::new(x, y, 0.10, 0.10).unwrap(),
            class: ClassId(class),
            score,
        }
    }

    fn cfg() -> TrackerConfig {
        TrackerConfig {
            min_hits: 1,
            ..TrackerConfig::default()
        }
    }

    #[test]
    fn fast_face_bootstraps_velocity_but_ambiguous_pair_does_not() {
        let face = |x| {
            let mut d = det(1, x, 0.42, 0.75);
            d.rect.w = 0.018;
            d.rect.h = 0.035;
            d
        };
        let mut tracker = ByteTracker::new(cfg());
        for (i, x) in [0.17, 0.129, 0.085, 0.032].into_iter().enumerate() {
            let tick = tracker.tick(FrameIndex(i as u32), &[face(x)]);
            assert_eq!(tick.spawns.len(), usize::from(i == 0));
        }
        let mut tracker = ByteTracker::new(cfg());
        tracker.tick(FrameIndex(0), &[face(0.17), face(0.25)]);
        assert!(
            tracker
                .tick(FrameIndex(1), &[face(0.21)])
                .updates
                .is_empty()
        );
    }

    #[test]
    fn spawns_only_from_high_scores() {
        let mut trk = ByteTracker::new(cfg());
        let low_only = vec![det(1, 0.4, 0.4, 0.2)];
        let tick = trk.tick(FrameIndex(0), &low_only);
        assert!(tick.spawns.is_empty(), "low score must not spawn");
        let high = vec![det(1, 0.4, 0.4, 0.9)];
        let tick = trk.tick(FrameIndex(1), &high);
        assert_eq!(tick.spawns.len(), 1);
    }

    #[test]
    fn class_isolation() {
        let mut trk = ByteTracker::new(cfg());
        trk.tick(FrameIndex(0), &[det(1, 0.2, 0.2, 0.9)]);
        // Same position but different class: no association, spawns a new ID.
        let tick = trk.tick(FrameIndex(1), &[det(3, 0.2, 0.2, 0.9)]);
        assert_eq!(tick.spawns.len(), 1);
        assert!(tick.updates.is_empty());
    }

    #[test]
    fn follows_object_with_dropping_confidence() {
        let mut trk = ByteTracker::new(cfg());
        trk.tick(FrameIndex(0), &[det(3, 0.10, 0.10, 0.9)]);
        trk.tick(FrameIndex(1), &[det(3, 0.11, 0.10, 0.8)]);
        // Confidence dips into the low pool: still associated, same ID.
        let tick = trk.tick(FrameIndex(2), &[det(3, 0.12, 0.10, 0.2)]);
        assert_eq!(tick.updates.len(), 1);
        assert_eq!(tick.updates[0].source, MatchSource::LowScore);
        assert!(tick.updates[0].confirmed);
        assert!(tick.spawns.is_empty());
    }

    #[test]
    fn empty_frame_ticks_and_eventually_ages_out() {
        let mut trk = ByteTracker::new(cfg());
        trk.tick(FrameIndex(0), &[det(1, 0.2, 0.2, 0.9)]);
        let max_age = trk.config().max_age_frames;
        let mut last = None;
        for i in 1..=(max_age + 2) {
            let tick = trk.tick(FrameIndex(i), &[]);
            if !tick.ends.is_empty() {
                last = Some((i, tick.ends[0].reason));
            }
        }
        let (end_frame, reason) = last.expect("track must age out");
        assert_eq!(end_frame, max_age + 1);
        assert_eq!(reason, EndReason::WindowExpired);
    }

    #[test]
    fn returning_detection_takes_over_same_id() {
        let mut trk = ByteTracker::new(TrackerConfig {
            max_age_frames: 5,
            ..cfg()
        });
        trk.tick(FrameIndex(0), &[det(1, 0.2, 0.2, 0.9)]);
        // Gap with no detections.
        trk.tick(FrameIndex(1), &[]);
        // Object returns at a nearby position: same session ID, no new spawn.
        let tick = trk.tick(FrameIndex(2), &[det(1, 0.21, 0.2, 0.85)]);
        assert!(tick.spawns.is_empty(), "return must not spawn a new ID");
        assert_eq!(tick.updates.len(), 1);
        assert!(tick.updates[0].confirmed);
    }

    #[test]
    fn crossing_objects_keep_ids_via_assignment() {
        // Two objects swap x positions; IoU-based optimal assignment keeps
        // them straight across the swap frame.
        let mut trk = ByteTracker::new(TrackerConfig {
            min_hits: 1,
            high_gate_distance: 0.9, // permissive gate for this synthetic test
            ..TrackerConfig::default()
        });
        trk.tick(
            FrameIndex(0),
            &[det(1, 0.10, 0.50, 0.9), det(1, 0.80, 0.50, 0.9)],
        );
        let ids: Vec<u64> = trk.states().iter().map(|s| s.id).collect();
        // Swap positions; predicted motion stays put, so each detection is
        // nearest to its ORIGINAL track after assignment.
        trk.tick(
            FrameIndex(1),
            &[det(1, 0.78, 0.50, 0.9), det(1, 0.12, 0.50, 0.9)],
        );
        let s = trk.states();
        let first = s.iter().find(|t| t.id == ids[0]).unwrap();
        let second = s.iter().find(|t| t.id == ids[1]).unwrap();
        assert!(first.last_rect.x < second.last_rect.x, "ids must not swap");
    }

    #[test]
    fn tiny_fast_plate_keeps_one_id_across_frames() {
        // The driving-clip truck defect: a small plate whose box nearly
        // doubles and slides right every frame has ~zero IoU between
        // adjacent frames. IoU-only association spawned a fresh ID per
        // frame (17 IDs in 17 frames); the small-box distance cost keeps
        // ONE established ID that confirms and follows the plate.
        let mut trk = ByteTracker::new(cfg());
        let mut id = 0u64;
        let frames = [
            (0.733, 0.008, 0.010),
            (0.743, 0.012, 0.010),
            (0.754, 0.013, 0.013),
            (0.768, 0.013, 0.012),
            (0.777, 0.012, 0.013),
            (0.785, 0.016, 0.013),
            (0.795, 0.016, 0.013),
            (0.810, 0.016, 0.014),
            (0.824, 0.017, 0.013),
            (0.839, 0.019, 0.016),
        ];
        for (i, (x, w, h)) in frames.iter().enumerate() {
            let dets = vec![TrackedDetection {
                rect: NormalizedRect::new(*x, 0.573 + 0.003 * i as f32, *w, *h).unwrap(),
                class: ClassId(3),
                score: 0.5,
            }];
            let tick = trk.tick(FrameIndex(i as u32), &dets);
            if i == 0 {
                id = tick.spawns[0].session_track;
            } else {
                assert!(
                    tick.spawns.is_empty(),
                    "frame {i} must not spawn a duplicate ID (got {:?})",
                    tick.spawns
                );
                assert_eq!(tick.updates.len(), 1);
                assert_eq!(tick.updates[0].session_track, id);
            }
        }
        assert_eq!(trk.states().len(), 1, "exactly one ID for one plate");
    }

    #[test]
    fn reacquire_does_not_reset_the_evidence_horizon() {
        // Recovery updates rolling geometry but must never refresh the
        // reliable anchor: the bounded gap is measured from the last
        // DETECTOR-confirmed frame, so a tracker-only chain cannot live
        // forever (the 306-frame sign false track).
        let mut trk = ByteTracker::new(TrackerConfig {
            min_hits: 1,
            ..cfg()
        });
        trk.tick(FrameIndex(0), &[det(3, 0.5, 0.5, 0.9)]);
        // Frame 1's high-score match confirms the tentative track and sets
        // the reliable anchor (spawns carry none).
        trk.tick(FrameIndex(1), &[det(3, 0.5, 0.5, 0.9)]);
        let anchor_frame = trk.states()[0].anchor.as_ref().unwrap().frame;
        assert_eq!(anchor_frame, FrameIndex(1));
        for i in 2..10u32 {
            let rect = NormalizedRect::new(0.5 + 0.01 * i as f32, 0.5, 0.1, 0.1).unwrap();
            assert!(trk.reacquire(1, FrameIndex(i), rect));
            let s = &trk.states()[0];
            let anchor = s.anchor.as_ref().unwrap();
            assert_eq!(anchor.frame, FrameIndex(1), "anchor must stay at frame 1");
            assert_eq!(s.time_since_update, 0, "rolling state does advance");
        }
    }

    #[test]
    fn persistent_low_score_chain_promotes_while_single_frame_noise_does_not() {
        let mut trk = ByteTracker::new(cfg());
        // Single low-score blip on frame 0 must not spawn.
        let t0 = trk.tick(FrameIndex(0), &[det(1, 0.2, 0.2, 0.22)]);
        assert!(t0.spawns.is_empty());
        // Missed frame 1 clears the blip.
        let t1 = trk.tick(FrameIndex(1), &[]);
        assert!(t1.spawns.is_empty());
        assert!(trk.states().is_empty());

        // Four consecutive consistent low-score detections promote on the 4th.
        for f in 2..=5u32 {
            let x = 0.4 + 0.005 * (f - 2) as f32;
            let tick = trk.tick(FrameIndex(f), &[det(1, x, 0.4, 0.24)]);
            if f < 5 {
                assert!(tick.spawns.is_empty(), "frame {f} should not promote yet");
            } else {
                assert_eq!(tick.spawns.len(), 1, "frame 5 should promote low chain");
            }
        }
        assert_eq!(trk.states().len(), 1);
    }

    #[test]
    fn unconfirmed_tracks_expire_before_confirmed_window() {
        let mut trk = ByteTracker::new(TrackerConfig {
            min_hits: 3,
            max_age_frames: 30,
            ..TrackerConfig::default()
        });
        trk.tick(FrameIndex(0), &[det(1, 0.2, 0.2, 0.9)]);
        assert!(!trk.states()[0].confirmed);
        trk.tick(FrameIndex(1), &[]);
        trk.tick(FrameIndex(2), &[]);
        assert_eq!(trk.states().len(), 1);
        let tick = trk.tick(FrameIndex(3), &[]);
        assert!(
            trk.states().is_empty(),
            "unconfirmed track must prune quickly"
        );
        assert_eq!(tick.ends.len(), 1);
    }

    #[test]
    fn cancel_spawn_removes_promoted_low_score_spawn_and_preserves_older_tracks() {
        let mut trk = ByteTracker::new(cfg());
        // Establish an older track on frame 0 so we verify cancel_spawn cannot
        // remove tracks from earlier frames.
        let t0 = trk.tick(FrameIndex(0), &[det(1, 0.1, 0.1, 0.9)]);
        let older_id = t0.spawns[0].session_track;

        // Build a 4-frame low-score chain at a separate location; it promotes
        // on frame 3 with hits == 4 and anchor == Some(...).
        let mut promoted_id = None;
        for f in 1..=4u32 {
            let x = 0.6 + 0.005 * (f - 1) as f32;
            let tick = trk.tick(
                FrameIndex(f),
                &[det(1, 0.1, 0.1, 0.9), det(1, x, 0.6, 0.24)],
            );
            if f == 4 {
                assert_eq!(tick.spawns.len(), 1);
                promoted_id = Some(tick.spawns[0].session_track);
            }
        }
        let promoted_id = promoted_id.expect("promoted low-score spawn");

        // Older track must NOT be cancellable.
        assert!(!trk.cancel_spawn(older_id));
        // Freshly promoted low-score spawn MUST be cancellable so a suppressed
        // spawn never lingers without a SessionFirstSeen in the project.
        assert!(trk.cancel_spawn(promoted_id));
        assert!(trk.states().iter().all(|s| s.id != promoted_id));
        assert!(trk.states().iter().any(|s| s.id == older_id));
    }
}
