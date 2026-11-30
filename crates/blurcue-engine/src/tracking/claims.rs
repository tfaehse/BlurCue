//! Joint same-class claim resolution for one presented frame.
//!
//! Every frame produces competing claims on the same pixels: detection-
//! backed updates (ByteTrack matched a fresh detector box), spawns (fresh
//! detector boxes that matched no track) and recovery proposals (UETrack
//! steps for tracks association missed). The detector's per-class NMS runs
//! BEFORE the tracker and cannot see a later recovery proposal colliding
//! with a detection-backed owner — so storage and rendering must resolve
//! all same-class claims jointly first.
//!
//! Per-frame rule: favor the fresh detection for GEOMETRY
//! and the best-supported established ID for IDENTITY. Recovery may reclaim
//! an unassigned detection or propose uncovered geometry; it may not create
//! a second owner for pixels a detection-backed claim already covers this
//! frame. Uncertainty is surfaced as a dropped claim with a reason, never a
//! silent double-redaction of one object with two IDs.
//!
//! Genuine nearby/crossing objects stay separate: resolution only merges
//! claims whose boxes nearly coincide (IoU well above the tracker's gates,
//! plus a tiny-box center rule for the zero-IoU adjacent-frame case), and
//! update-vs-update comparisons use IoU only so two real small plates close
//! together can never be adjudicated into one.

use blurcue_domain::NormalizedRect;

use super::bytetrack::{TrackSpawn, TrackUpdate};

/// Two claims describe the same physical object when their boxes nearly
/// coincide. The tiny-box rule covers adjacent-frame zero-IoU pairs (a
/// small plate moving fast) where centers still sit within a box size or
/// so of each other.
fn same_object(a: &NormalizedRect, b: &NormalizedRect, tiny_max_dim: f32) -> bool {
    let iou = a.iou(b);
    if iou >= 0.4 {
        return true;
    }
    let a_small = a.w.max(a.h) <= tiny_max_dim;
    let b_small = b.w.max(b.h) <= tiny_max_dim;
    if !(a_small && b_small) {
        return false;
    }
    let (acx, acy) = a.center();
    let (bcx, bcy) = b.center();
    let dist = ((acx - bcx).powi(2) + (acy - bcy).powi(2)).sqrt();
    let scale = a.w.max(a.h).max(b.w.max(b.h)).max(1e-4);
    dist <= 1.5 * scale
}

/// Outcome of resolving one frame's claims.
#[derive(Default)]
pub struct ClaimResolution {
    pub recovered: Vec<TrackUpdate>,
    pub updates: Vec<TrackUpdate>,
    pub spawns: Vec<TrackSpawn>,
    /// Recovery claims dropped this frame: (session track, reason). Each
    /// dropped claim counts as a failed recovery attempt for that track.
    pub dropped_recovery: Vec<(u64, String)>,
    /// This-frame spawns suppressed because an established detection-backed
    /// claim already owns the geometry: (session track, reason). The caller
    /// must remove the just-created tentative tracker state.
    pub suppressed_spawns: Vec<(u64, String)>,
    /// Detection-backed updates dropped because a better-supported update
    /// of the same class owns the same geometry: (session track, reason).
    pub dropped_updates: Vec<(u64, String)>,
}

/// Resolve all same-class claims for one frame. Input order is the tracker
/// tick's natural order; the result keeps only one owner per physical
/// object per class.
pub fn resolve_same_class_claims(
    mut recovered: Vec<TrackUpdate>,
    mut updates: Vec<TrackUpdate>,
    mut spawns: Vec<TrackSpawn>,
) -> ClaimResolution {
    let mut res = ClaimResolution::default();

    // --- 1. Detection-backed updates: drop same-class near-identical pairs,
    //       keeping the stronger evidence (score, then the lower/older ID).
    updates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.session_track.cmp(&b.session_track))
    });
    let mut kept_updates: Vec<TrackUpdate> = Vec::new();
    for u in updates.drain(..) {
        if let Some(dup) = kept_updates.iter().find(|k| {
            k.class == u.class
                && (k.rect.iou(&u.rect) >= UPDATE_DUPLICATE_IOU
                    || io_min(&k.rect, &u.rect) >= UPDATE_CONTAINMENT_IO_MIN)
        }) {
            res.dropped_updates.push((
                u.session_track,
                format!(
                    "duplicate of track {} on the same object",
                    dup.session_track
                ),
            ));
        } else {
            kept_updates.push(u);
        }
    }
    let updates = kept_updates;

    // --- 2. Recovery proposals: drop any that collide with an established
    //       detection-backed update of the same class. Unassigned fresh
    //       spawns do NOT evict an established recovered track — Step 4 favors
    //       the established ID for identity and reclaims the fresh geometry.
    let mut kept_recovered = Vec::new();
    for r in recovered.drain(..) {
        let update_collision = updates
            .iter()
            .find(|u| u.class == r.class && same_object(&u.rect, &r.rect, SMALL_BOX_MAX_DIM));
        match update_collision {
            Some(owner) => res.dropped_recovery.push((
                r.session_track,
                format!(
                    "recovery collided with detection-backed track {}",
                    owner.session_track
                ),
            )),
            None => kept_recovered.push(r),
        }
    }

    // --- 3. Remaining recovery proposals: two lost tracks recovering onto
    //       the same object keep only the best-supported one.
    kept_recovered.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.session_track.cmp(&b.session_track))
    });
    let mut resolved_recovered: Vec<TrackUpdate> = Vec::new();
    for r in kept_recovered {
        if let Some(dup) = resolved_recovered
            .iter()
            .find(|k| k.class == r.class && same_object(&k.rect, &r.rect, SMALL_BOX_MAX_DIM))
        {
            res.dropped_recovery.push((
                r.session_track,
                format!("duplicate recovery of track {}'s object", dup.session_track),
            ));
        } else {
            resolved_recovered.push(r);
        }
    }

    // --- 4. Spawns: suppress a fresh ID when an ESTABLISHED update OR kept
    //       recovery claim already owns the same geometry this frame. When
    //       suppressing in favor of a recovered track, adopt the fresh
    //       detection's box geometry on the established ID.
    let mut kept_spawns = Vec::new();
    for s in spawns.drain(..) {
        if let Some(u) = updates
            .iter()
            .find(|u| u.class == s.class && same_object(&u.rect, &s.rect, SMALL_BOX_MAX_DIM))
        {
            res.suppressed_spawns.push((
                s.session_track,
                format!("spawn duplicated established track {}", u.session_track),
            ));
        } else if let Some(r) = resolved_recovered
            .iter_mut()
            .find(|r| r.class == s.class && same_object(&r.rect, &s.rect, SMALL_BOX_MAX_DIM))
        {
            r.rect = s.rect;
            r.score = s.score;
            res.suppressed_spawns.push((
                s.session_track,
                format!("spawn duplicated established track {}", r.session_track),
            ));
        } else {
            kept_spawns.push(s);
        }
    }

    res.recovered = resolved_recovered;
    res.updates = updates;
    res.spawns = kept_spawns;
    res
}

/// Max side (normalized) under which the tiny-box center rule applies in
/// claim resolution. Matches the tracker's association threshold.
pub const SMALL_BOX_MAX_DIM: f32 = 0.02;

/// Same-class update-vs-update duplicate threshold. Sits just UNDER the
/// detector NMS level: the residual NMS pairs (a plate plus its shadow
/// strip at IoU just below the merge threshold) resolve to one owner here
/// instead of forming twin detection-backed tracks.
pub const UPDATE_DUPLICATE_IOU: f32 = 0.45;

/// Same-class update-vs-update containment threshold: when the overlap
/// covers this fraction of the SMALLER box, one box nearly contains the
/// other (a plate plus a diagonal bumper/shadow strip whose overall IoU
/// stays below [`UPDATE_DUPLICATE_IOU`]) — one owner. Distinct nearby
/// objects never reach it.
pub const UPDATE_CONTAINMENT_IO_MIN: f32 = 0.7;

/// Intersection over the smaller box's area.
fn io_min(a: &NormalizedRect, b: &NormalizedRect) -> f32 {
    let iw = (a.x + a.w).min(b.x + b.w) - a.x.max(b.x);
    let ih = (a.y + a.h).min(b.y + b.h) - a.y.max(b.y);
    let inter = iw.max(0.0) * ih.max(0.0);
    let min_area = a.area().min(b.area()).max(1e-8);
    inter / min_area
}

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_domain::{ClassId, NormalizedRect};

    fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
        NormalizedRect::new(x, y, w, h).unwrap()
    }

    fn update(id: u64, class: u8, r: NormalizedRect, score: f32) -> TrackUpdate {
        TrackUpdate {
            session_track: id,
            rect: r,
            class: ClassId(class),
            score,
            source: super::super::bytetrack::MatchSource::HighScore,
            confirmed: true,
        }
    }

    fn recovery(id: u64, class: u8, r: NormalizedRect, score: f32) -> TrackUpdate {
        TrackUpdate {
            session_track: id,
            rect: r,
            class: ClassId(class),
            score,
            source: super::super::bytetrack::MatchSource::HighScore,
            confirmed: true,
        }
    }

    fn spawn(id: u64, class: u8, r: NormalizedRect, score: f32) -> TrackSpawn {
        TrackSpawn {
            session_track: id,
            rect: r,
            class: ClassId(class),
            score,
        }
    }

    #[test]
    fn recovery_colliding_with_detection_is_dropped() {
        // The 450 pattern: track 55 recovered onto the plate, track 69
        // matched the fresh detection on the same plate.
        let plate = rect(0.643, 0.548, 0.028, 0.017);
        let res = resolve_same_class_claims(
            vec![recovery(55, 3, plate, 0.78)],
            vec![update(69, 3, plate, 0.51)],
            vec![],
        );
        assert_eq!(res.updates.len(), 1);
        assert_eq!(res.updates[0].session_track, 69);
        assert!(res.recovered.is_empty());
        assert_eq!(res.dropped_recovery.len(), 1);
        assert_eq!(res.dropped_recovery[0].0, 55);
    }

    #[test]
    fn distant_recovery_of_another_object_is_kept() {
        // Two physical objects: the detection on the green Fiat, the
        // recovery on the white car at the frame edge.
        let res = resolve_same_class_claims(
            vec![recovery(68, 3, rect(0.96, 0.547, 0.030, 0.027), 0.7)],
            vec![update(69, 3, rect(0.643, 0.548, 0.028, 0.017), 0.5)],
            vec![],
        );
        assert_eq!(res.recovered.len(), 1);
        assert_eq!(res.updates.len(), 1);
        assert!(res.dropped_recovery.is_empty());
    }

    #[test]
    fn spawn_on_an_established_track_is_suppressed() {
        // NMS kept two boxes of one plate; one matched track 69, the other
        // spawned 76.
        let det_a = rect(0.643, 0.548, 0.028, 0.017);
        let det_b = rect(0.644, 0.548, 0.029, 0.018);
        let res = resolve_same_class_claims(
            vec![],
            vec![update(69, 3, det_a, 0.51)],
            vec![spawn(76, 3, det_b, 0.44)],
        );
        assert_eq!(res.updates.len(), 1);
        assert!(res.spawns.is_empty());
        assert_eq!(res.suppressed_spawns.len(), 1);
        assert_eq!(res.suppressed_spawns[0].0, 76);
    }

    #[test]
    fn two_genuine_nearby_tiny_plates_survive() {
        // Two real cars crossing: two tiny plates ~2 box widths apart.
        // The center rule (≤1.5 sizes) must NOT merge them.
        let a = rect(0.400, 0.560, 0.008, 0.004);
        let b = rect(0.418, 0.560, 0.009, 0.004);
        let res = resolve_same_class_claims(
            vec![],
            vec![update(1, 3, a, 0.6), update(2, 3, b, 0.6)],
            vec![],
        );
        assert_eq!(res.updates.len(), 2, "distinct objects both kept");
        assert!(res.dropped_updates.is_empty());
    }

    #[test]
    fn tiny_zero_iou_recovery_next_to_detection_is_caught() {
        // Fast tiny plate: recovery proposal drifted to zero IoU with the
        // fresh detection but the centers sit within a box size.
        let det = rect(0.479, 0.547, 0.011, 0.005);
        let rec = rect(0.492, 0.547, 0.009, 0.004);
        let res = resolve_same_class_claims(
            vec![recovery(27, 3, rec, 0.4)],
            vec![update(28, 3, det, 0.5)],
            vec![],
        );
        assert!(res.recovered.is_empty());
        assert_eq!(res.updates[0].session_track, 28);
    }

    #[test]
    fn two_recoveries_on_one_object_keep_the_better_supported() {
        let res = resolve_same_class_claims(
            vec![
                recovery(10, 3, rect(0.502, 0.5, 0.02, 0.01), 0.6),
                recovery(11, 3, rect(0.499, 0.501, 0.02, 0.01), 0.8),
            ],
            vec![],
            vec![],
        );
        assert_eq!(res.recovered.len(), 1);
        assert_eq!(res.recovered[0].session_track, 11, "higher score wins");
        assert_eq!(res.dropped_recovery[0].0, 10);
    }

    #[test]
    fn different_classes_never_collide() {
        // A face box and a plate box legitimately overlap on one person.
        let r = rect(0.5, 0.5, 0.1, 0.1);
        let res = resolve_same_class_claims(
            vec![recovery(1, 1, r, 0.7)],
            vec![update(2, 3, r, 0.7)],
            vec![],
        );
        assert_eq!(res.recovered.len(), 1);
        assert_eq!(res.updates.len(), 1);
    }

    #[test]
    fn plate_plus_bumper_strip_resolves_to_one_owner() {
        // The driving-clip residual at frame 436: the white car's plate
        // (track 36) and a diagonal bumper strip (track 43) sit at IoU
        // 0.42 — under the duplicate threshold — but the strip is ~72%
        // contained in the plate box. Containment resolves it to one
        // owner; the higher-score plate survives.
        let plate = rect(0.863, 0.546, 0.022, 0.018);
        let strip = rect(0.860, 0.555, 0.025, 0.011);
        let res = resolve_same_class_claims(
            vec![],
            vec![update(36, 3, plate, 0.9), update(43, 3, strip, 0.67)],
            vec![],
        );
        assert_eq!(res.updates.len(), 1);
        assert_eq!(res.updates[0].session_track, 36);
        assert_eq!(res.dropped_updates[0].0, 43);
    }

    #[test]
    fn spawn_colliding_with_recovered_track_preserves_established_id() {
        let det = rect(0.50, 0.50, 0.04, 0.03);
        let rec = rect(0.505, 0.502, 0.04, 0.03);
        let res = resolve_same_class_claims(
            vec![recovery(12, 1, rec, 0.65)],
            vec![],
            vec![spawn(44, 1, det, 0.80)],
        );
        assert_eq!(res.recovered.len(), 1);
        assert_eq!(res.recovered[0].session_track, 12);
        assert_eq!(res.recovered[0].rect, det);
        assert!(res.spawns.is_empty());
        assert_eq!(res.suppressed_spawns.len(), 1);
        assert_eq!(res.suppressed_spawns[0].0, 44);
    }

    #[test]
    fn update_vs_update_uses_iou_only() {
        // Two tiny plates one box size apart: IoU 0 → both stay. The tiny
        // center rule is deliberately NOT applied between two updates so
        // duplicate suppression can never hide a second real plate.
        let a = rect(0.400, 0.560, 0.008, 0.004);
        let b = rect(0.409, 0.560, 0.008, 0.004);
        let res = resolve_same_class_claims(
            vec![],
            vec![update(1, 3, a, 0.6), update(2, 3, b, 0.6)],
            vec![],
        );
        assert_eq!(res.updates.len(), 2);
    }
}
