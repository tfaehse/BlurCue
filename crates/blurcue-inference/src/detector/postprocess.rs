//! Output decoding and merging: per-query sigmoid scores, class selection,
//! per-view coordinate inversion, cross-view per-class NMS and margin growth.
//!
//! Measured semantics (see `models/detection/manifest.toml`):
//! - `labels` are RAW per-class logits; the score is `sigmoid(logit)`.
//! - Channel `num_classes` (5) is the untrained no-object slot and is
//!   excluded; channels `0..num_classes` map to `ClassId` directly.
//! - `dets` are normalized cxcywh boxes over the model input.

use blurcue_domain::{ClassId, NormalizedRect};

use super::preprocess::ViewTransform;
use super::{Detection, DetectorConfig};

/// Smaller-box containment threshold for cross-view / duplicate fusion.
const CONTAINMENT_NMS_IO_MIN: f32 = 0.7;

/// Model-space margin within which a box is considered touching a tile border.
const TILE_EDGE_EPS: f32 = 0.02;

/// Extra WBF weight for high-resolution square/tile/ROI views compared to the
/// aspect-stretched full-frame view.
const TILE_VIEW_WEIGHT: f32 = 1.35;

fn io_min(a: &NormalizedRect, b: &NormalizedRect) -> f32 {
    let iw = (a.x + a.w).min(b.x + b.w) - a.x.max(b.x);
    let ih = (a.y + a.h).min(b.y + b.h) - a.y.max(b.y);
    let inter = iw.max(0.0) * ih.max(0.0);
    let min_area = a.area().min(b.area()).max(1e-8);
    inter / min_area
}

/// One decoded detection in frame-normalized coordinates, before merging.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedCandidate {
    /// Pre-margin geometry in frame-normalized coordinates.
    pub raw_rect: NormalizedRect,
    pub class: ClassId,
    pub score: f32,
    /// Relative geometry weight of the view that produced this candidate
    /// (higher for unstretched high-res tiles/ROIs than stretched full frames).
    pub view_weight: f32,
    /// True when the box touches an *internal* crop boundary (a tile edge that
    /// is strictly inside the outer video frame), indicating possible clipping.
    pub touches_internal_tile_edge: bool,
}

impl DecodedCandidate {
    /// Convenience constructor for tests and single-view callers.
    pub fn simple(raw_rect: NormalizedRect, class: ClassId, score: f32) -> Self {
        Self {
            raw_rect,
            class,
            score,
            view_weight: 1.0,
            touches_internal_tile_edge: false,
        }
    }
}

/// sigmoid(logit) with clamped exponent, matching the RF-DETR export decoder.
pub fn sigmoid(logit: f32) -> f32 {
    let x = -logit.clamp(-88.0, 88.0);
    1.0 / (1.0 + x.exp())
}

/// Decode one view's raw outputs into candidates.
///
/// * `dets`/`labels`: flattened `[1, num_queries, 4]` / `[1, num_queries,
///   num_channels]` f32 rows as returned by the session.
/// * `background_channel`: the excluded no-object slot (5 for this model).
///
/// Mirrors the RF-DETR export decoder's multi-class ranking: every
/// (query, selected class) pair whose sigmoid score reaches
/// `cfg.low_score_threshold` is emitted (a query may contribute more than one
/// detection, on different classes). Sub-`high_score_threshold` rows are kept
/// for the engine's low-score pool.
#[allow(clippy::too_many_arguments)]
pub fn decode_view(
    dets: &[f32],
    labels: &[f32],
    num_queries: usize,
    num_channels: usize,
    background_channel: usize,
    transform: &ViewTransform,
    cfg: &DetectorConfig,
    out: &mut Vec<DecodedCandidate>,
) {
    let mut selected_mask = [0u64; 4];
    for c in &cfg.selected_classes {
        selected_mask[(c.0 / 64) as usize] |= 1u64 << (c.0 % 64);
    }
    let (cx, cy, cw, ch) = transform.crop;
    let is_tile = cw < transform.frame_w || ch < transform.frame_h;
    let view_weight = if is_tile { TILE_VIEW_WEIGHT } else { 1.0 };
    let has_internal_left = cx > 0;
    let has_internal_top = cy > 0;
    let has_internal_right = cx + cw < transform.frame_w;
    let has_internal_bottom = cy + ch < transform.frame_h;

    for q in 0..num_queries {
        let dets_row = &dets[q * 4..q * 4 + 4];
        let labels_row = &labels[q * num_channels..q * num_channels + num_channels];
        for (c, &logit) in labels_row.iter().enumerate() {
            let is_selected = c < 256 && ((selected_mask[c / 64] >> (c % 64)) & 1) != 0;
            if c == background_channel || !is_selected {
                continue;
            }
            let class_id = ClassId(c as u8);
            let score = sigmoid(logit);
            if score < cfg.low_threshold_for(class_id) {
                continue;
            }
            // Normalized cxcywh -> normalized xyxy in model space -> frame space.
            let cx_m = dets_row[0];
            let cy_m = dets_row[1];
            let w = dets_row[2];
            let h = dets_row[3];
            let x1 = cx_m - w / 2.0;
            let y1 = cy_m - h / 2.0;
            let x2 = cx_m + w / 2.0;
            let y2 = cy_m + h / 2.0;
            let raw = transform.model_rect_to_frame(x1, y1, x2, y2);
            // Drop degenerate boxes and boxes entirely outside the frame.
            if raw.w <= 0.0 || raw.h <= 0.0 {
                continue;
            }
            let clamped = raw.clamp_to_unit();
            if clamped.w <= 0.0 || clamped.h <= 0.0 {
                continue;
            }
            let touches_internal_tile_edge = (has_internal_left && x1 <= TILE_EDGE_EPS)
                || (has_internal_top && y1 <= TILE_EDGE_EPS)
                || (has_internal_right && x2 >= 1.0 - TILE_EDGE_EPS)
                || (has_internal_bottom && y2 >= 1.0 - TILE_EDGE_EPS);
            out.push(DecodedCandidate {
                raw_rect: clamped,
                class: class_id,
                score,
                view_weight,
                touches_internal_tile_edge,
            });
        }
    }
}

/// Deterministic ordering for cross-view fusion: unclipped boxes first (when
/// comparing tile-clipped vs full boxes), then descending score, ties broken
/// by geometry `(x, y, w, h)` ascending and class.
fn candidate_order_key(c: &DecodedCandidate) -> (u8, f32, f32, f32, f32, f32, u8) {
    (
        u8::from(c.touches_internal_tile_edge),
        -c.score,
        c.raw_rect.x,
        c.raw_rect.y,
        c.raw_rect.w,
        c.raw_rect.h,
        c.class.0,
    )
}

/// Per-class Weighted Boxes Fusion (WBF) over all views' candidates at
/// `merge_iou`.
///
/// Overlapping same-class candidates (IoU > `merge_iou` or smaller-box
/// containment > `CONTAINMENT_NMS_IO_MIN`) are grouped into clusters. Within
/// each cluster:
/// - If any candidate is NOT clipped by an internal tile edge, clipped
///   candidates are excluded from geometry averaging so a sliced half-box
///   never pulls the fused box inward.
/// - Remaining boxes are averaged by `score * view_weight`, giving higher
///   geometric fidelity to unstretched high-resolution tile/ROI views while
///   keeping the cluster's highest confidence score.
/// - Singleton clusters return their exact original box unchanged.
pub fn merge_candidates(cands: Vec<DecodedCandidate>, merge_iou: f32) -> Vec<DecodedCandidate> {
    let mut sorted: Vec<DecodedCandidate> = cands;
    sorted.sort_by(|a, b| {
        candidate_order_key(a)
            .partial_cmp(&candidate_order_key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let apply_containment = merge_iou < 1.0;

    struct Cluster {
        class: ClassId,
        rep: NormalizedRect,
        members: Vec<DecodedCandidate>,
    }

    let mut clusters: Vec<Cluster> = Vec::new();
    for cand in sorted {
        let matched = clusters.iter_mut().find(|cl| {
            cl.class == cand.class
                && (cl.rep.iou(&cand.raw_rect) > merge_iou
                    || (apply_containment
                        && io_min(&cl.rep, &cand.raw_rect) > CONTAINMENT_NMS_IO_MIN))
        });
        if let Some(cl) = matched {
            cl.members.push(cand);
        } else {
            clusters.push(Cluster {
                class: cand.class,
                rep: cand.raw_rect,
                members: vec![cand],
            });
        }
    }

    let mut fused: Vec<DecodedCandidate> = Vec::with_capacity(clusters.len());
    for cl in clusters {
        if cl.members.len() == 1 {
            fused.push(cl.members[0]);
            continue;
        }
        let has_unclipped = cl.members.iter().any(|m| !m.touches_internal_tile_edge);
        let mut sum_w = 0.0f32;
        let mut x1 = 0.0f32;
        let mut y1 = 0.0f32;
        let mut x2 = 0.0f32;
        let mut y2 = 0.0f32;
        let mut best_score = 0.0f32;
        let mut best_view_weight = 1.0f32;
        for m in &cl.members {
            best_score = best_score.max(m.score);
            if has_unclipped && m.touches_internal_tile_edge {
                continue;
            }
            let w = (m.score * m.view_weight.max(0.01)).max(1e-6);
            sum_w += w;
            x1 += m.raw_rect.x * w;
            y1 += m.raw_rect.y * w;
            x2 += m.raw_rect.right() * w;
            y2 += m.raw_rect.bottom() * w;
            best_view_weight = best_view_weight.max(m.view_weight);
        }
        if sum_w <= 0.0 {
            fused.push(cl.members[0]);
            continue;
        }
        let fx1 = (x1 / sum_w).clamp(0.0, 1.0);
        let fy1 = (y1 / sum_w).clamp(0.0, 1.0);
        let fx2 = (x2 / sum_w).clamp(fx1, 1.0);
        let fy2 = (y2 / sum_w).clamp(fy1, 1.0);
        let rect = NormalizedRect::new(fx1, fy1, (fx2 - fx1).max(1e-6), (fy2 - fy1).max(1e-6))
            .unwrap_or(cl.members[0].raw_rect)
            .clamp_to_unit();
        fused.push(DecodedCandidate {
            raw_rect: rect,
            class: cl.class,
            score: best_score,
            view_weight: best_view_weight,
            touches_internal_tile_edge: !has_unclipped,
        });
    }

    fused.sort_by(|a, b| {
        candidate_order_key(a)
            .partial_cmp(&candidate_order_key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    fused
}

/// Convert merged candidates to output detections: margin growth applied
/// LAST, with the raw rect retained for the engine's tracker.
pub fn into_detections(cands: Vec<DecodedCandidate>, cfg: &DetectorConfig) -> Vec<Detection> {
    cands
        .into_iter()
        .map(|c| {
            let rect = c.raw_rect.grow(cfg.margin);
            Detection {
                rect,
                raw_rect: c.raw_rect,
                class: c.class,
                score: c.score,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
        NormalizedRect::new(x, y, w, h).unwrap()
    }

    fn cand(x: f32, y: f32, w: f32, h: f32, class: u8, score: f32) -> DecodedCandidate {
        DecodedCandidate::simple(rect(x, y, w, h), ClassId(class), score)
    }

    #[test]
    fn sigmoid_matches_reference_values() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((sigmoid(2.0) - 0.8807971).abs() < 1e-6);
        assert!((sigmoid(-3.0) - 0.047425874).abs() < 1e-6);
        // Extremes clamp instead of overflowing.
        assert!(sigmoid(-1000.0).abs() < 1e-10);
        assert!((sigmoid(1000.0) - 1.0).abs() < 1e-7);
    }

    #[test]
    fn decode_applies_background_and_class_filter() {
        let transform = ViewTransform {
            crop: (0, 0, 320, 240),
            frame_w: 320,
            frame_h: 240,
        };
        let cfg = DetectorConfig {
            selected_classes: vec![ClassId(1)],
            low_score_threshold: 0.1,
            ..DetectorConfig::default()
        };
        // 2 queries, 6 channels. Query 0: face logit 2.0 (score ~0.881),
        // plate logit 1.0, background logit 5.0 (must be ignored).
        // Query 1: face logit -3.0 (~0.047, below threshold).
        let dets = [0.5, 0.5, 0.2, 0.4, 0.1, 0.1, 0.05, 0.05];
        let labels = [0.0, 2.0, 0.0, 1.0, 0.0, 5.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0];
        let mut out = Vec::new();
        decode_view(&dets, &labels, 2, 6, 5, &transform, &cfg, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].class, ClassId(1));
        assert!((out[0].score - 0.8807971).abs() < 1e-6);
        // cxcywh (0.5,0.5,0.2,0.4) -> xyxy (0.4,0.3,0.6,0.7) -> frame is
        // identity here (crop == frame).
        assert!((out[0].raw_rect.x - 0.4).abs() < 1e-6);
        assert!((out[0].raw_rect.y - 0.3).abs() < 1e-6);
        assert!((out[0].raw_rect.w - 0.2).abs() < 1e-6);
        assert!((out[0].raw_rect.h - 0.4).abs() < 1e-6);
    }

    #[test]
    fn decode_emits_selected_pairs_regardless_of_argmax() {
        let transform = ViewTransform {
            crop: (0, 0, 100, 100),
            frame_w: 100,
            frame_h: 100,
        };
        let cfg = DetectorConfig {
            selected_classes: vec![ClassId(3)], // plate
            low_score_threshold: 0.1,
            ..DetectorConfig::default()
        };
        // Query 0: bicycle (ch 0) logit 8.0 dominates the query, but the
        // selected plate channel (ch 3) at logit -2 still decodes to
        // sigmoid(-2) ~= 0.119 >= 0.1 and is reported (multi-class ranking).
        let dets = [0.5, 0.5, 0.3, 0.3];
        let labels = [8.0, 0.0, 0.0, -2.0, 0.0, 0.0];
        let mut out = Vec::new();
        decode_view(&dets, &labels, 1, 6, 5, &transform, &cfg, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].class, ClassId(3));
        assert!((out[0].score - sigmoid(-2.0)).abs() < 1e-6);
    }

    #[test]
    fn decode_one_query_can_emit_two_selected_classes() {
        let transform = ViewTransform {
            crop: (0, 0, 100, 100),
            frame_w: 100,
            frame_h: 100,
        };
        let cfg = DetectorConfig {
            selected_classes: vec![ClassId(1), ClassId(3)],
            low_score_threshold: 0.2,
            ..DetectorConfig::default()
        };
        // One query scoring both face (2.0) and plate (1.5) above threshold.
        let dets = [0.5, 0.5, 0.3, 0.3];
        let labels = [0.0, 2.0, 0.0, 1.5, 0.0, 0.0];
        let mut out = Vec::new();
        decode_view(&dets, &labels, 1, 6, 5, &transform, &cfg, &mut out);
        assert_eq!(out.len(), 2);
        let classes: BTreeSet<u8> = out.iter().map(|c| c.class.0).collect();
        assert!(classes.contains(&1) && classes.contains(&3));
    }

    #[test]
    fn nms_keeps_highest_score_per_overlap() {
        let cands = vec![
            cand(0.1, 0.1, 0.3, 0.3, 1, 0.9),
            cand(0.12, 0.12, 0.3, 0.3, 1, 0.7), // overlaps > 0.5
            cand(0.6, 0.6, 0.3, 0.3, 1, 0.6),   // disjoint
        ];
        let kept = merge_candidates(cands, 0.5);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.9).abs() < 1e-6);
        assert!((kept[1].score - 0.6).abs() < 1e-6);
    }

    #[test]
    fn nms_suppresses_contained_box_below_iou_threshold() {
        let plate = cand(0.40, 0.40, 0.10, 0.10, 3, 0.90);
        // Contained inside plate (area 0.002 vs 0.01 -> IoU=0.2 < 0.5, IoMin=1.0 > 0.7).
        let inner = cand(0.42, 0.42, 0.05, 0.04, 3, 0.65);
        let kept = merge_candidates(vec![plate, inner], 0.5);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].score - 0.90).abs() < 1e-6);
    }

    #[test]
    fn nms_is_per_class() {
        let cands = vec![
            cand(0.1, 0.1, 0.3, 0.3, 1, 0.9),
            cand(0.1, 0.1, 0.3, 0.3, 3, 0.8), // same box, other class
        ];
        let kept = merge_candidates(cands, 0.5);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].class, ClassId(1));
        assert_eq!(kept[1].class, ClassId(3));
    }

    #[test]
    fn nms_ties_break_by_position_then_class() {
        // Identical scores and boxes: stable order = input order; identical
        // score with different boxes: x ascending wins.
        let cands = vec![
            cand(0.5, 0.1, 0.2, 0.2, 1, 0.8),
            cand(0.1, 0.1, 0.2, 0.2, 1, 0.8),
            cand(0.3, 0.1, 0.2, 0.2, 1, 0.8),
        ];
        let kept = merge_candidates(cands, 0.99);
        assert_eq!(kept.len(), 3);
        assert!((kept[0].raw_rect.x - 0.1).abs() < 1e-6);
        assert!((kept[1].raw_rect.x - 0.3).abs() < 1e-6);
        assert!((kept[2].raw_rect.x - 0.5).abs() < 1e-6);
        // Equal score+geometry across classes: class id ascending.
        let cands = vec![
            cand(0.1, 0.1, 0.2, 0.2, 3, 0.8),
            cand(0.1, 0.1, 0.2, 0.2, 1, 0.8),
        ];
        let kept = merge_candidates(cands, 0.99);
        assert_eq!(kept[0].class, ClassId(1));
        assert_eq!(kept[1].class, ClassId(3));
        // Determinism across runs.
        let again = merge_candidates(
            vec![
                cand(0.5, 0.1, 0.2, 0.2, 1, 0.8),
                cand(0.1, 0.1, 0.2, 0.2, 1, 0.8),
                cand(0.3, 0.1, 0.2, 0.2, 1, 0.8),
            ],
            0.99,
        );
        assert_eq!(kept.len(), 2);
        assert_eq!(again[0], kept[0]);
    }

    #[test]
    fn margin_grows_last_and_raw_rect_is_kept() {
        let cfg = DetectorConfig {
            margin: 0.5,
            ..DetectorConfig::default()
        };
        let dets = into_detections(vec![cand(0.4, 0.4, 0.2, 0.2, 1, 0.9)], &cfg);
        let d = &dets[0];
        // Raw stays put for tracking.
        assert_eq!(d.raw_rect, rect(0.4, 0.4, 0.2, 0.2));
        // Grown rect expands by half the box size on each edge, clamped.
        assert!((d.rect.x - 0.3).abs() < 1e-6);
        assert!((d.rect.y - 0.3).abs() < 1e-6);
        assert!((d.rect.right() - 0.7).abs() < 1e-6);
        assert!((d.rect.bottom() - 0.7).abs() < 1e-6);
    }

    #[test]
    fn wbf_prefers_unclipped_tile_and_fuses_weighted_geometry() {
        let full = DecodedCandidate {
            raw_rect: rect(0.20, 0.20, 0.20, 0.20),
            class: ClassId(1),
            score: 0.80,
            view_weight: 1.0,
            touches_internal_tile_edge: false,
        };
        let tile = DecodedCandidate {
            raw_rect: rect(0.22, 0.22, 0.16, 0.16),
            class: ClassId(1),
            score: 0.78,
            view_weight: TILE_VIEW_WEIGHT,
            touches_internal_tile_edge: false,
        };
        let clipped = DecodedCandidate {
            raw_rect: rect(0.22, 0.22, 0.08, 0.16),
            class: ClassId(1),
            score: 0.85,
            view_weight: TILE_VIEW_WEIGHT,
            touches_internal_tile_edge: true,
        };
        let merged = merge_candidates(vec![full, tile, clipped], 0.5);
        assert_eq!(merged.len(), 1);
        assert!((merged[0].score - 0.85).abs() < 1e-6);
        assert!(merged[0].raw_rect.w > 0.17 && merged[0].raw_rect.w < 0.19);
        assert!(!merged[0].touches_internal_tile_edge);
    }
}
