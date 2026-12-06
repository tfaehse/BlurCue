//! View scheduling: the deterministic list of frame regions (full frame plus
//! optional overlapping tiles) analyzed for one frame.
//!
//! All positions are in normalized frame coordinates and clipped to the frame.
//! Order is deterministic: the full frame first, then tiles row-major (y outer,
//! x inner).

use blurcue_domain::NormalizedRect;

use super::ViewSchedule;

/// One scheduled view region in normalized frame coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl ViewRect {
    /// The full-frame view for the given display dimensions.
    pub fn full_frame() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        }
    }

    /// Convert to display pixel space (independent rounding of origin and
    /// extent; callers clamp before sampling).
    pub fn to_pixel_rect(self, width: u32, height: u32) -> (u32, u32, u32, u32) {
        let x0 = (self.x * width as f32).round() as i64;
        let y0 = (self.y * height as f32).round() as i64;
        let x1 = ((self.x + self.w) * width as f32).round() as i64;
        let y1 = ((self.y + self.h) * height as f32).round() as i64;
        let x0 = x0.clamp(0, width as i64) as u32;
        let y0 = y0.clamp(0, height as i64) as u32;
        let x1 = x1.clamp(x0 as i64, width as i64) as u32;
        let y1 = y1.clamp(y0 as i64, height as i64) as u32;
        (x0, y0, x1 - x0, y1 - y0)
    }
}

/// Tile start positions along one axis in pixels.
///
/// `size <= tile` yields a single position at 0 (the tile covers the whole
/// axis, clipped to `size`). Otherwise `n = ceil((size - tile) / step) + 1`
/// positions are emitted with step `tile * (1 - overlap)`; positions beyond
/// `size - tile` snap back so every tile keeps its full size while the axis is
/// still covered end to end.
fn axis_positions(size: u32, tile: u32, overlap: f32) -> Vec<u32> {
    if tile == 0 || size <= tile {
        return vec![0];
    }
    let tile = tile as f32;
    let step = (tile * (1.0 - overlap)).max(1.0);
    let last_start = (size as f32 - tile).round().max(0.0);
    let n = ((last_start / step).ceil() as usize) + 1;
    (0..n)
        .map(|i| {
            let pos = i as f32 * step;
            pos.min(last_start).round() as u32
        })
        .collect()
}

/// Plan the views for one frame. The full frame is always scheduled first;
/// with [`ViewSchedule::Auto`] and a frame larger than `min_full_frame_dim`,
/// overlapping tiles follow in row-major order.
pub fn plan_views(frame_w: u32, frame_h: u32, schedule: &ViewSchedule) -> Vec<ViewRect> {
    if frame_w == 0 || frame_h == 0 {
        return Vec::new();
    }
    let mut views = vec![ViewRect::full_frame()];
    let ViewSchedule::Auto {
        tile_size_px,
        tile_overlap,
        min_full_frame_dim,
    } = schedule
    else {
        return views;
    };

    if frame_w.max(frame_h) <= *min_full_frame_dim || *tile_size_px == 0 {
        return views;
    }
    let overlap = tile_overlap.clamp(0.0, 0.95);
    let xs = axis_positions(frame_w, *tile_size_px, overlap);
    let ys = axis_positions(frame_h, *tile_size_px, overlap);

    // A single tile that covers both axes is the full frame; skip it to
    // avoid scheduling the same view twice.
    let single_tile_is_full =
        xs.len() == 1 && ys.len() == 1 && frame_w <= *tile_size_px && frame_h <= *tile_size_px;
    if single_tile_is_full {
        return views;
    }

    for &ty in &ys {
        for &tx in &xs {
            let tw = (*tile_size_px).min(frame_w - tx);
            let th = (*tile_size_px).min(frame_h - ty);
            views.push(ViewRect {
                x: tx as f32 / frame_w as f32,
                y: ty as f32 / frame_h as f32,
                w: tw as f32 / frame_w as f32,
                h: th as f32 / frame_h as f32,
            });
        }
    }
    views
}

/// Plan centered square ROI zoom views around small or low-confidence anchors
/// (e.g. distant faces/plates or predicted positions of small active tracks).
///
/// Nearby anchors that fit inside the same `roi_size_px` window are merged into
/// a single crop, and anchors already covered by an existing view of equal or
/// smaller pixel size are skipped. Returns at most `max_rois` views, clamped
/// inside the frame.
pub fn plan_roi_zoom_views(
    frame_w: u32,
    frame_h: u32,
    anchors: &[NormalizedRect],
    existing_views: &[ViewRect],
    roi_size_px: u32,
    max_rois: usize,
) -> Vec<ViewRect> {
    if frame_w == 0 || frame_h == 0 || anchors.is_empty() || roi_size_px == 0 || max_rois == 0 {
        return Vec::new();
    }
    let side = roi_size_px.min(frame_w).min(frame_h);
    if side >= frame_w && side >= frame_h {
        return Vec::new();
    }
    let roi_w_norm = side as f32 / frame_w as f32;
    let roi_h_norm = side as f32 / frame_h as f32;

    let mut rois: Vec<ViewRect> = Vec::new();
    for anchor in anchors {
        if rois.len() >= max_rois {
            break;
        }
        // Only zoom small objects that benefit from higher resolution.
        let max_px = (anchor.w * frame_w as f32).max(anchor.h * frame_h as f32);
        if max_px >= (side as f32) * 0.45 {
            continue;
        }
        let (cx, cy) = anchor.center();
        // Skip if already well inside an existing view of similar or smaller scale.
        let already_covered = existing_views.iter().chain(rois.iter()).any(|v| {
            let vw_px = v.w * frame_w as f32;
            let vh_px = v.h * frame_h as f32;
            let margin_x = v.w * 0.1;
            let margin_y = v.h * 0.1;
            vw_px <= (side as f32) * 1.15
                && vh_px <= (side as f32) * 1.15
                && cx >= v.x + margin_x
                && cx <= v.x + v.w - margin_x
                && cy >= v.y + margin_y
                && cy <= v.y + v.h - margin_y
        });
        if already_covered {
            continue;
        }
        let x = (cx - roi_w_norm * 0.5).clamp(0.0, (1.0 - roi_w_norm).max(0.0));
        let y = (cy - roi_h_norm * 0.5).clamp(0.0, (1.0 - roi_h_norm).max(0.0));
        rois.push(ViewRect {
            x,
            y,
            w: roi_w_norm,
            h: roi_h_norm,
        });
    }
    rois
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auto(tile: u32, overlap: f32, min_dim: u32) -> ViewSchedule {
        ViewSchedule::Auto {
            tile_size_px: tile,
            tile_overlap: overlap,
            min_full_frame_dim: min_dim,
        }
    }

    #[test]
    fn phone_4k_class_video_2560x1440_yields_16_views() {
        // The shipping schedule (640 px tiles, 0.15 overlap, min dim 1280)
        // on a 2560x1440 phone video: 5 column starts + 3 row starts = 15
        // tiles, PLUS the always-scheduled full frame = 16 detector runs
        // per frame. Documented with the bench
        // (`blurcue-engine/src/bin/tiling_bench.rs`): 16 scheduled views
        // measured as 16.0x the full-frame detector time.
        let views = plan_views(2560, 1440, &auto(640, 0.15, 1280));
        assert_eq!(views.len(), 1 + 15);
        // x starts: step = 544; last_start = 1920; n = ceil(1920/544) + 1
        // = 5 -> 0, 544, 1088, 1632, 1920 (snap).
        // y starts: last_start = 800; n = ceil(800/544) + 1 = 3 -> 0, 544,
        // 800 (snap).
        let expected_x = [0, 544, 1088, 1632, 1920];
        let expected_y = [0, 544, 800];
        let mut tiles = views.iter().skip(1);
        for &sy in &expected_y {
            for &sx in &expected_x {
                let v = tiles.next().expect("tile per grid cell");
                assert!(
                    (v.x * 2560.0 - sx as f32).abs() < 1e-3,
                    "x start {} vs {sx}",
                    v.x * 2560.0
                );
                assert!(
                    (v.y * 1440.0 - sy as f32).abs() < 1e-3,
                    "y start {} vs {sy}",
                    v.y * 1440.0
                );
            }
        }
        assert!(tiles.next().is_none(), "no extra tiles");
        // Full coverage end to end.
        for (px, py) in [(0, 0), (2559, 0), (0, 1439), (2559, 1439), (1280, 720)] {
            let covered = views.iter().any(|v| {
                px as f32 / 2560.0 >= v.x
                    && px as f32 / 2560.0 <= v.x + v.w
                    && py as f32 / 1440.0 >= v.y
                    && py as f32 / 1440.0 <= v.y + v.h
            });
            assert!(covered, "point ({px},{py}) not covered");
        }
    }

    #[test]
    fn full_frame_only_schedules_one_view() {
        let views = plan_views(1920, 1080, &ViewSchedule::FullFrameOnly);
        assert_eq!(views, vec![ViewRect::full_frame()]);
    }

    #[test]
    fn small_frame_gets_full_view_only() {
        let views = plan_views(1280, 720, &auto(640, 0.15, 1280));
        assert_eq!(views, vec![ViewRect::full_frame()]);
    }

    #[test]
    fn tiles_cover_1920x1080_exactly_with_overlap() {
        let views = plan_views(1920, 1080, &auto(640, 0.15, 1280));
        // Full frame + 4 columns x 2 rows of tiles.
        assert_eq!(views.len(), 1 + 4 * 2);
        assert_eq!(views[0], ViewRect::full_frame());
        // x starts: step = 640 * 0.85 = 544; (1920-640)/544 = 2.35 -> ceil 3, so
        // 4 starts 0, 544, 1088, 1632 -> last snaps to 1920-640 = 1280.
        // y starts: (1080-640)/544 = 0.81 -> ceil 1, so 2 starts 0, 440 -> snaps
        // to 1080-640 = 440.
        let expected_starts_x = [0, 544, 1088, 1280];
        let expected_starts_y = [0, 440];
        for (row, &sy) in expected_starts_y.iter().enumerate() {
            for (col, &sx) in expected_starts_x.iter().enumerate() {
                let v = views[1 + row * 4 + col];
                let want = ViewRect {
                    x: sx as f32 / 1920.0,
                    y: sy as f32 / 1080.0,
                    w: 640.0 / 1920.0,
                    h: 640.0 / 1080.0,
                };
                assert_eq!(v, want, "row {row} col {col}");
            }
        }
        // Full coverage: every corner of the frame is inside some tile.
        for (px, py) in [(0, 0), (1919, 0), (0, 1079), (1919, 1079), (960, 540)] {
            let covered = views.iter().skip(1).any(|v| {
                px as f32 / 1920.0 >= v.x
                    && px as f32 / 1920.0 <= v.x + v.w
                    && py as f32 / 1080.0 >= v.y
                    && py as f32 / 1080.0 <= v.y + v.h
            });
            assert!(covered, "point ({px},{py}) not covered by any tile");
        }
    }

    #[test]
    fn tiles_clip_to_frame_on_small_axis() {
        // Frame taller than wide; the y axis needs two slightly-overlapping
        // rows (0..640 and 80..720) and every tile keeps its full extent.
        let views = plan_views(2560, 720, &auto(640, 0.25, 1280));
        assert_eq!(views[0], ViewRect::full_frame());
        // x: step 480 -> last_start 1920, n = ceil(1920/480)+1 = 5
        // starts 0, 480, 960, 1440, 1920 (no snap; 1920 <= 2560-640).
        // y: size 720 > 640 -> step 480 -> last_start 80, n = 2 -> [0, 80].
        assert_eq!(views.len(), 1 + 5 * 2);
        let last = views.last().unwrap();
        assert_eq!(
            *last,
            ViewRect {
                x: 1920.0 / 2560.0,
                y: 80.0 / 720.0,
                w: 640.0 / 2560.0,
                h: 640.0 / 720.0
            }
        );
        for v in &views[1..] {
            assert!((v.w - 640.0 / 2560.0).abs() < 1e-6);
            assert!((v.h - 640.0 / 720.0).abs() < 1e-6);
        }
    }

    #[test]
    fn tile_larger_than_frame_is_not_duplicated() {
        let views = plan_views(600, 400, &auto(640, 0.15, 512));
        assert_eq!(views.len(), 1, "tile covering the whole frame is skipped");
    }

    #[test]
    fn order_is_deterministic_row_major() {
        let a = plan_views(1920, 1080, &auto(640, 0.15, 1280));
        let b = plan_views(1920, 1080, &auto(640, 0.15, 1280));
        assert_eq!(a, b);
        // Row-major: tiles in the same row share y, columns ascend in x, and
        // the second row comes after every tile of the first.
        assert_eq!(a[1].y, a[2].y);
        assert!(a[1].x < a[2].x);
        assert!(a[1].y < a[5].y);
        assert!(a[4].y < a[5].y, "row boundary after the 4th tile");
    }

    #[test]
    fn zero_dims_yield_no_views() {
        assert!(plan_views(0, 100, &ViewSchedule::FullFrameOnly).is_empty());
        assert!(plan_views(100, 0, &auto(640, 0.15, 1280)).is_empty());
    }

    #[test]
    fn pixel_rect_rounding() {
        let v = ViewRect {
            x: 0.25,
            y: 0.5,
            w: 0.1,
            h: 0.1,
        };
        assert_eq!(v.to_pixel_rect(640, 480), (160, 240, 64, 48));
        // Clipping: beyond-frame rect clamps into the frame.
        let v = ViewRect {
            x: 0.9,
            y: 0.9,
            w: 0.2,
            h: 0.2,
        };
        assert_eq!(v.to_pixel_rect(1000, 1000), (900, 900, 100, 100));
    }

    #[test]
    fn roi_zoom_centers_square_crop_on_small_anchor_and_caps_budget() {
        let small = NormalizedRect::new(0.49, 0.49, 0.02, 0.02).unwrap();
        let rois = plan_roi_zoom_views(1920, 1080, &[small], &[ViewRect::full_frame()], 576, 4);
        assert_eq!(rois.len(), 1);
        let (x, y, w, h) = rois[0].to_pixel_rect(1920, 1080);
        assert_eq!((w, h), (576, 576));
        assert!((x as i32 - 672).abs() <= 2);
        assert!((y as i32 - 252).abs() <= 2);
    }
}
