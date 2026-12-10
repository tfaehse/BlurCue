//! Mask inspector: real inspection rendering of an accepted ROI mask for the
//! selected track on the current frame.
//!
//! The committed mask is stored frame-local in DISPLAY pixel space
//! (`RoiMask.bounds` within the owning frame's post-orientation pixel size).
//! Rendering it on screen is a pure chain of transforms:
//!
//! ```text
//! ROI-local mask pixel
//!   -> frame display pixel   (add mask.bounds.x/y, clamp to the frame)
//!   -> normalized display    (divide by the frame's display pixel size)
//!   -> screen                (canvas norm_to_screen on the zoomed/panned rect)
//! ```
//!
//! The same resolution order the engine preview/compositor uses for export
//! (mask pixels resolve within the frame's display space), applied UI-side.
//! Full per-pixel painting is never done: the mask is downsampled to a
//! bounded cell grid (a cell is "on" if ANY of its mask pixels is set), so
//! the overlay always covers the mask and costs O(cells) shapes per frame.
//!
//! Quality is represented explicitly: an accepted mask whose observation
//! carries no validated model score renders as "Mask quality unverified"
//! — an unverified mask must never look like a verified one. The observation
//! box stays visible underneath (fallback geometry rule).

use blurcue_domain::RoiMask;
use egui::{Pos2, Rect, Stroke, Vec2};

use super::kit;
use super::tokens;

/// How confident we are in the inspected mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskQuality {
    /// A validated model score exists (SAM verified the result at accept
    /// time). The f32 is that score.
    Verified(f32),
    /// No validated score: the mask was accepted without verification.
    /// Rendered with an explicit "unknown" marker, never as a number.
    Unknown,
}

impl MaskQuality {
    /// One-line quality readout for the inspector chip.
    pub fn label(self) -> String {
        match self {
            MaskQuality::Verified(score) => format!("Mask quality {score:.2} (verified)"),
            MaskQuality::Unknown => "Mask quality unverified".to_owned(),
        }
    }
}

/// One inspected mask overlay (the selected track's committed mask on the
/// current frame).
#[derive(Clone, Debug)]
pub struct MaskOverlay<'a> {
    pub mask: &'a RoiMask,
    pub quality: MaskQuality,
}

/// Owned inspector payload stored in `CanvasState` between frames.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskInspect {
    pub mask: RoiMask,
    pub quality: MaskQuality,
}

/// Bounded downsample grid over a mask ROI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskCells {
    /// Cell size in ROI-local mask pixels (all full except the last column /
    /// row, which may be narrower).
    pub cell_w: u32,
    pub cell_h: u32,
    /// Number of cells across / down.
    pub cols: u32,
    pub rows: u32,
}

impl MaskCells {
    /// Partition a mask into at most `max_per_side` cells per axis (each
    /// cell at least 1 mask pixel).
    pub fn for_mask(mask: &RoiMask, max_per_side: u32) -> Self {
        let max_per_side = max_per_side.max(1);
        let cols = mask.width.max(1).min(max_per_side);
        let rows = mask.height.max(1).min(max_per_side);
        let cell_w = mask.width.div_ceil(cols).max(1);
        let cell_h = mask.height.div_ceil(rows).max(1);
        Self {
            cell_w,
            cell_h,
            cols,
            rows,
        }
    }

    /// Cells (column, row) containing at least one set mask pixel. Empty
    /// masks yield no cells.
    pub fn active(&self, mask: &RoiMask) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for row in 0..self.rows {
            for col in 0..self.cols {
                let x0 = col * self.cell_w;
                let y0 = row * self.cell_h;
                let x1 = (x0 + self.cell_w).min(mask.width);
                let y1 = (y0 + self.cell_h).min(mask.height);
                'scan: for y in y0..y1 {
                    for x in x0..x1 {
                        if mask.get(x, y) {
                            out.push((col, row));
                            break 'scan;
                        }
                    }
                }
            }
        }
        out
    }
}

/// Screen rectangle for one cell of the mask overlay: the full display
/// transform chain (ROI pixel -> frame display pixel -> normalized ->
/// screen), clamped to the frame's on-screen rect. Returns None for degenerate
/// frames or cells that fall entirely outside the drawn frame.
pub fn cell_to_screen(
    cell: (u32, u32),
    cells: &MaskCells,
    mask: &RoiMask,
    frame_size: (u32, u32),
    frame_rect: Rect,
) -> Option<Rect> {
    let (fw, fh) = (frame_size.0 as f32, frame_size.1 as f32);
    if fw <= 0.0 || fh <= 0.0 || frame_rect.width() <= 0.0 || frame_rect.height() <= 0.0 {
        return None;
    }
    // ROI-local cell extents in mask pixels.
    let lx0 = cell.0 * cells.cell_w;
    let ly0 = cell.1 * cells.cell_h;
    let lx1 = (lx0 + cells.cell_w).min(mask.width);
    let ly1 = (ly0 + cells.cell_h).min(mask.height);
    if lx1 <= lx0 || ly1 <= ly0 {
        return None;
    }
    // ROI-local -> frame display pixels (the mask bounds offset), clamped to
    // the frame so a stale mask (stored against a different frame size)
    // degrades to the visible part instead of drawing off-frame.
    let px0 = (mask.bounds.x as f32 + lx0 as f32).clamp(0.0, fw);
    let py0 = (mask.bounds.y as f32 + ly0 as f32).clamp(0.0, fh);
    let px1 = (mask.bounds.x as f32 + lx1 as f32).clamp(0.0, fw);
    let py1 = (mask.bounds.y as f32 + ly1 as f32).clamp(0.0, fh);
    if px1 <= px0 || py1 <= py0 {
        return None;
    }
    // Frame display pixels -> normalized -> screen (zoom/pan included).
    let min = Pos2::new(
        frame_rect.min.x + (px0 / fw) * frame_rect.width(),
        frame_rect.min.y + (py0 / fh) * frame_rect.height(),
    );
    let max = Pos2::new(
        frame_rect.min.x + (px1 / fw) * frame_rect.width(),
        frame_rect.min.y + (py1 / fh) * frame_rect.height(),
    );
    Some(Rect::from_min_max(min, max))
}

/// The mask-inspector accent: a teal, so a committed mask reads as an
/// inspected shape (distinct from the class outlines and the violet tracker).
const MASK_INSPECT_COLOR: egui::Color32 = tokens::MASK_INSPECT;
/// Half-transparent cell fill so the video frame stays visible underneath.
fn cell_fill() -> egui::Color32 {
    tokens::MASK_INSPECT.gamma_multiply(0.22)
}

/// Draw the mask inspector overlay onto the canvas: bounded cell grid over
/// the committed mask, an outline around its on-screen extent, and the
/// explicit quality chip. `bounds` clamps the chip into the canvas.
pub fn draw(
    painter: &egui::Painter,
    overlay: &MaskOverlay<'_>,
    frame_size: (u32, u32),
    frame_rect: Rect,
    bounds: Rect,
) {
    let cells = MaskCells::for_mask(overlay.mask, MAX_CELLS_PER_SIDE);
    let mut extent: Option<Rect> = None;
    for cell in cells.active(overlay.mask) {
        let Some(rect) = cell_to_screen(cell, &cells, overlay.mask, frame_size, frame_rect) else {
            continue;
        };
        painter.rect_filled(rect, 0.0, cell_fill());
        extent = Some(match extent {
            Some(e) => e.union(rect),
            None => rect,
        });
    }
    if let Some(extent) = extent {
        painter.rect_stroke(
            extent,
            0.0,
            Stroke::new(1.5, MASK_INSPECT_COLOR),
            egui::StrokeKind::Outside,
        );
        draw_quality_chip(
            painter,
            extent.left(),
            (extent.bottom() + 6.0).min(bounds.bottom() - 24.0),
            bounds,
            &overlay.quality.label(),
        );
    }
}

/// Upper bound on painted shapes per inspected mask (bounds UI paint cost).
pub const MAX_CELLS_PER_SIDE: u32 = 48;

fn draw_quality_chip(painter: &egui::Painter, preferred_x: f32, y: f32, bounds: Rect, text: &str) {
    let font = egui::FontId::proportional(tokens::TEXT_META);
    let galley = painter.layout_no_wrap(text.to_owned(), font, egui::Color32::WHITE);
    let pad = 4.0;
    let width = galley.size().x + pad * 2.0;
    let min_x = bounds.left() + 8.0;
    let max_x = (bounds.right() - width - 8.0).max(min_x);
    let pos = Pos2::new(preferred_x.clamp(min_x, max_x), y);
    let rect = Rect::from_min_size(pos, Vec2::new(width, galley.size().y + pad * 1.4));
    painter.rect_filled(
        rect,
        tokens::RADIUS_XS,
        MASK_INSPECT_COLOR.gamma_multiply(0.55),
    );
    kit::paint_text(
        painter,
        rect.left() + pad,
        rect.center().y,
        galley,
        egui::Color32::WHITE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(bounds: (i32, i32, i32, i32), w: u32, h: u32) -> RoiMask {
        let stride = RoiMask::stride(w) as usize;
        RoiMask::new(
            blurcue_domain::PixelRect::new(bounds.0, bounds.1, bounds.2, bounds.3).unwrap(),
            vec![0u8; stride * h as usize],
        )
        .unwrap()
    }

    #[test]
    fn cells_partition_and_detect_set_pixels() {
        let mut m = mask((0, 0, 10, 6), 10, 6);
        // One set pixel bottom-right, one top-left.
        m.set(9, 5, true);
        m.set(0, 0, true);
        let cells = MaskCells::for_mask(&m, 4);
        // 10x6 into at most 4 per side: cols 4 (cell 3px), rows 4 (cell 2px).
        assert_eq!((cells.cols, cells.rows), (4, 4));
        assert_eq!((cells.cell_w, cells.cell_h), (3, 2));
        let mut active = cells.active(&m);
        active.sort_unstable();
        assert_eq!(
            active,
            vec![(0, 0), (3, 2)],
            "cell (0,0) holds px (0,0); cell (3,2) spans x 9..10, y 4..6 and holds px (9,5)"
        );
        // Empty mask: no cells.
        let empty = mask((0, 0, 8, 8), 8, 8);
        assert!(MaskCells::for_mask(&empty, 8).active(&empty).is_empty());
        // Tiny masks stay >= 1px cells.
        let tiny = mask((0, 0, 2, 2), 2, 2);
        let c = MaskCells::for_mask(&tiny, 48);
        assert_eq!((c.cols, c.rows), (2, 2));
    }

    #[test]
    fn cells_respect_bound_of_max_per_side() {
        let m = mask((0, 0, 1000, 500), 1000, 500);
        let cells = MaskCells::for_mask(&m, MAX_CELLS_PER_SIDE);
        assert!(cells.cols <= MAX_CELLS_PER_SIDE);
        assert!(cells.rows <= MAX_CELLS_PER_SIDE);
        // Bounded shape count: cols*rows <= 48*48.
        assert!(cells.cols * cells.rows <= MAX_CELLS_PER_SIDE * MAX_CELLS_PER_SIDE);
    }

    fn frame_rect() -> Rect {
        // 100x50 screen rect at (200,100), i.e. 1 screen px = 0.01 norm on a
        // 100x50 display frame.
        Rect::from_min_max(Pos2::new(200.0, 100.0), Pos2::new(300.0, 150.0))
    }

    #[test]
    fn cell_to_screen_walks_the_full_display_transform() {
        // Mask ROI at display pixels (10, 20), size 10x10, on a 100x50 frame.
        let m = mask((10, 20, 10, 10), 10, 10);
        let cells = MaskCells::for_mask(&m, 2); // cell 5x5 mask px
        let r = cell_to_screen((0, 0), &cells, &m, (100, 50), frame_rect()).unwrap();
        // ROI px (0..5, 0..5) -> display px (10..15, 20..25) -> norm
        // (0.10..0.15, 0.40..0.50) -> screen 100..150 y maps 0.4->120,
        // 0.5->125 (50 px tall frame rect starting at y=100).
        let min = r.left_top();
        let max = r.right_bottom();
        assert!((min.x - 210.0).abs() < 1e-4, "{min:?}");
        assert!((min.y - 120.0).abs() < 1e-4, "{min:?}");
        assert!((max.x - 215.0).abs() < 1e-4, "{max:?}");
        assert!((max.y - 125.0).abs() < 1e-4, "{max:?}");

        // Zoom does not change correctness: double the rect size (2 screen px
        // per norm unit at the same origin) scales linearly.
        let zoomed = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(200.0, 100.0));
        let r = cell_to_screen((1, 1), &cells, &m, (100, 50), zoomed).unwrap();
        // Cell (1,1): ROI px 5..10 -> display 15..20, 25..30 -> norm
        // (0.15..0.20, 0.50..0.60) -> screen x 30..40, y 50..60.
        assert!((r.left() - 30.0).abs() < 1e-4);
        assert!((r.top() - 50.0).abs() < 1e-4);
        assert!((r.right() - 40.0).abs() < 1e-4);
        assert!((r.bottom() - 60.0).abs() < 1e-4);
    }

    #[test]
    fn cell_to_screen_clamps_stale_masks_into_the_frame() {
        // Mask stored against a bigger frame: ROI extends past 100x50.
        let m = mask((95, 45, 20, 20), 20, 20);
        let cells = MaskCells::for_mask(&m, 2); // cell 10x10
        let r = cell_to_screen((0, 0), &cells, &m, (100, 50), frame_rect()).unwrap();
        // Only the visible part (95..100, 45..50 display px) may paint.
        assert!((r.right() - 300.0).abs() < 1e-4, "clamped to frame right");
        assert!((r.bottom() - 150.0).abs() < 1e-4, "clamped to frame bottom");

        // A cell entirely outside the frame vanishes.
        let r = cell_to_screen((1, 1), &cells, &m, (100, 50), frame_rect());
        assert!(r.is_none(), "off-frame cell must not paint");
    }

    #[test]
    fn cell_to_screen_rejects_degenerate_input() {
        let m = mask((0, 0, 4, 4), 4, 4);
        let cells = MaskCells::for_mask(&m, 2);
        assert!(cell_to_screen((0, 0), &cells, &m, (0, 0), frame_rect()).is_none());
        assert!(
            cell_to_screen(
                (0, 0),
                &cells,
                &m,
                (100, 50),
                Rect::from_min_max(Pos2::ZERO, Pos2::ZERO)
            )
            .is_none()
        );
    }

    #[test]
    fn quality_labels_are_explicit() {
        assert_eq!(MaskQuality::Unknown.label(), "Mask quality unverified");
        let label = MaskQuality::Verified(0.876).label();
        assert!(label.contains("0.88"), "{label}");
        assert!(label.contains("verified"), "{label}");
        // An unknown quality never renders a number.
        assert!(!MaskQuality::Unknown.label().contains("0."));
    }
}
