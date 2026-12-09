//! Shared CPU reference compositor.
//!
//! One compositor serves preview, direct export and reviewed export so a
//! reviewed preview and the final render agree pixel-for-pixel at the same
//! resolution (G6). Effects apply inside the union of visible regions: a
//! pixel covered by multiple shapes is processed exactly once, in shape
//! order. All reads come from a pre-effect snapshot, making every effect
//! deterministic for a given configuration regardless of shape overlap.
//!
//! Boxes redact as rectangles or ellipses. Everything inside the outline is
//! redacted at full strength; blurred shapes then fade out across a soft
//! band OUTSIDE the outline, so the edge looks natural without ever
//! weakening the redaction itself. Cores are drawn before any soft edge, so
//! one shape's fading edge can never dilute another shape's core.

use blurcue_domain::{PixelRect, RoiMask};

/// Redaction effect applied to covered pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RedactEffect {
    /// Gaussian blur, approximated by three separable box passes. `strong`
    /// first collapses the shape to a coarse mosaic and adds a faint grain
    /// after blurring, so the result cannot be deblurred back to a face.
    Blur { radius_px: u32, strong: bool },
    /// Block-average pixelation.
    Pixelate { block_px: u32 },
    /// Solid blackout.
    Blackout,
}

/// Blur radius floor as a fraction of the shape's shorter side: the
/// configured radius alone (fixed per video) leaves a large close-up face
/// recognizable, so big shapes blur proportionally harder.
pub const BLUR_RADIUS_PER_SIDE: f32 = 0.2;
/// Pixelation never leaves more than this many blocks across the shape's
/// shorter side.
pub const PIXELATE_MAX_BLOCKS_ACROSS: u32 = 8;
/// Strong blur collapses the shape to at most this many mosaic cells
/// across its shorter side before blurring: the detail a recogniser or a
/// deconvolution would need is gone, not merely smoothed.
pub const STRONG_BLUR_CELLS_ACROSS: u32 = 8;
/// Peak amplitude (8-bit levels) of the grain added after a strong blur.
/// Invisible at a glance, but it swamps what deconvolution would amplify.
const STRONG_BLUR_GRAIN: i32 = 2;
/// Ellipse outlines use this multiple of the box's inscribed-ellipse radii:
/// the face (centred in its box) stays fully covered and only background
/// corners fall outside the redaction.
pub const ELLIPSE_SCALE: f32 = 1.12;
/// Width of a blurred shape's soft outer edge, as a fraction of its shorter
/// side, clamped to a pixel range.
const BLUR_FEATHER_PER_SIDE: f32 = 0.12;
const BLUR_FEATHER_MIN_PX: f32 = 2.0;
const BLUR_FEATHER_MAX_PX: f32 = 32.0;
/// Box-blur passes; three converge closely on a Gaussian kernel.
const BLUR_PASSES: usize = 3;

/// Outline of a box redaction (ignored when the shape carries a mask).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outline {
    #[default]
    Rect,
    Ellipse,
}

impl RedactEffect {
    #[cfg(test)]
    fn radius(self) -> u32 {
        match self {
            RedactEffect::Blur { radius_px, .. } => radius_px,
            _ => 0,
        }
    }

    /// The effect strength actually applied to `rect`: the configured
    /// strength, raised for large shapes so identity never survives.
    pub fn scaled_for(self, rect: PixelRect) -> RedactEffect {
        let side = rect.w.min(rect.h).max(0) as u32;
        match self {
            RedactEffect::Blur { radius_px, strong } => {
                let mut radius_px =
                    radius_px.max((side as f32 * BLUR_RADIUS_PER_SIDE).round() as u32);
                if strong {
                    // Blur at least one cell wide so no mosaic edge shows.
                    radius_px = radius_px.max(strong_cell_px(side));
                }
                RedactEffect::Blur { radius_px, strong }
            }
            RedactEffect::Pixelate { block_px } => RedactEffect::Pixelate {
                block_px: block_px.max(side.div_ceil(PIXELATE_MAX_BLOCKS_ACROSS)),
            },
            RedactEffect::Blackout => RedactEffect::Blackout,
        }
    }
}

/// Mosaic cell size of a strong blur for a shape whose shorter side is
/// `side` pixels.
fn strong_cell_px(side: u32) -> u32 {
    side.div_ceil(STRONG_BLUR_CELLS_ACROSS).max(2)
}

/// One resolved redaction region for a frame, in display pixel space.
#[derive(Clone, Debug)]
pub struct ResolvedShape {
    pub rect_px: PixelRect,
    /// Optional accepted mask (display pixel space). Present → effect applies
    /// to the mask's set pixels only; absent → the rect.
    pub mask: Option<RoiMask>,
    pub effect: RedactEffect,
    pub outline: Outline,
}

/// A mutable RGB8 frame (row stride in bytes).
pub struct FrameBuf<'a> {
    pub data: &'a mut [u8],
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

impl<'a> FrameBuf<'a> {
    pub fn new(data: &'a mut [u8], width: u32, height: u32) -> Self {
        Self {
            data,
            width,
            height,
            stride: width * 3,
        }
    }

    fn write(&mut self, x: u32, y: u32, rgb: [u8; 3]) {
        let off = (y as usize * self.stride as usize) + (x as usize * 3);
        self.data[off] = rgb[0];
        self.data[off + 1] = rgb[1];
        self.data[off + 2] = rgb[2];
    }
}

/// Union-coverage scratch bitmap (1 bit per pixel).
struct Coverage {
    bits: Vec<u8>,
    stride: u32,
}

impl Coverage {
    fn new(width: u32, height: u32) -> Self {
        Self {
            stride: width.div_ceil(8),
            bits: vec![0; width.div_ceil(8) as usize * height as usize],
        }
    }

    fn is_set(&self, x: u32, y: u32) -> bool {
        let idx = (y * self.stride + x / 8) as usize;
        self.bits[idx] & (1 << (7 - (x % 8))) != 0
    }

    fn claim(&mut self, x: u32, y: u32) -> bool {
        let idx = (y * self.stride + x / 8) as usize;
        let bit = 1 << (7 - (x % 8));
        if self.bits[idx] & bit != 0 {
            return false;
        }
        self.bits[idx] |= bit;
        true
    }
}

/// Pre-effect snapshot covering only one shape's needed source neighborhood.
struct RoiSnapshot {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    data: Vec<u8>,
}

impl RoiSnapshot {
    fn capture(frame: &FrameBuf, x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        let w = x1.saturating_sub(x0);
        let h = y1.saturating_sub(y0);
        let row_bytes = w as usize * 3;
        let mut data = vec![0u8; row_bytes * h as usize];
        for dy in 0..h {
            let src_off = ((y0 + dy) as usize * frame.stride as usize) + (x0 as usize * 3);
            let dst_off = dy as usize * row_bytes;
            data[dst_off..dst_off + row_bytes]
                .copy_from_slice(&frame.data[src_off..src_off + row_bytes]);
        }
        Self { x0, y0, w, h, data }
    }

    #[inline]
    fn read(&self, x: u32, y: u32) -> [u8; 3] {
        let off = ((y - self.y0) as usize * self.w as usize + (x - self.x0) as usize) * 3;
        [self.data[off], self.data[off + 1], self.data[off + 2]]
    }
}

/// Where a shape redacts, in frame pixels.
#[derive(Clone, Copy, Debug)]
enum Region {
    /// An accepted mask: exactly the mask's set pixels.
    Mask,
    /// Half-open box edges `[x0, x1) x [y0, y1)`.
    Rect {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    },
    Ellipse {
        cx: f32,
        cy: f32,
        ax: f32,
        ay: f32,
    },
}

/// Per-frame geometry of one shape.
#[derive(Clone, Copy, Debug)]
struct ShapeGeom {
    region: Region,
    /// Soft-edge width outside the outline (0 = hard edge).
    feather: f32,
    /// Frame-clamped pixel bounds of everything the shape touches
    /// (outline plus soft edge), half-open.
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl ShapeGeom {
    fn new(shape: &ResolvedShape, effect: RedactEffect, width: u32, height: u32) -> Option<Self> {
        if let Some(mask) = &shape.mask {
            let b = mask.bounds.clamp_to(width, height);
            if b.is_empty() {
                return None;
            }
            // A blurred mask gets a 1-px anti-aliased rim OUTSIDE the mask:
            // every mask pixel (the object's own outline included) is fully
            // redacted.
            let rim = u32::from(matches!(effect, RedactEffect::Blur { .. }));
            return Some(Self {
                region: Region::Mask,
                feather: rim as f32,
                x0: (b.x as u32).saturating_sub(rim),
                y0: (b.y as u32).saturating_sub(rim),
                x1: (b.right() as u32 + rim).min(width),
                y1: (b.bottom() as u32 + rim).min(height),
            });
        }
        let r = shape.rect_px;
        if r.w <= 0 || r.h <= 0 {
            return None;
        }
        let (bx0, by0, bx1, by1) = (r.x as f32, r.y as f32, r.right() as f32, r.bottom() as f32);
        let feather = match (effect, shape.outline) {
            (RedactEffect::Blur { .. }, _) => (r.w.min(r.h) as f32 * BLUR_FEATHER_PER_SIDE)
                .clamp(BLUR_FEATHER_MIN_PX, BLUR_FEATHER_MAX_PX),
            // Anti-aliased curve; axis-aligned rectangles need none.
            (RedactEffect::Blackout, Outline::Ellipse) => 1.0,
            _ => 0.0,
        };
        let (region, grow_x, grow_y) = match shape.outline {
            Outline::Rect => (
                Region::Rect {
                    x0: bx0,
                    y0: by0,
                    x1: bx1,
                    y1: by1,
                },
                0.0,
                0.0,
            ),
            Outline::Ellipse => {
                let (ax, ay) = (
                    r.w as f32 * 0.5 * ELLIPSE_SCALE,
                    r.h as f32 * 0.5 * ELLIPSE_SCALE,
                );
                (
                    Region::Ellipse {
                        cx: (bx0 + bx1) * 0.5,
                        cy: (by0 + by1) * 0.5,
                        ax,
                        ay,
                    },
                    ax - r.w as f32 * 0.5,
                    ay - r.h as f32 * 0.5,
                )
            }
        };
        let (gx, gy) = (grow_x + feather, grow_y + feather);
        let x0 = (bx0 - gx).floor().clamp(0.0, width as f32) as u32;
        let y0 = (by0 - gy).floor().clamp(0.0, height as f32) as u32;
        let x1 = (bx1 + gx).ceil().clamp(0.0, width as f32) as u32;
        let y1 = (by1 + gy).ceil().clamp(0.0, height as f32) as u32;
        (x0 < x1 && y0 < y1).then_some(Self {
            region,
            feather,
            x0,
            y0,
            x1,
            y1,
        })
    }

    /// Redaction weight of pixel `(x, y)`: 1 inside the outline, easing to
    /// 0 across the soft edge outside it.
    fn alpha(&self, x: u32, y: u32, mask: Option<&RoiMask>) -> f32 {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let d = match self.region {
            Region::Mask => {
                return if shape_contains(mask, x, y) {
                    1.0
                } else if self.feather > 0.0 && touches_mask(mask, x, y) {
                    MASK_RIM_ALPHA
                } else {
                    0.0
                };
            }
            Region::Rect { x0, y0, x1, y1 } => {
                let dx = (x0 - px).max(px - x1).max(0.0);
                let dy = (y0 - py).max(py - y1).max(0.0);
                (dx * dx + dy * dy).sqrt()
            }
            Region::Ellipse { cx, cy, ax, ay } => {
                ellipse_outside_distance(px - cx, py - cy, ax, ay)
            }
        };
        if d <= 0.0 {
            1.0
        } else if d >= self.feather {
            0.0
        } else {
            let t = d / self.feather;
            1.0 - t * t * (3.0 - 2.0 * t)
        }
    }
}

/// Approximate distance in pixels from `(dx, dy)` (relative to the centre)
/// to an ellipse with radii `ax, ay`; 0 inside. First-order:
/// `(q - 1) / |grad q|` with `q` the normalised radius.
fn ellipse_outside_distance(dx: f32, dy: f32, ax: f32, ay: f32) -> f32 {
    let q = ((dx / ax).powi(2) + (dy / ay).powi(2)).sqrt();
    if q <= 1.0 {
        return 0.0;
    }
    let gx = dx / (ax * ax * q);
    let gy = dy / (ay * ay * q);
    (q - 1.0) / (gx * gx + gy * gy).sqrt().max(f32::EPSILON)
}

/// Pre-effect pixels each effect needs: blur reads its kernel reach around
/// the shape, pixelation whole grid-aligned blocks, a soft blackout edge
/// the original under its anti-aliased rim.
fn snapshot_bounds(
    geom: &ShapeGeom,
    effect: RedactEffect,
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    match effect {
        RedactEffect::Blackout => {
            (geom.feather > 0.0).then_some((geom.x0, geom.y0, geom.x1, geom.y1))
        }
        RedactEffect::Pixelate { block_px } => {
            let b = block_px.max(1);
            Some((
                (geom.x0 / b) * b,
                (geom.y0 / b) * b,
                geom.x1.div_ceil(b).saturating_mul(b).min(width),
                geom.y1.div_ceil(b).saturating_mul(b).min(height),
            ))
        }
        RedactEffect::Blur { radius_px, .. } => {
            let pad = gaussian_pass_radius(radius_px) * BLUR_PASSES as u32;
            Some((
                geom.x0.saturating_sub(pad),
                geom.y0.saturating_sub(pad),
                geom.x1.saturating_add(pad).min(width),
                geom.y1.saturating_add(pad).min(height),
            ))
        }
    }
}

/// The compositor itself is stateless; per-frame scratch is local.
#[derive(Default)]
pub struct Compositor;

impl Compositor {
    pub fn new() -> Self {
        Self
    }

    /// Apply all shapes to the frame.
    pub fn apply(&self, frame: &mut FrameBuf, shapes: &[ResolvedShape]) {
        if shapes.is_empty() {
            return;
        }
        let (width, height) = (frame.width, frame.height);
        let effects: Vec<RedactEffect> = shapes
            .iter()
            .map(|s| s.effect.scaled_for(s.rect_px))
            .collect();
        let geoms: Vec<Option<ShapeGeom>> = shapes
            .iter()
            .zip(&effects)
            .map(|(s, &e)| ShapeGeom::new(s, e, width, height))
            .collect();
        // Snapshot only the tight neighbourhoods each effect reads, before
        // any write touches the frame: overlap reads stay pure.
        let snapshots: Vec<Option<RoiSnapshot>> = geoms
            .iter()
            .zip(&effects)
            .map(|(g, &e)| {
                let (sx0, sy0, sx1, sy1) = snapshot_bounds(g.as_ref()?, e, width, height)?;
                Some(RoiSnapshot::capture(frame, sx0, sy0, sx1, sy1))
            })
            .collect();
        let blurred: Vec<Option<Vec<u8>>> = snapshots
            .iter()
            .zip(&effects)
            .zip(shapes)
            .map(|((snap, e), shape)| match (snap, e) {
                (Some(snap), RedactEffect::Blur { radius_px, strong }) => Some(if *strong {
                    strong_blur(snap, *radius_px, shape.rect_px)
                } else {
                    gaussian_blur(snap, *radius_px)
                }),
                _ => None,
            })
            .collect();
        let multi = shapes.len() > 1;
        let mut coverage = multi.then(|| Coverage::new(width, height));

        // Phase 1: full-strength cores, each pixel processed once.
        for i in 0..shapes.len() {
            let Some(geom) = &geoms[i] else { continue };
            let mask = shapes[i].mask.as_ref();
            match effects[i] {
                RedactEffect::Blackout => apply_blackout(frame, geom, mask, coverage.as_mut()),
                RedactEffect::Pixelate { block_px } => apply_pixelate(
                    frame,
                    snapshots[i].as_ref().expect("pixelate snapshot"),
                    geom,
                    mask,
                    block_px.max(1),
                    coverage.as_mut(),
                ),
                RedactEffect::Blur { .. } => apply_blur_core(
                    frame,
                    snapshots[i].as_ref().expect("blur snapshot"),
                    blurred[i].as_deref().expect("blurred roi"),
                    geom,
                    mask,
                    coverage.as_mut(),
                ),
            }
        }

        // Phase 2: soft edges, only on pixels no core claimed; where edges
        // overlap the strongest weight wins.
        let mut edge_weight: std::collections::HashMap<(u32, u32), f32> = Default::default();
        for i in 0..shapes.len() {
            let Some(geom) = &geoms[i] else { continue };
            if geom.feather <= 0.0 {
                continue;
            }
            let Some(snap) = &snapshots[i] else { continue };
            let mask = shapes[i].mask.as_ref();
            for y in geom.y0..geom.y1 {
                for x in geom.x0..geom.x1 {
                    if coverage.as_ref().is_some_and(|c| c.is_set(x, y)) {
                        continue;
                    }
                    let a = geom.alpha(x, y, mask);
                    if a <= 0.0 || a >= 1.0 {
                        continue;
                    }
                    if multi {
                        let w = edge_weight.entry((x, y)).or_insert(0.0);
                        if a <= *w {
                            continue;
                        }
                        *w = a;
                    }
                    let effected = match effects[i] {
                        RedactEffect::Blur { .. } => {
                            let b = blurred[i].as_deref().expect("blurred roi");
                            let off = (((y - snap.y0) * snap.w + (x - snap.x0)) * 3) as usize;
                            [b[off], b[off + 1], b[off + 2]]
                        }
                        _ => BLACKOUT_RGB,
                    };
                    frame.write(x, y, blend_rgb(snap.read(x, y), effected, a));
                }
            }
        }
    }
}

const BLACKOUT_RGB: [u8; 3] = [8, 8, 8];
/// Weight of the anti-aliased rim just outside a blurred mask.
const MASK_RIM_ALPHA: f32 = 0.5;

/// Whether a pixel outside the mask has a 4-neighbour inside it.
fn touches_mask(mask: Option<&RoiMask>, x: u32, y: u32) -> bool {
    (x > 0 && shape_contains(mask, x - 1, y))
        || shape_contains(mask, x + 1, y)
        || (y > 0 && shape_contains(mask, x, y - 1))
        || shape_contains(mask, x, y + 1)
}

#[inline]
fn shape_contains(mask: Option<&RoiMask>, x: u32, y: u32) -> bool {
    match mask {
        None => true,
        Some(m) => {
            let mx = x as i32 - m.bounds.x;
            let my = y as i32 - m.bounds.y;
            mx >= 0
                && my >= 0
                && (mx as u32) < m.width
                && (my as u32) < m.height
                && m.get(mx as u32, my as u32)
        }
    }
}

#[inline]
fn claim_pixel(coverage: &mut Option<&mut Coverage>, x: u32, y: u32) -> bool {
    match coverage {
        Some(c) => c.claim(x, y),
        None => true,
    }
}

fn apply_blackout(
    frame: &mut FrameBuf,
    geom: &ShapeGeom,
    mask: Option<&RoiMask>,
    mut coverage: Option<&mut Coverage>,
) {
    for y in geom.y0..geom.y1 {
        for x in geom.x0..geom.x1 {
            if geom.alpha(x, y, mask) >= 1.0 && claim_pixel(&mut coverage, x, y) {
                frame.write(x, y, BLACKOUT_RGB);
            }
        }
    }
}

/// Block-once pixelation in O(1) per pixel: every covered pixel takes its
/// grid block's average, clipped to the outline (an ellipse gives a mosaic
/// with a smooth oval edge).
fn apply_pixelate(
    frame: &mut FrameBuf,
    snap: &RoiSnapshot,
    geom: &ShapeGeom,
    mask: Option<&RoiMask>,
    block: u32,
    mut coverage: Option<&mut Coverage>,
) {
    let mut by0 = (geom.y0 / block) * block;
    while by0 < geom.y1 {
        let mut bx0 = (geom.x0 / block) * block;
        while bx0 < geom.x1 {
            let avg = block_average(snap, bx0, by0, block);
            for y in by0.max(geom.y0)..(by0 + block).min(geom.y1) {
                for x in bx0.max(geom.x0)..(bx0 + block).min(geom.x1) {
                    if geom.alpha(x, y, mask) >= 1.0 && claim_pixel(&mut coverage, x, y) {
                        frame.write(x, y, avg);
                    }
                }
            }
            bx0 += block;
        }
        by0 += block;
    }
}

/// Block average from `snap` over the block whose origin is (bx0, by0).
fn block_average(snap: &RoiSnapshot, bx0: u32, by0: u32, block: u32) -> [u8; 3] {
    let x_end = (bx0 + block).min(snap.x0 + snap.w);
    let y_end = (by0 + block).min(snap.y0 + snap.h);
    let mut acc = [0u64; 3];
    let mut n = 0u64;
    for y in by0.max(snap.y0)..y_end {
        for x in bx0.max(snap.x0)..x_end {
            let v = snap.read(x, y);
            acc[0] += v[0] as u64;
            acc[1] += v[1] as u64;
            acc[2] += v[2] as u64;
            n += 1;
        }
    }
    if n == 0 {
        return [0, 0, 0];
    }
    [(acc[0] / n) as u8, (acc[1] / n) as u8, (acc[2] / n) as u8]
}

/// Per-pass radius of the three-pass box blur: the smallest whose overall
/// strength (variance) reaches the earlier two-pass blur's at `radius_px`,
/// so a configured radius is never weaker than before, just smoother.
#[inline]
fn gaussian_pass_radius(radius_px: u32) -> u32 {
    let p2 = ((radius_px.max(1) as f32) * std::f32::consts::FRAC_1_SQRT_2)
        .round()
        .max(1.0);
    // Variance of n box passes of radius p: n * ((2p + 1)^2 - 1) / 12.
    let variance = 2.0 * ((2.0 * p2 + 1.0).powi(2) - 1.0) / 12.0;
    let per_pass = variance / BLUR_PASSES as f32;
    (((12.0 * per_pass + 1.0).sqrt() - 1.0) * 0.5)
        .ceil()
        .max(1.0) as u32
}

/// Gaussian-approximating blur of a whole snapshot.
fn gaussian_blur(snap: &RoiSnapshot, radius_px: u32) -> Vec<u8> {
    gaussian_blur_buf(&snap.data, snap.w as usize, snap.h as usize, radius_px)
}

fn gaussian_blur_buf(src: &[u8], w: usize, h: usize, radius_px: u32) -> Vec<u8> {
    let r = gaussian_pass_radius(radius_px) as usize;
    let mut out = box_blur_once(src, w, h, r);
    for _ in 1..BLUR_PASSES {
        out = box_blur_once(&out, w, h, r);
    }
    out
}

/// Irreversible blur of a whole snapshot: a coarse mosaic anchored to the
/// shape's box (so the cells travel with the object instead of shimmering
/// as it moves), blurred smooth, plus a faint grain fixed to the same
/// anchor. A plain Gaussian keeps every input pixel in a known linear
/// mix that can be partly inverted; here only a few cell averages survive.
fn strong_blur(snap: &RoiSnapshot, radius_px: u32, anchor: PixelRect) -> Vec<u8> {
    let cell = strong_cell_px(anchor.w.min(anchor.h).max(0) as u32);
    let mosaic = mosaic_anchored(snap, anchor.x, anchor.y, cell);
    let mut out = gaussian_blur_buf(&mosaic, snap.w as usize, snap.h as usize, radius_px);
    add_grain(&mut out, snap, anchor.x, anchor.y);
    out
}

/// Replace every pixel of `snap` by the average of its mosaic cell; cells
/// are `cell` px squares on a grid through `(ax, ay)`, clipped to `snap`.
fn mosaic_anchored(snap: &RoiSnapshot, ax: i32, ay: i32, cell: u32) -> Vec<u8> {
    let (w, h) = (snap.w as usize, snap.h as usize);
    let cell = cell.max(1) as i64;
    // Local coordinate of the first grid line at or before the snapshot.
    let first = |origin: u32, anchor: i32| -> i64 {
        let rel = origin as i64 - anchor as i64;
        -rel.rem_euclid(cell)
    };
    let mut out = vec![0u8; snap.data.len()];
    let mut cy = first(snap.y0, ay);
    while cy < h as i64 {
        let (y0, y1) = (cy.max(0) as usize, ((cy + cell) as usize).min(h));
        let mut cx = first(snap.x0, ax);
        while cx < w as i64 {
            let (x0, x1) = (cx.max(0) as usize, ((cx + cell) as usize).min(w));
            let mut acc = [0u64; 3];
            for y in y0..y1 {
                for px in snap.data[(y * w + x0) * 3..(y * w + x1) * 3].chunks_exact(3) {
                    acc[0] += px[0] as u64;
                    acc[1] += px[1] as u64;
                    acc[2] += px[2] as u64;
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u64;
            let avg = [
                ((acc[0] + n / 2) / n) as u8,
                ((acc[1] + n / 2) / n) as u8,
                ((acc[2] + n / 2) / n) as u8,
            ];
            for y in y0..y1 {
                for px in out[(y * w + x0) * 3..(y * w + x1) * 3].chunks_exact_mut(3) {
                    px.copy_from_slice(&avg);
                }
            }
            cx += cell;
        }
        cy += cell;
    }
    out
}

/// Add a deterministic luma grain of ±[`STRONG_BLUR_GRAIN`] levels, keyed
/// on the pixel's position relative to the shape's anchor.
fn add_grain(buf: &mut [u8], snap: &RoiSnapshot, ax: i32, ay: i32) {
    let w = snap.w as usize;
    for (i, px) in buf.chunks_exact_mut(3).enumerate() {
        let x = (snap.x0 as i64 + (i % w) as i64 - ax as i64) as u32;
        let y = (snap.y0 as i64 + (i / w) as i64 - ay as i64) as u32;
        let span = (2 * STRONG_BLUR_GRAIN + 1) as u32;
        let n = (grain_hash(x, y) % span) as i32 - STRONG_BLUR_GRAIN;
        for c in px {
            *c = (*c as i32 + n).clamp(0, 255) as u8;
        }
    }
}

/// Small integer hash (lowbias32) of a 2-D position.
#[inline]
fn grain_hash(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

/// One separable sliding-window box blur pass (H + V) over an RGB8 buffer of
/// size `w × h` in O(1) per pixel, row-major for L1 cache locality.
fn box_blur_once(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut horiz = vec![0f32; w * h * 3];
    for y in 0..h {
        let row_base = y * w * 3;
        let w_right = r.min(w - 1);
        let mut hsum = [0u32; 3];
        let mut cnt = (w_right + 1) as f32;
        for x in 0..=w_right {
            let off = row_base + x * 3;
            hsum[0] += src[off] as u32;
            hsum[1] += src[off + 1] as u32;
            hsum[2] += src[off + 2] as u32;
        }
        horiz[row_base] = hsum[0] as f32 / cnt;
        horiz[row_base + 1] = hsum[1] as f32 / cnt;
        horiz[row_base + 2] = hsum[2] as f32 / cnt;

        for x in 1..w {
            if x > r {
                let off = row_base + (x - 1 - r) * 3;
                hsum[0] -= src[off] as u32;
                hsum[1] -= src[off + 1] as u32;
                hsum[2] -= src[off + 2] as u32;
                cnt -= 1.0;
            }
            if x + r < w {
                let off = row_base + (x + r) * 3;
                hsum[0] += src[off] as u32;
                hsum[1] += src[off + 1] as u32;
                hsum[2] += src[off + 2] as u32;
                cnt += 1.0;
            }
            let out_off = row_base + x * 3;
            horiz[out_off] = hsum[0] as f32 / cnt;
            horiz[out_off + 1] = hsum[1] as f32 / cnt;
            horiz[out_off + 2] = hsum[2] as f32 / cnt;
        }
    }

    let mut dst = vec![0u8; w * h * 3];
    let w_bot0 = r.min(h - 1);
    let mut vsum = vec![[0f64; 3]; w];
    for y in 0..=w_bot0 {
        let row_off = y * w * 3;
        for (acc, px) in vsum
            .iter_mut()
            .zip(horiz[row_off..row_off + w * 3].chunks_exact(3))
        {
            acc[0] += px[0] as f64;
            acc[1] += px[1] as f64;
            acc[2] += px[2] as f64;
        }
    }
    let mut cnt = (w_bot0 + 1) as f64;
    let inv_cnt0 = 1.0 / cnt;
    for (x, acc) in vsum.iter().enumerate() {
        let out_off = x * 3;
        dst[out_off] = (acc[0] * inv_cnt0).round().clamp(0.0, 255.0) as u8;
        dst[out_off + 1] = (acc[1] * inv_cnt0).round().clamp(0.0, 255.0) as u8;
        dst[out_off + 2] = (acc[2] * inv_cnt0).round().clamp(0.0, 255.0) as u8;
    }
    for y in 1..h {
        if y > r {
            let row_off = (y - 1 - r) * w * 3;
            for (acc, px) in vsum
                .iter_mut()
                .zip(horiz[row_off..row_off + w * 3].chunks_exact(3))
            {
                acc[0] -= px[0] as f64;
                acc[1] -= px[1] as f64;
                acc[2] -= px[2] as f64;
            }
            cnt -= 1.0;
        }
        if y + r < h {
            let row_off = (y + r) * w * 3;
            for (acc, px) in vsum
                .iter_mut()
                .zip(horiz[row_off..row_off + w * 3].chunks_exact(3))
            {
                acc[0] += px[0] as f64;
                acc[1] += px[1] as f64;
                acc[2] += px[2] as f64;
            }
            cnt += 1.0;
        }
        let inv_cnt = 1.0 / cnt;
        let dst_row = y * w * 3;
        for (x, acc) in vsum.iter().enumerate() {
            let out_off = dst_row + x * 3;
            dst[out_off] = (acc[0] * inv_cnt).round().clamp(0.0, 255.0) as u8;
            dst[out_off + 1] = (acc[1] * inv_cnt).round().clamp(0.0, 255.0) as u8;
            dst[out_off + 2] = (acc[2] * inv_cnt).round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

#[inline]
fn blend_rgb(orig: [u8; 3], blurred: [u8; 3], alpha: f32) -> [u8; 3] {
    let inv = 1.0 - alpha;
    [
        (orig[0] as f32 * inv + blurred[0] as f32 * alpha)
            .round()
            .clamp(0.0, 255.0) as u8,
        (orig[1] as f32 * inv + blurred[1] as f32 * alpha)
            .round()
            .clamp(0.0, 255.0) as u8,
        (orig[2] as f32 * inv + blurred[2] as f32 * alpha)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

/// Write the blurred core of a shape at full strength (a mask's
/// anti-aliased rim lies outside the mask and is drawn with the soft edges).
fn apply_blur_core(
    frame: &mut FrameBuf,
    snap: &RoiSnapshot,
    blurred: &[u8],
    geom: &ShapeGeom,
    mask: Option<&RoiMask>,
    mut coverage: Option<&mut Coverage>,
) {
    let sw = snap.w as usize;
    for fy in geom.y0..geom.y1 {
        let local_y = (fy - snap.y0) as usize;
        for fx in geom.x0..geom.x1 {
            if geom.alpha(fx, fy, mask) < 1.0 || !claim_pixel(&mut coverage, fx, fy) {
                continue;
            }
            let off = (local_y * sw + (fx - snap.x0) as usize) * 3;
            frame.write(fx, fy, [blurred[off], blurred[off + 1], blurred[off + 2]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: u32, h: u32) -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 3) as usize;
                v[o] = (x * 255 / w.max(1)) as u8;
                v[o + 1] = (y * 255 / h.max(1)) as u8;
                v[o + 2] = 128;
            }
        }
        v
    }

    fn px(data: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
        let o = ((y * w + x) * 3) as usize;
        [data[o], data[o + 1], data[o + 2]]
    }

    #[test]
    fn blackout_covers_rect_union() {
        let mut data = frame(64, 64);
        let shapes = vec![
            ResolvedShape {
                rect_px: PixelRect::new(10, 10, 20, 20).unwrap(),
                mask: None,
                effect: RedactEffect::Blackout,
                outline: Outline::Rect,
            },
            ResolvedShape {
                rect_px: PixelRect::new(25, 10, 20, 20).unwrap(), // overlaps previous by 5
                mask: None,
                effect: RedactEffect::Blackout,
                outline: Outline::Rect,
            },
        ];
        let mut fb = FrameBuf::new(&mut data, 64, 64);
        Compositor::new().apply(&mut fb, &shapes);
        assert_eq!(px(&data, 64, 15, 15), [8, 8, 8]);
        assert_eq!(px(&data, 64, 40, 15), [8, 8, 8]);
        assert_eq!(px(&data, 64, 5, 5), px(&frame(64, 64), 64, 5, 5));
        // Overlap region written once (still blackout value).
        assert_eq!(px(&data, 64, 27, 15), [8, 8, 8]);
    }

    #[test]
    fn pixelate_flattens_blocks() {
        let mut data = frame(64, 64);
        let shapes = vec![ResolvedShape {
            rect_px: PixelRect::new(0, 0, 32, 32).unwrap(),
            mask: None,
            effect: RedactEffect::Pixelate { block_px: 8 },
            outline: Outline::Rect,
        }];
        let mut fb = FrameBuf::new(&mut data, 64, 64);
        Compositor::new().apply(&mut fb, &shapes);
        // All pixels in the first 8x8 block share the same value.
        let a = px(&data, 64, 0, 0);
        let b = px(&data, 64, 5, 5);
        let c = px(&data, 64, 7, 3);
        assert_eq!(a, b);
        assert_eq!(b, c);
        // Outside region unchanged.
        assert_eq!(px(&data, 64, 40, 40), px(&frame(64, 64), 64, 40, 40));
    }

    #[test]
    fn blur_softens_deterministically() {
        // Sharp bright square on dark background inside the redaction rect:
        // blur must soften it (a linear gradient would be blur-invariant).
        let mut data = vec![0u8; 64 * 64 * 3];
        for y in 20..28 {
            for x in 20..28 {
                let o = ((y * 64 + x) * 3) as usize;
                data[o] = 220;
                data[o + 1] = 220;
                data[o + 2] = 220;
            }
        }
        let original = data.clone();
        let shapes = vec![ResolvedShape {
            rect_px: PixelRect::new(16, 16, 16, 16).unwrap(),
            mask: None,
            effect: RedactEffect::Blur {
                radius_px: 4,
                strong: false,
            },
            outline: Outline::Rect,
        }];
        {
            let mut fb = FrameBuf::new(&mut data, 64, 64);
            Compositor::new().apply(&mut fb, &shapes);
        }
        // A pixel on the bright square's edge is softened; far region intact.
        assert_ne!(px(&data, 64, 24, 24), px(&original, 64, 24, 24));
        assert_eq!(px(&data, 64, 2, 2), px(&original, 64, 2, 2));
        // Determinism: same input twice → same output.
        let mut again = original.clone();
        {
            let mut fb = FrameBuf::new(&mut again, 64, 64);
            Compositor::new().apply(&mut fb, &shapes);
        }
        assert_eq!(data, again);
    }

    #[test]
    fn mask_limits_effect() {
        let mut data = frame(32, 32);
        let stride = RoiMask::stride(16) as usize;
        let mut mask_bits = vec![0u8; stride * 16];
        // Set only the first half of the ROI rows.
        for y in 0..8usize {
            mask_bits[y * stride] = 0xFF;
            mask_bits[y * stride + 1] = 0xFF;
        }
        let mask = RoiMask::new(PixelRect::new(8, 8, 16, 16).unwrap(), mask_bits).unwrap();
        let shapes = vec![ResolvedShape {
            rect_px: PixelRect::new(8, 8, 16, 16).unwrap(),
            mask: Some(mask),
            effect: RedactEffect::Blackout,
            outline: Outline::Rect,
        }];
        let mut fb = FrameBuf::new(&mut data, 32, 32);
        Compositor::new().apply(&mut fb, &shapes);
        // Covered: y 8..16, x 8..24 (mask rows 0..8).
        assert_eq!(px(&data, 32, 9, 9), [8, 8, 8]);
        // Uncovered: mask rows 8..16 (frame rows 16..24) unchanged.
        assert_eq!(px(&data, 32, 9, 20), px(&frame(32, 32), 32, 9, 20));
    }

    #[test]
    fn empty_shapes_noop() {
        let mut data = frame(32, 32);
        let original = data.clone();
        let mut fb = FrameBuf::new(&mut data, 32, 32);
        Compositor::new().apply(&mut fb, &[]);
        assert_eq!(data, original);
    }

    fn checker(w: u32, h: u32) -> Vec<u8> {
        let mut data = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if (x / 4 + y / 4) % 2 == 0 { 230 } else { 20 };
                let o = ((y * w + x) * 3) as usize;
                data[o..o + 3].copy_from_slice(&[v, v, v]);
            }
        }
        data
    }

    fn shape(
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        effect: RedactEffect,
        outline: Outline,
    ) -> ResolvedShape {
        ResolvedShape {
            rect_px: PixelRect::new(x, y, w, h).unwrap(),
            mask: None,
            effect,
            outline,
        }
    }

    #[test]
    fn blur_is_full_strength_to_the_edge_and_fades_outside() {
        let (w, h) = (96u32, 64u32);
        let mut data = checker(w, h);
        let original = data.clone();
        let blur = RedactEffect::Blur {
            radius_px: 6,
            strong: false,
        };
        let s = shape(24, 16, 32, 32, blur, Outline::Rect);
        let mut fb = FrameBuf::new(&mut data, w, h);
        Compositor::new().apply(&mut fb, std::slice::from_ref(&s));

        // Reference: the same blur applied everywhere, no soft edge.
        let mut src = original.clone();
        let snap = RoiSnapshot::capture(&FrameBuf::new(&mut src, w, h), 0, 0, w, h);
        let full = gaussian_blur(&snap, blur.scaled_for(s.rect_px).radius());

        // Inside, right up to the box edge, every pixel is fully blurred.
        for y in 16..48 {
            for x in 24..56 {
                assert_eq!(
                    px(&data, w, x, y),
                    px(&full, w, x, y),
                    "({x},{y}) not fully redacted"
                );
            }
        }
        // Just outside the box the result lies between original and blur.
        let (o, f, d) = (
            px(&original, w, 57, 32)[0] as i32,
            px(&full, w, 57, 32)[0] as i32,
            px(&data, w, 57, 32)[0] as i32,
        );
        assert!(
            d != o && (d - o).abs() < (f - o).abs() + 1,
            "soft edge: orig {o}, blur {f}, got {d}"
        );
        // Beyond the soft edge the frame is untouched.
        assert_eq!(px(&data, w, 80, 32), px(&original, w, 80, 32));
        assert_eq!(px(&data, w, 2, 2), px(&original, w, 2, 2));
    }

    #[test]
    fn ellipse_covers_centre_and_edges_but_spares_box_corners() {
        let (w, h) = (80u32, 80u32);
        let mut data = frame(w, h);
        let original = data.clone();
        let s = shape(20, 20, 40, 40, RedactEffect::Blackout, Outline::Ellipse);
        let mut fb = FrameBuf::new(&mut data, w, h);
        Compositor::new().apply(&mut fb, &[s]);
        // Centre and the box's edge midpoints are covered.
        for (x, y) in [(40, 40), (20, 40), (59, 40), (40, 20), (40, 59)] {
            assert_eq!(px(&data, w, x, y), BLACKOUT_RGB, "({x},{y}) not covered");
        }
        // The box corner is background and stays as it was.
        assert_eq!(px(&data, w, 20, 20), px(&original, w, 20, 20));
        // Slightly beyond the box on the axis (ELLIPSE_SCALE) is still covered.
        assert_eq!(px(&data, w, 61, 40), BLACKOUT_RGB);
    }

    #[test]
    fn soft_edge_never_dilutes_another_shapes_core() {
        // A big blurred shape whose soft edge spills over a small blackout.
        let (w, h) = (128u32, 64u32);
        let mut data = checker(w, h);
        let shapes = [
            shape(
                8,
                8,
                48,
                48,
                RedactEffect::Blur {
                    radius_px: 8,
                    strong: false,
                },
                Outline::Ellipse,
            ),
            shape(60, 24, 12, 12, RedactEffect::Blackout, Outline::Rect),
        ];
        let mut fb = FrameBuf::new(&mut data, w, h);
        Compositor::new().apply(&mut fb, &shapes);
        for y in 24..36 {
            for x in 60..72 {
                assert_eq!(
                    px(&data, w, x, y),
                    BLACKOUT_RGB,
                    "core pixel ({x},{y}) diluted"
                );
            }
        }
    }

    #[test]
    fn pixelated_ellipse_is_a_mosaic_clipped_to_the_oval() {
        let (w, h) = (64u32, 64u32);
        let mut data = frame(w, h);
        let original = data.clone();
        let s = shape(
            8,
            8,
            48,
            48,
            RedactEffect::Pixelate { block_px: 8 },
            Outline::Ellipse,
        );
        let mut fb = FrameBuf::new(&mut data, w, h);
        Compositor::new().apply(&mut fb, &[s]);
        // A block well inside the oval is one flat colour.
        let first = px(&data, w, 24, 24);
        assert_ne!(first, px(&original, w, 24, 24));
        assert!((24..32).all(|y| (24..32).all(|x| px(&data, w, x, y) == first)));
        // The box corner lies outside the oval and is untouched.
        assert_eq!(px(&data, w, 8, 8), px(&original, w, 8, 8));
    }

    #[test]
    fn three_pass_blur_keeps_the_configured_strength() {
        // At least the old two-pass blur's variance, and not far above it.
        for r in [4u32, 12, 24, 80] {
            let p2 = ((r as f32) * std::f32::consts::FRAC_1_SQRT_2).round();
            let old = 2.0 * ((2.0 * p2 + 1.0).powi(2) - 1.0) / 12.0;
            let p3 = gaussian_pass_radius(r) as f32;
            let new = 3.0 * ((2.0 * p3 + 1.0).powi(2) - 1.0) / 12.0;
            // Never weaker; whole-pixel pass radii overshoot small blurs a bit.
            let max_ratio = if r < 10 { 1.6 } else { 1.2 };
            assert!(
                new >= old && new / old <= max_ratio,
                "radius {r}: variance {old} -> {new}"
            );
        }
    }

    #[test]
    fn effect_strength_scales_with_shape_size() {
        let small = PixelRect::new(0, 0, 40, 60).unwrap();
        let big = PixelRect::new(0, 0, 400, 500).unwrap();
        let blur = RedactEffect::Blur {
            radius_px: 24,
            strong: false,
        };
        assert_eq!(blur.scaled_for(small), blur, "small shapes keep the base");
        assert_eq!(
            blur.scaled_for(big),
            RedactEffect::Blur {
                radius_px: 80,
                strong: false
            },
            "big shapes blur in proportion"
        );
        let pix = RedactEffect::Pixelate { block_px: 24 };
        assert_eq!(pix.scaled_for(small), pix);
        assert_eq!(
            pix.scaled_for(big),
            RedactEffect::Pixelate { block_px: 50 },
            "at most 8 blocks across"
        );
        assert_eq!(
            RedactEffect::Blackout.scaled_for(big),
            RedactEffect::Blackout
        );
    }

    #[test]
    fn large_face_is_blurred_beyond_recognition() {
        // A 400x400 high-frequency pattern (stand-in for facial detail):
        // after redaction almost no local contrast may remain.
        let (w, h) = (500u32, 500u32);
        let mut data = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if (x / 6 + y / 6) % 2 == 0 { 230 } else { 20 };
                let o = ((y * w + x) * 3) as usize;
                data[o..o + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let shape = ResolvedShape {
            rect_px: PixelRect::new(50, 50, 400, 400).unwrap(),
            mask: None,
            effect: RedactEffect::Blur {
                radius_px: 24,
                strong: false,
            },
            outline: Outline::Rect,
        };
        let mut buf = FrameBuf::new(&mut data, w, h);
        Compositor::new().apply(&mut buf, &[shape]);
        let (mut lo, mut hi) = (255u8, 0u8);
        for y in 150..350u32 {
            for x in 150..350u32 {
                let v = data[((y * w + x) * 3) as usize];
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        assert!(
            hi - lo < 8,
            "residual contrast {} inside the shape",
            hi - lo
        );
    }

    /// Frame filled with `bg`, with a 2-px checker of `hi`/`lo` (phase
    /// `flip`) inside `[x0, x0 + n) x [y0, y0 + n)`.
    fn checker_face(w: u32, h: u32, x0: u32, y0: u32, n: u32, flip: bool) -> Vec<u8> {
        let mut data = vec![100u8; (w * h * 3) as usize];
        for y in y0..y0 + n {
            for x in x0..x0 + n {
                let on = ((x + y) % 2 == 0) ^ flip;
                let v = if on { 210 } else { 30 };
                let o = ((y * w + x) * 3) as usize;
                data[o..o + 3].copy_from_slice(&[v, v, v]);
            }
        }
        data
    }

    #[test]
    fn strong_blur_keeps_only_cell_averages() {
        // Two different "faces" whose mosaic cells have equal averages must
        // redact to the exact same pixels: nothing beyond the coarse cell
        // means survives, so no deblurring can tell them apart.
        let (w, h) = (128u32, 128u32);
        let s = shape(
            32,
            32,
            64,
            64,
            RedactEffect::Blur {
                radius_px: 12,
                strong: true,
            },
            Outline::Rect,
        );
        let mut a = checker_face(w, h, 32, 32, 64, false);
        let mut b = checker_face(w, h, 32, 32, 64, true);
        assert_ne!(a, b);
        Compositor::new().apply(&mut FrameBuf::new(&mut a, w, h), std::slice::from_ref(&s));
        Compositor::new().apply(&mut FrameBuf::new(&mut b, w, h), std::slice::from_ref(&s));
        assert_eq!(a, b, "strong blur leaked sub-cell detail");
    }

    #[test]
    fn soft_blur_still_distinguishes_the_same_faces() {
        // Control for the test above: a plain Gaussian keeps a trace of the
        // pattern's phase (that is what makes it invertible).
        let (w, h) = (128u32, 128u32);
        let s = shape(
            32,
            32,
            64,
            64,
            RedactEffect::Blur {
                radius_px: 2,
                strong: false,
            },
            Outline::Rect,
        );
        let mut a = checker_face(w, h, 32, 32, 64, false);
        let mut b = checker_face(w, h, 32, 32, 64, true);
        Compositor::new().apply(&mut FrameBuf::new(&mut a, w, h), std::slice::from_ref(&s));
        Compositor::new().apply(&mut FrameBuf::new(&mut b, w, h), std::slice::from_ref(&s));
        assert_ne!(a, b);
    }

    #[test]
    fn strong_blur_is_deterministic_and_flat_inside_large_shapes() {
        let (w, h) = (500u32, 500u32);
        let mut data = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if (x / 6 + y / 6) % 2 == 0 { 230 } else { 20 };
                let o = ((y * w + x) * 3) as usize;
                data[o..o + 3].copy_from_slice(&[v, v, v]);
            }
        }
        let original = data.clone();
        let s = shape(
            50,
            50,
            400,
            400,
            RedactEffect::Blur {
                radius_px: 24,
                strong: true,
            },
            Outline::Rect,
        );
        Compositor::new().apply(
            &mut FrameBuf::new(&mut data, w, h),
            std::slice::from_ref(&s),
        );
        let (mut lo, mut hi) = (255u8, 0u8);
        for y in 150..350u32 {
            for x in 150..350u32 {
                let v = data[((y * w + x) * 3) as usize];
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        // Only the faint grain (and smooth cell gradients) remain.
        assert!(
            hi - lo < 16,
            "residual contrast {} inside the shape",
            hi - lo
        );
        let mut again = original.clone();
        Compositor::new().apply(
            &mut FrameBuf::new(&mut again, w, h),
            std::slice::from_ref(&s),
        );
        assert_eq!(data, again);
        // Far outside the shape nothing changed.
        assert_eq!(px(&data, w, 2, 2), px(&original, w, 2, 2));
    }

    #[test]
    fn strong_blur_radius_covers_a_mosaic_cell() {
        // Small base radius on a mid-size shape: the radius grows to at
        // least one cell so no mosaic edge is visible.
        let rect = PixelRect::new(0, 0, 30, 160).unwrap();
        let e = RedactEffect::Blur {
            radius_px: 1,
            strong: true,
        }
        .scaled_for(rect);
        assert!(e.radius() >= strong_cell_px(30), "{e:?}");
    }

    #[test]
    fn blurred_mask_redacts_its_own_outline_fully() {
        // Mask = 16x16 square at (16,16) inside a 32x32 ROI at (8,8).
        let (w, h) = (48u32, 48u32);
        let mut data = checker(w, h);
        let original = data.clone();
        let stride = RoiMask::stride(32) as usize;
        let mut bits = vec![0u8; stride * 32];
        for y in 8..24usize {
            bits[y * stride + 1] = 0xFF;
            bits[y * stride + 2] = 0xFF;
        }
        let mask = RoiMask::new(PixelRect::new(8, 8, 32, 32).unwrap(), bits).unwrap();
        let blur = RedactEffect::Blur {
            radius_px: 4,
            strong: false,
        };
        let s = ResolvedShape {
            rect_px: PixelRect::new(8, 8, 32, 32).unwrap(),
            mask: Some(mask),
            effect: blur,
            outline: Outline::Rect,
        };
        Compositor::new().apply(
            &mut FrameBuf::new(&mut data, w, h),
            std::slice::from_ref(&s),
        );

        let mut src = original.clone();
        let snap = RoiSnapshot::capture(&FrameBuf::new(&mut src, w, h), 0, 0, w, h);
        let full = gaussian_blur(&snap, blur.scaled_for(s.rect_px).radius());
        // Mask edge pixels (first/last row and column) are fully blurred.
        for (x, y) in [(16, 16), (31, 16), (16, 31), (31, 31), (20, 16), (16, 20)] {
            assert_eq!(px(&data, w, x, y), px(&full, w, x, y), "({x},{y}) diluted");
        }
        // The rim just outside is a blend; two pixels out is untouched.
        let (o, f, d) = (
            px(&original, w, 15, 20)[0] as i32,
            px(&full, w, 15, 20)[0] as i32,
            px(&data, w, 15, 20)[0] as i32,
        );
        assert!(
            o == f || (d != o && d != f),
            "rim: orig {o}, blur {f}, got {d}"
        );
        assert_eq!(px(&data, w, 14, 20), px(&original, w, 14, 20));
        assert_eq!(px(&data, w, 33, 20), px(&original, w, 33, 20));
    }
}
