//! Shared CPU reference compositor.
//!
//! One compositor serves preview, direct export and reviewed export so a
//! reviewed preview and the final render agree pixel-for-pixel at the same
//! resolution (G6). Effects apply inside the union of visible regions: a
//! pixel covered by multiple shapes is processed exactly once, in shape
//! order. All reads come from a pre-effect snapshot, making every effect
//! deterministic for a given configuration regardless of shape overlap.

use blurcue_domain::{PixelRect, RoiMask};

/// Redaction effect applied to covered pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RedactEffect {
    /// Box-blur approximation of Gaussian blur (separable, two passes).
    Blur { radius_px: u32 },
    /// Block-average pixelation.
    Pixelate { block_px: u32 },
    /// Solid blackout.
    Blackout,
}

/// One resolved redaction region for a frame, in display pixel space.
#[derive(Clone, Debug)]
pub struct ResolvedShape {
    pub rect_px: PixelRect,
    /// Optional accepted mask (display pixel space). Present → effect applies
    /// to the mask's set pixels only; absent → the rect.
    pub mask: Option<RoiMask>,
    pub effect: RedactEffect,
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

fn shape_snapshot_bounds(
    shape: &ResolvedShape,
    rect: PixelRect,
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    let rx0 = rect.x.max(0) as u32;
    let ry0 = rect.y.max(0) as u32;
    let rx1 = rect.right().min(width as i32).max(0) as u32;
    let ry1 = rect.bottom().min(height as i32).max(0) as u32;
    match shape.effect {
        RedactEffect::Blackout => None,
        RedactEffect::Pixelate { block_px } => {
            let b = block_px.max(1);
            let sx0 = (rx0 / b) * b;
            let sy0 = (ry0 / b) * b;
            let sx1 = rx1.div_ceil(b).saturating_mul(b).min(width);
            let sy1 = ry1.div_ceil(b).saturating_mul(b).min(height);
            Some((sx0, sy0, sx1, sy1))
        }
        RedactEffect::Blur { radius_px } => {
            let r = radius_px.max(1);
            let sx0 = rx0.saturating_sub(r);
            let sy0 = ry0.saturating_sub(r);
            let sx1 = rx1.saturating_add(r).min(width);
            let sy1 = ry1.saturating_add(r).min(height);
            Some((sx0, sy0, sx1, sy1))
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
        // Snapshot only the tight ROI neighborhoods needed by non-Blackout
        // shapes before any writes touch `frame.data` (zero full-frame copy
        // for Blackout or sparse shapes while keeping overlap reads pure).
        let snapshots: Vec<Option<RoiSnapshot>> = shapes
            .iter()
            .map(|shape| {
                let effective = shape_effective_rect(shape, frame.width, frame.height)?;
                let (sx0, sy0, sx1, sy1) =
                    shape_snapshot_bounds(shape, effective, frame.width, frame.height)?;
                Some(RoiSnapshot::capture(frame, sx0, sy0, sx1, sy1))
            })
            .collect();
        let mut coverage = (shapes.len() > 1).then(|| Coverage::new(frame.width, frame.height));

        for (shape, snap) in shapes.iter().zip(snapshots.iter()) {
            let Some(effective) = shape_effective_rect(shape, frame.width, frame.height) else {
                continue;
            };
            let mask = shape.mask.as_ref();
            match shape.effect {
                RedactEffect::Blackout => {
                    apply_blackout(frame, effective, mask, coverage.as_mut());
                }
                RedactEffect::Pixelate { block_px } => {
                    let snap = snap.as_ref().expect("pixelate snapshot");
                    apply_pixelate(
                        frame,
                        snap,
                        effective,
                        mask,
                        block_px.max(1),
                        coverage.as_mut(),
                    );
                }
                RedactEffect::Blur { radius_px } => {
                    let snap = snap.as_ref().expect("blur snapshot");
                    apply_separable_blur(
                        frame,
                        snap,
                        effective,
                        mask,
                        radius_px.max(1),
                        coverage.as_mut(),
                    );
                }
            }
        }
    }
}

fn shape_effective_rect(shape: &ResolvedShape, width: u32, height: u32) -> Option<PixelRect> {
    let rect = shape.rect_px.clamp_to(width, height);
    if rect.is_empty() {
        return None;
    }
    if let Some(mask) = &shape.mask {
        let bounds = mask.bounds.clamp_to(width, height);
        if bounds.is_empty() {
            return None;
        }
        Some(bounds)
    } else {
        Some(rect)
    }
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
    rect: PixelRect,
    mask: Option<&RoiMask>,
    mut coverage: Option<&mut Coverage>,
) {
    let rx0 = rect.x.max(0) as u32;
    let ry0 = rect.y.max(0) as u32;
    let rx1 = rect.right() as u32;
    let ry1 = rect.bottom() as u32;
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            if shape_contains(mask, x, y) && claim_pixel(&mut coverage, x, y) {
                frame.write(x, y, [8, 8, 8]);
            }
        }
    }
}

/// Block-once pixelation in O(1) per pixel.
fn apply_pixelate(
    frame: &mut FrameBuf,
    snap: &RoiSnapshot,
    rect: PixelRect,
    mask: Option<&RoiMask>,
    block: u32,
    mut coverage: Option<&mut Coverage>,
) {
    let rx0 = rect.x.max(0) as u32;
    let ry0 = rect.y.max(0) as u32;
    let rx1 = rect.right() as u32;
    let ry1 = rect.bottom() as u32;
    let first_bx = (rx0 / block) * block;
    let first_by = (ry0 / block) * block;
    let mut by0 = first_by;
    while by0 < ry1 {
        let mut bx0 = first_bx;
        let fill_y0 = by0.max(ry0);
        let fill_y1 = (by0 + block).min(ry1);
        while bx0 < rx1 {
            let avg = block_average(snap, bx0, by0, block);
            let fill_x0 = bx0.max(rx0);
            let fill_x1 = (bx0 + block).min(rx1);
            for y in fill_y0..fill_y1 {
                for x in fill_x0..fill_x1 {
                    if shape_contains(mask, x, y) && claim_pixel(&mut coverage, x, y) {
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

/// True two-pass separable sliding-window box blur in O(1) per pixel.
fn apply_separable_blur(
    frame: &mut FrameBuf,
    snap: &RoiSnapshot,
    rect: PixelRect,
    mask: Option<&RoiMask>,
    r: u32,
    mut coverage: Option<&mut Coverage>,
) {
    let rx0 = rect.x.max(0) as u32;
    let ry0 = rect.y.max(0) as u32;
    let rx1 = rect.right() as u32;
    let ry1 = rect.bottom() as u32;
    let rw = (rx1 - rx0) as usize;
    let sx0 = snap.x0;
    let sx1 = snap.x0 + snap.w;
    let sy0 = snap.y0;
    let sy1 = snap.y0 + snap.h;
    let row_count = (sy1 - sy0) as usize;

    // Pass 1: horizontal sliding running sum over sy0..sy1 -> horiz[row_count * rw * 3].
    let mut horiz = vec![0f32; row_count * rw * 3];
    for fy in sy0..sy1 {
        let local_y = (fy - sy0) as usize;
        let w_left = rx0.saturating_sub(r).max(sx0);
        let w_right = rx0.saturating_add(r).min(sx1 - 1);
        let mut hsum = [0u32; 3];
        let mut cnt = (w_right - w_left + 1) as f32;
        for xx in w_left..=w_right {
            let px = snap.read(xx, fy);
            hsum[0] += px[0] as u32;
            hsum[1] += px[1] as u32;
            hsum[2] += px[2] as u32;
        }
        let row_base = local_y * rw * 3;
        horiz[row_base] = hsum[0] as f32 / cnt;
        horiz[row_base + 1] = hsum[1] as f32 / cnt;
        horiz[row_base + 2] = hsum[2] as f32 / cnt;

        for fx in (rx0 + 1)..rx1 {
            let old_left = fx as i32 - 1 - r as i32;
            if old_left >= sx0 as i32 {
                let px = snap.read(old_left as u32, fy);
                hsum[0] -= px[0] as u32;
                hsum[1] -= px[1] as u32;
                hsum[2] -= px[2] as u32;
                cnt -= 1.0;
            }
            let new_right = fx + r;
            if new_right < sx1 {
                let px = snap.read(new_right, fy);
                hsum[0] += px[0] as u32;
                hsum[1] += px[1] as u32;
                hsum[2] += px[2] as u32;
                cnt += 1.0;
            }
            let out_off = row_base + (fx - rx0) as usize * 3;
            horiz[out_off] = hsum[0] as f32 / cnt;
            horiz[out_off + 1] = hsum[1] as f32 / cnt;
            horiz[out_off + 2] = hsum[2] as f32 / cnt;
        }
    }

    // Pass 2: row-major vertical sliding running sum over horiz -> frame.
    // Iterating rows outer and columns inner keeps both `horiz` reads and
    // `frame` writes sequential in L1 cache and shares `inv_cnt` across the row.
    let w_top0 = ry0.saturating_sub(r).max(sy0);
    let w_bot0 = ry0.saturating_add(r).min(sy1 - 1);
    let mut vsum = vec![[0f64; 3]; rw];
    for yy in w_top0..=w_bot0 {
        let row_off = (yy - sy0) as usize * rw * 3;
        for (acc, px) in vsum
            .iter_mut()
            .zip(horiz[row_off..row_off + rw * 3].chunks_exact(3))
        {
            acc[0] += px[0] as f64;
            acc[1] += px[1] as f64;
            acc[2] += px[2] as f64;
        }
    }
    let mut cnt = (w_bot0 - w_top0 + 1) as f64;
    let inv_cnt0 = 1.0 / cnt;
    for (dx, acc) in vsum.iter().enumerate() {
        let fx = rx0 + dx as u32;
        if shape_contains(mask, fx, ry0) && claim_pixel(&mut coverage, fx, ry0) {
            frame.write(
                fx,
                ry0,
                [
                    (acc[0] * inv_cnt0).round().clamp(0.0, 255.0) as u8,
                    (acc[1] * inv_cnt0).round().clamp(0.0, 255.0) as u8,
                    (acc[2] * inv_cnt0).round().clamp(0.0, 255.0) as u8,
                ],
            );
        }
    }
    for fy in (ry0 + 1)..ry1 {
        let old_top = fy as i32 - 1 - r as i32;
        if old_top >= sy0 as i32 {
            let row_off = (old_top as u32 - sy0) as usize * rw * 3;
            for (acc, px) in vsum
                .iter_mut()
                .zip(horiz[row_off..row_off + rw * 3].chunks_exact(3))
            {
                acc[0] -= px[0] as f64;
                acc[1] -= px[1] as f64;
                acc[2] -= px[2] as f64;
            }
            cnt -= 1.0;
        }
        let new_bot = fy + r;
        if new_bot < sy1 {
            let row_off = (new_bot - sy0) as usize * rw * 3;
            for (acc, px) in vsum
                .iter_mut()
                .zip(horiz[row_off..row_off + rw * 3].chunks_exact(3))
            {
                acc[0] += px[0] as f64;
                acc[1] += px[1] as f64;
                acc[2] += px[2] as f64;
            }
            cnt += 1.0;
        }
        let inv_cnt = 1.0 / cnt;
        for (dx, acc) in vsum.iter().enumerate() {
            let fx = rx0 + dx as u32;
            if shape_contains(mask, fx, fy) && claim_pixel(&mut coverage, fx, fy) {
                frame.write(
                    fx,
                    fy,
                    [
                        (acc[0] * inv_cnt).round().clamp(0.0, 255.0) as u8,
                        (acc[1] * inv_cnt).round().clamp(0.0, 255.0) as u8,
                        (acc[2] * inv_cnt).round().clamp(0.0, 255.0) as u8,
                    ],
                );
            }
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
            },
            ResolvedShape {
                rect_px: PixelRect::new(25, 10, 20, 20).unwrap(), // overlaps previous by 5
                mask: None,
                effect: RedactEffect::Blackout,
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
            effect: RedactEffect::Blur { radius_px: 4 },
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
}
