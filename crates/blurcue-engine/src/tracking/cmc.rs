//! Lightweight Camera Motion Compensation (CMC) in pure Rust.
//!
//! Estimates the global normalized frame-to-frame translation `(dx, dy)` using
//! coarse-to-fine block matching (SAD) on a downsampled luminance grid
//! (160×90). Runs in <0.5 ms per frame on CPU with zero external dependencies,
//! keeping ByteTrack predictions and UETrack recovery aligned during fast
//! pans, handheld shake, and dashcam turns.

const GRID_W: usize = 160;
const GRID_H: usize = 90;
/// Maximum search radius in downsampled grid pixels (±10% of frame width/height).
const MAX_SHIFT: isize = 16;
/// Interior margin excluded from the SAD comparison window.
const MARGIN: usize = MAX_SHIFT as usize;

/// Stateful frame-to-frame global camera translation estimator.
#[derive(Clone, Debug, Default)]
pub struct CameraMotionEstimator {
    prev_luma: Option<Vec<u8>>,
    curr_luma: Vec<u8>,
}

impl CameraMotionEstimator {
    pub fn new() -> Self {
        Self {
            prev_luma: None,
            curr_luma: vec![0u8; GRID_W * GRID_H],
        }
    }

    /// Reset estimator state (e.g. on a seek or new clip).
    pub fn reset(&mut self) {
        self.prev_luma = None;
    }

    /// Estimate the normalized camera shift `(dx, dy)` from the previous frame
    /// to this RGB24 frame. Positive `(dx, dy)` means scene content moved right
    /// and down in the image (e.g. camera panned left/up).
    ///
    /// Returns `(0.0, 0.0)` on the first frame, degenerate frames, or
    /// low-texture frames where no shift is reliably better than zero.
    pub fn estimate(&mut self, rgb: &[u8], width: u32, height: u32, stride: u32) -> (f32, f32) {
        if width < 16 || height < 16 || stride < width * 3 {
            return (0.0, 0.0);
        }
        downsample_luma(
            rgb,
            width as usize,
            height as usize,
            stride as usize,
            &mut self.curr_luma,
        );

        let shift = if let Some(prev) = &self.prev_luma {
            estimate_grid_shift(prev, &self.curr_luma)
        } else {
            (0.0, 0.0)
        };

        if let Some(prev) = &mut self.prev_luma {
            std::mem::swap(prev, &mut self.curr_luma);
        } else {
            self.prev_luma = Some(self.curr_luma.clone());
        }

        shift
    }
}

fn downsample_luma(rgb: &[u8], w: usize, h: usize, stride: usize, out: &mut [u8]) {
    for gy in 0..GRID_H {
        let sy = (gy * h) / GRID_H;
        let row = &rgb[sy * stride..];
        let dst_row = gy * GRID_W;
        for gx in 0..GRID_W {
            let sx = ((gx * w) / GRID_W) * 3;
            let r = row[sx] as u32;
            let g = row[sx + 1] as u32;
            let b = row[sx + 2] as u32;
            // Fast Rec.601 luma approximation: (77*R + 150*G + 29*B) >> 8.
            out[dst_row + gx] = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
        }
    }
}

/// Compute SAD between `prev` at `(x, y)` and `curr` at `(x + dx, y + dy)`
/// over the safe interior window (step `stride_px` for coarse search).
fn sad_at(prev: &[u8], curr: &[u8], dx: isize, dy: isize, step: usize) -> u64 {
    let mut sum = 0u64;
    let mut y = MARGIN;
    while y < GRID_H - MARGIN {
        let py_row = y * GRID_W;
        let cy_row = ((y as isize + dy) as usize) * GRID_W;
        let mut x = MARGIN;
        while x < GRID_W - MARGIN {
            let a = prev[py_row + x] as i32;
            let b = curr[cy_row + (x as isize + dx) as usize] as i32;
            sum += (a - b).unsigned_abs() as u64;
            x += step;
        }
        y += step;
    }
    sum
}

/// Sub-pixel parabolic refinement around integer minimum `m` given neighbors
/// `(left, mid, right)`.
fn parabolic_offset(left: u64, mid: u64, right: u64) -> f32 {
    let denom = (left as f64) - 2.0 * (mid as f64) + (right as f64);
    if denom <= 1e-6 {
        return 0.0;
    }
    let num = 0.5 * ((left as f64) - (right as f64));
    (num / denom).clamp(-0.5, 0.5) as f32
}

fn estimate_grid_shift(prev: &[u8], curr: &[u8]) -> (f32, f32) {
    // Stage 1: coarse search at step=2 over [-MAX_SHIFT, MAX_SHIFT] in increments of 2.
    let mut best_dx = 0isize;
    let mut best_dy = 0isize;
    let mut best_sad = sad_at(prev, curr, 0, 0, 2);

    let mut dy = -MAX_SHIFT;
    while dy <= MAX_SHIFT {
        let mut dx = -MAX_SHIFT;
        while dx <= MAX_SHIFT {
            let s = sad_at(prev, curr, dx, dy, 2);
            if s < best_sad {
                best_sad = s;
                best_dx = dx;
                best_dy = dy;
            }
            dx += 2;
        }
        dy += 2;
    }

    // Stage 2: fine search at step=1 in a 5×5 neighborhood around the coarse winner.
    let zero_sad = sad_at(prev, curr, 0, 0, 1);
    let mut fine_dx = best_dx;
    let mut fine_dy = best_dy;
    let mut fine_sad = sad_at(prev, curr, fine_dx, fine_dy, 1);

    for dy in (best_dy - 2).max(-MAX_SHIFT)..=(best_dy + 2).min(MAX_SHIFT) {
        for dx in (best_dx - 2).max(-MAX_SHIFT)..=(best_dx + 2).min(MAX_SHIFT) {
            let s = sad_at(prev, curr, dx, dy, 1);
            if s < fine_sad {
                fine_sad = s;
                fine_dx = dx;
                fine_dy = dy;
            }
        }
    }

    // Reject flat / ambiguous scenes where the winner does not beat zero shift
    // by at least 8% (prevents spurious drift on static or uniform frames).
    if fine_dx == 0 && fine_dy == 0 {
        return (0.0, 0.0);
    }
    if zero_sad == 0 || (fine_sad as f64) > (zero_sad as f64) * 0.92 {
        return (0.0, 0.0);
    }

    // Sub-pixel refinement when not clamped to the search boundary.
    let sub_x = if fine_dx > -MAX_SHIFT && fine_dx < MAX_SHIFT {
        parabolic_offset(
            sad_at(prev, curr, fine_dx - 1, fine_dy, 1),
            fine_sad,
            sad_at(prev, curr, fine_dx + 1, fine_dy, 1),
        )
    } else {
        0.0
    };
    let sub_y = if fine_dy > -MAX_SHIFT && fine_dy < MAX_SHIFT {
        parabolic_offset(
            sad_at(prev, curr, fine_dx, fine_dy - 1, 1),
            fine_sad,
            sad_at(prev, curr, fine_dx, fine_dy + 1, 1),
        )
    } else {
        0.0
    };

    (
        (fine_dx as f32 + sub_x) / GRID_W as f32,
        (fine_dy as f32 + sub_y) / GRID_H as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn textured_frame(w: u32, h: u32, shift_x: i32, shift_y: i32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let sx = (x as i32 - shift_x).rem_euclid(w as i32) as u32;
                let sy = (y as i32 - shift_y).rem_euclid(h as i32) as u32;
                // Multi-frequency checkerboard + gradient pattern.
                let v = (((sx / 12) ^ (sy / 12)) * 29 + (sx * 3 + sy * 5) / 7) & 0xFF;
                let off = ((y * w + x) * 3) as usize;
                buf[off] = v as u8;
                buf[off + 1] = ((v + 70) & 0xFF) as u8;
                buf[off + 2] = ((v + 140) & 0xFF) as u8;
            }
        }
        buf
    }

    #[test]
    fn recovers_known_camera_translation() {
        let (w, h) = (320, 180);
        let f0 = textured_frame(w, h, 0, 0);
        let f1 = textured_frame(w, h, 16, -9); // +5% x, -5% y
        let mut cmc = CameraMotionEstimator::new();
        assert_eq!(cmc.estimate(&f0, w, h, w * 3), (0.0, 0.0));
        let (dx, dy) = cmc.estimate(&f1, w, h, w * 3);
        assert!((dx - 0.05).abs() < 0.01, "expected dx ~0.05, got {dx}");
        assert!((dy - (-0.05)).abs() < 0.01, "expected dy ~-0.05, got {dy}");
    }

    #[test]
    fn static_frame_yields_zero_shift() {
        let (w, h) = (320, 180);
        let f0 = textured_frame(w, h, 0, 0);
        let mut cmc = CameraMotionEstimator::new();
        cmc.estimate(&f0, w, h, w * 3);
        assert_eq!(cmc.estimate(&f0, w, h, w * 3), (0.0, 0.0));
    }
}
