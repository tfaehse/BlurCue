//! EfficientViT-SAM-L0 frame preprocessing and prompt geometry.
//!
//! Publisher-contract preprocessing (no graph modifications): aspect
//! preserving resize of the longest side to [`ENCODER_SIZE`], /255,
//! ImageNet-family mean/std, zero pad bottom-right to a square
//! [`ENCODER_SIZE`] input. Box prompts use the 1024-long-side coordinate
//! convention as two corner points with labels 2/3; mask logits come back
//! at [`MASK_SIZE`]² and are restored to frame pixels with the upstream
//! two-stage bilinear math, computed per ROI.

use crate::{InferenceError, InferenceResult, PixelView};

/// Encoder input (and embedding-grid source) size, pixels.
pub const ENCODER_SIZE: u32 = 512;
/// Embedding grid (`ENCODER_SIZE / 8`).
pub const EMBED_GRID: u32 = 64;
/// Decoder mask logits resolution.
pub const MASK_SIZE: u32 = 256;
/// Long-side coordinate convention the decoder prompts use (SAM family).
pub const PROMPT_LONG_SIDE: f64 = 1024.0;

/// Upstream pixel statistics (0..1 scale).
const MEAN: [f32; 3] = [123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0];
const STD: [f32; 3] = [58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0];

/// Aspect-preserving resize + normalize + bottom-right zero pad.
///
/// Returns the encoder-ready NCHW buffer plus the resized (non-padded)
/// extent, which defines the prompt geometry.
pub fn preprocess_frame(view: &PixelView) -> InferenceResult<(Vec<f32>, u32, u32)> {
    if view.width == 0 || view.height == 0 {
        return Err(InferenceError::Segmentation("empty frame view".into()));
    }
    let long = view.width.max(view.height) as f64;
    let scale = ENCODER_SIZE as f64 / long;
    let nh = round_half_up(view.height as f64 * scale) as u32;
    let nw = round_half_up(view.width as f64 * scale) as u32;

    // Resize straight from the view into the (nh, nw) extent, 0..1 floats.
    let plane = (nh as usize) * (nw as usize);
    let mut resized = vec![0.0f32; 3 * plane];
    resize_view_planes(view, nh, nw, &mut resized);

    // Normalize.
    let size = ENCODER_SIZE as usize;
    let out_plane = size * size;
    let mut data = vec![0.0f32; 3 * out_plane];
    for c in 0..3 {
        for row in 0..nh as usize {
            let src = c * plane + row * nw as usize;
            let dst = c * out_plane + row * size;
            for col in 0..nw as usize {
                data[dst + col] = (resized[src + col] - MEAN[c]) / STD[c];
            }
        }
    }
    Ok((data, nh, nw))
}

fn resize_view_planes(view: &PixelView, nh: u32, nw: u32, out: &mut [f32]) {
    let plane = (nh as usize) * (nw as usize);
    let inv255 = 1.0f32 / 255.0;
    for c in 0..3usize {
        for row in 0..nh {
            // 1D source coordinates for this output row.
            let sy = ((row as f64 + 0.5) * view.height as f64 / nh as f64 - 0.5).max(0.0);
            let y0 = (sy.floor() as u32).min(view.height - 1);
            let y1 = (y0 + 1).min(view.height - 1);
            let fy = (sy - y0 as f64) as f32;
            for col in 0..nw {
                let sx = ((col as f64 + 0.5) * view.width as f64 / nw as f64 - 0.5).max(0.0);
                let x0 = (sx.floor() as u32).min(view.width - 1);
                let x1 = (x0 + 1).min(view.width - 1);
                let fx = (sx - x0 as f64) as f32;
                let off00 = (y0 as usize * view.stride as usize) + x0 as usize * 3 + c;
                let off01 = (y0 as usize * view.stride as usize) + x1 as usize * 3 + c;
                let off10 = (y1 as usize * view.stride as usize) + x0 as usize * 3 + c;
                let off11 = (y1 as usize * view.stride as usize) + x1 as usize * 3 + c;
                let top =
                    (view.data[off00] as f32 * (1.0 - fx) + view.data[off01] as f32 * fx) * inv255;
                let bot =
                    (view.data[off10] as f32 * (1.0 - fx) + view.data[off11] as f32 * fx) * inv255;
                out[c * plane + row as usize * nw as usize + col as usize] =
                    top * (1.0 - fy) + bot * fy;
            }
        }
    }
}

fn round_half_up(v: f64) -> f64 {
    (v + 0.5).floor()
}

/// Scale a frame-pixel coordinate pair into the 1024-long-side prompt
/// convention (upstream `apply_coords`: plain scaling against the exact
/// prepadded extent from [`preprocess_frame`]).
pub fn frame_to_prompt(
    x: f64,
    y: f64,
    prepadded_w: u32,
    prepadded_h: u32,
    width: u32,
    height: u32,
) -> (f32, f32) {
    let sx = prepadded_w as f64 / width as f64;
    let sy = prepadded_h as f64 / height as f64;
    ((x * sx) as f32, (y * sy) as f32)
}

/// Corner points (labels 2/3) for a frame-pixel box prompt, in the decoder's
/// input layout: coords `[1, 2, 2]` (x, y pairs), labels `[1, 2]`.
pub fn box_prompt_points(
    box_px: &crate::tracking::PixelBox,
    prepadded_w: u32,
    prepadded_h: u32,
    width: u32,
    height: u32,
) -> ([f32; 4], [f32; 2]) {
    let (x1, y1) = frame_to_prompt(
        box_px.x as f64,
        box_px.y as f64,
        prepadded_w,
        prepadded_h,
        width,
        height,
    );
    let (x2, y2) = frame_to_prompt(
        (box_px.x + box_px.w) as f64,
        (box_px.y + box_px.h) as f64,
        prepadded_w,
        prepadded_h,
        width,
        height,
    );
    ([x1, y1, x2, y2], [2.0, 3.0])
}

/// Sample the 256² mask logits at a frame pixel, mirroring upstream
/// `mask_postprocessing` exactly but computed pointwise: bilinear
/// 256 → 1024 grid (`align_corners=False` half-pixel mapping), identity
/// crop to the prepadded extent, bilinear prepadded → frame.
pub fn sample_mask_logits(
    logits: &[f32],
    frame_x: u32,
    frame_y: u32,
    prepadded_w: u32,
    prepadded_h: u32,
    width: u32,
    height: u32,
) -> f32 {
    // Frame pixel → prepadded (1024-grid) coordinate.
    let gx = (frame_x as f64 + 0.5) * (prepadded_w as f64 / width as f64) - 0.5;
    let gy = (frame_y as f64 + 0.5) * (prepadded_h as f64 / height as f64) - 0.5;
    // 1024-grid coordinate → 256-logits coordinate (interpolate output i
    // reads input at (i + 0.5) * in/out - 0.5 with in/out = 256/1024).
    let lx = (gx + 0.5) * (MASK_SIZE as f64 / PROMPT_LONG_SIDE) - 0.5;
    let ly = (gy + 0.5) * (MASK_SIZE as f64 / PROMPT_LONG_SIDE) - 0.5;
    bilinear_sample(logits, MASK_SIZE, MASK_SIZE, lx, ly)
}

fn bilinear_sample(data: &[f32], w: u32, h: u32, x: f64, y: f64) -> f32 {
    let xm = x.max(0.0).min((w - 1) as f64);
    let ym = y.max(0.0).min((h - 1) as f64);
    let x0 = xm.floor() as u32;
    let y0 = ym.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (xm - x0 as f64) as f32;
    let fy = (ym - y0 as f64) as f32;
    let top = data[(y0 * w + x0) as usize] * (1.0 - fx) + data[(y0 * w + x1) as usize] * fx;
    let bot = data[(y1 * w + x0) as usize] * (1.0 - fx) + data[(y1 * w + x1) as usize] * fx;
    top * (1.0 - fy) + bot * fy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::PixelBox;

    fn view(data: &[u8], w: u32, h: u32) -> PixelView<'_> {
        PixelView::new(data, w, h, w * 3)
    }

    #[test]
    fn padded_region_is_mean_normalized_zero() {
        // Wide frame: 512x256 → resized extent (512, 256), bottom half pad.
        let data = vec![255u8; 512 * 256 * 3];
        let v = view(&data, 512, 256);
        let (tensor, nh, nw) = preprocess_frame(&v).unwrap();
        assert_eq!((nh, nw), (256, 512));
        let size = ENCODER_SIZE as usize;
        // Row 300 (padding) is LITERAL zero in normalized space: upstream
        // pads the normalized tensor with value=0 (not (0-mean)/std).
        let got = tensor[300 * size];
        assert_eq!(got, 0.0, "padding must stay literal zero, got {got}");
    }

    #[test]
    fn box_prompt_corners_convention() {
        let b = PixelBox::new(0.0, 0.0, 640.0, 480.0);
        // 640x480: prepadded extent for the 1024 convention is (1024, 768).
        let (pts, labels) = box_prompt_points(&b, 1024, 768, 640, 480);
        assert_eq!(labels, [2.0, 3.0]);
        assert!((pts[0]).abs() < 1e-4 && (pts[1]).abs() < 1e-4);
        assert!((pts[2] - 1024.0).abs() < 1e-3);
        assert!((pts[3] - 768.0).abs() < 1e-3);
    }

    #[test]
    fn mask_sampling_matches_grid_alignment() {
        // Constant logits must sample to that constant everywhere.
        let logits = vec![0.7f32; (MASK_SIZE * MASK_SIZE) as usize];
        for (x, y) in [(0u32, 0u32), (640, 480), (100, 4), (639, 479)] {
            let s = sample_mask_logits(&logits, x, y, 1024, 768, 640, 480);
            assert!((s - 0.7).abs() < 1e-5);
        }
    }
}
