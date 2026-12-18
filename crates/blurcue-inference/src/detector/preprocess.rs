//! View preprocessing: crop a scheduled view from a pixel view, stretch it to
//! the 384x384 model input, normalize, and record the exact inverse transform.
//!
//! Measured semantics (see `models/detection/manifest.toml`): the pinned
//! RF-DETR Nano export consumes an RGB image STRETCHED to 384x384 (aspect
//! ignored) and normalized with ImageNet mean/std. Inference resize uses
//! half-pixel bilinear sampling without antialias, matching torchvision's
//! `resize(..., antialias=False)` used by RF-DETR's own predict/export path.

use std::collections::HashMap;
use std::sync::Arc;

use blurcue_domain::NormalizedRect;

use super::ViewRect;
use crate::{InferenceError, InferenceResult, PixelView};

/// Model input edge length in pixels.
pub const MODEL_SIZE: u32 = 384;

/// ImageNet channel mean (RGB order).
pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet channel std (RGB order).
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Exact compile-time LUT for `u8 as f32 / 255.0` (avoids per-pixel int->float
/// casts and divisions while staying bit-identical to torchvision `ToTensor`
/// and the golden SHA-256 parity test).
const U8_UNIT_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = i as f32 / 255.0;
        i += 1;
    }
    lut
};

/// Cached bilinear sampling tables for one `(crop_w, crop_h, model_size)` triple.
#[derive(Clone, Debug)]
struct BilinearTable {
    x0: Vec<usize>,
    x1: Vec<usize>,
    wx: Vec<f32>,
    y0: Vec<usize>,
    y1: Vec<usize>,
    wy: Vec<f32>,
}

impl BilinearTable {
    fn build(cw: u32, ch: u32, model_size: u32) -> Self {
        let n = model_size as usize;
        let sx = sample_coords(cw as usize, n);
        let sy = sample_coords(ch as usize, n);
        let mut x0 = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut wx = Vec::with_capacity(n);
        for &s in &sx {
            let f = s.floor();
            let i0 = (f as i64).clamp(0, cw as i64 - 1) as usize;
            x0.push(i0);
            x1.push((i0 + 1).min(cw as usize - 1));
            wx.push((s - f) as f32);
        }
        let mut y0 = Vec::with_capacity(n);
        let mut y1 = Vec::with_capacity(n);
        let mut wy = Vec::with_capacity(n);
        for &s in &sy {
            let f = s.floor();
            let i0 = (f as i64).clamp(0, ch as i64 - 1) as usize;
            y0.push(i0);
            y1.push((i0 + 1).min(ch as usize - 1));
            wy.push((s - f) as f32);
        }
        Self {
            x0,
            x1,
            wx,
            y0,
            y1,
            wy,
        }
    }
}

/// Reusable per-session cache of bilinear sampling tables keyed by
/// `(crop_w, crop_h, model_size)`. Eliminates all per-frame heap allocations
/// during view preprocessing.
#[derive(Default, Debug)]
pub struct PreprocessCache {
    tables: HashMap<(u32, u32, u32), Arc<BilinearTable>>,
}

impl PreprocessCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn get_or_build(&mut self, cw: u32, ch: u32, model_size: u32) -> Arc<BilinearTable> {
        self.tables
            .entry((cw, ch, model_size))
            .or_insert_with(|| Arc::new(BilinearTable::build(cw, ch, model_size)))
            .clone()
    }
}

/// Per-view inversion record: maps model-input coordinates back to
/// frame-normalized coordinates exactly as the pixels were sampled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewTransform {
    /// The crop actually sampled from the frame, in display pixel space.
    pub crop: (u32, u32, u32, u32),
    /// Display dimensions of the owning frame.
    pub frame_w: u32,
    pub frame_h: u32,
}

impl ViewTransform {
    /// Map a box in normalized model-input space (xyxy) to frame-normalized
    /// coordinates. The crop is stretched onto the model input, so the mapping
    /// is linear per axis: model coordinate -> crop pixel -> frame normalized.
    pub fn model_rect_to_frame(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> NormalizedRect {
        let (cx, cy, cw, ch) = self.crop;
        let fx = |mx: f32| (cx as f32 + mx * cw as f32) / self.frame_w as f32;
        let fy = |my: f32| (cy as f32 + my * ch as f32) / self.frame_h as f32;
        let ax = fx(x1);
        let ay = fy(y1);
        let bx = fx(x2);
        let by = fy(y2);
        NormalizedRect::new(ax, ay, bx - ax, by - ay)
            .expect("linear inverse mapping yields finite, non-negative rect")
    }
}

/// Compute the pixel crop for a normalized view rect: round the edges to
/// pixels and clamp to the frame. Empty crops are rejected.
pub fn view_rect_to_crop(
    view: &PixelView,
    view_rect: ViewRect,
) -> InferenceResult<(u32, u32, u32, u32)> {
    let (x, y, w, h) = view_rect.to_pixel_rect(view.width, view.height);
    if w == 0 || h == 0 {
        return Err(InferenceError::Detector(format!(
            "scheduled view is empty after clipping: view=({},{},{},{}) frame={}x{}",
            view_rect.x, view_rect.y, view_rect.w, view_rect.h, view.width, view.height
        )));
    }
    Ok((x, y, w, h))
}

/// Preprocess one view to the default `MODEL_SIZE x MODEL_SIZE` (384×384).
pub fn preprocess_view(
    view: &PixelView,
    view_rect: ViewRect,
) -> InferenceResult<(Vec<f32>, ViewTransform)> {
    preprocess_view_sized(view, view_rect, MODEL_SIZE)
}

/// Preprocess one view: crop `view_rect` from `view`, stretch it to
/// `model_size x model_size` with half-pixel bilinear sampling (no antialias),
/// normalize to ImageNet statistics, and return the NCHW tensor plus the
/// inversion record.
///
/// The output is laid out as `[1, 3, model_size, model_size]` float32, RGB.
pub fn preprocess_view_sized(
    view: &PixelView,
    view_rect: ViewRect,
    model_size: u32,
) -> InferenceResult<(Vec<f32>, ViewTransform)> {
    let mut out = Vec::new();
    let tf = preprocess_view_sized_into(view, view_rect, model_size, &mut out)?;
    Ok((out, tf))
}

/// Preprocess one view directly into a caller-owned scratch `Vec<f32>`,
/// reusing its capacity across views and frames.
pub fn preprocess_view_sized_into(
    view: &PixelView,
    view_rect: ViewRect,
    model_size: u32,
    out: &mut Vec<f32>,
) -> InferenceResult<ViewTransform> {
    let mut cache = PreprocessCache::new();
    preprocess_view_cached_into(view, view_rect, model_size, &mut cache, out)
}

/// Preprocess one view using a reusable [`PreprocessCache`] (zero heap
/// allocations on cache hit).
pub fn preprocess_view_cached_into(
    view: &PixelView,
    view_rect: ViewRect,
    model_size: u32,
    cache: &mut PreprocessCache,
    out: &mut Vec<f32>,
) -> InferenceResult<ViewTransform> {
    let (cx, cy, cw, ch) = view_rect_to_crop(view, view_rect)?;
    if view.stride < view.width * 3 {
        return Err(InferenceError::Detector(format!(
            "pixel view stride {} is narrower than width {} * 3",
            view.stride, view.width
        )));
    }
    if model_size == 0 {
        return Err(InferenceError::Detector("model_size must be > 0".into()));
    }

    let n = model_size as usize;
    let plane = n * n;
    out.resize(3 * plane, 0.0f32);
    let table = cache.get_or_build(cw, ch, model_size);
    fill_chw_slice(view, cx, cy, n, &table, out.as_mut_slice());

    Ok(ViewTransform {
        crop: (cx, cy, cw, ch),
        frame_w: view.width,
        frame_h: view.height,
    })
}

/// Preprocess a batch of scheduled views into a contiguous `[B, 3, S, S]`
/// buffer. When `views.len() > 1`, tiles are preprocessed in parallel across
/// OS threads using `std::thread::scope`.
pub fn preprocess_views_batch_into(
    view: &PixelView,
    views: &[ViewRect],
    model_size: u32,
    cache: &mut PreprocessCache,
    out: &mut Vec<f32>,
) -> InferenceResult<Vec<ViewTransform>> {
    if view.stride < view.width * 3 {
        return Err(InferenceError::Detector(format!(
            "pixel view stride {} is narrower than width {} * 3",
            view.stride, view.width
        )));
    }
    if model_size == 0 {
        return Err(InferenceError::Detector("model_size must be > 0".into()));
    }
    let n = model_size as usize;
    let per_view = 3 * n * n;
    out.resize(views.len() * per_view, 0.0f32);

    let mut plan: Vec<(u32, u32, ViewTransform, Arc<BilinearTable>)> =
        Vec::with_capacity(views.len());
    for &vr in views {
        let (cx, cy, cw, ch) = view_rect_to_crop(view, vr)?;
        let table = cache.get_or_build(cw, ch, model_size);
        let tf = ViewTransform {
            crop: (cx, cy, cw, ch),
            frame_w: view.width,
            frame_h: view.height,
        };
        plan.push((cx, cy, tf, table));
    }

    if plan.len() <= 1 {
        if let Some((cx, cy, _, table)) = plan.first() {
            fill_chw_slice(view, *cx, *cy, n, table, out.as_mut_slice());
        }
    } else {
        std::thread::scope(|scope| {
            for (slot, (cx, cy, _, table)) in out.chunks_mut(per_view).zip(&plan) {
                let cx = *cx;
                let cy = *cy;
                let table = table.as_ref();
                scope.spawn(move || {
                    fill_chw_slice(view, cx, cy, n, table, slot);
                });
            }
        });
    }

    Ok(plan.into_iter().map(|(_, _, tf, _)| tf).collect())
}

/// Preprocess views from multiple frames into a contiguous `[B, 3, S, S]` NCHW
/// buffer in parallel across CPU cores.
pub fn preprocess_frame_views_batch_into(
    items: &[(&PixelView<'_>, ViewRect)],
    model_size: u32,
    cache: &mut PreprocessCache,
    out: &mut Vec<f32>,
) -> InferenceResult<Vec<ViewTransform>> {
    if model_size == 0 {
        return Err(InferenceError::Detector("model_size must be > 0".into()));
    }
    let n = model_size as usize;
    let per_view = 3 * n * n;
    out.resize(items.len() * per_view, 0.0f32);

    let mut plan: Vec<(&PixelView<'_>, u32, u32, ViewTransform, Arc<BilinearTable>)> =
        Vec::with_capacity(items.len());
    for &(view, vr) in items {
        if view.stride < view.width * 3 {
            return Err(InferenceError::Detector(format!(
                "pixel view stride {} is narrower than width {} * 3",
                view.stride, view.width
            )));
        }
        let (cx, cy, cw, ch) = view_rect_to_crop(view, vr)?;
        let table = cache.get_or_build(cw, ch, model_size);
        let tf = ViewTransform {
            crop: (cx, cy, cw, ch),
            frame_w: view.width,
            frame_h: view.height,
        };
        plan.push((view, cx, cy, tf, table));
    }

    if plan.len() <= 1 {
        if let Some((view, cx, cy, _, table)) = plan.first() {
            fill_chw_slice(view, *cx, *cy, n, table, out.as_mut_slice());
        }
    } else {
        std::thread::scope(|scope| {
            for (slot, (view, cx, cy, _, table)) in out.chunks_mut(per_view).zip(&plan) {
                let view = *view;
                let cx = *cx;
                let cy = *cy;
                let table = table.as_ref();
                scope.spawn(move || {
                    fill_chw_slice(view, cx, cy, n, table, slot);
                });
            }
        });
    }

    Ok(plan.into_iter().map(|(_, _, _, tf, _)| tf).collect())
}

fn fill_chw_slice(
    view: &PixelView,
    cx: u32,
    cy: u32,
    n: usize,
    table: &BilinearTable,
    out: &mut [f32],
) {
    let plane = n * n;
    let (plane0, rest) = out.split_at_mut(plane);
    let (plane1, plane2) = rest.split_at_mut(plane);
    let stride = view.stride as usize;
    let cx = cx as usize;
    let cy = cy as usize;

    for oy in 0..n {
        let y0 = table.y0[oy];
        let y1 = table.y1[oy];
        let wy = table.wy[oy];
        let inv_wy = 1.0 - wy;
        let row0 = &view.data[(cy + y0) * stride..];
        let row1 = &view.data[(cy + y1) * stride..];
        let out_row = oy * n;
        for ox in 0..n {
            let col0 = (cx + table.x0[ox]) * 3;
            let col1 = (cx + table.x1[ox]) * 3;
            let ax = table.wx[ox];
            let inv_ax = 1.0 - ax;

            let r = (U8_UNIT_LUT[row0[col0] as usize] * inv_ax
                + U8_UNIT_LUT[row0[col1] as usize] * ax)
                * inv_wy
                + (U8_UNIT_LUT[row1[col0] as usize] * inv_ax
                    + U8_UNIT_LUT[row1[col1] as usize] * ax)
                    * wy;
            let g = (U8_UNIT_LUT[row0[col0 + 1] as usize] * inv_ax
                + U8_UNIT_LUT[row0[col1 + 1] as usize] * ax)
                * inv_wy
                + (U8_UNIT_LUT[row1[col0 + 1] as usize] * inv_ax
                    + U8_UNIT_LUT[row1[col1 + 1] as usize] * ax)
                    * wy;
            let b = (U8_UNIT_LUT[row0[col0 + 2] as usize] * inv_ax
                + U8_UNIT_LUT[row0[col1 + 2] as usize] * ax)
                * inv_wy
                + (U8_UNIT_LUT[row1[col0 + 2] as usize] * inv_ax
                    + U8_UNIT_LUT[row1[col1 + 2] as usize] * ax)
                    * wy;

            let dst = out_row + ox;
            plane0[dst] = (r - MEAN[0]) / STD[0];
            plane1[dst] = (g - MEAN[1]) / STD[1];
            plane2[dst] = (b - MEAN[2]) / STD[2];
        }
    }
}

/// Half-pixel sample positions for `in` -> `out`: `(i + 0.5) * in / out - 0.5`
/// clamped to `[0, in - 1]`.
fn sample_coords(input_len: usize, output_len: usize) -> Vec<f64> {
    let input_len = input_len as f64;
    let output_len = output_len as f64;
    (0..output_len as usize)
        .map(|i| (((i as f64 + 0.5) * input_len / output_len) - 0.5).clamp(0.0, input_len - 1.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_view(w: u32, h: u32, rgb: [u8; 3]) -> PixelView<'static> {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..w * h {
            data.extend_from_slice(&rgb);
        }
        // Leak into a 'static slice for the helper (tests only).
        let data: &'static [u8] = Box::leak(data.into_boxed_slice());
        PixelView::new(data, w, h, w * 3)
    }

    #[test]
    fn full_frame_transform_round_trips() {
        let view = solid_view(320, 240, [128, 64, 32]);
        let (buf, tf) = preprocess_view(&view, ViewRect::full_frame()).unwrap();
        assert_eq!(buf.len(), 3 * 384 * 384);
        // A box covering the whole model input maps back to the whole frame.
        let r = tf.model_rect_to_frame(0.0, 0.0, 1.0, 1.0);
        assert!((r.x - 0.0).abs() < 1e-6 && (r.y - 0.0).abs() < 1e-6);
        assert!((r.w - 1.0).abs() < 1e-6 && (r.h - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tile_transform_round_trip_is_linear() {
        let view = solid_view(1000, 800, [10, 200, 30]);
        let rect = ViewRect {
            x: 0.2,
            y: 0.25,
            w: 0.4,
            h: 0.5,
        };
        let (_buf, tf) = preprocess_view(&view, rect).unwrap();
        // Crop pixels: x 200..600, y 200..600 (0.2*1000 .. 0.6*1000, etc.).
        assert_eq!(tf.crop, (200, 200, 400, 400));
        // Model mid-point maps to the crop center in frame coords.
        let mid = tf.model_rect_to_frame(0.5, 0.5, 0.5, 0.5);
        let want_x = (200.0 + 0.5 * 400.0) / 1000.0;
        let want_y = (200.0 + 0.5 * 400.0) / 800.0;
        assert!((mid.x - want_x).abs() < 1e-6);
        assert!((mid.y - want_y).abs() < 1e-6);
        // Model [0,1] maps to the crop bounds in frame coords.
        let full = tf.model_rect_to_frame(0.0, 0.0, 1.0, 1.0);
        assert!((full.x - 0.2).abs() < 1e-6, "x0 {}", full.x);
        assert!((full.y - 0.25).abs() < 1e-6, "y0 {}", full.y);
        assert!((full.right() - 0.6).abs() < 1e-6, "x1 {}", full.right());
        assert!((full.bottom() - 0.75).abs() < 1e-6, "y1 {}", full.bottom());
    }

    #[test]
    fn solid_color_normalizes_to_imagenet_offset() {
        let view = solid_view(64, 64, [255, 0, 0]);
        let (buf, _tf) = preprocess_view(&view, ViewRect::full_frame()).unwrap();
        let want_r = (1.0 - MEAN[0]) / STD[0];
        let want_g = (0.0 - MEAN[1]) / STD[1];
        let want_b = (0.0 - MEAN[2]) / STD[2];
        let n = 384 * 384;
        // R plane.
        for &idx in &[0usize, 1000, n - 1] {
            assert!((buf[idx] - want_r).abs() < 1e-5, "R[{idx}]={}", buf[idx]);
        }
        // G plane.
        for &idx in &[n, n + 55_000, 2 * n - 1] {
            assert!((buf[idx] - want_g).abs() < 1e-5, "G[{idx}]={}", buf[idx]);
        }
        // B plane.
        for &idx in &[2 * n, 3 * n - 1] {
            assert!((buf[idx] - want_b).abs() < 1e-5, "B[{idx}]={}", buf[idx]);
        }
    }

    #[test]
    fn resize_uses_half_pixel_centers() {
        // 2x1 source stretched to 4x1: half-pixel coords are
        // (i + 0.5)*2/4 - 0.5 = [-0.25 -> 0, 0.25, 0.75, 1.25 -> 1].
        let view = solid_view(2, 1, [255, 255, 255]);
        let (buf, _tf) = preprocess_view(&view, ViewRect::full_frame()).unwrap();
        // All pixels identical (solid source) — verify against a known value.
        let want = (1.0 - MEAN[0]) / STD[0];
        for &v in buf.iter().take(16) {
            assert!((v - want).abs() < 1e-5);
        }
        // Gradient source to verify interpolation positions.
        let mut data = Vec::with_capacity(4 * 3);
        for x in 0..4u8 {
            data.extend_from_slice(&[x * 60, 0, 0]);
        }
        let data: &'static [u8] = Box::leak(data.into_boxed_slice());
        let grad = PixelView::new(data, 4, 1, 12);
        let (buf2, _tf2) = preprocess_view(&grad, ViewRect::full_frame()).unwrap();
        // Half-pixel centers over 4 -> 384: output column k samples source
        // position s = (k + 0.5) * 4 / 384 - 0.5 (clamped). Column 144 lands
        // at s ~= 1.005 (pixel 1 = 60 with a 0.5% blend of pixel 2 = 120).
        let unnormalize = |v: f32| v * STD[0] + MEAN[0];
        let got = unnormalize(buf2[144]) * 255.0;
        let want = 60.0 * (1.0 - 0.005_208_3) + 120.0 * 0.005_208_3;
        assert!((got - want).abs() < 1.0, "col144 got {got}, want {want}");
        // Column 288 lands at s ~= 2.505 -> blend of pixels 2 (120) and 3 (180).
        let got = unnormalize(buf2[288]) * 255.0;
        let want = 120.0 * 0.494_791_7 + 180.0 * 0.505_208_3;
        assert!((got - want).abs() < 1.0, "col288 got {got}, want {want}");
    }

    #[test]
    fn rejects_empty_and_malformed_views() {
        let view = solid_view(32, 32, [0, 0, 0]);
        // View rect fully outside the frame clips to empty.
        let outside = ViewRect {
            x: 1.5,
            y: 0.0,
            w: 0.5,
            h: 0.5,
        };
        assert!(preprocess_view(&view, outside).is_err());
        // Stride narrower than width*3.
        let bad = PixelView::new(&view.data[..64], 32, 1, 32);
        assert!(preprocess_view(&bad, ViewRect::full_frame()).is_err());
    }

    #[test]
    fn sample_coords_matches_reference_formula() {
        // 320 -> 384 (fixture upscale): spot-check against the Python probe.
        let coords = sample_coords(320, 384);
        let expect_0: f64 = (0.5 * 320.0 / 384.0) - 0.5;
        assert!((coords[0] - expect_0.clamp(0.0, 319.0)).abs() < 1e-12);
        let i = 383;
        let expect: f64 = (((i as f64 + 0.5) * 320.0 / 384.0) - 0.5).clamp(0.0, 319.0);
        assert!((coords[i] - expect).abs() < 1e-12);
    }

    #[test]
    fn preprocess_view_sized_supports_576_704_and_1280() {
        let view = solid_view(1280, 720, [120, 120, 120]);
        let (buf576, tf576) =
            preprocess_view_sized(&view, ViewRect::full_frame(), 576).expect("preprocess 576");
        assert_eq!(buf576.len(), 3 * 576 * 576);
        assert_eq!(tf576.crop, (0, 0, 1280, 720));

        let (buf704, tf704) =
            preprocess_view_sized(&view, ViewRect::full_frame(), 704).expect("preprocess 704");
        assert_eq!(buf704.len(), 3 * 704 * 704);
        assert_eq!(tf704.crop, (0, 0, 1280, 720));

        let (buf1280, tf1280) =
            preprocess_view_sized(&view, ViewRect::full_frame(), 1280).expect("preprocess 1280");
        assert_eq!(buf1280.len(), 3 * 1280 * 1280);
        assert_eq!(tf1280.crop, (0, 0, 1280, 720));
    }
}
