//! UETrack-S frame crops: upstream-exact crop extraction, normalization and
//! inverse geometry.
//!
//! The graph consumes RGB crops already resized and ImageNet-normalized
//! (float32 NCHW); the search-crop box mapping back to frame coordinates and
//! frame clipping happen here. All arithmetic mirrors the reference tracker
//! (f64 intermediates, Python `round` = round-half-to-even, `ceil` crop
//! sizes, half-pixel-center bilinear resize) so the exported graph's parity
//! fixtures apply byte-for-byte at every stage.

use crate::{InferenceError, InferenceResult, PixelView};

/// Pinned UETrack-S inference geometry (`experiments/uetrack/uetrack_small.yaml`).
pub const TEMPLATE_SIZE: u32 = 112;
pub const TEMPLATE_FACTOR: f64 = 2.0;
pub const SEARCH_SIZE: u32 = 224;
pub const SEARCH_FACTOR: f64 = 4.0;
/// Encoder patch stride (patch 16).
pub const STRIDE: u32 = 16;
/// Center-head feature grid (`SEARCH_SIZE / STRIDE`).
pub const SCORE_MAP_SIZE: u32 = 14;

/// ImageNet normalization applied to 0..1 RGB values (upstream Preprocessor).
pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// A box in frame pixel coordinates: `x`, `y`, `w`, `h` (float; the tracker
/// carries sub-pixel boxes through the video).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl PixelBox {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn center(&self) -> (f32, f32) {
        (self.x + 0.5 * self.w, self.y + 0.5 * self.h)
    }

    pub fn area(&self) -> f32 {
        self.w * self.h
    }

    /// Axis-aligned IoU against another frame-pixel box.
    pub fn iou(&self, other: &PixelBox) -> f32 {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.w).min(other.x + other.w);
        let y1 = (self.y + self.h).min(other.y + other.h);
        let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }

    /// Clamp to the frame (no margin: a redaction box must never extend past
    /// the media). Upstream clips with a 10 px margin; that margin is a
    /// documented deviation — redaction boxes stay inside the frame.
    pub fn clipped_to(mut self, width: u32, height: u32) -> PixelBox {
        self.x = self.x.clamp(0.0, width as f32);
        self.y = self.y.clamp(0.0, height as f32);
        self.w = self.w.clamp(0.0, width as f32 - self.x).max(0.0);
        self.h = self.h.clamp(0.0, height as f32 - self.y).max(0.0);
        self
    }
}

/// Python `round()`: round-half-to-even on `.5` boundaries. The crop origin
/// arithmetic lands exactly on `.5` regularly (even-sized boxes), so this is
/// parity-relevant, not pedantry.
pub(crate) fn round_py(v: f64) -> f64 {
    let floor = v.floor();
    let diff = v - floor;
    if (diff > 0.5) || (diff == 0.5 && (floor as i64) % 2 != 0) {
        floor + 1.0
    } else {
        floor
    }
}

/// An extracted, resized, normalized crop ready for the graph, plus the
/// scale factor between the graph's crop grid and frame pixels
/// (`resize_factor = out_sz / crop_sz`) and the ACTUAL crop placement in
/// frame pixels. Inverse mapping must use the actual placement — the origin
/// is rounded (half-to-even) and padded at frame edges, so recomputing it
/// from the prompt box would compound rounding drift across steps.
pub struct Crop {
    /// Normalized float32 data in NCHW layout, length `3 * out * out`.
    pub data: Vec<f32>,
    pub resize_factor: f64,
    /// The crop's origin in frame pixels (the rounded, padded `x1`/`y1`).
    pub origin: (f64, f64),
    /// The crop's side length in frame pixels (`ceil`, before resize).
    pub crop_sz: f64,
}

/// Upstream `sample_target`: a square crop around `box` of area
/// `factor² × box area`, constant (black) padding outside the frame,
/// bilinear resize to `out × out`, /255 + ImageNet normalization.
///
/// Resize runs on 0..1 floats (not upstream's uint8 pipeline); this matches
/// the export parity harness exactly and avoids uint8 quantization.
pub fn sample_target(
    view: &PixelView,
    box_px: &PixelBox,
    factor: f64,
    out: u32,
) -> InferenceResult<Crop> {
    let (w, h) = (box_px.w as f64, box_px.h as f64);
    if w <= 0.0 || h <= 0.0 {
        return Err(InferenceError::Tracking(format!(
            "invalid crop box {box_px:?}: non-positive size"
        )));
    }
    let crop_sz = ((w * h).sqrt() * factor).ceil();
    if crop_sz < 1.0 {
        return Err(InferenceError::Tracking(
            "crop box too small: crop size below one pixel".into(),
        ));
    }

    let x1 = round_py(box_px.x as f64 + 0.5 * w - 0.5 * crop_sz);
    let y1 = round_py(box_px.y as f64 + 0.5 * h - 0.5 * crop_sz);
    let x2 = x1 + crop_sz;
    let y2 = y1 + crop_sz;

    let frame_w = view.width as i64;
    let frame_h = view.height as i64;
    let x1_pad = (-x1).max(0.0);
    let x2_pad = (x2 - frame_w as f64 + 1.0).max(0.0);
    let y1_pad = (-y1).max(0.0);
    let y2_pad = (y2 - frame_h as f64 + 1.0).max(0.0);

    // The source rectangle inside the frame (integer pixel bounds of the
    // padded crop), row-major gather into a crop_sz × crop_sz float buffer.
    let src_x0 = (x1 + x1_pad) as i64;
    let src_y0 = (y1 + y1_pad) as i64;
    let src_x1 = (x2 - x2_pad) as i64;
    let src_y1 = (y2 - y2_pad) as i64;
    if src_x1 <= src_x0 || src_y1 <= src_y0 {
        return Err(InferenceError::Tracking(format!(
            "crop box {box_px:?} is entirely outside the frame {}x{}",
            view.width, view.height
        )));
    }

    let crop = crop_sz as usize;
    let mut buf = vec![0.0f32; 3 * crop * crop];
    let inv255 = 1.0 / 255.0;
    for row in src_y0..src_y1 {
        // Clamp against float rounding at the crop boundary (y2 = y1 +
        // crop_sz can land a hair past the integer bound).
        let dy = ((row as f64 - y1) as usize).min(crop - 1);
        let row_off = (row as usize) * view.stride as usize;
        let col_lo = src_x0 as usize;
        let dst_col = (((src_x0 as f64) - x1) as usize).min(crop);
        let d_end = (((src_x1 as f64) - x1) as usize).min(crop);
        let dst_base = dy * crop + dst_col;
        // Row-wise copy of RGB triples into packed CHW planes.
        for (dx, sx) in (col_lo..col_lo + (d_end - dst_col)).enumerate() {
            let off = row_off + sx * 3;
            let d = dst_base + dx;
            buf[d] = view.data[off] as f32 * inv255;
            buf[d + crop * crop] = view.data[off + 1] as f32 * inv255;
            buf[d + 2 * crop * crop] = view.data[off + 2] as f32 * inv255;
        }
    }

    let resize_factor = out as f64 / crop_sz;
    let data = if crop == out as usize {
        normalize_chw(&buf, out as usize)
    } else {
        let resized = resize_bilinear(&buf, crop, crop, out as usize, out as usize);
        normalize_chw(&resized, out as usize)
    };
    Ok(Crop {
        data,
        resize_factor,
        origin: (x1, y1),
        crop_sz,
    })
}

/// Map a normalized crop buffer (packed CHW, values 0..1) to normalized
/// network input (ImageNet mean/std).
fn normalize_chw(data: &[f32], size: usize) -> Vec<f32> {
    let plane = size * size;
    let mut out = vec![0.0f32; data.len()];
    for c in 0..3 {
        let mean = MEAN[c];
        let std = STD[c];
        for i in 0..plane {
            out[c * plane + i] = (data[c * plane + i] - mean) / std;
        }
    }
    out
}

/// Half-pixel-center bilinear resize (OpenCV `INTER_LINEAR` coordinate
/// convention) on a packed CHW float image. Border = clamp (replicate);
/// crops already carry black padding for out-of-frame regions, so clamp
/// only affects the resize kernel edge.
pub(crate) fn resize_bilinear(
    data: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let channels = data.len() / (src_w * src_h);
    let mut out = vec![0.0f32; channels * dst_w * dst_h];
    let sx_scale = src_w as f64 / dst_w as f64;
    let sy_scale = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let sy = ((dy as f64 + 0.5) * sy_scale - 0.5).max(0.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = (sy - y0 as f64) as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f64 + 0.5) * sx_scale - 0.5).max(0.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = (sx - x0 as f64) as f32;
            for c in 0..channels {
                let plane = c * src_w * src_h;
                let top =
                    data[plane + y0 * src_w + x0] * (1.0 - fx) + data[plane + y0 * src_w + x1] * fx;
                let bot =
                    data[plane + y1 * src_w + x0] * (1.0 - fx) + data[plane + y1 * src_w + x1] * fx;
                out[c * dst_w * dst_h + dy * dst_w + dx] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    out
}

/// Upstream `transform_image_to_crop(..., normalize=True)`: where the box
/// annotated by the user sits inside the template crop, normalized xywh.
pub fn transform_image_to_crop(
    box_px: &PixelBox,
    crop_box: &PixelBox,
    resize_factor: f64,
    crop_sz: u32,
) -> [f32; 4] {
    let (ecx, ecy) = crop_box.center();
    let (icx, icy) = box_px.center();
    let sz = crop_sz as f64;
    let out_cx = (sz - 1.0) / 2.0 + (f64::from(icx) - f64::from(ecx)) * resize_factor;
    let out_cy = (sz - 1.0) / 2.0 + (f64::from(icy) - f64::from(ecy)) * resize_factor;
    let out_w = box_px.w as f64 * resize_factor;
    let out_h = box_px.h as f64 * resize_factor;
    [
        ((out_cx - 0.5 * out_w) / (sz - 1.0)) as f32,
        ((out_cy - 0.5 * out_h) / (sz - 1.0)) as f32,
        (out_w / (sz - 1.0)) as f32,
        (out_h / (sz - 1.0)) as f32,
    ]
}

/// Upstream `map_box_back`: a graph output box (cxcywh, normalized to the
/// search crop grid) back to frame pixels around the previous state's crop.
pub fn map_box_back(
    pred_cxcywh: [f32; 4],
    search_crop_origin: (f64, f64),
    crop_sz: f64,
) -> PixelBox {
    let (origin_x, origin_y) = search_crop_origin;
    let cx = pred_cxcywh[0] as f64 * crop_sz + origin_x;
    let cy = pred_cxcywh[1] as f64 * crop_sz + origin_y;
    let w = pred_cxcywh[2] as f64 * crop_sz;
    let h = pred_cxcywh[3] as f64 * crop_sz;
    PixelBox::new(
        (cx - 0.5 * w) as f32,
        (cy - 0.5 * h) as f32,
        w as f32,
        h as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(data: &[u8], w: u32, h: u32) -> PixelView<'_> {
        PixelView::new(data, w, h, w * 3)
    }

    #[test]
    fn round_half_even_matches_python() {
        assert_eq!(round_py(0.5), 0.0);
        assert_eq!(round_py(1.5), 2.0);
        assert_eq!(round_py(2.5), 2.0);
        assert_eq!(round_py(3.5), 4.0);
        assert_eq!(round_py(-0.5), 0.0);
        assert_eq!(round_py(-1.5), -2.0);
        assert_eq!(round_py(2.4), 2.0);
        assert_eq!(round_py(2.6), 3.0);
    }

    #[test]
    fn centered_box_crop_is_normalized_center() {
        // 64x48 box centered in a 480x640 frame: crop lands fully inside,
        // template_anno must be exactly centered (0.5, 0.5).
        let w = 640usize;
        let data = vec![128u8; w * 480 * 3];
        let v = view(&data, 640, 480);
        let b = PixelBox::new(288.0, 216.0, 64.0, 48.0);
        let crop = sample_target(&v, &b, TEMPLATE_FACTOR, TEMPLATE_SIZE).unwrap();
        let anno = transform_image_to_crop(&b, &b, crop.resize_factor, TEMPLATE_SIZE);
        // anno is normalized xywh of the box INSIDE the template crop: the
        // box center lands at the crop center and the box fills w*rf/(sz-1)
        // of the crop. f32 noise through (crop_sz - 1): ~1e-5.
        let rf = crop.resize_factor;
        let expect_w = (b.w as f64 * rf) / (TEMPLATE_SIZE as f64 - 1.0);
        let expect_h = (b.h as f64 * rf) / (TEMPLATE_SIZE as f64 - 1.0);
        assert!(
            (anno[2] as f64 - expect_w).abs() < 1e-5,
            "anno[2] = {}",
            anno[2]
        );
        assert!(
            (anno[3] as f64 - expect_h).abs() < 1e-5,
            "anno[3] = {}",
            anno[3]
        );
        let cx = anno[0] + anno[2] / 2.0;
        let cy = anno[1] + anno[3] / 2.0;
        assert!((cx - 0.5).abs() < 1e-4, "cx = {cx}");
        assert!((cy - 0.5).abs() < 1e-4, "cy = {cy}");
    }

    #[test]
    fn out_of_frame_padding_is_black() {
        let w = 320usize;
        let data = vec![255u8; w * 240 * 3];
        let v = view(&data, 320, 240);
        // Box pushed against the left edge so the crop extends out of frame.
        let b = PixelBox::new(0.0, 100.0, 40.0, 40.0);
        let crop = sample_target(&v, &b, SEARCH_FACTOR, SEARCH_SIZE).unwrap();
        // Column 0 of the search crop is padding (black => (0 - mean)/std).
        let expected = (0.0f32 - MEAN[0]) / STD[0];
        for row in 0..SEARCH_SIZE as usize {
            let got = crop.data[row * SEARCH_SIZE as usize];
            assert!(
                (got - expected).abs() < 1e-6,
                "padded column must be black-normalized: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn resize_bilinear_matches_hand_computed() {
        // 2x1 source, 4x2 destination: half-pixel-center mapping.
        let src = vec![1.0f32, 0.0, 1.0, 0.0]; // CHW 1 channel, 2x1
        let dst = resize_bilinear(&src, 2, 1, 4, 2);
        // dst column centers: sx = (dx+0.5)*0.5-0.5 → [-0.25, 0.25, 0.75,
        // 1.25]; clamped + bilinear → [1, 0.75, 0.25, 0] per row.
        assert!((dst[0] - 1.0).abs() < 1e-6);
        assert!((dst[1] - 0.75).abs() < 1e-6);
        assert!((dst[2] - 0.25).abs() < 1e-6);
        assert!((dst[3] - 0.0).abs() < 1e-6);
        // Both rows identical (vertical replicate).
        for i in 0..4 {
            assert!((dst[i] - dst[4 + i]).abs() < 1e-6);
        }
    }

    #[test]
    fn map_box_back_translates_to_crop_origin() {
        // A prediction at the crop center with the box's own size maps back
        // exactly onto the box (for a centered crop).
        let frame_w = 640.0;
        let b = PixelBox::new(200.0, 150.0, 64.0, 48.0);
        let (cx, cy) = b.center();
        let crop_sz = (b.w as f64 * b.h as f64).sqrt() * SEARCH_FACTOR;
        let origin = (cx as f64 - crop_sz / 2.0, cy as f64 - crop_sz / 2.0);
        let pred: [f32; 4] = [
            0.5,
            0.5,
            (b.w as f64 / crop_sz) as f32,
            (b.h as f64 / crop_sz) as f32,
        ];
        let back = map_box_back(pred, origin, crop_sz);
        assert!((back.x - b.x).abs() < 1e-3);
        assert!((back.y - b.y).abs() < 1e-3);
        assert!((back.w - b.w).abs() < 1e-3 * frame_w);
        let _ = frame_w;
    }

    #[test]
    fn clipping_contains_box_in_frame() {
        let b = PixelBox::new(-5.0, -5.0, 100.0, 100.0).clipped_to(320, 240);
        assert_eq!(b.x, 0.0);
        assert_eq!(b.y, 0.0);
        let b = PixelBox::new(300.0, 200.0, 100.0, 100.0).clipped_to(320, 240);
        assert!((b.x + b.w - 320.0).abs() < 1e-6);
        assert!((b.y + b.h - 240.0).abs() < 1e-6);
    }

    #[test]
    fn crop_reports_the_actual_rounded_padded_transform() {
        // A fractional-center box whose exact crop origin lands on .5: the
        // reported origin must be the ROUNDED integer origin the pixel
        // gather actually used — and mapping a centered prediction back with
        // it must land on the box, not half a pixel off.
        let data = vec![64u8; 400 * 300 * 3];
        let v = view(&data, 400, 300);
        // 50x40 box at fractional center (105.5, 92.5) → exact origin
        // x = 105.5 - crop_sz/2; crop_sz = sqrt(50*40)*4 = 178.9 → x ≈ 16.05
        // (non-half rounding), and a HALF-INTEGER exact-origin case at an
        // even-sized box: 64x64 → crop_sz = 256 → origin = cx - 128 exactly.
        let b = PixelBox::new(73.5, 60.5, 64.0, 64.0);
        let crop = sample_target(&v, &b, SEARCH_FACTOR, SEARCH_SIZE).unwrap();
        assert_eq!(crop.crop_sz, 256.0);
        let (cx, cy) = b.center();
        assert_eq!(crop.origin.0, round_py(cx as f64 - 128.0));
        assert_eq!(crop.origin.1, round_py(cy as f64 - 128.0));
        // Round trip: a prediction that locates the box correctly WITHIN the
        // actual crop maps back EXACTLY onto the box using the reported
        // transform. (A graph that "sees" the true position predicts
        // cxcywh relative to the crop the pixels were gathered from — the
        // old recomputed-origin path mapped that same prediction half a
        // pixel off whenever the exact origin landed on .5.)
        let (cx, cy) = b.center();
        let pred: [f32; 4] = [
            ((cx as f64 - crop.origin.0) / crop.crop_sz) as f32,
            ((cy as f64 - crop.origin.1) / crop.crop_sz) as f32,
            (b.w as f64 / crop.crop_sz) as f32,
            (b.h as f64 / crop.crop_sz) as f32,
        ];
        let back = map_box_back(pred, crop.origin, crop.crop_sz);
        assert!((back.x - b.x).abs() < 1e-3, "x {} vs {}", back.x, b.x);
        assert!((back.y - b.y).abs() < 1e-3, "y {} vs {}", back.y, b.y);
    }

    #[test]
    fn crop_at_frame_edge_reports_padded_origin() {
        // A box against the top-left corner: the crop extends out of frame
        // (padding), and the reported origin goes NEGATIVE — the actual
        // placement the gather used. Inverse mapping from it must land the
        // box where it is, not shift it into the frame.
        let data = vec![64u8; 200 * 200 * 3];
        let v = view(&data, 200, 200);
        let b = PixelBox::new(0.0, 0.0, 40.0, 40.0);
        let crop = sample_target(&v, &b, SEARCH_FACTOR, SEARCH_SIZE).unwrap();
        assert!(crop.origin.0 < 0.0 && crop.origin.1 < 0.0);
        let pred: [f32; 4] = [
            0.5,
            0.5,
            (b.w as f64 / crop.crop_sz) as f32,
            (b.h as f64 / crop.crop_sz) as f32,
        ];
        let back = map_box_back(pred, crop.origin, crop.crop_sz).clipped_to(200, 200);
        assert!((back.x - b.x).abs() < 1e-3);
        assert!((back.y - b.y).abs() < 1e-3);
    }
}
