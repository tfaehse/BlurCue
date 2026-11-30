//! Normalized display-space geometry, pixel rectangles and ROI masks.
//!
//! Tracking and editing operate in *normalized display space*: coordinates in
//! `[0, 1]` relative to the displayed (post-orientation) frame. One inverse
//! mapping to source pixels lives here so export, mask placement and review
//! all agree on rotation and letterbox handling.

use crate::frame::Orientation;
use crate::{DomainError, DomainResult};
use serde::{Deserialize, Serialize};

/// Rectangle in normalized display space. `x`/`y` are the top-left corner in
/// `[0, 1]`, `w`/`h` are non-negative extents also normalized by display size.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct NormalizedRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl NormalizedRect {
    /// Validated constructor; rejects non-finite or negative extents.
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> DomainResult<Self> {
        if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()) {
            return Err(DomainError::InvalidRect("non-finite component".into()));
        }
        if w < 0.0 || h < 0.0 {
            return Err(DomainError::InvalidRect("negative extent".into()));
        }
        Ok(Self { x, y, w, h })
    }

    pub fn from_cxcywh(cx: f32, cy: f32, w: f32, h: f32) -> DomainResult<Self> {
        Self::new(cx - w / 2.0, cy - h / 2.0, w, h)
    }

    pub const fn center(&self) -> (f32, f32) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }

    pub const fn right(&self) -> f32 {
        self.x + self.w
    }

    pub const fn bottom(&self) -> f32 {
        self.y + self.h
    }

    pub fn area(&self) -> f32 {
        self.w * self.h
    }

    /// Clamped intersection area with `other`.
    pub fn intersection_area(&self, other: &NormalizedRect) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = self.right().min(other.right());
        let y2 = self.bottom().min(other.bottom());
        (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
    }

    pub fn iou(&self, other: &NormalizedRect) -> f32 {
        let inter = self.intersection_area(other);
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }

    pub fn contains_center_of(&self, other: &NormalizedRect) -> bool {
        let (cx, cy) = other.center();
        cx >= self.x && cx <= self.right() && cy >= self.y && cy <= self.bottom()
    }

    /// Grow each edge by a proportional `margin` (fraction of the box size),
    /// clamped to the unit square.
    pub fn grow(&self, margin: f32) -> Self {
        let dx = self.w * margin;
        let dy = self.h * margin;
        let x = (self.x - dx).max(0.0);
        let y = (self.y - dy).max(0.0);
        let x2 = (self.right() + dx).min(1.0);
        let y2 = (self.bottom() + dy).min(1.0);
        Self {
            x,
            y,
            w: (x2 - x).max(0.0),
            h: (y2 - y).max(0.0),
        }
    }

    /// Clamp to the unit square; empty results are possible for boxes fully
    /// outside the frame and callers must treat them as "not visible".
    pub fn clamp_to_unit(&self) -> Self {
        let x = self.x.clamp(0.0, 1.0);
        let y = self.y.clamp(0.0, 1.0);
        let x2 = self.right().clamp(0.0, 1.0);
        let y2 = self.bottom().clamp(0.0, 1.0);
        Self {
            x,
            y,
            w: (x2 - x).max(0.0),
            h: (y2 - y).max(0.0),
        }
    }

    /// Convert to display pixel space. Rounding policy: floor the top-left,
    /// ceil the bottom-right so the effect always covers the box interior.
    pub fn to_pixel(&self, display_width: u32, display_height: u32) -> PixelRect {
        let dw = display_width as f32;
        let dh = display_height as f32;
        let x0 = (self.x * dw).floor() as i32;
        let y0 = (self.y * dh).floor() as i32;
        let x1 = (self.right() * dw).ceil() as i32;
        let y1 = (self.bottom() * dh).ceil() as i32;
        PixelRect {
            x: x0.clamp(0, display_width as i32),
            y: y0.clamp(0, display_height as i32),
            w: (x1 - x0).clamp(0, display_width as i32),
            h: (y1 - y0).clamp(0, display_height as i32),
        }
    }
}

/// Rectangle in integer pixel space (display or source, by context).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PixelRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl PixelRect {
    pub fn new(x: i32, y: i32, w: i32, h: i32) -> DomainResult<Self> {
        if w < 0 || h < 0 {
            return Err(DomainError::InvalidRect("negative extent".into()));
        }
        Ok(Self { x, y, w, h })
    }

    pub const fn right(&self) -> i32 {
        self.x + self.w
    }

    pub const fn bottom(&self) -> i32 {
        self.y + self.h
    }

    pub const fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Tuple form for wire/trace payloads.
    pub const fn into_tuple(self) -> (i32, i32, i32, i32) {
        (self.x, self.y, self.w, self.h)
    }

    pub fn area(&self) -> i64 {
        self.w as i64 * self.h as i64
    }

    pub fn intersect(&self, other: &PixelRect) -> PixelRect {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = self.right().min(other.right());
        let y2 = self.bottom().min(other.bottom());
        Self {
            x: x1,
            y: y1,
            w: (x2 - x1).max(0),
            h: (y2 - y1).max(0),
        }
    }

    /// Clamp into `0..width` / `0..height`.
    pub fn clamp_to(&self, width: u32, height: u32) -> PixelRect {
        let x = self.x.clamp(0, width as i32);
        let y = self.y.clamp(0, height as i32);
        let x2 = self.right().clamp(0, width as i32);
        let y2 = self.bottom().clamp(0, height as i32);
        Self {
            x,
            y,
            w: x2 - x,
            h: y2 - y,
        }
    }
}

/// Compact, frame-local binary mask stored as a region of interest: bitpacked
/// rows (MSB first) covering `bounds` in the display pixel space of the frame
/// the mask belongs to. Storing only the ROI keeps accepted masks small.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoiMask {
    /// ROI bounds in display pixel space of the owning frame.
    pub bounds: PixelRect,
    pub width: u32,
    pub height: u32,
    /// Bitpacked rows, MSB first, stride `ceil(width / 8)`, length
    /// `stride * height`.
    pub data: Vec<u8>,
}

impl RoiMask {
    pub fn stride(width: u32) -> u32 {
        width.div_ceil(8)
    }

    pub fn new(bounds: PixelRect, data: Vec<u8>) -> DomainResult<Self> {
        if bounds.is_empty() {
            return Err(DomainError::InvalidMask("empty bounds".into()));
        }
        let width = bounds.w as u32;
        let height = bounds.h as u32;
        let expected = Self::stride(width) as usize * height as usize;
        if data.len() != expected {
            return Err(DomainError::InvalidMask(format!(
                "data length {} does not match ROI {}x{} (expected {expected})",
                data.len(),
                width,
                height
            )));
        }
        Ok(Self {
            bounds,
            width,
            height,
            data,
        })
    }

    pub fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let stride = Self::stride(self.width) as usize;
        let byte = self.data[y as usize * stride + (x / 8) as usize];
        (byte >> (7 - (x % 8))) & 1 == 1
    }

    pub fn set(&mut self, x: u32, y: u32, value: bool) {
        if x >= self.width || y >= self.height {
            return;
        }
        let stride = Self::stride(self.width) as usize;
        let idx = y as usize * stride + (x / 8) as usize;
        if value {
            self.data[idx] |= 1 << (7 - (x % 8));
        } else {
            self.data[idx] &= !(1 << (7 - (x % 8)));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.data.iter().all(|b| *b == 0)
    }

    /// Fraction of set bits; cheap nonemptiness/coverage probe.
    pub fn coverage(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let ones: u64 = self.data.iter().map(|b| b.count_ones() as u64).sum();
        ones as f32 / (self.width as f32 * self.height as f32)
    }

    /// Axis-aligned bounds of set pixels, in ROI-local coordinates.
    pub fn tight_bounds(&self) -> Option<PixelRect> {
        let stride = Self::stride(self.width) as usize;
        let mut min_x = self.width as i32;
        let mut min_y = self.height as i32;
        let mut max_x = -1i32;
        let mut max_y = -1i32;
        for y in 0..self.height as usize {
            for x in 0..self.width as usize {
                if (self.data[y * stride + (x / 8)] >> (7 - (x % 8))) & 1 == 1 {
                    min_x = min_x.min(x as i32);
                    max_x = max_x.max(x as i32);
                    min_y = min_y.min(y as i32);
                    max_y = max_y.max(y as i32);
                }
            }
        }
        if max_x < 0 {
            None
        } else {
            Some(PixelRect {
                x: min_x,
                y: min_y,
                w: (max_x - min_x + 1),
                h: (max_y - min_y + 1),
            })
        }
    }
}

/// Bidirectional mapping between normalized display space and source pixel
/// space, including container rotation. All consumers (player, inference,
/// masks, export) go through this single transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayTransform {
    pub orientation: Orientation,
    /// Coded (pre-rotation) source dimensions.
    pub source_width: u32,
    pub source_height: u32,
}

impl DisplayTransform {
    pub fn new(orientation: Orientation, source_width: u32, source_height: u32) -> Self {
        Self {
            orientation,
            source_width,
            source_height,
        }
    }

    /// Display dimensions after rotation is applied.
    pub fn display_size(&self) -> (u32, u32) {
        if self.orientation.swaps_axes() {
            (self.source_height, self.source_width)
        } else {
            (self.source_width, self.source_height)
        }
    }

    /// Map a display pixel rect to source pixel space (rounded outward so the
    /// source region fully covers the display rect), clamped to the frame.
    pub fn display_to_source(&self, rect: PixelRect) -> PixelRect {
        let (dw, dh) = self.display_size();
        let rect = rect.clamp_to(dw, dh);
        let out = match self.orientation {
            Orientation::Deg0 => rect,
            // Display = source rotated 90° clockwise; display dims are (H, W).
            Orientation::Deg90 => PixelRect {
                x: rect.y,
                y: self.source_height as i32 - rect.right(),
                w: rect.h,
                h: rect.w,
            },
            Orientation::Deg180 => PixelRect {
                x: self.source_width as i32 - rect.right(),
                y: self.source_height as i32 - rect.bottom(),
                w: rect.w,
                h: rect.h,
            },
            // Display = source rotated 90° counter-clockwise; display dims are (H, W).
            Orientation::Deg270 => PixelRect {
                x: self.source_width as i32 - rect.bottom(),
                y: rect.x,
                w: rect.h,
                h: rect.w,
            },
        };
        out.clamp_to(self.source_width, self.source_height)
    }

    /// Map a source pixel rect to display pixel space, clamped to display.
    pub fn source_to_display(&self, rect: PixelRect) -> PixelRect {
        let rect = rect.clamp_to(self.source_width, self.source_height);
        let out = match self.orientation {
            Orientation::Deg0 => rect,
            Orientation::Deg90 => PixelRect {
                x: self.source_height as i32 - rect.bottom(),
                y: rect.x,
                w: rect.h,
                h: rect.w,
            },
            Orientation::Deg180 => PixelRect {
                x: self.source_width as i32 - rect.right(),
                y: self.source_height as i32 - rect.bottom(),
                w: rect.w,
                h: rect.h,
            },
            Orientation::Deg270 => PixelRect {
                x: rect.y,
                y: self.source_width as i32 - rect.right(),
                w: rect.h,
                h: rect.w,
            },
        };
        let (dw, dh) = self.display_size();
        out.clamp_to(dw, dh)
    }

    /// Map a normalized display rect to source pixel space. Applies margin
    /// growth first if requested by the caller; this function itself is the
    /// single inverse transform used everywhere.
    pub fn display_rect_to_source(&self, rect: NormalizedRect) -> PixelRect {
        let (dw, dh) = self.display_size();
        self.display_to_source(rect.to_pixel(dw, dh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
        NormalizedRect::new(x, y, w, h).unwrap()
    }

    #[test]
    fn rect_iou_identical_is_one() {
        let a = rect(0.1, 0.2, 0.3, 0.4);
        assert!((a.iou(&a) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rect_iou_disjoint_is_zero() {
        let a = rect(0.0, 0.0, 0.2, 0.2);
        let b = rect(0.5, 0.5, 0.2, 0.2);
        assert!(a.iou(&b) < 1e-6);
    }

    #[test]
    fn rect_grow_clamps() {
        let a = rect(0.0, 0.0, 0.5, 0.5).grow(0.5);
        assert!(a.x.abs() < 1e-6 && a.y.abs() < 1e-6);
        assert!((a.right() - 0.75).abs() < 1e-6);
        assert!((a.bottom() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn to_pixel_rounds_outward() {
        // 640x480 display; rect (0.25, 0.5, 0.1, 0.1) -> x 160..224, y 240..288
        let p = rect(0.25, 0.5, 0.1, 0.1).to_pixel(640, 480);
        assert_eq!((p.x, p.y, p.w, p.h), (160, 240, 64, 48));
    }

    #[test]
    fn reject_invalid_rects() {
        assert!(NormalizedRect::new(0.0, 0.0, -0.1, 0.1).is_err());
        assert!(NormalizedRect::new(f32::NAN, 0.0, 0.1, 0.1).is_err());
        assert!(PixelRect::new(0, 0, -1, 1).is_err());
    }

    #[test]
    fn roi_mask_roundtrip() {
        let bounds = PixelRect::new(4, 2, 10, 3).unwrap();
        let stride = RoiMask::stride(10) as usize;
        let mut mask = RoiMask::new(bounds, vec![0u8; stride * 3]).unwrap();
        assert!(mask.is_empty());
        mask.set(9, 0, true);
        mask.set(0, 2, true);
        assert!(mask.get(9, 0));
        assert!(mask.get(0, 2));
        assert!(!mask.get(9, 1));
        assert!(!mask.is_empty());
        let tb = mask.tight_bounds().unwrap();
        assert_eq!((tb.x, tb.y, tb.w, tb.h), (0, 0, 10, 3));
    }

    #[test]
    fn roi_mask_rejects_bad_length() {
        let bounds = PixelRect::new(0, 0, 9, 2).unwrap();
        assert!(RoiMask::new(bounds, vec![0u8; 3]).is_err());
    }

    /// Round-trip property for every orientation: display -> source -> display
    /// recovers the same rectangle, and source -> display -> source likewise.
    #[test]
    fn display_transform_roundtrip() {
        for orientation in [
            Orientation::Deg0,
            Orientation::Deg90,
            Orientation::Deg180,
            Orientation::Deg270,
        ] {
            let tf = DisplayTransform::new(orientation, 1920, 1080);
            let (dw, dh) = tf.display_size();
            let expected = (dw, dh);
            match orientation {
                Orientation::Deg0 | Orientation::Deg180 => assert_eq!(expected, (1920, 1080)),
                _ => assert_eq!(expected, (1080, 1920)),
            }
            // Display rect -> source -> display.
            let d = PixelRect::new(100, 200, 300, 400).unwrap();
            let s = tf.display_to_source(d);
            let d2 = tf.source_to_display(s);
            let d_clamped = d;
            assert_eq!(d_clamped, d2, "orientation {orientation:?}");
            // Source rect -> display -> source.
            let s = PixelRect::new(50, 60, 70, 80).unwrap();
            let d = tf.source_to_display(s);
            let s2 = tf.display_to_source(d);
            assert_eq!(s, s2, "orientation {orientation:?}");
        }
    }
}
