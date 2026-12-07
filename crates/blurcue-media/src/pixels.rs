//! Display-oriented RGB pixel buffers and the coded-to-display rotation.
//!
//! [`FramePixels`] is the single pixel handoff format out of the media layer:
//! tightly packed RGB24 with `stride == width * 3`, already rotated into
//! display orientation. Consumers that need another format (the detector's
//! planar tensors, the compositor) read via `as_slice`/`rgb` and convert
//! themselves; the media crate does not depend on the inference crate.

use crate::MediaResult;
use blurcue_domain::Orientation;

/// A tightly packed RGB24 frame in display orientation.
#[derive(Clone, Debug)]
pub struct FramePixels {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: u32,
}

impl FramePixels {
    /// Construct from packed RGB24 data; validates the buffer length.
    pub fn new(data: Vec<u8>, width: u32, height: u32, stride: u32) -> MediaResult<Self> {
        let expected = stride as usize * height as usize;
        if width > stride {
            return Err(crate::MediaError::Decode(format!(
                "pixel buffer width {width} exceeds stride {stride}"
            )));
        }
        if data.len() < expected {
            return Err(crate::MediaError::Decode(format!(
                "pixel buffer length {} is smaller than stride*height ({expected})",
                data.len()
            )));
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Bytes per row; equals `width * 3` for buffers produced by the media
    /// layer.
    pub fn stride(&self) -> u32 {
        self.stride
    }

    /// RGB triple at display pixel `(x, y)`; `(0, 0, 0)` when out of bounds.
    pub fn rgb(&self, x: u32, y: u32) -> [u8; 3] {
        if x >= self.width || y >= self.height {
            return [0, 0, 0];
        }
        let offset = y as usize * self.stride as usize + x as usize * 3;
        [
            self.data[offset],
            self.data[offset + 1],
            self.data[offset + 2],
        ]
    }
}

/// Rotate packed RGB24 from coded orientation into display orientation.
///
/// The mapping matches [`blurcue_domain::DisplayTransform`] exactly: display
/// pixels are the coded pixels rotated `orientation.degrees()` clockwise.
/// Returns the rotated buffer with `stride == new_width * 3`.
pub(crate) fn rotate_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    orientation: Orientation,
) -> (Vec<u8>, u32, u32, u32) {
    match orientation {
        Orientation::Deg0 => (src.to_vec(), width, height, stride),
        Orientation::Deg90 | Orientation::Deg270 => {
            let (w2, h2) = (height, width);
            let stride2 = w2 * 3;
            let mut dst = vec![0u8; stride2 as usize * h2 as usize];
            const TILE: u32 = 32;
            for by in (0..h2).step_by(TILE as usize) {
                let y_end = (by + TILE).min(h2);
                for bx in (0..w2).step_by(TILE as usize) {
                    let x_end = (bx + TILE).min(w2);
                    for dy in by..y_end {
                        let out_row = dy as usize * stride2 as usize;
                        for dx in bx..x_end {
                            // Inverse mappings, matching DisplayTransform:
                            // Deg90: display(dx,dy) = coded(dy, H-1-dx)
                            // Deg270: display(dx,dy) = coded(W-1-dy, dx)
                            let (sx, sy) = if orientation == Orientation::Deg90 {
                                (dy, height - 1 - dx)
                            } else {
                                (width - 1 - dy, dx)
                            };
                            let in_off = sy as usize * stride as usize + sx as usize * 3;
                            let out_off = out_row + dx as usize * 3;
                            dst[out_off] = src[in_off];
                            dst[out_off + 1] = src[in_off + 1];
                            dst[out_off + 2] = src[in_off + 2];
                        }
                    }
                }
            }
            (dst, w2, h2, stride2)
        }
        Orientation::Deg180 => {
            let stride2 = width * 3;
            let mut dst = vec![0u8; stride2 as usize * height as usize];
            for dy in 0..height {
                let out_row = dy as usize * stride2 as usize;
                for dx in 0..width {
                    let sx = width - 1 - dx;
                    let sy = height - 1 - dy;
                    let in_off = sy as usize * stride as usize + sx as usize * 3;
                    let out_off = out_row + dx as usize * 3;
                    dst[out_off] = src[in_off];
                    dst[out_off + 1] = src[in_off + 1];
                    dst[out_off + 2] = src[in_off + 2];
                }
            }
            (dst, width, height, stride2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a coded buffer where every pixel encodes (x, y) as RGB
    /// ((x / 4 + 1) mod 256, (y / 4 + 1) mod 256, 0); stride == width * 3.
    fn gradient(width: u32, height: u32) -> Vec<u8> {
        let stride = width * 3;
        let mut data = vec![0u8; stride as usize * height as usize];
        for y in 0..height {
            for x in 0..width {
                let off = y as usize * stride as usize + x as usize * 3;
                data[off] = ((x / 4 + 1) % 256) as u8;
                data[off + 1] = ((y / 4 + 1) % 256) as u8;
            }
        }
        data
    }

    fn pixel_of(data: &[u8], stride: u32, x: u32, y: u32) -> [u8; 3] {
        let off = y as usize * stride as usize + x as usize * 3;
        [data[off], data[off + 1], data[off + 2]]
    }

    fn expected_display(orientation: Orientation, w: u32, h: u32, x: u32, y: u32) -> [u8; 3] {
        // The domain transform is the single source of truth: map the display
        // pixel back to coded space via `display_to_source` on a 1x1 rect.
        let tf = blurcue_domain::DisplayTransform::new(orientation, w, h);
        let rect = tf.display_to_source(blurcue_domain::PixelRect {
            x: x as i32,
            y: y as i32,
            w: 1,
            h: 1,
        });
        pixel_of(&gradient(w, h), w * 3, rect.x as u32, rect.y as u32)
    }

    /// The Rust rotation must agree with the domain DisplayTransform for
    /// every orientation on a gradient with per-pixel-coded-position colors.
    #[test]
    fn rotation_matches_display_transform() {
        let (w, h) = (32u32, 16u32);
        let src = gradient(w, h);
        for orientation in [
            Orientation::Deg0,
            Orientation::Deg90,
            Orientation::Deg180,
            Orientation::Deg270,
        ] {
            let (dst, w2, h2, stride2) = rotate_rgb(&src, w, h, w * 3, orientation);
            let (ew, eh) = if orientation.swaps_axes() {
                (h, w)
            } else {
                (w, h)
            };
            assert_eq!((w2, h2), (ew, eh), "orientation {orientation:?}");
            assert_eq!(stride2, w2 * 3);
            assert_eq!(dst.len(), stride2 as usize * h2 as usize);
            for dy in 0..h2 {
                for dx in 0..w2 {
                    let got = pixel_of(&dst, stride2, dx, dy);
                    let want = expected_display(orientation, w, h, dx, dy);
                    assert_eq!(got, want, "orientation {orientation:?} at ({dx},{dy})");
                }
            }
        }
    }

    #[test]
    fn frame_pixels_bounds() {
        let px = FramePixels::new(vec![1u8; 6], 1, 2, 3).unwrap();
        assert_eq!((px.width(), px.height(), px.stride()), (1, 2, 3));
        assert_eq!(px.rgb(0, 0), [1, 1, 1]);
        assert_eq!(px.rgb(5, 5), [0, 0, 0]);
        assert!(FramePixels::new(vec![1u8; 5], 1, 2, 3).is_err());
        // Width beyond the stride is invalid even with enough bytes.
        assert!(FramePixels::new(vec![1u8; 12], 5, 2, 3).is_err());
    }
}
