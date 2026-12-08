//! Colour handling: source colour description, the SDR output colour the
//! pipeline renders into, and HDR (PQ / HLG) to SDR BT.709 tone mapping.
//!
//! Every decoded frame becomes 8-bit display-referred RGB in the *output*
//! colour (BT.709, or BT.601 for SD sources that declare it). SDR sources are
//! converted with their real matrix and range; HDR sources are decoded at 16
//! bits per channel, linearized, gamut-mapped from BT.2020 to BT.709 and tone
//! mapped to SDR. The encoder converts back with the same output matrix and
//! tags the stream, so players interpret the result correctly.

use std::os::raw::c_int;

// AVColorRange
const AVCOL_RANGE_JPEG: c_int = 2;
// AVColorPrimaries
const AVCOL_PRI_BT709: c_int = 1;
const AVCOL_PRI_BT470BG: c_int = 5;
const AVCOL_PRI_SMPTE170M: c_int = 6;
const AVCOL_PRI_BT2020: c_int = 9;
// AVColorTransferCharacteristic
const AVCOL_TRC_BT709: c_int = 1;
const AVCOL_TRC_SMPTE170M: c_int = 6;
const AVCOL_TRC_SMPTE2084: c_int = 16;
const AVCOL_TRC_ARIB_STD_B67: c_int = 18;
// AVColorSpace
const AVCOL_SPC_BT709: c_int = 1;
const AVCOL_SPC_BT470BG: c_int = 5;
const AVCOL_SPC_SMPTE170M: c_int = 6;
const AVCOL_SPC_BT2020_NCL: c_int = 9;
const AVCOL_SPC_BT2020_CL: c_int = 10;
// AVPixelFormat values of the deprecated full-range "J" formats (ABI-stable).
const AV_PIX_FMT_YUVJ420P: c_int = 12;
const AV_PIX_FMT_YUVJ422P: c_int = 13;
const AV_PIX_FMT_YUVJ444P: c_int = 14;

/// HDR transfer function of a source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrTransfer {
    /// SMPTE ST 2084 (HDR10, Dolby Vision base layers).
    Pq,
    /// ARIB STD-B67 hybrid log-gamma (iPhone and broadcast HDR).
    Hlg,
}

/// Colour description of the source video stream, as signalled by the
/// container/bitstream (libav `AVColor*` values; 2 = unspecified).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceColor {
    pub space: i32,
    pub range: i32,
    pub primaries: i32,
    pub trc: i32,
}

impl Default for SourceColor {
    fn default() -> Self {
        Self {
            space: 2,
            range: 0,
            primaries: 2,
            trc: 2,
        }
    }
}

impl SourceColor {
    /// HDR transfer of the source, if it is HDR.
    pub fn hdr(&self) -> Option<HdrTransfer> {
        match self.trc {
            AVCOL_TRC_SMPTE2084 => Some(HdrTransfer::Pq),
            AVCOL_TRC_ARIB_STD_B67 => Some(HdrTransfer::Hlg),
            _ => None,
        }
    }

    /// True when the samples use the full (0–255) range.
    pub(crate) fn is_full_range(&self, pix_fmt: c_int) -> bool {
        self.range == AVCOL_RANGE_JPEG
            || matches!(
                pix_fmt,
                AV_PIX_FMT_YUVJ420P | AV_PIX_FMT_YUVJ422P | AV_PIX_FMT_YUVJ444P
            )
    }

    /// YUV matrix (as an `AVColorSpace` / `SWS_CS_*` value) the source
    /// samples are encoded with; unspecified falls back to FFmpeg's own
    /// convention (BT.709 for HD, BT.601 for SD).
    pub(crate) fn matrix(&self, height: u32) -> c_int {
        match self.space {
            AVCOL_SPC_BT709 | AVCOL_SPC_BT470BG | AVCOL_SPC_SMPTE170M => self.space,
            AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => AVCOL_SPC_BT2020_NCL,
            _ if self.hdr().is_some() || self.primaries == AVCOL_PRI_BT2020 => AVCOL_SPC_BT2020_NCL,
            _ if height >= 720 => AVCOL_SPC_BT709,
            _ => AVCOL_SPC_SMPTE170M,
        }
    }

    /// The SDR colour the pipeline renders into and the encoder tags.
    pub fn output(&self, height: u32) -> OutputColor {
        if self.hdr().is_some() {
            return OutputColor::BT709;
        }
        match self.matrix(height) {
            AVCOL_SPC_BT470BG | AVCOL_SPC_SMPTE170M => OutputColor {
                space: self.matrix(height),
                primaries: if matches!(self.primaries, AVCOL_PRI_BT470BG | AVCOL_PRI_SMPTE170M) {
                    self.primaries
                } else {
                    AVCOL_PRI_SMPTE170M
                },
                trc: AVCOL_TRC_SMPTE170M,
            },
            // BT.2020 SDR (rare): rendered as BT.709 like HDR.
            _ => OutputColor::BT709,
        }
    }
}

/// Colour of the rendered RGB frames and of the encoded output stream
/// (always limited range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputColor {
    pub space: i32,
    pub primaries: i32,
    pub trc: i32,
}

impl OutputColor {
    pub const BT709: OutputColor = OutputColor {
        space: AVCOL_SPC_BT709,
        primaries: AVCOL_PRI_BT709,
        trc: AVCOL_TRC_BT709,
    };
}

impl Default for OutputColor {
    fn default() -> Self {
        Self::BT709
    }
}

// ---------------------------------------------------------------------------
// HDR -> SDR tone mapping
// ---------------------------------------------------------------------------

/// Reference (diffuse) white in nits; maps to SDR white.
const REFERENCE_WHITE_NITS: f32 = 203.0;
/// Peak assumed for HLG (nominal 1000-nit display) and for PQ content
/// without mastering metadata.
const PEAK_NITS: f32 = 1000.0;
/// Exposure (in units of reference white) applied before the roll-off.
/// Calibrated against Apple's own HLG -> SDR rendering (AVFoundation, as in
/// Photos/QuickTime) of iPhone footage: mid-tones and overcast skies land
/// within a few 8-bit levels of it. Raise to brighten every HDR source.
const EXPOSURE: f32 = 0.43;
const LINEAR_LUT_BITS: u32 = 16;
const OUT_LUT_SIZE: usize = 4096;

/// Precomputed tables for one HDR transfer.
pub(crate) struct ToneMapper {
    transfer: HdrTransfer,
    /// 16-bit code value -> linear light (scene-linear for HLG, nits/10000
    /// for PQ).
    to_linear: Vec<f32>,
    /// SDR linear [0,1] -> 8-bit BT.709 display code (BT.1886 inverse).
    to_display: Vec<u8>,
    /// Ys in [0,1] -> Ys^(gamma-1) for the HLG OOTF.
    hlg_ootf: Vec<f32>,
}

impl ToneMapper {
    pub(crate) fn new(transfer: HdrTransfer) -> Self {
        let n = 1usize << LINEAR_LUT_BITS;
        let to_linear = (0..n)
            .map(|i| {
                let e = i as f32 / (n - 1) as f32;
                match transfer {
                    HdrTransfer::Pq => pq_eotf(e),
                    HdrTransfer::Hlg => hlg_inverse_oetf(e),
                }
            })
            .collect();
        let to_display = (0..OUT_LUT_SIZE)
            .map(|i| {
                let l = i as f32 / (OUT_LUT_SIZE - 1) as f32;
                (l.powf(1.0 / 2.4) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
            })
            .collect();
        let hlg_ootf = (0..OUT_LUT_SIZE)
            .map(|i| (i as f32 / (OUT_LUT_SIZE - 1) as f32).powf(0.2))
            .collect();
        Self {
            transfer,
            to_linear,
            to_display,
            hlg_ootf,
        }
    }

    /// Tone map packed native-endian RGB48 (BT.2020, HDR transfer, full
    /// range) into packed RGB24 (BT.709 SDR). Rows are split across threads.
    pub(crate) fn map(&self, src: &[u16], dst: &mut [u8], width: usize, height: usize) {
        let row = width * 3;
        debug_assert!(src.len() >= row * height && dst.len() >= row * height);
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(height.max(1));
        let rows_per = height.div_ceil(threads.max(1)).max(1);
        std::thread::scope(|scope| {
            for (s, d) in src[..row * height]
                .chunks(row * rows_per)
                .zip(dst[..row * height].chunks_mut(row * rows_per))
            {
                scope.spawn(move || self.map_rows(s, d));
            }
        });
    }

    fn map_rows(&self, src: &[u16], dst: &mut [u8]) {
        // BT.2020 -> BT.709 primaries (linear light).
        const M: [[f32; 3]; 3] = [
            [1.660_491, -0.587_641_1, -0.072_849_86],
            [-0.124_550_5, 1.132_9, -0.008_349_42],
            [-0.018_150_76, -0.100_578_9, 1.118_729_7],
        ];
        // Peak in exposed units: the curve lands exactly here on SDR white.
        let peak = EXPOSURE * PEAK_NITS / REFERENCE_WHITE_NITS;
        let inv_peak_sq = 1.0 / (peak * peak);
        let lut_max = (OUT_LUT_SIZE - 1) as f32;
        for (s, d) in src.chunks_exact(3).zip(dst.chunks_exact_mut(3)) {
            let r = self.to_linear[s[0] as usize];
            let g = self.to_linear[s[1] as usize];
            let b = self.to_linear[s[2] as usize];
            // Absolute display light in units of reference white.
            let (r, g, b) = match self.transfer {
                HdrTransfer::Pq => {
                    let k = 10_000.0 / REFERENCE_WHITE_NITS;
                    (r * k, g * k, b * k)
                }
                HdrTransfer::Hlg => {
                    // OOTF: Fd = Lw * Ys^(gamma - 1) * E, gamma = 1.2 @ 1000 nits.
                    let ys = (0.2627 * r + 0.678 * g + 0.0593 * b).clamp(0.0, 1.0);
                    let k =
                        PEAK_NITS / REFERENCE_WHITE_NITS * self.hlg_ootf[(ys * lut_max) as usize];
                    (r * k, g * k, b * k)
                }
            };
            let r2 = (M[0][0] * r + M[0][1] * g + M[0][2] * b).max(0.0);
            let g2 = (M[1][0] * r + M[1][1] * g + M[1][2] * b).max(0.0);
            let b2 = (M[2][0] * r + M[2][1] * g + M[2][2] * b).max(0.0);
            // Extended Reinhard on luminance: smooth from the shadows up,
            // keeps local contrast in highlights (clouds, skies) and maps the
            // assumed peak exactly onto SDR white. Scaling RGB by one factor
            // keeps hue.
            let y = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2;
            let (mut r3, mut g3, mut b3) = if y > 0.0 {
                let ye = y * EXPOSURE;
                let yd = (ye * (1.0 + ye * inv_peak_sq) / (1.0 + ye)).min(1.0);
                let s = yd / y;
                (r2 * s, g2 * s, b2 * s)
            } else {
                (0.0, 0.0, 0.0)
            };
            // Gamut fit: a bright saturated colour that would clip a channel
            // is pulled toward neutral at the same luminance instead, so
            // highlights fade to white rather than shifting hue.
            let m = r3.max(g3).max(b3);
            if m > 1.0 {
                let yd = 0.2126 * r3 + 0.7152 * g3 + 0.0722 * b3;
                let t = ((m - 1.0) / (m - yd).max(f32::EPSILON)).clamp(0.0, 1.0);
                r3 += (yd - r3) * t;
                g3 += (yd - g3) * t;
                b3 += (yd - b3) * t;
            }
            let q = |v: f32| self.to_display[(v.clamp(0.0, 1.0) * lut_max) as usize];
            d[0] = q(r3);
            d[1] = q(g3);
            d[2] = q(b3);
        }
    }
}

fn pq_eotf(e: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.843_75;
    const C1: f32 = 0.835_937_5;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.6875;
    let p = e.max(0.0).powf(1.0 / M2);
    ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

fn hlg_inverse_oetf(e: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    if e <= 0.5 {
        e * e / 3.0
    } else {
        ((((e - C) / A).exp()) + B) / 12.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_detection_and_output_color() {
        let hlg = SourceColor {
            space: 9,
            range: 1,
            primaries: 9,
            trc: 18,
        };
        assert_eq!(hlg.hdr(), Some(HdrTransfer::Hlg));
        assert_eq!(hlg.output(2160), OutputColor::BT709);
        let sd = SourceColor {
            space: 6,
            range: 1,
            primaries: 6,
            trc: 6,
        };
        assert_eq!(sd.output(480).space, 6);
        let unspecified = SourceColor::default();
        assert_eq!(unspecified.matrix(1080), 1);
        assert_eq!(unspecified.matrix(480), 6);
        assert!(
            SourceColor {
                range: 2,
                ..unspecified
            }
            .is_full_range(0)
        );
        assert!(unspecified.is_full_range(AV_PIX_FMT_YUVJ420P));
        assert!(!unspecified.is_full_range(0));
    }

    #[test]
    fn tone_map_is_monotonic_and_keeps_neutrals_neutral() {
        for t in [HdrTransfer::Hlg, HdrTransfer::Pq] {
            let tm = ToneMapper::new(t);
            let mut last = 0u8;
            for code in (0..=65535u32).step_by(4096).chain([65535]) {
                let c = code as u16;
                let mut out = [0u8; 3];
                tm.map(&[c, c, c], &mut out, 1, 1);
                assert_eq!(out[0], out[1]);
                assert_eq!(out[1], out[2]);
                assert!(out[0] >= last, "{t:?} not monotonic at {code}");
                last = out[0];
            }
            assert!(last >= 250, "{t:?} peak maps to {last}");
        }
    }

    fn map_grey(tm: &ToneMapper, signal: f32) -> u8 {
        let c = (signal * 65535.0) as u16;
        let mut out = [0u8; 3];
        tm.map(&[c, c, c], &mut out, 1, 1);
        out[0]
    }

    #[test]
    fn hlg_reference_white_leaves_highlight_headroom() {
        // HLG 75% signal is reference white (~203 nits). Like Apple's SDR
        // rendering it lands on a bright grey, leaving the top of the SDR
        // range for skies and other highlights instead of clipping them.
        let tm = ToneMapper::new(HdrTransfer::Hlg);
        let v = map_grey(&tm, 0.75);
        assert!((150..=175).contains(&v), "reference white -> {v}");
    }

    #[test]
    fn highlights_keep_their_contrast() {
        // An overcast sky spans roughly HLG 78%..88%. The old knee squeezed
        // that into ~4 output levels and the clouds vanished; it must keep
        // clearly visible gradation.
        let tm = ToneMapper::new(HdrTransfer::Hlg);
        let (lo, hi) = (map_grey(&tm, 0.78), map_grey(&tm, 0.88));
        assert!(hi - lo >= 20, "sky gradation {lo}..{hi}");
        assert!(hi < 230, "bright sky must not hit white ({hi})");
    }

    #[test]
    fn bright_saturated_colours_fade_toward_white_without_hue_flip() {
        // A very bright, saturated blue (HLG signal) must stay in gamut,
        // stay bluish (blue the largest channel) and never wrap around.
        let tm = ToneMapper::new(HdrTransfer::Hlg);
        let mut out = [0u8; 3];
        let px = [(0.55 * 65535.0) as u16, (0.70 * 65535.0) as u16, 65535];
        tm.map(&px, &mut out, 1, 1);
        let [r, g, b] = out;
        assert!(b >= g && g >= r, "hue order lost: {out:?}");
        assert!(b > 200, "bright blue too dark: {out:?}");
    }
}
