//! Mask refinement: EfficientViT-SAM-L0 box-to-mask probing on one decoded
//! frame.
//!
//! Two distinct editor actions share this probe:
//! - **box snap** (automatic, background): the mask is only a hint for the
//!   tight bounds of the committed box — redaction stays a box;
//! - **refine to mask** (explicit preview/accept): the exact bitmap becomes
//!   an accepted mask after the user accepts it.
//!
//! The source box is never modified by a failed probe: empty, failed or
//! rejected results leave box redaction active. Embeddings are cached per
//! (source identity, displayed frame, display transform, model revision) —
//! never per prompt box — so different boxes on the same frame reuse one
//! encoder run.

use std::time::Instant;

use blurcue_domain::{NormalizedRect, Orientation, PixelRect, RoiMask};
use blurcue_inference::segmentation::EfficientSam;
use blurcue_inference::tracking::PixelBox;
use blurcue_inference::{DeviceChoice, PixelView};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::workers::embedding_cache_key;

/// One mask-probe request (editor-facing).
#[derive(Clone, Debug)]
pub struct MaskRefineRequest {
    pub source: std::path::PathBuf,
    /// Content identity of the source video (part of the embedding key).
    pub fingerprint: String,
    /// Presentation frame to decode.
    pub frame: blurcue_domain::FrameIndex,
    /// The committed box (normalized display space); the mask covers this
    /// region's surroundings within the grown ROI.
    pub rect: NormalizedRect,
    /// Display transform of the frame (part of the embedding key: a rotated
    /// view of the same frame is a different embedding).
    pub orientation: Orientation,
    pub source_width: u32,
    pub source_height: u32,
    pub device: DeviceChoice,
    /// The project the request belongs to: its stored presentation index
    /// lets the frame fetch seek straight to the right keyframe. `None`
    /// still works, but seeks deep into a clip then decode from the start.
    pub project: Option<std::path::PathBuf>,
    /// Pose the box with a positive point at its centre (see
    /// [`centre_point_for_class`]); also enables the centre-coverage check.
    pub centre_point: bool,
}

/// Classes whose box centre lies on the object itself, so a prompt point
/// there is safe (and fixes hair-only masks on blurry faces). Not bicycles
/// or similar, whose box centre can be background.
pub fn centre_point_for_class(class: &str) -> bool {
    matches!(class, "face" | "plate")
}

/// A face or plate mask must cover at least this much of the middle of its
/// box (the central half in each dimension); less means the mask found
/// something around the object (hair around a face) and the box is kept.
pub const MIN_CENTRE_COVERAGE: f32 = 0.5;

/// A decoded, thresholded mask candidate in frame pixel space.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskCandidate {
    /// ROI origin and size within the frame (the candidate's pixel grid).
    pub roi_x: u32,
    pub roi_y: u32,
    pub width: u32,
    pub height: u32,
    /// Row-major boolean grid (`width × height`), true = masked pixel.
    pub data: Vec<bool>,
    /// The decoder's IoU prediction for this prompt.
    pub iou: f32,
    /// Fraction of the ROI the mask covers.
    pub coverage: f32,
    /// Display dimensions of the decoded frame (tight bounds are
    /// normalized against these).
    pub frame_width: u32,
    pub frame_height: u32,
    /// Wall-clock cost of the encoder+decoder work behind this candidate.
    pub inference_ms: u64,
}

impl MaskCandidate {
    /// An empty mask must never erase box redaction: the editor treats
    /// coverage below this as a failed probe and keeps the box.
    pub fn is_empty(&self) -> bool {
        self.coverage <= 0.01
    }

    /// Axis-aligned bounds of the set pixels, in ROI-local coordinates.
    pub fn tight_bounds(&self) -> Option<PixelRect> {
        let mut min_x = self.width as i32;
        let mut min_y = self.height as i32;
        let mut max_x = -1i32;
        let mut max_y = -1i32;
        for y in 0..self.height as usize {
            for x in 0..self.width as usize {
                if self.data[y * self.width as usize + x] {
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
                w: max_x - min_x + 1,
                h: max_y - min_y + 1,
            })
        }
    }

    /// The snap result: the mask's tight bounds in normalized display space
    /// (a tighter box — never a mask). None when the mask is empty.
    /// Fraction of the central half of `rect` (normalized display space)
    /// that the mask covers.
    pub fn centre_coverage(&self, rect: &NormalizedRect) -> f32 {
        let (fw, fh) = (self.frame_width as f32, self.frame_height as f32);
        let x0 = ((rect.x + rect.w * 0.25) * fw).floor().max(0.0) as i64;
        let y0 = ((rect.y + rect.h * 0.25) * fh).floor().max(0.0) as i64;
        let x1 = ((rect.x + rect.w * 0.75) * fw).ceil().min(fw) as i64;
        let y1 = ((rect.y + rect.h * 0.75) * fh).ceil().min(fh) as i64;
        let (mut total, mut set) = (0u64, 0u64);
        for y in y0..y1 {
            for x in x0..x1 {
                total += 1;
                let (mx, my) = (x - self.roi_x as i64, y - self.roi_y as i64);
                if mx >= 0
                    && my >= 0
                    && (mx as u32) < self.width
                    && (my as u32) < self.height
                    && self.data[(my as u32 * self.width + mx as u32) as usize]
                {
                    set += 1;
                }
            }
        }
        if total == 0 {
            1.0
        } else {
            set as f32 / total as f32
        }
    }

    /// Whether this candidate is acceptable for `request`: a centre-point
    /// (face/plate) mask must cover the middle of its box. Err explains why
    /// the box is kept instead.
    pub fn check_centre(&self, request: &MaskRefineRequest) -> Result<(), String> {
        if !request.centre_point {
            return Ok(());
        }
        let cov = self.centre_coverage(&request.rect);
        if cov < MIN_CENTRE_COVERAGE {
            return Err(format!(
                "mask leaves the middle of the box uncovered ({:.0}% covered) — keeping the box",
                cov * 100.0
            ));
        }
        Ok(())
    }

    pub fn tight_snap_box(&self) -> Option<NormalizedRect> {
        if self.is_empty() || self.frame_width == 0 || self.frame_height == 0 {
            return None;
        }
        let tight = self.tight_bounds()?;
        let fw = self.frame_width as f32;
        let fh = self.frame_height as f32;
        let x0 = (self.roi_x as f32 + tight.x as f32) / fw;
        let y0 = (self.roi_y as f32 + tight.y as f32) / fh;
        NormalizedRect::new(x0, y0, tight.w as f32 / fw, tight.h as f32 / fh).ok()
    }

    /// The exact accepted-mask bitmap for refine-to-mask: the candidate
    /// grid cropped to its tight bounds and stored with those bounds in
    /// frame pixel space. The full ROI grid is never packed against tight
    /// bounds (which would reject a valid mask or misplace it).
    pub fn to_roi_mask(&self) -> Option<RoiMask> {
        let tight = self.tight_bounds()?;
        let stride = RoiMask::stride(tight.w as u32) as usize;
        let mut packed = vec![0u8; stride * tight.h as usize];
        for ty in 0..tight.h as usize {
            for tx in 0..tight.w as usize {
                let sx = tight.x as usize + tx;
                let sy = tight.y as usize + ty;
                if self.data[sy * self.width as usize + sx] {
                    packed[ty * stride + tx / 8] |= 1 << (7 - (tx % 8));
                }
            }
        }
        let bounds = PixelRect::new(
            self.roi_x as i32 + tight.x,
            self.roi_y as i32 + tight.y,
            tight.w,
            tight.h,
        )
        .ok()?;
        RoiMask::new(bounds, packed).ok()
    }
}

/// A frame for a mask probe: shared from the canvas preview, or decoded.
pub enum MaskFrame {
    Shared(std::sync::Arc<crate::preview::PreviewPixels>),
    Decoded(blurcue_media::DecodedVideoFrame),
}

impl MaskFrame {
    pub fn view(&self) -> PixelView<'_> {
        match self {
            MaskFrame::Shared(px) => PixelView::new(&px.pixels, px.width, px.height, px.stride),
            MaskFrame::Decoded(f) => PixelView::new(
                f.pixels.as_slice(),
                f.pixels.width(),
                f.pixels.height(),
                f.pixels.stride(),
            ),
        }
    }
}

/// Where mask probes get their frames, kept warm across requests (one per
/// mask worker):
/// 1. the frame the canvas preview just decoded, when the request targets
///    it (the common case: masking the frame on screen) — no decode at all;
/// 2. otherwise a reader kept open per source with the project's stored
///    presentation index preloaded, so a seek lands on the right keyframe
///    instead of decoding forward from the start of the video.
#[derive(Default)]
pub struct MaskFrameSource {
    shared: Option<crate::frame_share::RecentRawFrame>,
    reader: Option<WarmReader>,
}

struct WarmReader {
    source: std::path::PathBuf,
    project: Option<std::path::PathBuf>,
    reader: SourceReader,
    /// Frames of the stored index preloaded into `reader`.
    preloaded: usize,
}

impl MaskFrameSource {
    pub fn new(shared: Option<crate::frame_share::RecentRawFrame>) -> Self {
        Self {
            shared,
            reader: None,
        }
    }

    /// Drop the open reader (project switch).
    pub fn reset(&mut self) {
        self.reader = None;
    }

    pub fn fetch(&mut self, request: &MaskRefineRequest) -> Result<MaskFrame, EngineError> {
        if let Some(px) = self
            .shared
            .as_ref()
            .and_then(|s| s.get(&request.fingerprint, request.frame.0))
            .filter(|px| px.width == request.source_width && px.height == request.source_height)
        {
            return Ok(MaskFrame::Shared(px));
        }
        let stale = self
            .reader
            .as_ref()
            .is_none_or(|w| w.source != request.source || w.project != request.project);
        if stale {
            let mut reader = SourceReader::open(&request.source)?;
            let preloaded = request.project.as_deref().map_or(0, |p| {
                crate::media_index::preload_stored_index(p, &mut reader)
            });
            self.reader = Some(WarmReader {
                source: request.source.clone(),
                project: request.project.clone(),
                reader,
                preloaded,
            });
        }
        let warm = self.reader.as_mut().expect("opened above");
        // The index is persisted shortly after a video is opened: pick it up
        // once it exists (or grows) instead of decoding from the start.
        if warm.preloaded <= request.frame.0 as usize
            && let Some(project) = &warm.project
        {
            warm.preloaded = crate::media_index::preload_stored_index(project, &mut warm.reader);
        }
        warm.reader.seek_presentation(request.frame)?;
        match warm.reader.next_video()? {
            Some(frame) if frame.index == request.frame => Ok(MaskFrame::Decoded(frame)),
            _ => {
                // Never probe a different frame than requested.
                self.reader = None;
                Err(EngineError::Media(
                    blurcue_media::MediaError::UnsupportedInput("frame missing".into()),
                ))
            }
        }
    }
}

/// Probe the mask for the box with a caller-owned session (a warm worker's
/// session: the embedding cache persists across prompts) and frame source.
/// The embedding is keyed by source identity + frame + transform + ACTUAL
/// CROP, so repeated prompts on the same frame — including different boxes
/// on the same crop — reuse it.
///
/// Small box prompts crop the ORIGINAL frame with context BEFORE encoding:
/// a 26-pixel plate inside a full 2560-wide frame is a few pixels in the
/// encoder's 512-grid (nothing to segment), while the same plate inside a
/// 192-pixel crop fills a healthy fraction of the grid. Large prompts keep
/// the full-frame embedding (one encode reused across boxes).
pub fn probe_mask_with(
    session: &mut EfficientSam,
    frames: &mut MaskFrameSource,
    request: &MaskRefineRequest,
) -> Result<MaskCandidate, EngineError> {
    let started = Instant::now();
    let frame = frames.fetch(request)?;
    let fetch_ms = started.elapsed().as_millis();
    let candidate = probe_mask_in_view(session, request, &frame.view())?;
    log::debug!(
        "mask probe frame {}: fetch {fetch_ms} ms ({}), total {} ms",
        request.frame.0,
        if matches!(frame, MaskFrame::Shared(_)) {
            "shared from preview"
        } else {
            "decoded"
        },
        started.elapsed().as_millis()
    );
    Ok(MaskCandidate {
        inference_ms: started.elapsed().as_millis() as u64,
        ..candidate
    })
}

/// One-off [`probe_mask_with`] with a fresh frame source.
pub fn probe_mask(
    session: &mut EfficientSam,
    request: &MaskRefineRequest,
) -> Result<MaskCandidate, EngineError> {
    probe_mask_with(session, &mut MaskFrameSource::new(None), request)
}

/// The probe body over an ALREADY-DECODED frame: shared by the one-off
/// request path and the batch refinement job (which decodes each frame
/// exactly once for every box on it).
pub fn probe_mask_in_view(
    session: &mut EfficientSam,
    request: &MaskRefineRequest,
    view: &PixelView,
) -> Result<MaskCandidate, EngineError> {
    let started = Instant::now();
    let width = view.width;
    let height = view.height;

    let box_px = PixelBox::new(
        request.rect.x * width as f32,
        request.rect.y * height as f32,
        request.rect.w * width as f32,
        request.rect.h * height as f32,
    )
    .clipped_to(width, height);

    // Small-prompt crop: the box with context, integer rect, clamped.
    let crop = snap_crop_rect(&box_px, width, height)
        .filter(|_| box_px.w.max(box_px.h) < SNAP_CROP_MAX_PROMPT_PX);
    let (encode_view, prompt_box, crop_key) = match &crop {
        Some(c) => {
            let offset = (c.y as usize) * (view.stride as usize) + (c.x as usize) * 3;
            let sub = PixelView::new(&view.data[offset..], c.w, c.h, view.stride);
            let translated = PixelBox::new(
                box_px.x - c.x as f32,
                box_px.y - c.y as f32,
                box_px.w,
                box_px.h,
            );
            (sub, translated, Some((c.x, c.y, c.w, c.h)))
        }
        None => (
            PixelView::new(view.data, view.width, view.height, view.stride),
            box_px,
            None,
        ),
    };

    let key = embedding_cache_key(
        &request.fingerprint,
        request.frame,
        request.orientation,
        request.source_width,
        request.source_height,
        blurcue_inference::segmentation::SEGMENTATION_PACK_REVISION,
        crop_key,
    );
    let out = session
        .mask_for_prompt(
            key,
            &encode_view,
            &prompt_box,
            if request.centre_point {
                blurcue_inference::segmentation::BoxPrompt::BoxWithCentre
            } else {
                blurcue_inference::segmentation::BoxPrompt::Box
            },
        )
        .map_err(EngineError::from)?;

    // ROI: the box grown slightly so the mask's soft edge is represented,
    // in the SAME pixel space the prompt used; mapped back to frame space
    // for the candidate (the mask grid itself is ROI-local).
    let grow_x = (prompt_box.w * 0.10).ceil().max(4.0);
    let grow_y = (prompt_box.h * 0.10).ceil().max(4.0);
    let roi_local = PixelBox::new(
        prompt_box.x - grow_x,
        prompt_box.y - grow_y,
        prompt_box.w + 2.0 * grow_x,
        prompt_box.h + 2.0 * grow_y,
    )
    .clipped_to(encode_view.width, encode_view.height);
    let (rw, rh, data) = out.roi_mask(roi_local);
    let (roi_x, roi_y) = match &crop {
        Some(c) => (roi_local.x + c.x as f32, roi_local.y + c.y as f32),
        None => (roi_local.x, roi_local.y),
    };
    let set = data.iter().filter(|&&b| b).count();
    let coverage = set as f32 / (rw * rh).max(1) as f32;
    Ok(MaskCandidate {
        roi_x: roi_x.round().max(0.0) as u32,
        roi_y: roi_y.round().max(0.0) as u32,
        width: rw,
        height: rh,
        data,
        iou: out.iou,
        coverage,
        frame_width: width,
        frame_height: height,
        inference_ms: started.elapsed().as_millis() as u64,
    })
}

/// A prompt box with max side below this (source pixels) uses the cropped
/// encode path — past this size the full-frame embedding carries enough
/// pixels for the encoder grid.
pub const SNAP_CROP_MAX_PROMPT_PX: f32 = 96.0;

/// The snap crop for a small prompt: a context square around the box,
/// `SNAP_CROP_CONTEXT_FACTOR ×` the box's max side, clamped to
/// [`SNAP_CROP_MIN_SIDE`, `SNAP_CROP_MAX_SIDE`] and to the frame. Returns
/// integer pixels; None is impossible for a clipped in-frame box.
pub const SNAP_CROP_CONTEXT_FACTOR: f32 = 6.0;
pub const SNAP_CROP_MIN_SIDE: u32 = 128;
pub const SNAP_CROP_MAX_SIDE: u32 = 512;

pub fn snap_crop_rect(box_px: &PixelBox, width: u32, height: u32) -> Option<SnapCrop> {
    let side = (box_px.w.max(box_px.h) * SNAP_CROP_CONTEXT_FACTOR)
        .clamp(SNAP_CROP_MIN_SIDE as f32, SNAP_CROP_MAX_SIDE as f32);
    let (bcx, bcy) = box_px.center();
    let x0 = ((bcx - side / 2.0).round().max(0.0)) as u32;
    let y0 = ((bcy - side / 2.0).round().max(0.0)) as u32;
    if x0 >= width || y0 >= height {
        return None;
    }
    let w = (side as u32).min(width - x0).max(1);
    let h = (side as u32).min(height - y0).max(1);
    Some(SnapCrop { x: x0, y: y0, w, h })
}

/// The integer crop rect used for a small-prompt encode (frame pixels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapCrop {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(width: u32, height: u32, set: impl Fn(u32, u32) -> bool) -> MaskCandidate {
        let data: Vec<bool> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| set(x, y))
            .collect();
        let set_count = data.iter().filter(|&&b| b).count();
        MaskCandidate {
            roi_x: 40,
            roi_y: 30,
            width,
            height,
            data,
            iou: 0.9,
            coverage: set_count as f32 / (width * height).max(1) as f32,
            frame_width: 60,
            frame_height: 50,
            inference_ms: 20,
        }
    }

    #[test]
    fn empty_mask_rule_is_enforced() {
        let c = candidate(4, 4, |_, _| false);
        assert!(c.is_empty());
        assert!(c.tight_snap_box().is_none());
        let c = candidate(4, 4, |x, y| x < 2 && y < 2);
        assert!(!c.is_empty());
    }

    #[test]
    fn tight_snap_box_is_exact() {
        // ROI at (40,30) 20x20; set pixels form a 6x4 block at ROI (3,2).
        let c = candidate(20, 20, |x, y| (3..9).contains(&x) && (2..6).contains(&y));
        let box_norm = c.tight_snap_box().expect("non-empty");
        // Tight bounds in frame pixels: (43, 32) size 6x4. Frame is 60x50.
        assert!((box_norm.x - 43.0 / 60.0).abs() < 1e-4, "{box_norm:?}");
        assert!((box_norm.y - 32.0 / 50.0).abs() < 1e-4, "{box_norm:?}");
        assert!((box_norm.w - 6.0 / 60.0).abs() < 1e-4, "{box_norm:?}");
        assert!((box_norm.h - 4.0 / 50.0).abs() < 1e-4, "{box_norm:?}");
    }

    #[test]
    fn roi_mask_repacks_to_exact_tight_bounds() {
        // Set pixels: a 3x2 block at ROI (2,1). Frame coords: (42,31).
        let c = candidate(10, 6, |x, y| (2..5).contains(&x) && (1..3).contains(&y));
        let mask = c.to_roi_mask().expect("mask");
        assert_eq!(
            (mask.bounds.x, mask.bounds.y, mask.bounds.w, mask.bounds.h),
            (42, 31, 3, 2),
            "bounds are the exact tight bounds in frame pixels"
        );
        // Every set pixel of the cropped bitmap decodes at its frame spot.
        let ones: usize = mask.data.iter().map(|b| b.count_ones() as usize).sum();
        assert_eq!(ones, 6, "six set pixels carried exactly (padding clear)");
        assert_eq!(mask.data.len(), RoiMask::stride(3) as usize * 2);
    }

    #[test]
    fn embedding_key_excludes_the_prompt_box() {
        let a = embedding_cache_key(
            "fp",
            blurcue_domain::FrameIndex(7),
            Orientation::Deg0,
            1920,
            1080,
            "efficientvit-sam-l0-onnx-v2",
            None,
        );
        // Same everything -> equal (deterministic).
        let b = embedding_cache_key(
            "fp",
            blurcue_domain::FrameIndex(7),
            Orientation::Deg0,
            1920,
            1080,
            "efficientvit-sam-l0-onnx-v2",
            None,
        );
        assert_eq!(a, b);
        // Different frame / transform / source -> different.
        let c = embedding_cache_key(
            "fp",
            blurcue_domain::FrameIndex(8),
            Orientation::Deg0,
            1920,
            1080,
            "efficientvit-sam-l0-onnx-v2",
            None,
        );
        let d = embedding_cache_key(
            "fp",
            blurcue_domain::FrameIndex(7),
            Orientation::Deg90,
            1920,
            1080,
            "efficientvit-sam-l0-onnx-v2",
            None,
        );
        let e = embedding_cache_key(
            "other",
            blurcue_domain::FrameIndex(7),
            Orientation::Deg0,
            1920,
            1080,
            "efficientvit-sam-l0-onnx-v2",
            None,
        );
        // A different crop of the same frame is a different embedding.
        let f = embedding_cache_key(
            "fp",
            blurcue_domain::FrameIndex(7),
            Orientation::Deg0,
            1920,
            1080,
            "efficientvit-sam-l0-onnx-v2",
            Some((100, 200, 256, 256)),
        );
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_ne!(a, e);
        assert_ne!(a, f);
    }

    #[test]
    fn snap_crop_gives_a_small_box_context() {
        // A 26x8 plate in a 2560x1440 frame: the crop is a context square
        // (>= 128, <= 512, 6x the box side), clamped to the frame, with the
        // box comfortably inside.
        let b = PixelBox::new(2290.0, 860.0, 26.0, 8.0);
        let c = snap_crop_rect(&b, 2560, 1440).expect("crop");
        assert_eq!((c.w, c.h), (156, 156), "6x the 26px box side");
        assert!(c.x + c.w <= 2560 && c.y + c.h <= 1440);
        let cx = c.x as f32 + c.w as f32 / 2.0;
        let cy = c.y as f32 + c.h as f32 / 2.0;
        assert!((cx - 2303.0).abs() < 2.0 && (cy - 864.0).abs() < 2.0);

        // Against the top-left corner: clamped, still non-degenerate.
        let b = PixelBox::new(0.0, 0.0, 40.0, 40.0);
        let c = snap_crop_rect(&b, 2560, 1440).expect("crop");
        assert_eq!((c.x, c.y), (0, 0));
        assert_eq!((c.w, c.h), (240, 240));
    }

    #[test]
    fn implausible_snaps_keep_the_drawn_box() {
        use crate::workers::plausible_snap;
        let drawn = NormalizedRect::new(0.5, 0.5, 0.02, 0.01).unwrap();
        // A reasonable tightening: accepted.
        let tight = NormalizedRect::new(0.502, 0.502, 0.016, 0.008).unwrap();
        assert!(plausible_snap(&drawn, &tight));
        // A sliver (area < 25% of the prompt): rejected.
        let sliver = NormalizedRect::new(0.505, 0.503, 0.006, 0.002).unwrap();
        assert!(!plausible_snap(&drawn, &sliver));
        // A candidate that drifted a full prompt-size away: rejected.
        let moved = NormalizedRect::new(0.525, 0.5, 0.02, 0.01).unwrap();
        assert!(!plausible_snap(&drawn, &moved));
    }

    fn request_for(rect: NormalizedRect, centre_point: bool) -> MaskRefineRequest {
        MaskRefineRequest {
            source: "clip.mp4".into(),
            fingerprint: "fp".into(),
            frame: blurcue_domain::FrameIndex(0),
            rect,
            orientation: Orientation::Deg0,
            source_width: 60,
            source_height: 50,
            device: DeviceChoice::Cpu,
            project: None,
            centre_point,
        }
    }

    #[test]
    fn centre_point_classes() {
        assert!(centre_point_for_class("face"));
        assert!(centre_point_for_class("plate"));
        for other in ["bicycle", "person", "vehicle", ""] {
            assert!(!centre_point_for_class(other), "{other}");
        }
    }

    #[test]
    fn a_mask_around_the_middle_of_a_face_box_is_rejected() {
        // ROI (40,30) 20x20 in a 60x50 frame; the box is exactly the ROI.
        let rect = NormalizedRect::new(40.0 / 60.0, 30.0 / 50.0, 20.0 / 60.0, 20.0 / 50.0).unwrap();
        let ring = candidate(20, 20, |x, y| {
            !(4..16).contains(&x) || !(4..16).contains(&y)
        });
        let full = candidate(20, 20, |_, _| true);
        assert!(ring.centre_coverage(&rect) < 0.05);
        assert!((full.centre_coverage(&rect) - 1.0).abs() < 1e-6);
        // Faces/plates: hair-only masks keep the box; good masks pass.
        let why = ring.check_centre(&request_for(rect, true)).unwrap_err();
        assert!(why.contains("keeping the box"), "{why}");
        assert!(full.check_centre(&request_for(rect, true)).is_ok());
        // Other classes are not judged by their centre.
        assert!(ring.check_centre(&request_for(rect, false)).is_ok());
    }
}
