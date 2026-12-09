//! Burned-in overlay detection: dashcam-style text (date, time, speed, GPS)
//! drawn into every frame at a fixed position.
//!
//! No model is involved. An overlay is found by two properties no scene
//! content shares:
//! 1. **It never moves.** Edges that sit at the same pixel in most of a set
//!    of frames sampled across the clip are static; the moving scene washes
//!    out of that map, leaving overlays (and static parts of the car such
//!    as the hood or dashboard).
//! 2. **It looks like text.** A short, wide strip dense with short vertical
//!    strokes. The hood is one long smooth curve and fails this test.
//!
//! Stacked lines (date over GPS) merge into one region. Regions are static
//! for the whole clip, so redacting one is a box held over every frame.

use std::path::Path;

use blurcue_domain::{FrameIndex, NormalizedRect};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::pipeline::CancelFlag;

/// Frames sampled across the clip.
pub const SAMPLE_FRAMES: u32 = 16;
/// Analysis resolution: frames are box-downscaled until the longer side is
/// at most this (overlay text stays several pixels tall).
const MAX_ANALYSIS_SIDE: u32 = 1280;
/// Luma gradient (0-255 scale, central difference) that counts as an edge.
const EDGE_THRESHOLD: i32 = 48;
/// A stroke is static when present in at least this share of samples.
const STATIC_SHARE: f32 = 0.7;
/// Changing digits are edges in at least this share of samples; used only
/// to grow an accepted line across them.
const ACTIVE_SHARE: f32 = 0.3;
/// The middle of the frame must be moving: at most this share of its edge
/// pixels may be static, or the clip is treated as a still scene.
const MAX_STATIC_SCENE_SHARE: f32 = 0.15;
/// Overlays sit in a band along the top or bottom of the frame.
const EDGE_BAND: f32 = 0.22;

/// One detected overlay region.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayRegion {
    /// Normalized display-space rectangle, padded around the text.
    pub rect: NormalizedRect,
    /// Text lines merged into this region.
    pub lines: u32,
}

/// Grayscale analysis frame (downscaled luma).
#[derive(Clone)]
pub struct LumaFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl LumaFrame {
    /// Downscale a packed RGB frame to luma at analysis resolution.
    pub fn from_rgb(rgb: &[u8], width: u32, height: u32, stride: u32) -> Self {
        let factor = width.max(height).div_ceil(MAX_ANALYSIS_SIDE).max(1);
        let (w, h) = (width / factor, height / factor);
        let mut data = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0u32;
                for dy in 0..factor {
                    let row = ((y * factor + dy) * stride) as usize;
                    for dx in 0..factor {
                        let o = row + ((x * factor + dx) * 3) as usize;
                        acc +=
                            77 * rgb[o] as u32 + 150 * rgb[o + 1] as u32 + 29 * rgb[o + 2] as u32;
                    }
                }
                data[(y * w + x) as usize] = (acc / (256 * factor * factor)) as u8;
            }
        }
        Self {
            width: w,
            height: h,
            data,
        }
    }
}

/// Sample frames across `video` and detect overlays. `project` (when given)
/// supplies the stored presentation index so each sample is a fast seek.
pub fn detect_overlays(
    video: &Path,
    project: Option<&Path>,
    cancel: &CancelFlag,
) -> Result<Vec<OverlayRegion>, EngineError> {
    let mut reader = SourceReader::open(video)?;
    let mut indexed = project.map_or(0, |p| {
        crate::media_index::preload_stored_index(p, &mut reader)
    });
    if indexed == 0 {
        // No stored index yet: build one (a fast container scan for camera
        // footage) so every sample is a keyframe seek, not a decode from the
        // start of the video.
        let times = crate::media_index::build_presentation_times(video, &mut |_, _| {}, cancel)?;
        if reader.preload_presentation_index(&times).is_ok() {
            indexed = times.len();
        }
    }
    let total = indexed as u32;
    let mut frames = Vec::new();
    for i in 0..SAMPLE_FRAMES {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        // Skip the first and last 5%: intros and fades.
        let n = if total > 1 {
            (total as f64 * (0.05 + 0.9 * (i as f64 + 0.5) / SAMPLE_FRAMES as f64)) as u32
        } else {
            i
        };
        if reader.seek_presentation(FrameIndex(n)).is_err() {
            break;
        }
        let Ok(Some(f)) = reader.next_video() else {
            break;
        };
        frames.push(LumaFrame::from_rgb(
            f.pixels.as_slice(),
            f.pixels.width(),
            f.pixels.height(),
            f.pixels.stride(),
        ));
    }
    Ok(detect_in_frames(&frames))
}

/// Detect overlays in already-sampled analysis frames (all the same size).
pub fn detect_in_frames(frames: &[LumaFrame]) -> Vec<OverlayRegion> {
    let Some(first) = frames.first() else {
        return Vec::new();
    };
    // Too few samples cannot separate a static overlay from a still scene.
    if frames.len() < 6 {
        return Vec::new();
    }
    let (w, h) = (first.width as usize, first.height as usize);
    if frames
        .iter()
        .any(|f| f.width as usize != w || f.height as usize != h)
        || w < 16
        || h < 16
    {
        return Vec::new();
    }
    let k = frames.len() as f32;

    // 1. Per pixel: in how many samples is there an edge, and in how many a
    // VERTICAL stroke (horizontal gradient dominates)? Characters are built
    // from vertical strokes; the hood and dashboard are mostly horizontal
    // contours, so the stroke map keeps them apart.
    let mut edge_count = vec![0u16; w * h];
    let mut stroke_count = vec![0u16; w * h];
    for f in frames {
        let d = &f.data;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let gx = (d[i + 1] as i32 - d[i - 1] as i32).abs();
                let gy = (d[i + w] as i32 - d[i - w] as i32).abs();
                if gx.max(gy) >= EDGE_THRESHOLD {
                    edge_count[i] += 1;
                    if gx >= gy {
                        stroke_count[i] += 1;
                    }
                }
            }
        }
    }
    let static_need = (k * STATIC_SHARE).ceil() as u16;
    // Static strokes: the fixed characters (units, separators, labels).
    let static_stroke: Vec<bool> = stroke_count.iter().map(|&c| c >= static_need).collect();
    // Active strokes: present often but not always (changing digits). Only
    // used to grow an already accepted line, never to start one.
    let active_need = (k * ACTIVE_SHARE).ceil() as u16;
    let active: Vec<bool> = stroke_count.iter().map(|&c| c >= active_need).collect();

    // A still camera makes the whole scene static: text in the scene (a
    // sign, a display) would then look exactly like a burned-in overlay.
    // Only a moving scene separates the two, so require one.
    let (mut mid_edges, mut mid_static) = (0u64, 0u64);
    for y in (h * 3 / 10)..(h * 7 / 10) {
        for x in (w / 10)..(w * 9 / 10) {
            let c = edge_count[y * w + x];
            if c > 0 {
                mid_edges += 1;
                if c >= static_need {
                    mid_static += 1;
                }
            }
        }
    }
    if mid_edges > 0 && (mid_static as f32) > MAX_STATIC_SCENE_SHARE * mid_edges as f32 {
        return Vec::new();
    }

    // 2. Fragments: static strokes joined horizontally within the bands.
    let band = ((h as f32) * EDGE_BAND) as usize;
    let in_band = |y: usize| y < band || y >= h - band;
    let gap = (w / 240).max(2);
    let mut joined = vec![false; w * h];
    for y in (0..h).filter(|&y| in_band(y)) {
        let mut last: Option<usize> = None;
        for x in 0..w {
            if static_stroke[y * w + x] {
                if let Some(l) = last
                    && x - l <= gap
                {
                    joined[y * w + l..=y * w + x].fill(true);
                }
                joined[y * w + x] = true;
                last = Some(x);
            }
        }
    }
    let fragments = components(&joined, w, h);

    // 3. Lines: fragments sharing their rows with small gaps between them.
    let mut lines: Vec<Bbox> = fragments
        .into_iter()
        .filter(|b| b.h() >= 3 && (b.h() as f32) <= h as f32 * 0.06)
        .collect();
    merge_while(&mut lines, |a, b| {
        let overlap = a.y1.min(b.y1).saturating_sub(a.y0.max(b.y0));
        overlap * 2 >= a.h().min(b.h()) && a.x_gap(b) <= 3 * a.h().max(b.h())
    });

    // 4. Keep text-like lines, then grow each across changing digits.
    let mut lines: Vec<Bbox> = lines
        .into_iter()
        .filter(|l| is_text_line(l, &static_stroke, w, h))
        .map(|l| grow_along_row(l, &active, w, h))
        .collect();

    // 5. Regions: stacked lines (date over GPS) and lines on one row.
    let mut counts: Vec<u32> = vec![1; lines.len()];
    loop {
        let mut merged = false;
        'outer: for a in 0..lines.len() {
            for b in a + 1..lines.len() {
                let (la, lb) = (lines[a], lines[b]);
                let line_h = la.h().max(lb.h());
                let same_row = la.y_gap(&lb) == 0 && la.x_gap(&lb) <= 2 * line_h;
                let stacked = la.x_gap(&lb) == 0 && la.y_gap(&lb) <= line_h;
                if same_row || stacked {
                    lines[a] = la.union(&lb);
                    counts[a] += counts[b];
                    lines.remove(b);
                    counts.remove(b);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }

    // 6. Pad and normalize.
    lines
        .into_iter()
        .zip(counts)
        .filter_map(|(b, n)| {
            let line_h = (b.h() as f32 / n as f32).max(1.0);
            let pad = (line_h * 0.4).ceil();
            let nx0 = (b.x0 as f32 - pad).max(0.0);
            let ny0 = (b.y0 as f32 - pad).max(0.0);
            let nx1 = (b.x1 as f32 + pad).min(w as f32);
            let ny1 = (b.y1 as f32 + pad).min(h as f32);
            NormalizedRect::new(
                nx0 / w as f32,
                ny0 / h as f32,
                (nx1 - nx0) / w as f32,
                (ny1 - ny0) / h as f32,
            )
            .ok()
            .map(|rect| OverlayRegion { rect, lines: n })
        })
        .collect()
}

/// Half-open pixel box `[x0, x1) x [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bbox {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Bbox {
    fn w(&self) -> usize {
        self.x1 - self.x0
    }
    fn h(&self) -> usize {
        self.y1 - self.y0
    }
    fn x_gap(&self, o: &Bbox) -> usize {
        o.x0.saturating_sub(self.x1)
            .max(self.x0.saturating_sub(o.x1))
    }
    fn y_gap(&self, o: &Bbox) -> usize {
        o.y0.saturating_sub(self.y1)
            .max(self.y0.saturating_sub(o.y1))
    }
    fn union(&self, o: &Bbox) -> Bbox {
        Bbox {
            x0: self.x0.min(o.x0),
            y0: self.y0.min(o.y0),
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
        }
    }
}

/// Merge pairs until no pair satisfies `joinable`.
fn merge_while(boxes: &mut Vec<Bbox>, joinable: impl Fn(&Bbox, &Bbox) -> bool) {
    loop {
        let mut merged = false;
        'outer: for a in 0..boxes.len() {
            for b in a + 1..boxes.len() {
                if joinable(&boxes[a], &boxes[b]) {
                    boxes[a] = boxes[a].union(&boxes[b]);
                    boxes.remove(b);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            return;
        }
    }
}

/// 4-connected component boxes of `mask`.
fn components(mask: &[bool], w: usize, h: usize) -> Vec<Bbox> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        let mut b = Bbox {
            x0: w,
            y0: h,
            x1: 0,
            y1: 0,
        };
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            b.x0 = b.x0.min(x);
            b.y0 = b.y0.min(y);
            b.x1 = b.x1.max(x + 1);
            b.y1 = b.y1.max(y + 1);
            let mut push = |j: usize| {
                if mask[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < w {
                push(i + 1);
            }
            if y > 0 {
                push(i - w);
            }
            if y + 1 < h {
                push(i + w);
            }
        }
        out.push(b);
    }
    out
}

/// Whether a line box holds characters rather than a static contour.
fn is_text_line(b: &Bbox, static_stroke: &[bool], w: usize, h: usize) -> bool {
    let (bw, bh) = (b.w(), b.h());
    // A line of characters: short and wide.
    if bh < 3 || bh as f32 > h as f32 * 0.06 || bw < bh * 3 || bw < 16 {
        return false;
    }
    let mut strokes = 0usize;
    for y in b.y0..b.y1 {
        strokes += static_stroke[y * w + b.x0..y * w + b.x1]
            .iter()
            .filter(|&&s| s)
            .count();
    }
    if (strokes as f32) / ((bw * bh) as f32) < 0.06 {
        return false;
    }
    // Many separate strokes along the line (a contour crosses once).
    let rows = [b.y0 + bh / 3, b.y0 + bh / 2, b.y0 + (2 * bh) / 3];
    let mut runs = 0usize;
    for &y in &rows {
        let mut inside = false;
        for x in b.x0..b.x1 {
            let s = static_stroke[y * w + x];
            if s && !inside {
                runs += 1;
            }
            inside = s;
        }
    }
    let runs_per_height = runs as f32 / rows.len() as f32 / (bw as f32 / bh as f32);
    runs_per_height >= 0.4
}

/// Extend a text line sideways across changing content (digits that are
/// strokes in some samples but not most), stopping at the first gap wider
/// than two line heights. A column only counts when the activity is
/// confined to the line's rows: a busy background (foliage, texture) is
/// just as active above and below the line and stops the growth there.
fn grow_along_row(mut b: Bbox, active: &[bool], w: usize, h: usize) -> Bbox {
    let reach = 2 * b.h();
    let (above0, below1) = (b.y0.saturating_sub(b.h()), (b.y1 + b.h()).min(h));
    let band_rows = (b.y0 - above0) + (below1 - b.y1);
    let column_text = |x: usize| {
        if !(b.y0..b.y1).any(|y| active[y * w + x]) {
            return false;
        }
        let outside = (above0..b.y0)
            .chain(b.y1..below1)
            .filter(|&y| active[y * w + x])
            .count();
        outside * 3 <= band_rows
    };
    loop {
        let found = (b.x1..(b.x1 + reach).min(w))
            .rev()
            .find(|&x| column_text(x));
        match found {
            Some(x) if x >= b.x1 => b.x1 = x + 1,
            _ => break,
        }
    }
    loop {
        let found = (b.x0.saturating_sub(reach)..b.x0).find(|&x| column_text(x));
        match found {
            Some(x) if x < b.x0 => b.x0 = x,
            _ => break,
        }
    }
    b
}

/// Class name of burned-in text tracks (added to a document's class map on
/// first use; not a detector class).
pub const OVERLAY_CLASS: &str = "text";
/// Label of the tracks [`redact_overlays`] creates.
pub const OVERLAY_LABEL: &str = "Burned-in text";

/// Whether tracks of `class_name` may be refined to masks or snapped.
/// Burned-in text keeps its box: SAM segments objects, and on a strip of
/// glyphs it returns ragged letter fragments that leave the text readable.
pub fn class_takes_masks(class_name: &str) -> bool {
    class_name != OVERLAY_CLASS
}

/// Redact `regions` for the whole clip as ONE undoable edit: per region a
/// manual "text" track at frame 0, held over every frame, labelled
/// [`OVERLAY_LABEL`]. Returns the created tracks.
pub fn redact_overlays(
    session: &mut crate::editor::EditorSession,
    regions: &[NormalizedRect],
    expected_base: blurcue_domain::RevisionId,
) -> Result<Vec<blurcue_domain::TrackId>, EngineError> {
    use blurcue_domain::{EditCommand, FrameKey, FrameSpan, SourceId, TrackId};
    if regions.is_empty() {
        return Ok(Vec::new());
    }
    let frames = session.frame_count(SourceId(1))?;
    if frames == 0 {
        return Err(EngineError::Job(
            "the video is still being indexed — try again in a moment".into(),
        ));
    }
    let class = session.ensure_class(OVERLAY_CLASS)?;
    let first = FrameKey::new(SourceId(1), FrameIndex(0));
    let span = FrameSpan::new(FrameIndex(0), FrameIndex(frames as u32 - 1));
    // Tracks created by one grouped edit get consecutive ids, so each
    // track's hold and label can name it in the same (single undo) group.
    let next = session.next_track_id()?.0;
    let expected: Vec<TrackId> = (0..regions.len() as u64)
        .map(|i| TrackId(next + i))
        .collect();
    let mut cmds = Vec::with_capacity(regions.len() * 3);
    for (rect, &track) in regions.iter().zip(&expected) {
        cmds.push(EditCommand::CreateManualTrack {
            frame: first,
            class,
            rect: *rect,
        });
        cmds.push(EditCommand::PropagateGeometry {
            track,
            anchor: first,
            span,
        });
        cmds.push(EditCommand::SetTrackLabel {
            track,
            label: OVERLAY_LABEL.into(),
        });
    }
    let outcome = session.apply_edits_grouped(cmds, expected_base)?;
    if outcome.created_tracks != expected {
        return Err(EngineError::Job(format!(
            "overlay tracks got ids {:?}, expected {expected:?}",
            outcome.created_tracks
        )));
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic clip: textured scene that shifts every frame, a static
    /// "hood" curve at the bottom, and a static text line top-left.
    fn synthetic(frames: usize, with_text: bool) -> Vec<LumaFrame> {
        let (w, h) = (640u32, 360u32);
        (0..frames)
            .map(|t| {
                let mut data = vec![0u8; (w * h) as usize];
                for y in 0..h {
                    for x in 0..w {
                        // Moving scene: diagonal texture shifted per frame.
                        let v = (((x + y + t as u32 * 37) / 9) % 2) * 90 + 60;
                        data[(y * w + x) as usize] = v as u8;
                    }
                }
                // Static hood: a smooth dark curve near the bottom.
                for x in 0..w {
                    let fx = x as f32 / w as f32 - 0.5;
                    let top = (h as f32 * 0.86 + 60.0 * fx * fx) as u32;
                    for y in top..h {
                        data[(y * w + x) as usize] = 10;
                    }
                }
                if with_text {
                    // Static text: 40 "characters" of vertical strokes.
                    for c in 0..40u32 {
                        for y in 12..24u32 {
                            for dx in [0u32, 1, 5, 6] {
                                data[(y * w + 10 + c * 8 + dx) as usize] = 250;
                            }
                        }
                    }
                }
                LumaFrame {
                    width: w,
                    height: h,
                    data,
                }
            })
            .collect()
    }

    #[test]
    fn finds_static_text_and_ignores_the_hood() {
        let found = detect_in_frames(&synthetic(16, true));
        assert_eq!(found.len(), 1, "{found:?}");
        let r = found[0].rect;
        // Text spans x 10..328, y 12..24 of 640x360.
        assert!(r.x < 10.0 / 640.0 && r.x + r.w > 328.0 / 640.0, "{r:?}");
        assert!(r.y < 12.0 / 360.0 && r.y + r.h > 24.0 / 360.0, "{r:?}");
        assert!(r.y + r.h < 0.15, "stays a strip at the top: {r:?}");
    }

    #[test]
    fn no_overlay_means_no_region() {
        assert!(detect_in_frames(&synthetic(16, false)).is_empty());
    }

    #[test]
    fn too_few_samples_detect_nothing() {
        assert!(detect_in_frames(&synthetic(3, true)).is_empty());
    }
}
