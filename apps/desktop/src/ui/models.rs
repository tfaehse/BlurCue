//! Shared UI model types and pure helper math, kept egui-light and unit
//! tested without a GPU: presentation-index timeline mapping, playback
//! advancement on real PTS deltas, PTS formatting, lane-segment building.

#[cfg(test)]
use blurcue_domain::FrameIndex;
use blurcue_domain::{
    MediaTime, Observation, ObservationOrigin, TrackId, TrackOrigin, TrackStatus,
};

use blurcue_engine::runtime::ImageReply;

// ---------------------------------------------------------------------------
// Timeline mapping: presentation index <-> pixel x
// ---------------------------------------------------------------------------

/// Visible window of the timeline in presentation-index space. All mapping is
/// presentation-index based; nominal fps is never involved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelineView {
    /// First presentation index visible at the left edge.
    pub first_index: u32,
    /// Number of presentation frames visible across the full width.
    pub frames_visible: u32,
}

impl TimelineView {
    pub const MIN_FRAMES_VISIBLE: u32 = 8;
    pub const MAX_FRAMES_VISIBLE: u32 = 1 << 22;

    pub fn new(first_index: u32, frames_visible: u32) -> Self {
        Self {
            first_index,
            frames_visible: frames_visible
                .clamp(Self::MIN_FRAMES_VISIBLE, Self::MAX_FRAMES_VISIBLE),
        }
    }

    /// Pixel x (within a widget `width_px` wide) for a presentation index.
    /// Values outside the window extrapolate (the caller clips).
    pub fn index_to_x(&self, index: u32, width_px: f32) -> f32 {
        let frames = (index as f64) - (self.first_index as f64);
        let scale = width_px.max(1.0) as f64 / self.frames_visible as f64;
        (frames * scale) as f32
    }

    /// Presentation index for pixel x (clamped into the visible window).
    pub fn x_to_index(&self, x: f32, width_px: f32) -> u32 {
        if width_px <= 0.0 {
            return self.first_index;
        }
        let frames = (x as f64) * (self.frames_visible as f64) / (width_px as f64);
        let idx = self.first_index as f64 + frames.floor();
        idx.clamp(
            self.first_index as f64,
            self.first_index as f64 + self.frames_visible as f64 - 1.0,
        ) as u32
    }

    /// Zoom by `factor` (>1 = more detail), keeping `anchor_index` fixed at
    /// its current screen position.
    pub fn zoom_around(&self, factor: f32, anchor_index: u32) -> TimelineView {
        let new_visible = ((self.frames_visible as f32 / factor).round() as u32)
            .clamp(Self::MIN_FRAMES_VISIBLE, Self::MAX_FRAMES_VISIBLE);
        // Keep the anchor at the same relative position within the window.
        let rel = if self.frames_visible > 1 {
            (anchor_index.saturating_sub(self.first_index)) as f32
                / (self.frames_visible - 1) as f32
        } else {
            0.0
        };
        let first = (anchor_index as f32) - rel * (new_visible as f32 - 1.0);
        Self::new((first.round() as i64).max(0) as u32, new_visible)
    }

    /// Shift the window by `delta` presentation frames (clamped at 0).
    pub fn pan(&self, delta: i64) -> TimelineView {
        let first = self.first_index as i64 + delta;
        Self::new(first.max(0) as u32, self.frames_visible)
    }

    /// Ruler tick step in presentation frames: a "nice" 1/2/5-decade value
    /// so labels stay readable at any zoom.
    pub fn tick_step(&self) -> u32 {
        let raw = self.frames_visible as f32 / 8.0;
        let mag = 10f32.powf(raw.max(1e-3).log10().floor());
        for m in [1.0, 2.0, 5.0, 10.0] {
            let candidate = mag * m;
            if raw <= candidate {
                return candidate.max(1.0) as u32;
            }
        }
        (mag * 10.0) as u32
    }
}

/// How many seconds of media the timeline shows when a project opens.
pub const DEFAULT_TIMELINE_SECONDS: f64 = 20.0;

/// Presentation frames covering the first `seconds` of media, measured on
/// real PTS (never nominal fps). The whole clip when it is shorter, or
/// while the index has not reached that far yet.
pub fn frames_for_seconds(times: &[MediaTime], frame_count: u64, seconds: f64) -> u32 {
    let whole = frame_count.min(u32::MAX as u64) as u32;
    let Some(first) = times.first() else {
        return whole;
    };
    let t0 = first.seconds_f64();
    let n = times.partition_point(|t| t.seconds_f64() - t0 < seconds);
    if n >= times.len() {
        whole
    } else {
        (n as u32).clamp(1, whole.max(1))
    }
}

/// A scrollbar thumb along a track `track_len` px long: `start` from the
/// track's beginning and `len`, for a window of `visible` units at `offset`
/// within `total` units (frames or lane rows). The thumb never shrinks
/// below `min_len` so it stays grabbable on long clips.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollThumb {
    pub start: f32,
    pub len: f32,
}

pub fn scroll_thumb(
    offset: f64,
    visible: f64,
    total: f64,
    track_len: f32,
    min_len: f32,
) -> ScrollThumb {
    if total <= visible || total <= 0.0 {
        return ScrollThumb {
            start: 0.0,
            len: track_len,
        };
    }
    let len = ((visible / total) as f32 * track_len).clamp(min_len.min(track_len), track_len);
    let travel = track_len - len;
    let frac = (offset / (total - visible)).clamp(0.0, 1.0) as f32;
    ScrollThumb {
        start: frac * travel,
        len,
    }
}

/// The window offset for a thumb whose start sits at `thumb_start` px
/// (inverse of [`scroll_thumb`]; clamped to the scrollable range).
pub fn scroll_offset_for(
    thumb_start: f32,
    thumb_len: f32,
    track_len: f32,
    visible: f64,
    total: f64,
) -> f64 {
    let travel = (track_len - thumb_len) as f64;
    let range = (total - visible).max(0.0);
    if travel <= 0.0 || range <= 0.0 {
        return 0.0;
    }
    ((thumb_start as f64 / travel).clamp(0.0, 1.0) * range).round()
}

// ---------------------------------------------------------------------------
// Lane segments (timeline track lanes)
// ---------------------------------------------------------------------------

/// One visual run of same-origin observations on a timeline lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneSegment {
    pub from: u32,
    pub to: u32,
    pub origin: ObservationOrigin,
}

/// Merge a track's observations (any order) into consecutive same-origin
/// runs, sorted by presentation index.
pub fn build_lane_segments(observations: &[Observation]) -> Vec<LaneSegment> {
    let mut sorted: Vec<(u32, ObservationOrigin)> = observations
        .iter()
        .map(|o| (o.frame.index.0, o.origin))
        .collect();
    sorted.sort_unstable_by_key(|(i, _)| *i);
    sorted.dedup_by(|a, b| a.0 == b.0);
    let mut segments: Vec<LaneSegment> = Vec::new();
    for (index, origin) in sorted {
        match segments.last_mut() {
            Some(seg) if seg.origin == origin && seg.to + 1 == index => seg.to = index,
            _ => segments.push(LaneSegment {
                from: index,
                to: index,
                origin,
            }),
        }
    }
    segments
}

/// Presentation-index span of a track's observations (None when empty).
pub fn track_span(observations: &[Observation]) -> Option<(u32, u32)> {
    let (mut lo, mut hi) = (u32::MAX, 0u32);
    for o in observations {
        lo = lo.min(o.frame.index.0);
        hi = hi.max(o.frame.index.0);
    }
    if lo == u32::MAX { None } else { Some((lo, hi)) }
}

// ---------------------------------------------------------------------------
// Playback advancement on real PTS deltas
// ---------------------------------------------------------------------------

/// Advance (or rewind) a presentation index by `delta_seconds` of media time,
/// using the actual PTS deltas between presented frames. Works for variable
/// frame rates; nominal fps is never used.
pub fn advance_index_by(current: u32, delta_seconds: f64, times: &[MediaTime]) -> u32 {
    if times.is_empty() {
        return current;
    }
    let last = times.len() as u32 - 1;
    let mut idx = current.min(last);
    if delta_seconds == 0.0 {
        return idx;
    }
    let mut remaining = delta_seconds.abs();
    while remaining > 0.0 {
        let step = match (idx, delta_seconds > 0.0) {
            (_, true) if idx >= last => break,
            (0, false) => break,
            (_, true) => {
                times[(idx + 1) as usize].seconds_f64() - times[idx as usize].seconds_f64()
            }
            (_, false) => {
                times[idx as usize].seconds_f64() - times[(idx - 1) as usize].seconds_f64()
            }
        };
        if step <= 0.0 {
            // Degenerate timestamps; move by exactly one frame to avoid stalls.
            idx = if delta_seconds > 0.0 {
                idx + 1
            } else {
                idx - 1
            };
        } else if step <= remaining + 1e-9 {
            // Tiny epsilon: successive f64 PTS conversions differ by ~1 ulp,
            // which must not stall an exact full-frame step.
            idx = if delta_seconds > 0.0 {
                idx + 1
            } else {
                idx - 1
            };
            remaining -= step;
        } else {
            break;
        }
    }
    idx
}

// ---------------------------------------------------------------------------
// Formatting (real PTS readouts)
// ---------------------------------------------------------------------------

/// `h:mm:ss.mmm` (or `m:ss.mmm` under an hour).
pub fn format_hms(seconds: f64) -> String {
    let s = seconds.max(0.0);
    let total_ms = (s * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let sec = total_s % 60;
    let min = (total_s / 60) % 60;
    let hour = total_s / 3600;
    if hour > 0 {
        format!("{hour}:{min:02}:{sec:02}.{ms:03}")
    } else {
        format!("{min}:{sec:02}.{ms:03}")
    }
}

/// Short digest display for receipts/diagnostics.
pub fn short_sha(sha: &str) -> String {
    sha.chars().take(12).collect()
}

/// `m:ss` elapsed-time readout for job rows — the timecode without its
/// milliseconds, so every time in the app reads the same way.
pub fn format_elapsed(seconds: f64) -> String {
    let s = seconds.max(0.0).floor() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

// ---------------------------------------------------------------------------
// Track identity labels ("Plate #17")
// ---------------------------------------------------------------------------

/// What a person calls the inference backend, from the identifier the
/// runtime reports ("CoreMLExecutionProvider" -> "CoreML").
pub fn friendly_provider(id: &str) -> String {
    let lower = id.to_ascii_lowercase();
    let known = [
        ("coreml", "CoreML"),
        ("cuda", "CUDA"),
        ("tensorrt", "TensorRT"),
        ("rocm", "ROCm"),
        ("dnnl", "oneDNN"),
        ("openvino", "OpenVINO"),
        ("xnnpack", "XNNPACK"),
        ("cpu", "CPU"),
    ];
    for (needle, name) in known {
        if lower.contains(needle) {
            return name.to_owned();
        }
    }
    id.to_owned()
}

/// The detector choices, worded the same everywhere they appear.
pub const DETECTOR_OPTIONS: [(&str, &str); 4] = [
    ("large-1280", "RF-DETR Large 1280 (ultra detail)"),
    ("large", "RF-DETR Large 704 (high accuracy)"),
    ("medium", "RF-DETR Medium 576 (balanced)"),
    ("nano", "RF-DETR Nano 384 (fastest)"),
];

/// A model pack's name from the signed catalog ("UETrack-B"), or its id
/// when the catalog does not know it. User-facing text never shows an id.
pub fn pack_title(pack_id: &str) -> String {
    crate::ui::model_delivery::catalog_pack_meta(pack_id)
        .map(|m| m.title)
        .unwrap_or_else(|| pack_id.to_owned())
}

/// Stable object label: "{Class} #{id}" with the project track ID, e.g.
/// "Plate #17". The class name is shown in sentence case (the class map
/// stores "plate"). The ID survives refinement, propagation, save and reopen.
pub fn format_track_label(class_name: &str, track_id: TrackId) -> String {
    format!("{} #{}", capitalize(class_name), track_id.0)
}

/// The first letter uppercase ("plate" -> "Plate").
pub fn capitalize(word: &str) -> String {
    let mut c = word.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Stale async result protection
// ---------------------------------------------------------------------------

/// Decide whether an image reply may paint: it must answer the LATEST issued
/// tag AND belong to the currently displayed frame. A stale async result is
/// dropped: a stale result must never paint.
pub fn accept_image_reply(
    latest_tag: u64,
    current_key: blurcue_domain::FrameKey,
    reply: &ImageReply,
) -> bool {
    reply.tag == latest_tag && reply.key == current_key
}

// Colors (class, canvas and origin) live in `tokens`.

// ---------------------------------------------------------------------------
// Track labels
// ---------------------------------------------------------------------------

/// Status text for a track: "active", or where and why it ended.
pub fn track_status_label(status: &TrackStatus) -> String {
    match status {
        TrackStatus::Active => "active".into(),
        TrackStatus::Ended { reason, last_frame } => {
            format!("ended at frame {} ({reason:?})", last_frame.0)
        }
    }
}

/// Track origin ("manual" / "detection"); shown capitalized.
pub fn track_origin_label(origin: TrackOrigin) -> &'static str {
    match origin {
        TrackOrigin::Manual => "manual",
        TrackOrigin::Detection => "detection",
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_window_is_twenty_seconds_of_real_time() {
        // 25 fps for 60 s: the first 20 s are 500 frames.
        let times: Vec<MediaTime> = (0..1500)
            .map(|i| MediaTime::new(i, blurcue_domain::Rational::new(1, 25)))
            .collect();
        assert_eq!(frames_for_seconds(&times, 1500, 20.0), 500);
        // A 10 s clip shows whole.
        assert_eq!(frames_for_seconds(&times[..250], 250, 20.0), 250);
        // Index still growing and short of 20 s: whole known clip.
        assert_eq!(frames_for_seconds(&times[..300], 1500, 20.0), 1500);
        assert_eq!(frames_for_seconds(&[], 90, 20.0), 90);
    }

    #[test]
    fn scroll_thumb_round_trips_and_keeps_a_minimum_size() {
        let t = scroll_thumb(0.0, 500.0, 1500.0, 300.0, 24.0);
        assert_eq!(
            t,
            ScrollThumb {
                start: 0.0,
                len: 100.0
            }
        );
        let end = scroll_thumb(1000.0, 500.0, 1500.0, 300.0, 24.0);
        assert_eq!(end.start, 200.0);
        assert_eq!(
            scroll_offset_for(end.start, end.len, 300.0, 500.0, 1500.0),
            1000.0
        );
        assert_eq!(scroll_offset_for(100.0, 100.0, 300.0, 500.0, 1500.0), 500.0);
        // A tiny window on a long clip still gets a grabbable thumb.
        let tiny = scroll_thumb(0.0, 10.0, 1_000_000.0, 300.0, 24.0);
        assert_eq!(tiny.len, 24.0);
        // Everything visible: the thumb fills the track.
        assert_eq!(scroll_thumb(0.0, 90.0, 90.0, 300.0, 24.0).len, 300.0);
    }

    use super::*;
    use blurcue_domain::{FrameKey, Rational, SourceId};
    use blurcue_engine::runtime::ImageKind;

    fn tb(den: i32) -> Rational {
        Rational::new(1, den)
    }

    fn cfr_times(count: usize, ticks_per_frame: i64, den: i32) -> Vec<MediaTime> {
        (0..count)
            .map(|i| MediaTime::new(i as i64 * ticks_per_frame, tb(den)))
            .collect()
    }

    #[test]
    fn timeline_mapping_roundtrip() {
        let view = TimelineView::new(100, 1000);
        let w = 800.0;
        for idx in [100u32, 150, 400, 1099] {
            let x = view.index_to_x(idx, w);
            assert_eq!(view.x_to_index(x, w), idx, "index {idx}");
        }
        // Pixel scale is linear.
        let x0 = view.index_to_x(100, w);
        let x1 = view.index_to_x(200, w);
        assert!((x1 - x0 - (w * 100.0 / 1000.0)).abs() < 1e-4);
        // Off-window positions extrapolate monotonically.
        assert!(view.index_to_x(50, w) < 0.0);
        assert!(view.index_to_x(1200, w) > w);
    }

    #[test]
    fn x_to_index_clamps_into_window() {
        let view = TimelineView::new(50, 100);
        assert_eq!(view.x_to_index(-100.0, 800.0), 50);
        assert_eq!(view.x_to_index(1000.0, 800.0), 149);
        assert_eq!(view.x_to_index(0.0, 0.0), 50, "zero width is safe");
    }

    #[test]
    fn zoom_keeps_anchor_and_clamps() {
        let view = TimelineView::new(0, 1000);
        let zoomed = view.zoom_around(2.0, 400);
        assert_eq!(zoomed.frames_visible, 500);
        // Anchor stays at its relative position (40% of window).
        let rel_before = 400.0 / 999.0;
        let rel_after = (400 - zoomed.first_index) as f32 / (zoomed.frames_visible - 1) as f32;
        assert!((rel_before - rel_after).abs() < 0.01);
        // Zoom limits.
        let max_zoom = view.zoom_around(1e9, 0);
        assert_eq!(max_zoom.frames_visible, TimelineView::MIN_FRAMES_VISIBLE);
        let min_zoom = view.zoom_around(1e-9, 0);
        assert_eq!(min_zoom.frames_visible, TimelineView::MAX_FRAMES_VISIBLE);
    }

    #[test]
    fn pan_clamps_at_zero() {
        let view = TimelineView::new(10, 100);
        assert_eq!(view.pan(-50).first_index, 0);
        assert_eq!(view.pan(5).first_index, 15);
    }

    #[test]
    fn tick_steps_are_nice_values() {
        assert_eq!(TimelineView::new(0, 16).tick_step(), 2);
        assert_eq!(TimelineView::new(0, 80).tick_step(), 10);
        assert_eq!(TimelineView::new(0, 8000).tick_step(), 1000);
        assert!(TimelineView::new(0, TimelineView::MIN_FRAMES_VISIBLE).tick_step() >= 1);
    }

    #[test]
    fn lane_segments_merge_consecutive_same_origin() {
        let mk = |i: u32, origin: ObservationOrigin| Observation {
            track: blurcue_domain::TrackId(1),
            frame: FrameKey::new(SourceId(1), FrameIndex(i)),
            rect: Default::default(),
            origin,
            score: None,
            mask: None,
            generation: 1,
            revision: blurcue_domain::RevisionId(0),
            anchor: None,
            anchor_criterion: None,
            extent: None,
        };
        let obs = vec![
            mk(12, ObservationOrigin::Detection),
            mk(10, ObservationOrigin::Detection),
            mk(11, ObservationOrigin::Detection),
            mk(20, ObservationOrigin::Recovery),
            mk(21, ObservationOrigin::Recovery),
            mk(30, ObservationOrigin::Manual),
        ];
        let segs = build_lane_segments(&obs);
        assert_eq!(
            segs,
            vec![
                LaneSegment {
                    from: 10,
                    to: 12,
                    origin: ObservationOrigin::Detection
                },
                LaneSegment {
                    from: 20,
                    to: 21,
                    origin: ObservationOrigin::Recovery
                },
                LaneSegment {
                    from: 30,
                    to: 30,
                    origin: ObservationOrigin::Manual
                },
            ]
        );
    }

    #[test]
    fn advance_uses_pts_deltas() {
        // 59.94 CFR: 1001 ticks of 1/60000 s per frame.
        let times = cfr_times(600, 1001, 60000);
        // Half a frame forward: stays.
        assert_eq!(advance_index_by(10, 0.008, &times), 10);
        // One full frame step (1001/60000 s).
        assert_eq!(advance_index_by(10, 1001.0 / 60000.0, &times), 11);
        // Ten frames.
        assert_eq!(advance_index_by(10, 10010.0 / 60000.0, &times), 20);
        // Backwards.
        assert_eq!(advance_index_by(10, -(1001.0 / 60000.0), &times), 9);
        // Clamps at both ends.
        assert_eq!(advance_index_by(0, -10.0, &times), 0);
        assert_eq!(advance_index_by(599, 10.0, &times), 599);
    }

    #[test]
    fn advance_handles_vfr() {
        // VFR: frames at 0, 1/60, 4/60, 5/60, 8/60, 12/60 s.
        let stamps = [0i64, 1000, 4000, 5000, 8000, 12000];
        let times: Vec<MediaTime> = stamps
            .iter()
            .map(|&p| MediaTime::new(p, tb(60000)))
            .collect();
        // Exactly one (irregular) step lands on the next frame.
        assert_eq!(advance_index_by(0, 1.0 / 60.0, &times), 1);
        // From 1/60, advancing 3/60 reaches 4/60 = frame 2 (nothing between).
        assert_eq!(advance_index_by(1, 3.0 / 60.0, &times), 2);
        // A sub-step shorter than the next gap stays.
        assert_eq!(advance_index_by(3, 1.0 / 60.0, &times), 3);
        // From 8/60, advancing 5/60 passes 12/60 and clamps at the end.
        assert_eq!(advance_index_by(4, 5.0 / 60.0, &times), 5);
    }

    #[test]
    fn format_helpers() {
        assert_eq!(format_hms(0.0), "0:00.000");
        assert_eq!(format_hms(65.5), "1:05.500");
        assert_eq!(format_hms(3661.25), "1:01:01.250");
    }

    #[test]
    fn stale_replies_are_rejected() {
        let key = FrameKey::new(SourceId(1), FrameIndex(3));
        let mk = |tag: u64, key: FrameKey| ImageReply {
            tag,
            key,
            kind: ImageKind::Raw,
            pixels: vec![],
            width: 0,
            height: 0,
            error: None,
            // Document identity fields added by the image-worker contract
            // (lane A); raw replies are revision-independent.
            document_id: String::new(),
            document_revision: 0,
        };
        // Right tag, right frame.
        assert!(accept_image_reply(7, key, &mk(7, key)));
        // Older tag: stale, dropped.
        assert!(!accept_image_reply(8, key, &mk(7, key)));
        // Newer tag than anything issued: also invalid.
        assert!(!accept_image_reply(8, key, &mk(9, key)));
        // Right tag, wrong frame (scrubbed away): dropped.
        let other = FrameKey::new(SourceId(1), FrameIndex(4));
        assert!(!accept_image_reply(8, key, &mk(8, other)));
    }

    #[test]
    fn track_label_format_is_class_and_id() {
        assert_eq!(format_track_label("Plate", TrackId(17)), "Plate #17");
        assert_eq!(format_track_label("Face", TrackId(3)), "Face #3");
        assert_eq!(format_track_label("vehicle", TrackId(1)), "Vehicle #1");
        assert_eq!(format_track_label("plate", TrackId(4)), "Plate #4");
    }

    #[test]
    fn elapsed_formatting_matches_the_timecode() {
        assert_eq!(format_elapsed(0.0), "0:00");
        assert_eq!(format_elapsed(5.9), "0:05");
        assert_eq!(format_elapsed(65.0), "1:05");
        assert_eq!(format_elapsed(600.0), "10:00");
        assert_eq!(format_elapsed(-3.0), "0:00");
        // The same instant reads the same in both, up to the milliseconds.
        assert_eq!(format_hms(65.0), "1:05.000");
    }

    #[test]
    fn provider_names_are_readable() {
        assert_eq!(friendly_provider("CoreMLExecutionProvider"), "CoreML");
        assert_eq!(friendly_provider("CPUExecutionProvider"), "CPU");
        assert_eq!(friendly_provider("CUDAExecutionProvider"), "CUDA");
        assert_eq!(friendly_provider("DnnlExecutionProvider"), "oneDNN");
        assert_eq!(friendly_provider("SomethingNew"), "SomethingNew");
    }
}
