//! Lazy bounded timeline thumbnails (track-editor plan §2).
//!
//! Design rules, all enforced here and unit tested without a GPU:
//!
//! * **Bounded**: the cache holds a fixed maximum number of entries; inserting
//!   beyond the bound evicts the OLDEST entry (insertion order, refreshed on
//!   re-insert). The requested set and the unavailable set are pruned with
//!   the visible window, so nothing grows with clip length.
//! * **Lazy**: thumbnails are only requested for slots currently (or soon)
//!   visible, at most `MAX_REQUESTS_PER_FRAME` per UI frame, nearest the
//!   playhead first. Requests are intents — this module never decodes.
//! * **Never blocks playback or seek**: everything is a pure, allocation-
//!   bounded state machine; a scroll/seek simply changes what is requested
//!   next frame. Lost replies self-heal: requested marks are pruned once a
//!   slot scrolls far out of view, so it is requested again on return.

// Part of this module (the request scheduler API) is exercised directly by
// unit tests alongside the timeline strip.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet, VecDeque};

/// Fixed maximum number of cached thumbnails (bounded working set).
pub const DEFAULT_CACHE_CAP: usize = 128;
/// One thumbnail slot per N presentation frames.
pub const DEFAULT_SLOT_STRIDE: u32 = 24;
/// Request intents issued per UI frame (bounded; never blocks the frame).
pub const MAX_REQUESTS_PER_FRAME: usize = 4;
/// Requested marks are pruned when a slot is this many widths away from the
/// visible window; a pruned slot can be requested again (lost-reply healing).
const PRUNE_WIDTHS: u32 = 3;

/// Decoded thumbnail pixels: RGB, `width * height * 3` bytes, display-
/// oriented (same pixel contract as `ImageReply`). RGBA conversion happens
/// at texture upload, only for slots actually visible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThumbPixels {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl ThumbPixels {
    /// Downscaled fill color for placeholder-free sizing checks in tests.
    pub fn solid(width: u32, height: u32, r: u8, g: u8, b: u8) -> Self {
        Self {
            rgb: vec![r, g, b]
                .into_iter()
                .cycle()
                .take(width as usize * height as usize * 3)
                .collect(),
            width,
            height,
        }
    }
}

/// Bounded FIFO thumbnail cache with request bookkeeping.
#[derive(Clone)]
pub struct ThumbnailCache {
    cap: usize,
    map: HashMap<u32, ThumbPixels>,
    /// Eviction order, oldest first. Mirrors `map` keys.
    order: VecDeque<u32>,
    requested: HashSet<u32>,
    unavailable: HashSet<u32>,
}

impl Default for ThumbnailCache {
    /// `ThumbnailCache::new(DEFAULT_CACHE_CAP)` — a derived Default would
    /// carry cap 0, which no insert can ever satisfy.
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_CAP)
    }
}

impl ThumbnailCache {
    /// A cache holding at most `cap` entries (at least 1).
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            map: HashMap::new(),
            order: VecDeque::new(),
            requested: HashSet::new(),
            unavailable: HashSet::new(),
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn get(&self, slot: u32) -> Option<&ThumbPixels> {
        self.map.get(&slot)
    }

    pub fn contains(&self, slot: u32) -> bool {
        self.map.contains_key(&slot)
    }

    /// Inserts (or refreshes) a slot. When at capacity, the OLDEST entry is
    /// evicted; returns any evicted slot IDs so callers can drop matching GPU
    /// textures without leaking VRAM.
    pub fn insert(&mut self, slot: u32, pixels: ThumbPixels) -> Vec<u32> {
        if self.map.insert(slot, pixels).is_some() {
            // Refresh of an existing slot: re-date it (len unchanged).
            self.touch(slot);
            return Vec::new();
        }
        // New slot: the invariant is len <= cap before, so len <= cap + 1
        // here; evict oldest entries until back within the bound.
        let mut evicted = Vec::new();
        while self.map.len() > self.cap {
            let oldest = self
                .order
                .pop_front()
                .expect("non-empty order tracks non-empty map");
            self.map.remove(&oldest);
            evicted.push(oldest);
        }
        self.order.push_back(slot);
        evicted
    }

    fn touch(&mut self, slot: u32) {
        if let Some(pos) = self.order.iter().position(|s| *s == slot) {
            self.order.remove(pos);
        }
        self.order.push_back(slot);
    }

    /// Marks a slot as requested this session (dedupes in-flight requests).
    pub fn mark_requested(&mut self, slot: u32) {
        self.requested.insert(slot);
    }

    pub fn is_requested(&self, slot: u32) -> bool {
        self.requested.contains(&slot)
    }

    /// A slot whose decode failed: never re-requested (a broken frame must
    /// not loop a failing decode forever). The thumbnail simply stays a
    /// placeholder.
    pub fn mark_unavailable(&mut self, slot: u32) {
        self.requested.remove(&slot);
        self.unavailable.insert(slot);
    }

    pub fn is_unavailable(&self, slot: u32) -> bool {
        self.unavailable.contains(&slot)
    }

    /// Drops requested marks outside `visible` (plus `PRUNE_WIDTHS` widths of
    /// margin). Called with the visible window each frame; bounds the set and
    /// heals lost replies.
    pub fn prune_requested(&mut self, visible: (u32, u32), frame_count: u64) {
        let span = visible.1.saturating_sub(visible.0).max(1);
        let lo = visible.0.saturating_sub(span * PRUNE_WIDTHS);
        let hi = visible
            .1
            .saturating_add(span * PRUNE_WIDTHS)
            .min(u32::MAX - 1);
        let hi = hi.min(frame_count.saturating_sub(1).min(u32::MAX as u64) as u32);
        self.requested.retain(|s| *s >= lo && *s <= hi);
    }

    /// Drops everything (project switch / source change).
    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.requested.clear();
        self.unavailable.clear();
    }
}

/// The presentation-index a slot represents (slot = first frame of the slot).
pub fn slot_for_index(index: u32, stride: u32) -> u32 {
    let stride = stride.max(1);
    index - (index % stride)
}

/// Slot stride for a zoom level: the largest power of two whose slot is at
/// most `target_px` wide (at least 1). Powers of two nest — every slot of a
/// coarser stride is also a slot of the finer ones — so thumbnails cached
/// at one zoom are reused at the next.
pub fn stride_for_zoom(frames_per_px: f32, target_px: f32) -> u32 {
    let frames = (frames_per_px * target_px).max(1.0);
    if !frames.is_finite() || frames >= (1u32 << 31) as f32 {
        return 1 << 31;
    }
    1 << (frames as u32).ilog2()
}

/// Texture coordinates that fill a `slot_aspect` (w/h) rect with an image
/// of `image_aspect` without stretching: the image is scaled to cover the
/// rect and the overflow is cropped evenly from both sides (film strip).
/// Returns `(u0, v0, u1, v1)`.
pub fn cover_uv(image_aspect: f32, slot_aspect: f32) -> (f32, f32, f32, f32) {
    if image_aspect <= 0.0 || slot_aspect <= 0.0 {
        return (0.0, 0.0, 1.0, 1.0);
    }
    if image_aspect > slot_aspect {
        let keep = slot_aspect / image_aspect;
        let u0 = (1.0 - keep) / 2.0;
        (u0, 0.0, u0 + keep, 1.0)
    } else {
        let keep = image_aspect / slot_aspect;
        let v0 = (1.0 - keep) / 2.0;
        (0.0, v0, 1.0, v0 + keep)
    }
}

/// Chooses which visible slots to request. Pure: returns at most
/// `max_batch` slot indices, nearest `focus` (the playhead) first, skipping
/// cached / already-requested / known-unavailable slots. The caller must
/// `mark_requested` what it issues (convenience: use `plan_and_mark`).
pub fn plan_requests(
    cache: &ThumbnailCache,
    visible: (u32, u32),
    stride: u32,
    focus: u32,
    max_batch: usize,
) -> Vec<u32> {
    if visible.1 < visible.0 {
        return Vec::new();
    }
    let stride = stride.max(1);
    let first = slot_for_index(visible.0, stride);
    let mut candidates: Vec<u32> = Vec::new();
    let mut slot = first;
    let mut guard = 0usize;
    while slot <= visible.1 && guard < 1 << 20 {
        guard += 1;
        if !cache.contains(slot) && !cache.is_requested(slot) && !cache.is_unavailable(slot) {
            candidates.push(slot);
        }
        slot = slot.saturating_add(stride);
        if slot == 0 {
            break;
        }
    }
    candidates.sort_by_key(|s| s.abs_diff(focus));
    candidates.truncate(max_batch.max(0));
    candidates
}

/// `plan_requests` + marks what it returns as requested.
pub fn plan_and_mark(
    cache: &mut ThumbnailCache,
    visible: (u32, u32),
    stride: u32,
    focus: u32,
    max_batch: usize,
) -> Vec<u32> {
    let slots = plan_requests(cache, visible, stride, focus, max_batch);
    for slot in &slots {
        cache.mark_requested(*slot);
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_follows_the_zoom_in_nesting_powers_of_two() {
        // 48 px target: 1 frame per px -> 32 (the largest power <= 48).
        assert_eq!(stride_for_zoom(1.0, 48.0), 32);
        assert_eq!(stride_for_zoom(0.5, 48.0), 16);
        // Zoomed in past one frame per slot: every frame is a slot.
        assert_eq!(stride_for_zoom(0.001, 48.0), 1);
        // Zoomed far out (15 min at 60 fps across 1400 px).
        assert_eq!(stride_for_zoom(54_000.0 / 1400.0, 48.0), 1024);
        // Nesting: slots of the coarser stride are slots of the finer one.
        assert_eq!(slot_for_index(1024, 32), 1024);
    }

    #[test]
    fn cover_crops_instead_of_stretching() {
        // A 16:9 image in a 4:1 slot keeps full width, crops top/bottom.
        let (u0, v0, u1, v1) = cover_uv(16.0 / 9.0, 4.0);
        assert_eq!((u0, u1), (0.0, 1.0));
        assert!((v1 - v0 - (16.0 / 9.0) / 4.0).abs() < 1e-6);
        assert!((v0 - (1.0 - (v1 - v0)) / 2.0).abs() < 1e-6, "centred");
        // ... and in a 1:1 slot keeps full height, crops the sides.
        let (u0, v0, u1, v1) = cover_uv(16.0 / 9.0, 1.0);
        assert_eq!((v0, v1), (0.0, 1.0));
        assert!((u1 - u0 - 9.0 / 16.0).abs() < 1e-6);
        // Same aspect: the whole image.
        assert_eq!(cover_uv(2.0, 2.0), (0.0, 0.0, 1.0, 1.0));
    }

    fn px(seed: u8) -> ThumbPixels {
        ThumbPixels::solid(4, 3, seed, seed, seed)
    }

    #[test]
    fn cache_is_bounded_and_evicts_oldest() {
        let mut cache = ThumbnailCache::new(4);
        for s in 0..6u32 {
            cache.insert(s, px(s as u8));
        }
        assert_eq!(cache.len(), 4, "fixed max entries");
        // Oldest two (0, 1) are gone; the newest four survive.
        assert!(!cache.contains(0) && !cache.contains(1));
        assert!(cache.contains(2) && cache.contains(5));
    }

    #[test]
    fn refresh_redates_and_capacity_never_shrinks_a_live_entry() {
        let mut cache = ThumbnailCache::new(3);
        for s in 0..3u32 {
            cache.insert(s, px(s as u8));
        }
        // Refreshing the oldest keeps it alive across a later insert.
        cache.insert(0, px(200));
        cache.insert(3, px(3));
        assert!(cache.contains(0), "refreshed entry must be re-dated");
        assert!(!cache.contains(1), "slot 1 is now the oldest and evicted");
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.get(0).map(|p| p.rgb[0]), Some(200));
    }

    #[test]
    fn cap_is_at_least_one() {
        let mut cache = ThumbnailCache::new(0);
        cache.insert(7, px(1));
        cache.insert(9, px(2));
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(9));
    }

    #[test]
    fn clear_resets_everything() {
        let mut cache = ThumbnailCache::new(8);
        cache.insert(1, px(1));
        cache.mark_requested(2);
        cache.mark_unavailable(3);
        cache.clear();
        assert!(cache.is_empty());
        assert!(!cache.is_requested(2));
        assert!(!cache.is_unavailable(3));
    }

    #[test]
    fn default_cache_and_thumb_state_are_usable() {
        // `TimelineState::default()` (used by app.rs) builds `ThumbState`
        // through `Default`; it must equal `new()` — bounded cache and the
        // documented stride, never cap 0 / stride 0.
        let mut cache = ThumbnailCache::default();
        assert_eq!(cache.cap(), DEFAULT_CACHE_CAP);
        for s in 0..(DEFAULT_CACHE_CAP + 8) as u32 {
            cache.insert(s, px(s as u8));
        }
        assert_eq!(cache.len(), DEFAULT_CACHE_CAP, "default cap is enforced");
        let st = crate::ui::timeline::ThumbState::default();
        assert_eq!(st.stride, DEFAULT_SLOT_STRIDE);
        assert_eq!(st.cache.cap(), DEFAULT_CACHE_CAP);
        assert!(!st.enabled);
    }

    #[test]
    fn slots_align_to_stride() {
        assert_eq!(slot_for_index(0, 24), 0);
        assert_eq!(slot_for_index(25, 24), 24);
        assert_eq!(slot_for_index(47, 24), 24);
        assert_eq!(slot_for_index(48, 24), 48);
        // Degenerate stride still works.
        assert_eq!(slot_for_index(5, 0), 5);
    }

    #[test]
    fn planning_is_lazy_bounded_and_focus_ordered() {
        let cache = ThumbnailCache::new(128);
        // Visible window 48..=96, stride 24 -> slots 48, 72, 96.
        let slots = plan_requests(&cache, (48, 96), 24, 0, MAX_REQUESTS_PER_FRAME);
        assert_eq!(slots, vec![48, 72, 96], "all visible slots requested");
        // Focus nearest the playhead first when the batch is smaller.
        let slots = plan_requests(&cache, (48, 960), 24, 500, 2);
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0], 504, "slot nearest the focus comes first");
        assert!(slots[1].abs_diff(500) >= slots[0].abs_diff(500));
    }

    #[test]
    fn planning_skips_cached_requested_and_unavailable() {
        let mut cache = ThumbnailCache::new(128);
        cache.insert(48, px(1));
        cache.mark_requested(72);
        cache.mark_unavailable(96);
        let slots = plan_and_mark(&mut cache, (48, 96), 24, 0, MAX_REQUESTS_PER_FRAME);
        assert!(
            slots.is_empty(),
            "nothing left to request in this window: {slots:?}"
        );
        // What was planned is marked, so the next plan is empty too. A fresh
        // window (slots 120 and 144, both <= visible.1) yields both.
        let again = plan_requests(&cache, (120, 144), 24, 0, MAX_REQUESTS_PER_FRAME);
        assert_eq!(again, vec![120, 144]);
    }

    #[test]
    fn pruning_bounds_requests_and_heals_lost_replies() {
        let mut cache = ThumbnailCache::new(128);
        // Window (0,100) -> span 100, prune margin 3*100 = 300.
        cache.mark_requested(350);
        cache.prune_requested((0, 100), 100_000);
        assert!(cache.is_requested(350), "within margin: still requested");
        // A lost reply for a far-outside slot must not wedge it forever:
        // once it is >3 window-widths out, the mark is dropped and the slot
        // is requested again on return.
        cache.mark_requested(10_000);
        cache.prune_requested((0, 100), 100_000);
        assert!(
            !cache.is_requested(10_000),
            "far-outside mark pruned; slot can be requested again"
        );
        // Unavailable marks survive pruning (never re-requested).
        cache.mark_unavailable(900_000);
        cache.prune_requested((0, 100), 100_000);
        assert!(cache.is_unavailable(900_000));
    }

    #[test]
    fn planning_stops_at_clip_end() {
        let mut cache = ThumbnailCache::new(128);
        let slots = plan_and_mark(&mut cache, (90, 200), 24, 100, MAX_REQUESTS_PER_FRAME);
        // First slot is 72 (covers the window start); candidates 72, 96, 120,
        // 144, 168, 192 ordered by distance to focus 100, truncated to the
        // batch bound.
        assert_eq!(slots, vec![96, 120, 72, 144], "batch bound applies");
        assert!(slots.len() <= MAX_REQUESTS_PER_FRAME);
        // u32 ceiling: no overflow at the end of a long clip.
        let slots = plan_requests(&cache, (u32::MAX - 30, u32::MAX - 1), 24, 0, 4);
        assert!(slots.len() <= 4);
    }
}
