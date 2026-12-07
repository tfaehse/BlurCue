//! Timeline: presentation-index ruler (never nominal-fps derived), track
//! lanes with anchor segments colored by origin, keyframe markers (human
//! and detector anchors — click a marker to jump to its true frame),
//! spans being recomputed by background retracks, uncertain-coverage bands
//! (passive amber — the approved concept has no review queue), suppressed
//! spans, playhead, click/drag-to-seek, wheel pan and zoom controls, and an
//! optional lazy thumbnail strip (see [`super::thumbnails`]).

use blurcue_domain::{Suppression, TrackId, TrackOrigin};
use egui::{Pos2, Rect, Sense, Stroke, Vec2};

use super::kit::{self, Icon};
use super::models::{LaneSegment, TimelineView};
use super::thumbnails::{self, ThumbPixels, ThumbnailCache};
use super::tokens::{self, Palette};

/// One lane (a track) as drawn on the timeline.
pub struct TrackLane {
    pub track_id: TrackId,
    pub class_name: String,
    pub origin: TrackOrigin,
    pub active: bool,
    pub segments: Vec<LaneSegment>,
}

/// One keyframe marker on a lane: a protected anchor (human or detector).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyframeMark {
    pub frame: u32,
    pub kind: KeyframeKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum KeyframeKind {
    /// Drawn or adjusted by a person (always wins).
    Human,
    /// Genuine class-matched detection above the recorded high threshold.
    Detector,
}

impl KeyframeKind {
    pub(crate) fn color(self, p: &Palette) -> egui::Color32 {
        match self {
            KeyframeKind::Human => p.keyframe_human,
            KeyframeKind::Detector => p.keyframe_detector,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            KeyframeKind::Human => "Drawn keyframe",
            KeyframeKind::Detector => "Detected keyframe",
        }
    }
}

/// One painted keyframe glyph on a lane, laid out by
/// [`layout_keyframe_glyphs`]. A glyph's `frame` is always the TRUE frame it
/// stands for — the layout never displaces a marker horizontally (the
/// concept's timestamp-preserving rule); crowded human keyframes stack
/// vertically at their shared ruler position instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkerGlyph {
    /// The true keyframe frame this glyph stands for (click/jump target and
    /// the tooltip's first frame).
    pub frame: u32,
    /// Last true frame this glyph covers (== `frame` except merged detector
    /// runs, whose tooltip names the covered range).
    pub last_frame: u32,
    pub kind: KeyframeKind,
    /// How many keyframe marks this glyph represents (merged detector runs).
    pub count: u32,
    /// Lane-local x of the glyph center (ruler-true position).
    pub dx: f32,
    /// Vertical offset from the lane center (stacked humans), negative up.
    pub dy: f32,
    /// Painted half-extent (5.0 → 12 px square; stacked humans shrink).
    pub size: f32,
}

/// Painted half-extent of a full-size marker (the MARKER_PX glyph bounds).
const MARKER_HALF: f32 = 5.0;
/// Vertical step between stacked human squares (rows are 20 px tall with a
/// 4 px gap; ±8 px stays inside the lane plus its breathing room).
const STACK_STEP: f32 = 4.0;

/// Vertical offset for the `level`-th human square in a crowded cluster.
/// The first square centers on the lane; the next climb upward, further
/// ones continue BELOW the center once the top is full — five squares stay
/// individually readable without any horizontal displacement.
fn stack_offset(level: usize) -> f32 {
    match level {
        0 => 0.0,
        1 => -STACK_STEP,
        2 => -2.0 * STACK_STEP,
        3 => STACK_STEP,
        4 => 2.0 * STACK_STEP,
        _ => 2.0 * STACK_STEP,
    }
}

/// Lay out a lane's keyframe marks into painted glyphs (pure; unit-tested).
///
/// - Detectors whose painted bounds overlap at the current zoom merge into
///   one diamond with a count (the first mark's frame is the glyph's
///   position and jump target; the tooltip names the covered range).
/// - Humans never merge and never move: each becomes its own square at its
///   exact ruler x, stacking vertically when a previous human is within one
///   glyph width.
///
/// Marks may arrive in any order; the result is sorted by frame. `x_of`
/// maps a frame to its lane-local x.
pub(crate) fn layout_keyframe_glyphs(
    marks: &[KeyframeMark],
    x_of: &mut dyn FnMut(u32) -> f32,
) -> Vec<MarkerGlyph> {
    let mut sorted: Vec<&KeyframeMark> = marks.iter().collect();
    sorted.sort_by_key(|m| m.frame);
    let mut glyphs: Vec<MarkerGlyph> = Vec::with_capacity(sorted.len());
    let mut last_detector_dx = f32::NEG_INFINITY;
    let mut human_run: Option<(f32, usize)> = None; // (previous human dx, cluster level)
    for mark in sorted {
        let dx = x_of(mark.frame);
        if mark.kind == KeyframeKind::Human {
            // A new cluster starts when the previous human is farther than
            // one glyph width away (or a detector glyph separated them).
            let level = match human_run {
                Some((prev_dx, level)) if (dx - prev_dx).abs() <= MARKER_HALF * 2.4 => level + 1,
                _ => 0,
            };
            human_run = Some((dx, level));
            glyphs.push(MarkerGlyph {
                frame: mark.frame,
                last_frame: mark.frame,
                kind: mark.kind,
                count: 1,
                dx,
                dy: stack_offset(level),
                size: if level == 0 { MARKER_HALF } else { 4.0 },
            });
            continue;
        }
        // Detectors: merge into the previous detector run while the painted
        // bounds overlap (centers within one glyph width). Any detector mark
        // also ends a human stack cluster.
        human_run = None;
        if last_detector_dx.is_finite() && (dx - last_detector_dx).abs() <= MARKER_HALF * 2.4 {
            if let Some(last) = glyphs.last_mut() {
                if last.kind == KeyframeKind::Detector {
                    last.count += 1;
                    last.last_frame = mark.frame;
                    last_detector_dx = dx;
                    continue;
                }
            }
        }
        last_detector_dx = dx;
        glyphs.push(MarkerGlyph {
            frame: mark.frame,
            last_frame: mark.frame,
            kind: mark.kind,
            count: 1,
            dx,
            dy: 0.0,
            size: MARKER_HALF,
        });
    }
    glyphs
}

pub struct TimelineData<'a> {
    pub frame_count: u64,
    pub playhead: u32,
    pub lanes: &'a [TrackLane],
    pub suppressions: &'a [Suppression],
    /// Track selected in the editor (lane highlighted).
    pub selected: Option<TrackId>,
    /// Protected keyframes per track (markers, click-to-seek).
    pub keyframes: &'a [(TrackId, Vec<KeyframeMark>)],
    /// Spans currently being recomputed by background retracks
    /// (track, inclusive range) — hatched bands.
    pub updating_spans: &'a [(TrackId, u64, (u32, u32))],
    /// Persisted stale-coverage spans (committed geometry predates the seed
    /// edit they depend on) — amber bands that survive a restart and block a
    /// reviewed export until retrack or undo resolves them.
    pub stale_spans: &'a [blurcue_domain::StaleSpan],
    /// Real PTS per presentation frame (ruler labels; None → frame indices).
    pub times: &'a [blurcue_domain::MediaTime],
}

#[derive(Clone, Debug, Default)]
pub struct TimelineState {
    pub view: Option<TimelineView>,
    /// First visible lane row (vertical lane scrolling; the selected track's
    /// lane is revealed by the app when the selection changes elsewhere).
    pub lane_scroll: usize,
    /// Last observed playhead so auto-follow only triggers when the playhead
    /// actually moves (never fighting manual Shift+wheel horizontal panning).
    pub last_playhead: Option<u32>,
    /// Lazy bounded thumbnail strip state. Disabled by default: the app opts
    /// in once the source is open and playback is usable, and drains the
    /// returned request intents each frame (see `ThumbState::drain_requests`).
    pub thumbs: ThumbState,
}

/// Thumbnail strip state owned by the app between frames.
#[derive(Clone)]
pub struct ThumbState {
    /// Off until the app enables it after playback is usable (the strip
    /// paints nothing while off — no behavior change for existing flows).
    pub enabled: bool,
    pub cache: ThumbnailCache,
    pub stride: u32,
    textures: std::collections::HashMap<u32, egui::TextureHandle>,
}

impl Default for ThumbState {
    /// `ThumbState::new()` — a derived Default would leave stride 0.
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ThumbState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThumbState")
            .field("enabled", &self.enabled)
            .field("cached", &self.cache.len())
            .field("stride", &self.stride)
            .field("textures", &self.textures.len())
            .finish()
    }
}

impl ThumbState {
    pub fn new() -> Self {
        Self {
            enabled: false,
            cache: ThumbnailCache::new(thumbnails::DEFAULT_CACHE_CAP),
            stride: thumbnails::DEFAULT_SLOT_STRIDE,
            textures: std::collections::HashMap::new(),
        }
    }

    /// Prunes stale request marks and plans the next bounded batch of lazy
    /// thumbnail requests for the visible window. The APP calls this once per
    /// frame and issues the returned slots through the engine facade; a lost
    /// reply self-heals via pruning (see module docs of `thumbnails`).
    pub fn drain_requests(
        &mut self,
        visible: (u32, u32),
        focus: u32,
        frame_count: u64,
    ) -> Vec<u32> {
        self.cache.prune_requested(visible, frame_count);
        thumbnails::plan_and_mark(
            &mut self.cache,
            visible,
            self.stride,
            focus,
            thumbnails::MAX_REQUESTS_PER_FRAME,
        )
    }

    /// Delivers a decoded slot. Any previous texture for the slot (and any
    /// slot evicted from the bounded cache) is dropped so GPU VRAM stays bounded.
    pub fn provide(&mut self, slot: u32, pixels: ThumbPixels) {
        self.textures.remove(&slot);
        for evicted in self.cache.insert(slot, pixels) {
            self.textures.remove(&evicted);
        }
    }

    /// A slot that failed to decode: stops retrying, keeps the placeholder.
    pub fn mark_unavailable(&mut self, slot: u32) {
        self.cache.mark_unavailable(slot);
    }

    /// Drops all thumbnails and textures (project/source switch).
    pub fn clear(&mut self) {
        self.cache.clear();
        self.textures.clear();
    }

    /// Texture for a slot, uploading from cached pixels on first use.
    fn texture_for(&mut self, ctx: &egui::Context, slot: u32) -> Option<&egui::TextureHandle> {
        if let std::collections::hash_map::Entry::Vacant(entry) = self.textures.entry(slot) {
            let pixels = self.cache.get(slot)?;
            let mut rgba = Vec::with_capacity(pixels.rgb.len() / 3 * 4);
            for px in pixels.rgb.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            let image = egui::ColorImage::from_rgba_unmultiplied(
                [pixels.width.max(1) as usize, pixels.height.max(1) as usize],
                &rgba,
            );
            let handle =
                ctx.load_texture(format!("timeline-thumb-{slot}"), image, Default::default());
            entry.insert(handle);
        }
        self.textures.get(&slot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TimelineAction {
    Seek(u32),
    /// Clicking a lane selects its track (the same selection everywhere).
    SelectTrack(TrackId),
    /// Clicking a keyframe glyph jumps to that keyframe's TRUE frame and
    /// selects its track (the glyph is the topmost hit target on its lane).
    KeyframeJump(u32, TrackId),
}

pub const RULER_H: f32 = 24.0;
pub const LANE_H: f32 = 20.0;
pub const LANE_GAP: f32 = 4.0;
/// The zoom controls at the right of the ruler: three 28 px buttons and
/// their gaps, with 8 px on each side.
const CONTROLS_W: f32 = tokens::CONTROL_H * 3.0 + tokens::SPACE_XS * 2.0 + tokens::SPACE_S * 2.0;
/// Height of the thumbnail strip band (between ruler and lanes) when enabled.
pub const THUMB_STRIP_H: f32 = 28.0;
/// Height of the legend row above the ruler (the lane color legend).
pub const LEGEND_H: f32 = 28.0;

/// How many lane rows the click hit-test considers: every row from the
/// scroll offset on — the pointer cannot reach rows the paint loop clipped
/// (they lie outside the panel band).
fn visible_lane_rows(total_lanes: usize) -> usize {
    total_lanes
}

/// The lanes slice from `first_row` on (pure).
fn lanes_slice<'a>(data: &TimelineData<'a>, first_row: usize) -> &'a [TrackLane] {
    data.lanes.get(first_row..).unwrap_or(&[])
}

/// The row (absolute, scroll offset included) under a pointer y — None
/// above the lanes band.
fn lane_row_at(y: f32, lanes_top: f32, visible_rows: usize) -> Option<usize> {
    if y < lanes_top {
        return None;
    }
    let row = ((y - lanes_top) / (LANE_H + LANE_GAP)).floor() as usize;
    (row < visible_rows).then_some(row)
}

/// Legend marks (shape + text encode state alongside color).
enum LegendMark {
    /// A human keyframe: an amber square.
    Human,
    /// A detector keyframe: a blue diamond.
    Detector,
    /// A run of boxes with this origin: a bar in the origin color.
    Origin(egui::Color32),
    /// Stale coverage: an amber-outlined band.
    Stale,
}

fn legend_item(ui: &mut egui::Ui, p: &Palette, label: &str, mark: LegendMark) {
    // This helper is laid out inside a right-to-left strip, so allocate the
    // label first (to the right) and the swatch second (to its left).
    ui.label(tokens::meta(label, p));
    let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let cx = rect.center();
    match mark {
        LegendMark::Human => {
            // The lane paints human keyframes as amber squares — the legend
            // uses the identical shape (shape AND color encode state).
            let square = Rect::from_center_size(cx, egui::vec2(8.0, 8.0));
            painter.rect_filled(square, 1.0, p.keyframe_human);
        }
        LegendMark::Detector => {
            let tri = vec![
                Pos2::new(cx.x, cx.y - 4.5),
                Pos2::new(cx.x + 4.5, cx.y),
                Pos2::new(cx.x, cx.y + 4.5),
                Pos2::new(cx.x - 4.5, cx.y),
            ];
            painter.add(egui::Shape::convex_polygon(
                tri,
                p.keyframe_detector,
                Stroke::NONE,
            ));
        }
        LegendMark::Origin(color) => {
            painter.rect_filled(
                Rect::from_center_size(cx, egui::vec2(12.0, 8.0)),
                2.0,
                color,
            );
        }
        LegendMark::Stale => {
            let band = Rect::from_center_size(cx, egui::vec2(12.0, 8.0));
            painter.rect_filled(band, 2.0, p.stale.gamma_multiply(0.35));
            painter.rect_stroke(
                band,
                2.0,
                Stroke::new(1.0, p.stale),
                egui::StrokeKind::Inside,
            );
        }
    }
    ui.add_space(tokens::SPACE_M);
}

/// Clamp a seek target into the valid presentation range.
pub fn clamp_seek(index: u32, frame_count: u64) -> u32 {
    if frame_count == 0 {
        0
    } else {
        index.min((frame_count - 1) as u32)
    }
}

/// Draw the timeline and process interaction.
pub fn show(
    ui: &mut egui::Ui,
    state: &mut TimelineState,
    p: &Palette,
    data: &TimelineData<'_>,
) -> Option<TimelineAction> {
    let available = ui.available_rect_before_wrap();

    // Legend row ("Timeline — ◆ Keyframe · hatch marks"),
    // consuming the top strip; the ruler/lanes fill the rest.
    let legend_rect = Rect::from_min_size(available.min, Vec2::new(available.width(), LEGEND_H));
    let mut legend = ui.new_child(egui::UiBuilder::new().max_rect(legend_rect));
    legend.horizontal(|l| {
        l.add_space(tokens::SPACE_M);
        l.label(tokens::medium_at("Timeline", tokens::TEXT_BODY));
        l.with_layout(egui::Layout::right_to_left(egui::Align::Center), |l| {
            l.add_space(tokens::SPACE_M);
            // RTL container: items render right-to-left, so append in
            // reverse priority — the row reads LTR "drawn ■ tracked ▬ …".
            // Every lane color is explained here, so each one means something.
            legend_item(l, p, "Stale: blocks export", LegendMark::Stale);
            legend_item(
                l,
                p,
                "Interpolated",
                LegendMark::Origin(tokens::ORIGIN_INTERPOLATED),
            );
            legend_item(
                l,
                p,
                "Recovered",
                LegendMark::Origin(tokens::ORIGIN_RECOVERED),
            );
            legend_item(
                l,
                p,
                "Tracked",
                LegendMark::Origin(tokens::ORIGIN_PROPAGATED),
            );
            legend_item(l, p, "Drawn", LegendMark::Origin(tokens::ORIGIN_MANUAL));
            legend_item(l, p, "Detector keyframe", LegendMark::Detector);
            legend_item(l, p, "Human keyframe", LegendMark::Human);
        });
    });
    let available = Rect::from_min_max(
        Pos2::new(available.min.x, available.min.y + LEGEND_H),
        available.max,
    );
    let width = (available.width() - CONTROLS_W).max(80.0);
    let lanes_area = Rect::from_min_size(available.min, Vec2::new(width, available.height()));
    let controls_rect = Rect::from_min_max(
        Pos2::new(available.right() - CONTROLS_W, available.min.y),
        available.max,
    );

    // Lazily init / clamp the view to the source length.
    let frames_visible = if data.frame_count > 0 {
        (data.frame_count as u32).clamp(
            TimelineView::MIN_FRAMES_VISIBLE,
            TimelineView::MAX_FRAMES_VISIBLE,
        )
    } else {
        TimelineView::MIN_FRAMES_VISIBLE
    };
    let view = state.view.unwrap_or(TimelineView::new(0, frames_visible));

    let response = ui.allocate_rect(lanes_area, Sense::click_and_drag());

    // The lanes band starts after the ruler and the optional thumbnail
    // strip (needed by the click hit-test below).
    let lanes_top = lanes_area.min.y
        + RULER_H
        + if state.thumbs.enabled {
            THUMB_STRIP_H
        } else {
            0.0
        };

    // --- interaction ---------------------------------------------------------
    let mut action: Option<TimelineAction> = None;
    let pointer = response.hover_pos();

    // Wheel over the lanes:
    // - Cmd/Ctrl+wheel zooms around cursor
    // - Shift+wheel pans horizontally
    // - Plain wheel scrolls track lanes vertically
    let scroll = ui.input(|i| i.raw_scroll_delta.y);
    let shift = ui.input(|i| i.modifiers.shift);
    let zoom_mod = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
    if scroll != 0.0 && response.hovered() {
        if zoom_mod {
            let factor = if scroll > 0.0 { 1.25 } else { 0.8 };
            let anchor = pointer
                .map(|pt| {
                    clamp_seek(
                        view.x_to_index(pt.x - lanes_area.min.x, width),
                        data.frame_count,
                    )
                })
                .unwrap_or(data.playhead);
            state.view = Some(view.zoom_around(factor, anchor));
        } else if shift {
            if width > 1.0 {
                let per_px = view.frames_visible as f32 / width;
                let delta = (-scroll * per_px * 0.5).round() as i64;
                state.view = Some(view.pan(delta));
            }
        } else {
            // One lane row (24 px) per 40 px of scroll.
            let rows = (-scroll / 40.0).round() as i64;
            let max = data.lanes.len().saturating_sub(1);
            state.lane_scroll = (state.lane_scroll as i64 + rows).clamp(0, max as i64) as usize;
        }
    }

    // A DRAG scrubs; a CLICK on a lane row selects its track (the same
    // selection the dock and canvas use); a click on the ruler strip
    // (above the lanes band) seeks. No dead zones, no stolen clicks.
    if response.dragged() || response.drag_started() {
        if let Some(p) = pointer {
            let x = p.x - lanes_area.min.x;
            let idx = clamp_seek(view.x_to_index(x, width), data.frame_count);
            action = Some(TimelineAction::Seek(idx));
        }
    } else if response.clicked() {
        if let Some(p) = pointer {
            if let Some(row) = lane_row_at(p.y, lanes_top, visible_lane_rows(data.lanes.len())) {
                if let Some(lane) = lanes_slice(data, state.lane_scroll).get(row) {
                    action = Some(TimelineAction::SelectTrack(lane.track_id));
                }
            }
            if action.is_none() && p.y < lanes_top {
                let x = p.x - lanes_area.min.x;
                let idx = clamp_seek(view.x_to_index(x, width), data.frame_count);
                action = Some(TimelineAction::Seek(idx));
            }
        }
    }

    // --- painting -------------------------------------------------------------
    let painter = ui.painter_at(lanes_area);
    painter.rect_filled(lanes_area, 2.0, p.surface);

    let lane_count = data.lanes.len();
    // Thumbnail strip (when enabled) sits between the ruler and the lanes.
    let strip_h = if state.thumbs.enabled {
        THUMB_STRIP_H
    } else {
        0.0
    };
    let strip = Rect::from_min_max(
        Pos2::new(lanes_area.min.x, lanes_area.min.y + RULER_H),
        Pos2::new(
            lanes_area.max.x,
            lanes_area.min.y + RULER_H + strip_h.max(0.0),
        ),
    );
    debug_assert!(
        (lanes_top - strip.bottom()).abs() < 0.5,
        "lanes_top hoist drift"
    );
    let lanes_bottom = lanes_area.min.y + available.height();
    let lane_band = Rect::from_min_max(
        Pos2::new(lanes_area.min.x, lanes_top),
        Pos2::new(lanes_area.max.x, lanes_bottom.max(lanes_top + 1.0)),
    );

    // Ruler.
    let ruler = Rect::from_min_max(
        lanes_area.min,
        Pos2::new(lanes_area.max.x, lanes_area.min.y + RULER_H),
    );
    painter.rect_filled(ruler, 2.0, p.panel);
    let step = view.tick_step();
    let first_tick = (view.first_index / step) * step;
    let mut tick = first_tick;
    let mut guard = 0;
    // Major ticks carry DISTINCT, ACCURATE time labels; when the zoom makes
    // adjacent labels collide, later labels are SKIPPED (the tick stays
    // drawn) — an overlapping label reads as noise, a sparse set of exact
    // labels reads as a timeline. Minor ticks are never labeled.
    let mut last_label_right = f32::NEG_INFINITY;
    let mut last_label_text = String::new();
    let label_gap = 8.0;
    while guard < 4096 {
        guard += 1;
        let x = view.index_to_x(tick, width);
        if x > width {
            break;
        }
        if x >= 0.0 {
            let tp = Pos2::new(lanes_area.min.x + x, ruler.bottom());
            painter.line_segment(
                [tp, Pos2::new(tp.x, ruler.bottom() - 6.0)],
                Stroke::new(1.0, p.text_faint),
            );
            let label = ruler_label(tick, data.times);
            let galley = painter.layout_no_wrap(
                label.clone(),
                egui::FontId::monospace(tokens::TEXT_META),
                p.text_muted,
            );
            let label_width = galley.size().x;
            let label_left = tp.x + tokens::SPACE_XS;
            let label_right = label_left + label_width;
            // Skip a label that would OVERLAP the previous one OR repeat its
            // exact text (distinct ticks rounding to the same string render
            // as one wrong timeline; a sparse set of distinct, accurate
            // labels reads as a timeline). The tick itself stays drawn.
            if label != last_label_text && label_left >= last_label_right + label_gap {
                kit::paint_text(&painter, label_left, ruler.center().y, galley, p.text_muted);
                last_label_right = label_right;
                last_label_text = label;
            }
        }
        tick += step;
        if tick > view.first_index + view.frames_visible {
            break;
        }
    }
    // Minor ticks.
    let minor = (step / 4).max(1);
    let mut t = (view.first_index / minor) * minor;
    let mut guard = 0;
    while guard < 8192 {
        guard += 1;
        let x = view.index_to_x(t, width);
        if x > width || t > view.first_index + view.frames_visible {
            break;
        }
        if x >= 0.0 && !t.is_multiple_of(step) {
            let tp = Pos2::new(lanes_area.min.x + x, ruler.bottom());
            painter.line_segment(
                [tp, Pos2::new(tp.x, ruler.bottom() - 3.0)],
                Stroke::new(1.0, p.divider),
            );
        }
        t += minor;
    }

    // Thumbnail strip: one bounded, lazily-loaded slot image per `stride`
    // presentation frames. Cached slots paint their texture; everything else
    // stays a quiet placeholder. Never blocks seek or playback: slot fetches
    // are intents drained by the app (`ThumbState::drain_requests`).
    if state.thumbs.enabled && strip.height() >= 8.0 {
        painter.rect_filled(strip, 2.0, p.panel);
        let slot_w = frames_to_px(state.thumbs.stride.max(1) as f32, view, width);
        let first_slot = thumbnails::slot_for_index(view.first_index, state.thumbs.stride);
        let mut slot = first_slot;
        let mut guard = 0usize;
        while guard < 4096 {
            guard += 1;
            let x0 = view.index_to_x(slot, width);
            if x0 > width {
                break;
            }
            let thumb_rect = Rect::from_min_max(
                Pos2::new(lanes_area.min.x + x0 + 0.5, strip.min.y + 1.0),
                Pos2::new(
                    (lanes_area.min.x + x0 + slot_w - 0.5).min(strip.max.x),
                    strip.max.y - 1.0,
                ),
            );
            if thumb_rect.width() >= 2.0
                && thumb_rect.height() >= 2.0
                && thumb_rect.max.x > lanes_area.min.x
                && thumb_rect.min.x < strip.max.x
            {
                match state.thumbs.texture_for(ui.ctx(), slot).map(|t| t.id()) {
                    Some(tex_id) => {
                        painter.image(
                            tex_id,
                            thumb_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }
                    None if !state.thumbs.cache.is_unavailable(slot) => {
                        painter.rect_filled(thumb_rect, 1.0, p.text_faint.gamma_multiply(0.10));
                    }
                    _ => {}
                }
            }
            slot = slot.saturating_add(state.thumbs.stride.max(1));
            if slot == 0 || slot > view.first_index.saturating_add(view.frames_visible) {
                break;
            }
        }
    }

    // Lanes (vertically scrollable: `lane_scroll` is the first visible
    // row; lower tracks are reached by wheel or by selection reveal).
    // A keyframe-glyph click observed while painting (the glyphs register
    // after the lane body, so a glyph is the topmost hit target): it jumps
    // to the glyph's true frame AND selects its track, taking precedence
    // over the lane's plain select below.
    let mut marker_jump: Option<(u32, TrackId)> = None;
    for (row, lane) in lanes_slice(data, state.lane_scroll).iter().enumerate() {
        let y0 = lanes_top + row as f32 * (LANE_H + LANE_GAP);
        if y0 > lanes_bottom {
            break;
        }
        let row_rect = Rect::from_min_max(
            Pos2::new(lanes_area.min.x, y0),
            Pos2::new(lanes_area.max.x, y0 + LANE_H),
        );
        let selected = data.selected.map(|s| s == lane.track_id).unwrap_or(false);
        // MUTE unselected lanes while a selection exists (the mockup: the
        // selected track and the playhead stand out): their background,
        // anchor segments and keyframe glyphs dim; uncertainty bands keep
        // full strength (they are warnings, not decoration).
        let muted = data.selected.is_some() && !selected;
        let bg = if selected {
            p.selection
        } else if muted {
            p.panel.gamma_multiply(0.75)
        } else {
            p.panel_elevated
        };
        painter.rect_filled(row_rect, tokens::RADIUS_XS, bg);

        // Suppressed spans for this track: gray hatched band.
        for s in data
            .suppressions
            .iter()
            .filter(|s| s.track == lane.track_id)
        {
            let x0 = view.index_to_x(s.from.0, width);
            let x1 = view.index_to_x(s.to.0, width) + frames_to_px(1.0, view, width);
            let band = Rect::from_min_max(
                Pos2::new(row_rect.min.x + x0.max(0.0), row_rect.min.y + 2.0),
                Pos2::new(row_rect.min.x + x1.min(width), row_rect.max.y - 2.0),
            );
            if band.width() > 0.0 {
                painter.rect_filled(band, 2.0, p.suppressed.gamma_multiply(0.30));
            }
        }

        // Spans being recomputed by a background retrack: cyan hatched band
        // (the last committed redaction stays visible while pending).
        for (_t, job, (lo, hi)) in data
            .updating_spans
            .iter()
            .filter(|(t, _, _)| *t == lane.track_id)
        {
            let x0 = view.index_to_x(*lo, width);
            let x1 = view.index_to_x(*hi, width) + frames_to_px(1.0, view, width);
            let band = Rect::from_min_max(
                Pos2::new(row_rect.min.x + x0.max(0.0), row_rect.min.y + 1.0),
                Pos2::new(row_rect.min.x + x1.min(width), row_rect.max.y - 1.0),
            );
            if band.width() > 0.0 {
                painter.rect_filled(band, 2.0, p.retrack_pending.gamma_multiply(0.25));
                painter.rect_stroke(
                    band,
                    2.0,
                    Stroke::new(1.0, p.retrack_pending),
                    egui::StrokeKind::Inside,
                );
                let _ = job;
            }
        }

        // Stale-coverage spans: amber band — the committed geometry here is
        // older than the seed edit it depends on (a cancelled, failed or
        // never-run retrack leaves these flagged; a reviewed export refuses
        // them until retrack or undo resolves the span).
        for s in data.stale_spans.iter().filter(|s| s.track == lane.track_id) {
            let x0 = view.index_to_x(s.from.0, width);
            let x1 = view.index_to_x(s.to.0, width) + frames_to_px(1.0, view, width);
            let band = Rect::from_min_max(
                Pos2::new(row_rect.min.x + x0.max(0.0), row_rect.min.y + 1.0),
                Pos2::new(row_rect.min.x + x1.min(width), row_rect.max.y - 1.0),
            );
            if band.width() > 0.0 {
                painter.rect_filled(band, 2.0, p.stale.gamma_multiply(0.28));
                painter.rect_stroke(
                    band,
                    2.0,
                    Stroke::new(1.0, p.stale),
                    egui::StrokeKind::Inside,
                );
            }
        }

        // Anchor segments colored by origin.
        for seg in &lane.segments {
            let x0 = view.index_to_x(seg.from, width);
            let x1 = view.index_to_x(seg.to, width) + frames_to_px(1.0, view, width);
            let seg_rect = Rect::from_min_max(
                Pos2::new(row_rect.min.x + x0.max(0.0), row_rect.min.y + 2.0),
                Pos2::new(row_rect.min.x + x1.min(width), row_rect.max.y - 2.0),
            );
            if seg_rect.width() > 0.5 && seg_rect.min.x < row_rect.max.x {
                let color = tokens::origin_color(seg.origin);
                let color = if muted {
                    color.gamma_multiply(0.42)
                } else {
                    color
                };
                painter.rect_filled(
                    seg_rect,
                    3.0,
                    color.gamma_multiply(if lane.active { 0.85 } else { 0.4 }),
                );
            }
        }

        // Keyframe markers: human = amber square, detector = blue diamond.
        // Detector marks whose PAINTED BOUNDS overlap at the current zoom
        // GROUP into one glyph with a count: the glyph is ~12 px wide, so at
        // the compact fixture's ~6.7 px/frame adjacent diamonds overlap and
        // nearly-identical diamonds read as noise — a grouped glyph with a
        // count reads as "many detector keyframes here". Zooming in past
        // one glyph width per frame separates them again.
        //
        // Humans are NEVER grouped and NEVER displaced horizontally: every
        // human keyframe is an individually drawn, individually clickable
        // square at ITS OWN ruler position. When several land within a glyph
        // width of each other they STACK VERTICALLY at that position (the
        // concept's timestamp-preserving presentation) instead of being
        // nudged sideways — a nudge moves the marker away from its frame.
        // Every glyph answers clicks (jump to that keyframe's frame); the
        // lane's own click (select track) yields to a marker click.
        let empty_marks: Vec<KeyframeMark> = Vec::new();
        let marks = data
            .keyframes
            .iter()
            .find(|(t, _)| *t == lane.track_id)
            .map(|(_, m)| m)
            .unwrap_or(&empty_marks);
        let glyphs = layout_keyframe_glyphs(marks, &mut |frame| {
            view.index_to_x(frame, width) + frames_to_px(0.5, view, width)
        });
        for glyph in glyphs {
            let cx = row_rect.min.x + glyph.dx;
            let cy = row_rect.center().y + glyph.dy;
            let half = glyph.size * 1.2;
            let color = glyph.kind.color(p);
            let color = if muted {
                color.gamma_multiply(0.42)
            } else {
                color
            };
            match glyph.kind {
                KeyframeKind::Human => {
                    let square = Rect::from_center_size(Pos2::new(cx, cy), Vec2::splat(half * 2.0));
                    painter.rect_filled(square, 1.5, color);
                    painter.rect_stroke(
                        square,
                        1.5,
                        Stroke::new(1.0, tokens::MARKER_OUTLINE),
                        egui::StrokeKind::Inside,
                    );
                }
                KeyframeKind::Detector => {
                    let diamond = vec![
                        Pos2::new(cx, cy - glyph.size),
                        Pos2::new(cx + glyph.size, cy),
                        Pos2::new(cx, cy + glyph.size),
                        Pos2::new(cx - glyph.size, cy),
                    ];
                    painter.add(egui::Shape::convex_polygon(
                        diamond,
                        color,
                        Stroke::new(1.0, tokens::MARKER_OUTLINE),
                    ));
                }
            }
            if glyph.count > 1 {
                // A merged run of detector keyframes: how many, in quiet mono.
                let count = painter.layout_no_wrap(
                    format!("×{}", glyph.count),
                    egui::FontId::monospace(tokens::TEXT_META),
                    p.text_faint,
                );
                kit::paint_text(
                    &painter,
                    cx + glyph.size + tokens::SPACE_XS,
                    cy,
                    count,
                    p.text_faint,
                );
            }
            // Direct pointer access: click a glyph to jump to its keyframe's
            // TRUE frame (keyboard [ / ] remain the fast path). Registered
            // after the lane body, so the glyph is the topmost hit target;
            // the lane click still selects when the pointer is off-glyph.
            let hit = Rect::from_center_size(
                Pos2::new(cx, cy),
                Vec2::new(MARKER_HALF * 2.4, MARKER_HALF * 2.4),
            );
            let tooltip = if glyph.count > 1 {
                format!(
                    "{}s at frames {}–{} ({} grouped). Click to jump ([ and ])",
                    glyph.kind.label(),
                    glyph.frame,
                    glyph.last_frame,
                    glyph.count
                )
            } else {
                format!(
                    "{} at frame {}. Click to jump ([ and ])",
                    glyph.kind.label(),
                    glyph.frame
                )
            };
            let resp = ui
                .interact(
                    hit,
                    egui::Id::new(("kf", lane.track_id.0, glyph.frame)),
                    Sense::click(),
                )
                .on_hover_text(tooltip);
            if resp.clicked() && marker_jump.is_none() {
                marker_jump = Some((glyph.frame, lane.track_id));
            }
        }

        // The class dot (the signature): every lane says what kind of object
        // it is, on a small backing so it reads over any run color.
        {
            let backing = Rect::from_center_size(
                Pos2::new(row_rect.left() + 10.0, row_rect.center().y),
                egui::Vec2::splat(12.0),
            );
            painter.rect_filled(backing, backing.height() / 2.0, bg);
            let mut dot = tokens::class_color(&lane.class_name, p);
            if muted {
                dot = dot.gamma_multiply(0.55);
            }
            painter.circle_filled(backing.center(), 4.0, dot);
        }

        // Lane label: the SELECTED lane always, the hovered lane when the
        // pointer is over it (dense footage first — 70 unlabeled rows stay
        // quiet until they matter). Manual tracks marked explicitly.
        let hovered_track = ui
            .input(|i| i.pointer.latest_pos())
            .and_then(|pos| lane_row_at(pos.y, lanes_top, visible_lane_rows(data.lanes.len())))
            .and_then(|row| lanes_slice(data, state.lane_scroll).get(row))
            .map(|l| l.track_id == lane.track_id)
            .unwrap_or(false);
        if selected || hovered_track {
            let origin_tag = if lane.origin == TrackOrigin::Manual {
                " (manual)"
            } else {
                ""
            };
            // Label on a small backing so it stays readable over any segment,
            // fully inside the lane (never clipped by the panel edge).
            let label = format!(
                "{}{}",
                super::models::format_track_label(&lane.class_name, lane.track_id),
                origin_tag
            );
            let ink = if selected { p.on_selection } else { p.text };
            let galley =
                painter.layout_no_wrap(label, egui::FontId::monospace(tokens::TEXT_META), ink);
            let label_size = galley.size();
            let label_rect = Rect::from_min_size(
                Pos2::new(
                    row_rect.min.x + 20.0,
                    row_rect.center().y - label_size.y / 2.0,
                ),
                label_size + egui::vec2(tokens::SPACE_S, 0.0),
            );
            let label_bg = if selected {
                p.selection
            } else {
                p.panel_elevated
            };
            painter.rect_filled(label_rect, tokens::RADIUS_XS, label_bg.gamma_multiply(0.92));
            kit::paint_text(
                &painter,
                row_rect.min.x + 24.0,
                row_rect.center().y,
                galley,
                ink,
            );
        }
    }

    // A marker click wins over the lane's plain select (the operator aimed
    // at a specific keyframe, not just the lane).
    if let Some((frame, track)) = marker_jump {
        action = Some(TimelineAction::KeyframeJump(
            clamp_seek(frame, data.frame_count),
            track,
        ));
    }

    // Playhead (auto-follow ONLY when the playhead moved since last frame, so
    // manual Shift+wheel horizontal panning isn't immediately snapped back).
    let playhead_moved = state.last_playhead != Some(data.playhead);
    state.last_playhead = Some(data.playhead);
    let total_frames = data.frame_count.min(u32::MAX as u64) as u32;
    let end_visible = view.first_index.saturating_add(view.frames_visible);
    if playhead_moved
        && total_frames > view.frames_visible
        && (data.playhead < view.first_index || data.playhead >= end_visible)
    {
        let target_first = data
            .playhead
            .saturating_sub(view.frames_visible / 4)
            .min(total_frames.saturating_sub(view.frames_visible));
        state.view = Some(TimelineView {
            first_index: target_first,
            frames_visible: view.frames_visible,
        });
    }
    let px = view.index_to_x(data.playhead, width) + frames_to_px(0.5, view, width);
    if px >= 0.0 && px <= width {
        let x = lanes_area.min.x + px;
        painter.line_segment(
            [
                Pos2::new(x, lanes_area.min.y),
                Pos2::new(x, lanes_area.max.y),
            ],
            Stroke::new(2.0, p.playhead),
        );
        // Marker triangle in the ruler.
        let tri = vec![
            Pos2::new(x - 5.0, ruler.min.y + 1.0),
            Pos2::new(x + 5.0, ruler.min.y + 1.0),
            Pos2::new(x, ruler.min.y + 9.0),
        ];
        painter.add(egui::Shape::convex_polygon(tri, p.playhead, Stroke::NONE));
    }

    // Empty-lane hint.
    if lane_count == 0 {
        let hint = painter.layout_no_wrap(
            "No objects yet. Draw a box on the video or run Auto-annotate.".to_owned(),
            egui::FontId::proportional(tokens::TEXT_BODY),
            p.text_faint,
        );
        let center = lane_band.center();
        kit::paint_text(
            &painter,
            center.x - hint.size().x / 2.0,
            center.y,
            hint,
            p.text_faint,
        );
    }

    // --- controls ---------------------------------------------------------------
    let mut controls_ui = ui.new_child(egui::UiBuilder::new().max_rect(controls_rect));
    let header_h = RULER_H
        + if state.thumbs.enabled {
            THUMB_STRIP_H
        } else {
            0.0
        };
    controls_ui.add_space(((header_h - tokens::CONTROL_H) / 2.0).max(0.0));
    controls_ui.horizontal(|h| {
        h.add_space(tokens::SPACE_S);
        h.spacing_mut().item_spacing.x = tokens::SPACE_XS;
        // Zoom anchors at the playhead; fit preserves the playhead and
        // selection (only the view window changes). Each button is named by
        // ACTION for assistive technology.
        if kit::icon_button(Icon::ZoomOut)
            .tooltip("Zoom out (anchored at the playhead)")
            .ui(h, p)
            .clicked()
        {
            state.view = Some(view.zoom_around(0.7, data.playhead));
        }
        if kit::icon_button(Icon::ZoomIn)
            .tooltip("Zoom in (anchored at the playhead)")
            .ui(h, p)
            .clicked()
        {
            state.view = Some(view.zoom_around(1.4, data.playhead));
        }
        if kit::icon_button(Icon::Fit)
            .tooltip("Fit the whole timeline (playhead and selection stay)")
            .ui(h, p)
            .clicked()
        {
            state.view = Some(TimelineView::new(
                0,
                frames_visible.max(TimelineView::MIN_FRAMES_VISIBLE),
            ));
        }
    });
    action
}

/// Ruler tick label: short media time (`0:05`) when the presentation index
/// has a real PTS, else the presentation index. Timing itself is never
/// derived from these labels.
fn ruler_label(tick: u32, times: &[blurcue_domain::MediaTime]) -> String {
    match times.get(tick as usize) {
        Some(mt) => {
            // Compact tick format: m:ss (hours prefixed when needed).
            let s = mt.seconds_f64().max(0.0);
            let total = (s * 1000.0).round() as u64;
            let sec = total / 1000;
            let (m, sec) = (sec / 60, sec % 60);
            let (h, m) = (m / 60, m % 60);
            if h > 0 {
                format!("{h}:{m:02}:{sec:02}")
            } else {
                format!("{m}:{sec:02}")
            }
        }
        None => format!("{tick}"),
    }
}

fn frames_to_px(frames: f32, view: TimelineView, width: f32) -> f32 {
    (frames * width / view.frames_visible.max(1) as f32).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seek_clamps_to_frame_count() {
        assert_eq!(clamp_seek(10, 600), 10);
        assert_eq!(clamp_seek(599, 600), 599);
        assert_eq!(clamp_seek(1000, 600), 599);
        assert_eq!(clamp_seek(0, 0), 0);
        assert_eq!(clamp_seek(100, 0), 0);
    }
    #[test]
    fn lane_hit_test_maps_pointer_rows_including_scroll() {
        let top = 100.0;
        // 24 px pitch: rows 0..N from the lanes band top.
        assert_eq!(lane_row_at(top - 1.0, top, 6), None, "above the band");
        assert_eq!(lane_row_at(top, top, 6), Some(0));
        assert_eq!(lane_row_at(top + 23.0, top, 6), Some(0));
        assert_eq!(lane_row_at(top + 24.0, top, 6), Some(1));
        assert_eq!(lane_row_at(top + 71.0, top, 6), Some(2));
        assert_eq!(lane_row_at(top + 72.0, top, 6), Some(3));
        assert_eq!(
            lane_row_at(top + 500.0, top, 6),
            None,
            "beyond the visible rows"
        );
    }

    #[test]
    fn lane_slice_scrolls_to_the_first_visible_row() {
        // lanes_slice (with the loop's per-row clip) is the scroll window.
        let lanes = vec![
            TrackLane {
                track_id: TrackId(1),
                class_name: "face".into(),
                origin: blurcue_domain::TrackOrigin::Detection,
                active: true,
                segments: vec![],
            },
            TrackLane {
                track_id: TrackId(2),
                class_name: "face".into(),
                origin: blurcue_domain::TrackOrigin::Detection,
                active: true,
                segments: vec![],
            },
            TrackLane {
                track_id: TrackId(3),
                class_name: "face".into(),
                origin: blurcue_domain::TrackOrigin::Detection,
                active: true,
                segments: vec![],
            },
        ];
        let data = TimelineData {
            frame_count: 100,
            playhead: 0,
            lanes: &lanes,
            suppressions: &[],
            selected: None,
            keyframes: &[],
            updating_spans: &[],
            stale_spans: &[],
            times: &[],
        };
        assert_eq!(lanes_slice(&data, 0)[0].track_id, TrackId(1));
        assert_eq!(lanes_slice(&data, 2)[0].track_id, TrackId(3));
        assert!(lanes_slice(&data, 9).is_empty(), "scrolled past the end");
    }

    /// 1 px per frame: a keyframe at frame f paints at x = f.
    fn x_per_frame() -> impl FnMut(u32) -> f32 {
        |f: u32| f as f32
    }

    fn human(f: u32) -> KeyframeMark {
        KeyframeMark {
            frame: f,
            kind: KeyframeKind::Human,
        }
    }
    fn detector(f: u32) -> KeyframeMark {
        KeyframeMark {
            frame: f,
            kind: KeyframeKind::Detector,
        }
    }

    #[test]
    fn human_markers_keep_their_true_positions() {
        // Two humans 100 frames apart, one 6 frames later (within a glyph
        // width): ALL dx values equal their frame's ruler x — the crowded
        // pair must stack vertically, never shift sideways.
        let glyphs =
            layout_keyframe_glyphs(&[human(50), human(150), human(156)], &mut x_per_frame());
        assert_eq!(glyphs.len(), 3);
        assert_eq!(glyphs[0].dx, 50.0);
        assert_eq!(glyphs[1].dx, 150.0);
        assert_eq!(glyphs[2].dx, 156.0, "no horizontal nudge");
        assert_eq!(glyphs[2].frame, 156);
        assert!(glyphs[1].dy == 0.0 && glyphs[2].dy < 0.0, "stacked apart");
        assert!(glyphs[2].size < glyphs[0].size, "stacked squares shrink");
    }

    #[test]
    fn separated_humans_share_the_lane_center() {
        let glyphs =
            layout_keyframe_glyphs(&[human(10), human(400), human(800)], &mut x_per_frame());
        assert!(glyphs.iter().all(|g| g.dy == 0.0 && g.count == 1));
    }

    #[test]
    fn crowded_humans_get_distinct_offsets() {
        // Six humans within a glyph width: five DISTINCT dy slots (stack up
        // two, down two, clamp the rest) at their own true x positions.
        let glyphs = layout_keyframe_glyphs(
            &[
                human(5),
                human(7),
                human(9),
                human(11),
                human(13),
                human(15),
            ],
            &mut x_per_frame(),
        );
        assert_eq!(glyphs.len(), 6);
        assert!(glyphs.iter().all(|g| g.dx == g.frame as f32));
        let mut dys: Vec<i32> = glyphs.iter().map(|g| (g.dy * 100.0) as i32).collect();
        dys.sort();
        dys.dedup();
        assert!(dys.len() >= 5, "five distinguishable stack slots: {dys:?}");
    }

    #[test]
    fn detector_runs_merge_with_count_and_range() {
        // 6.7 px/frame compact zoom: adjacent detectors merge into one
        // glyph anchored at the FIRST frame, counting up and naming range.
        let px_per_frame = 6.7;
        let mut x_of = |f: u32| f as f32 * px_per_frame;
        let glyphs = layout_keyframe_glyphs(
            &[detector(100), detector(101), detector(102), detector(130)],
            &mut x_of,
        );
        assert_eq!(glyphs.len(), 2);
        assert_eq!(glyphs[0].frame, 100);
        assert_eq!(glyphs[0].last_frame, 102);
        assert_eq!(glyphs[0].count, 3);
        assert_eq!(glyphs[1].frame, 130);
        assert_eq!(glyphs[1].count, 1);
    }

    #[test]
    fn detector_breaks_a_human_stack_cluster() {
        // h(100) h(103) d(104) h(106): the detector separates the human
        // clusters, so h(106) returns to the lane center — and the two
        // detector frames merge into one glyph.
        let glyphs = layout_keyframe_glyphs(
            &[human(100), human(103), detector(104), human(106)],
            &mut x_per_frame(),
        );
        assert_eq!(glyphs.len(), 4);
        assert_eq!(glyphs[1].dy, stack_offset(1));
        assert_eq!(glyphs[2].kind, KeyframeKind::Detector);
        assert_eq!(glyphs[2].count, 1, "a human after blocks the merge");
        assert_eq!(glyphs[3].dy, 0.0);
    }

    #[test]
    fn marks_are_sorted_into_frame_order() {
        let glyphs =
            layout_keyframe_glyphs(&[human(300), human(100), detector(200)], &mut x_per_frame());
        let frames: Vec<u32> = glyphs.iter().map(|g| g.frame).collect();
        assert_eq!(frames, vec![100, 200, 300]);
    }
}
