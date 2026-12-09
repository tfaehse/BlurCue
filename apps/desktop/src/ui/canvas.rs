//! Video canvas: display-space rendering of the decoded frame, zoom/pan,
//! selectable object boxes, draw-new-box tool, move/resize handles, per-shape
//! box-vs-mask styling. Nothing but the annotations is drawn over the
//! footage: the tool, the shape mode and the zoom are stated by the tool rail
//! and the transport bar, so the picture stays unobstructed. The one
//! exception is the DrawBox crosshair: a pair of full-frame guides that
//! follow the pointer only while that tool is active.
//!
//! All interaction math is pure and unit tested (hit testing, letterboxing,
//! drag-to-rect, corner resize). The egui widget only translates pointer
//! events into those pure functions and emits intent actions — state changes
//! go through the app and the Bridge, never directly into the document.

use blurcue_domain::{ClassId, ClassMap, NormalizedRect, ObservationOrigin, TrackId};
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};

use super::kit;
use super::mask_inspector::{self, MaskOverlay};
use super::models::format_track_label;
use super::tokens;

// ---------------------------------------------------------------------------
// Pure geometry + hit-testing math
// ---------------------------------------------------------------------------

/// A canvas corner (screen position of a box corner).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// Where a pointer hit landed on a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitZone {
    Body,
    Corner(Corner),
}

/// Result of hit-testing the frame content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub track: TrackId,
    pub zone: HitZone,
}

/// Letterboxed, centered rect that fits a `frame_w x frame_h` image into
/// `available` (display aspect preserved).
pub fn fit_frame_rect(available: Rect, frame_w: u32, frame_h: u32) -> Rect {
    if frame_w == 0 || frame_h == 0 || available.width() <= 0.0 || available.height() <= 0.0 {
        return Rect::from_min_size(available.min, Vec2::ZERO);
    }
    let scale = (available.width() / frame_w as f32).min(available.height() / frame_h as f32);
    let size = Vec2::new(frame_w as f32 * scale, frame_h as f32 * scale);
    Rect::from_center_size(available.center(), size)
}

/// Map a screen position to normalized display coordinates ([0,1]²).
/// Returns None when the point is outside the drawn frame.
pub fn screen_to_norm(p: Pos2, frame_rect: Rect) -> Option<(f32, f32)> {
    if !frame_rect.contains(p) || frame_rect.width() <= 0.0 || frame_rect.height() <= 0.0 {
        return None;
    }
    let nx = (p.x - frame_rect.min.x) / frame_rect.width();
    let ny = (p.y - frame_rect.min.y) / frame_rect.height();
    Some((nx, ny))
}

/// Map normalized display coordinates to a screen position.
pub fn norm_to_screen(norm: (f32, f32), frame_rect: Rect) -> Pos2 {
    Pos2::new(
        frame_rect.min.x + norm.0 * frame_rect.width(),
        frame_rect.min.y + norm.1 * frame_rect.height(),
    )
}

/// Convert a handle radius in pixels to normalized units for a frame rect.
pub fn handle_size_norm(handle_px: f32, frame_rect: Rect) -> f32 {
    (handle_px / frame_rect.width().max(1.0)).min(0.5)
}

fn corner_point(rect: NormalizedRect, corner: Corner) -> (f32, f32) {
    match corner {
        Corner::TopLeft => (rect.x, rect.y),
        Corner::TopRight => (rect.right(), rect.y),
        Corner::BottomLeft => (rect.x, rect.bottom()),
        Corner::BottomRight => (rect.right(), rect.bottom()),
    }
}

/// Hit-test a normalized point against the frame's boxes. Corner handles win
/// over box bodies; among bodies the SMALLEST containing rect wins so that
/// repeated editing of one object on a crowded frame cannot grab a neighbor.
pub fn hit_test(
    point: (f32, f32),
    rects: &[(TrackId, NormalizedRect)],
    handle_norm: f32,
) -> Option<Hit> {
    // Corner handles (half-size square around each corner).
    let mut corner_hit: Option<(TrackId, Corner, f32)> = None;
    for (track, rect) in rects {
        for corner in [
            Corner::TopLeft,
            Corner::TopRight,
            Corner::BottomLeft,
            Corner::BottomRight,
        ] {
            let (cx, cy) = corner_point(*rect, corner);
            let dx = (point.0 - cx).abs();
            let dy = (point.1 - cy).abs();
            if dx <= handle_norm && dy <= handle_norm {
                let area = rect.area();
                if corner_hit.map(|(_, _, a)| area < a).unwrap_or(true) {
                    corner_hit = Some((*track, corner, area));
                }
            }
        }
    }
    if let Some((track, corner, _)) = corner_hit {
        return Some(Hit {
            track,
            zone: HitZone::Corner(corner),
        });
    }
    // Bodies: smallest containing rect wins.
    let mut body: Option<(TrackId, f32)> = None;
    for (track, rect) in rects {
        let inside = point.0 >= rect.x
            && point.0 <= rect.right()
            && point.1 >= rect.y
            && point.1 <= rect.bottom();
        if inside && body.map(|(_, a)| rect.area() < a).unwrap_or(true) {
            body = Some((*track, rect.area()));
        }
    }
    body.map(|(track, _)| Hit {
        track,
        zone: HitZone::Body,
    })
}

/// Rect spanned by a drag from `start` to `end` (normalized), clamped to the
/// unit square.
pub fn rect_from_drag(start: (f32, f32), end: (f32, f32)) -> NormalizedRect {
    let x0 = start.0.clamp(0.0, 1.0);
    let y0 = start.1.clamp(0.0, 1.0);
    let x1 = end.0.clamp(0.0, 1.0);
    let y1 = end.1.clamp(0.0, 1.0);
    NormalizedRect::new(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs())
        .expect("drag rect components finite and non-negative")
}

/// Move one corner of `rect` to `point` (normalized), keeping the opposite
/// corner fixed and enforcing `min` extents. Clamped to the unit square.
pub fn resize_rect(
    rect: NormalizedRect,
    corner: Corner,
    point: (f32, f32),
    min: f32,
) -> NormalizedRect {
    let min = min.max(0.0);
    let px = point.0.clamp(0.0, 1.0);
    let py = point.1.clamp(0.0, 1.0);
    let (x, y, right, bottom) = match corner {
        Corner::TopLeft => (
            px.min(rect.right() - min).max(0.0),
            py.min(rect.bottom() - min).max(0.0),
            rect.right(),
            rect.bottom(),
        ),
        Corner::TopRight => (
            rect.x,
            py.min(rect.bottom() - min).max(0.0),
            px.max(rect.x + min).min(1.0),
            rect.bottom(),
        ),
        Corner::BottomLeft => (
            px.min(rect.right() - min).max(0.0),
            rect.y,
            rect.right(),
            py.max(rect.y + min).min(1.0),
        ),
        Corner::BottomRight => (
            rect.x,
            rect.y,
            px.max(rect.x + min).min(1.0),
            py.max(rect.y + min).min(1.0),
        ),
    };
    NormalizedRect::new(x, y, (right - x).max(min), (bottom - y).max(min))
        .expect("resize components finite and non-negative")
}

/// Move a rect so its center follows `new_center` (normalized), clamped so
/// the rect stays inside the unit square.
pub fn move_rect(rect: NormalizedRect, new_center: (f32, f32)) -> NormalizedRect {
    let (cx, cy) = rect.center();
    let half_w = rect.w / 2.0;
    let half_h = rect.h / 2.0;
    let x = (new_center.0 - half_w).clamp(0.0, 1.0 - rect.w.min(1.0));
    let y = (new_center.1 - half_h).clamp(0.0, 1.0 - rect.h.min(1.0));
    let _ = (cx, cy);
    NormalizedRect::new(x, y, rect.w, rect.h).expect("move keeps finite components")
}

/// True when a dragged rect is big enough to commit (filters stray clicks).
pub fn drag_rect_is_big_enough(rect: NormalizedRect, min_norm: f32) -> bool {
    rect.w >= min_norm && rect.h >= min_norm
}

/// The DrawBox crosshair: a vertical and a horizontal guide through the
/// pointer, each spanning the WHOLE drawn frame, so the eye can carry the
/// cursor's column and row out to any object edge (the labelling-tool
/// standard). `None` in every other tool.
pub fn crosshair_lines(
    tool: Tool,
    pointer_norm: (f32, f32),
    frame_rect: Rect,
) -> Option<[(Pos2, Pos2); 2]> {
    if tool != Tool::DrawBox {
        return None;
    }
    let p = norm_to_screen(pointer_norm, frame_rect);
    Some([
        (
            Pos2::new(p.x, frame_rect.top()),
            Pos2::new(p.x, frame_rect.bottom()),
        ),
        (
            Pos2::new(frame_rect.left(), p.y),
            Pos2::new(frame_rect.right(), p.y),
        ),
    ])
}

// ---------------------------------------------------------------------------
// Widget state + actions
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Select,
    DrawBox,
}

/// Pan/zoom/tool state owned by the app between frames.
#[derive(Clone, Debug, Default)]
pub struct CanvasState {
    pub tool: Tool,
    /// Zoom factor; 1.0 = frame fitted to the canvas.
    pub zoom: f32,
    /// Pan offset in normalized units of the FITTED frame size.
    pub pan_norm: (f32, f32),
    /// Mask inspector payload: the SELECTED track's committed ROI mask on
    /// the current frame plus its explicit quality. `None` when the
    /// selected observation has no mask (or nothing is selected). The app
    /// fills it from the project store via the bridge; it renders through the
    /// display transform onto the zoomed frame with the box still visible
    /// underneath.
    pub mask_inspector: Option<mask_inspector::MaskInspect>,
    drag: Option<DragState>,
    /// The pointer's frame-normalized position on the last frame.
    pub last_pointer_norm: Option<(f32, f32)>,
    /// Track targeted by a right-click context menu on the canvas.
    context_track: Option<TrackId>,
}

impl CanvasState {
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Reset the view to fitted (zoom 1, centered).
    pub fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan_norm = (0.0, 0.0);
    }
}

#[derive(Clone, Debug)]
enum DragKind {
    Pan,
    Draw,
    Move {
        track: TrackId,
        grab_offset: (f32, f32),
        origin: NormalizedRect,
    },
    Resize {
        track: TrackId,
        corner: Corner,
        origin: NormalizedRect,
    },
}

#[derive(Clone, Debug)]
struct DragState {
    kind: DragKind,
    start_norm: (f32, f32),
    current_norm: (f32, f32),
}

/// Quick actions triggered from a right-click context menu on a canvas box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanvasContextCmd {
    ExcludeFrame,
    KeepUnblurred,
    RefineMask,
    TrackForward,
    TrackBackward,
    SplitHere,
    EndHere,
    DeleteFrameBox,
    DeleteTrack,
}

/// What the user did on the canvas this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum CanvasAction {
    SelectTrack(TrackId),
    Deselect,
    /// Draw tool released a new box.
    CommitNewBox(NormalizedRect),
    /// Box moved to a new rect.
    CommitMove(TrackId, NormalizedRect),
    /// Box resized to a new rect.
    CommitResize(TrackId, NormalizedRect),
    /// Context menu command invoked on a box.
    ContextAction(TrackId, CanvasContextCmd),
}

/// Everything the widget needs to draw one frame.
pub struct CanvasData<'a> {
    /// (track, class, rect, has_mask, origin) for visible observations on
    /// the current frame.
    pub observations: &'a [(TrackId, ClassId, NormalizedRect, bool, ObservationOrigin)],
    /// Class name registry for the stable "{Class} #{id}" box labels.
    pub class_map: &'a ClassMap,
    pub selected: Option<TrackId>,
    pub show_overlays: bool,
    /// Dense footage first: labels default to the SELECTED object (plus the
    /// hovered object); a tracked object's identity matters where the
    /// operator's attention is. Opt-in for every label lives on the tool
    /// rail (`show_all_labels`).
    pub pointer_norm: Option<(f32, f32)>,
    pub show_all_labels: bool,
    /// Frame dimensions in display pixels (post-orientation).
    pub frame_size: (u32, u32),
    pub texture: Option<&'a egui::TextureHandle>,
    /// No preview frame can be shown for this source (a centered notice; the
    /// transient "decoding" state is reported by the transport bar instead).
    pub preview_unavailable: bool,
    /// SAM snap preview: the mask-tight rectangle drawn as a dashed overlay
    /// while the user decides to accept or discard the adjustment.
    pub snap_preview: Option<NormalizedRect>,
    /// Suggested burned-in text regions, outlined while the user decides.
    pub overlay_suggestions: &'a [NormalizedRect],
    /// Refine-to-mask preview: the ACTUAL candidate silhouette rendered over
    /// the video while the user decides (texture carries the alpha).
    pub mask_overlay: Option<MaskSilhouette<'a>>,
}

/// The candidate-silhouette overlay for the refine-to-mask preview.
pub struct MaskSilhouette<'a> {
    pub texture: &'a egui::TextureHandle,
    /// The candidate's ROI in normalized display space.
    pub roi: NormalizedRect,
}

impl Default for CanvasData<'static> {
    fn default() -> Self {
        Self {
            observations: &[],
            class_map: default_class_map(),
            selected: None,
            show_overlays: true,
            pointer_norm: None,
            show_all_labels: false,
            frame_size: (16, 9),
            texture: None,
            preview_unavailable: false,
            snap_preview: None,
            overlay_suggestions: &[],
            mask_overlay: None,
        }
    }
}

/// Backing storage for the Default impl (ClassMap is borrowed by CanvasData).
static DEFAULT_CLASS_MAP: std::sync::OnceLock<ClassMap> = std::sync::OnceLock::new();

fn default_class_map() -> &'static ClassMap {
    DEFAULT_CLASS_MAP.get_or_init(ClassMap::application)
}

/// Corner radius of the placeholder frame and of the chips over the video.
const RADIUS: f32 = tokens::RADIUS_CONTROL;
const RADIUS_XS: f32 = tokens::RADIUS_XS;
const HANDLE_PX: f32 = 7.0;
const MIN_RECT_NORM: f32 = 0.01;
const ZOOM_MIN: f32 = 1.0;
const ZOOM_MAX: f32 = 16.0;

/// Draw the canvas and process interaction. Returns the action (if any).
pub fn show(
    ui: &mut egui::Ui,
    state: &mut CanvasState,
    p: &tokens::Palette,
    data: &CanvasData<'_>,
) -> Option<CanvasAction> {
    let available = ui.available_rect_before_wrap();
    let response = ui.allocate_rect(available, Sense::click_and_drag());
    let base = fit_frame_rect(available, data.frame_size.0, data.frame_size.1);
    let draw_rect = draw_rect_for(state, base);

    // Zoom with the wheel, around the cursor.
    let scroll = ui.input(|i| i.raw_scroll_delta.y);
    if scroll != 0.0 && response.hovered() {
        if let Some(hover) = response.hover_pos() {
            zoom_at(
                state,
                base,
                hover,
                if scroll > 0.0 { 1.15 } else { 1.0 / 1.15 },
            );
        }
    }

    // Pointer position in normalized coords. Fall back to `interact_pointer_pos`
    // while dragging so a drag that leaves the canvas border stays pinned to the
    // frame edge instead of dropping the pointer reading.
    let pointer = response
        .hover_pos()
        .or_else(|| response.interact_pointer_pos());
    let pointer_norm = pointer.and_then(|p| screen_to_norm(p, draw_rect));
    // The same pointer read from the surround: pinned to the frame edge, so a
    // drag (and the box-mode crosshair) keeps tracking where it left the frame.
    let pointer_clamped = pointer.and_then(|p| screen_to_norm_clamped(p, draw_rect));
    state.last_pointer_norm = pointer_norm;

    let mut action: Option<CanvasAction> = None;

    // --- start drags --------------------------------------------------------
    if response.drag_started() {
        if let Some(norm) = pointer_clamped {
            let middle = ui.input(|i| i.pointer.button_down(egui::PointerButton::Middle));
            let (start, kind) = if middle {
                (norm, DragKind::Pan)
            } else if state.tool == Tool::DrawBox {
                (norm, DragKind::Draw)
            } else {
                match hit_test(
                    norm,
                    &data
                        .observations
                        .iter()
                        .map(|(t, _, r, _, _)| (*t, *r))
                        .collect::<Vec<_>>(),
                    handle_size_norm(HANDLE_PX, draw_rect),
                ) {
                    Some(Hit {
                        track,
                        zone: HitZone::Corner(corner),
                    }) => {
                        let origin = data
                            .observations
                            .iter()
                            .find(|(t, ..)| *t == track)
                            .map(|(_, _, r, _, _)| *r)
                            .expect("hit rect present");
                        (
                            norm,
                            DragKind::Resize {
                                track,
                                corner,
                                origin,
                            },
                        )
                    }
                    Some(Hit {
                        track,
                        zone: HitZone::Body,
                    }) => {
                        let origin = data
                            .observations
                            .iter()
                            .find(|(t, ..)| *t == track)
                            .map(|(_, _, r, _, _)| *r)
                            .expect("hit rect present");
                        let grab_offset = (norm.0 - origin.center().0, norm.1 - origin.center().1);
                        (
                            norm,
                            DragKind::Move {
                                track,
                                grab_offset,
                                origin,
                            },
                        )
                    }
                    None => (norm, DragKind::Pan),
                }
            };
            state.drag = Some(DragState {
                kind,
                start_norm: start,
                current_norm: norm,
            });
        }
    }

    // --- update drags ---------------------------------------------------------
    if let Some(drag) = state.drag.as_mut() {
        if let Some(norm) = pointer_clamped {
            drag.current_norm = norm;
        }
        if response.dragged() {
            // Pan accumulates in screen deltas (works when the pointer leaves
            // the frame rect too).
            if matches!(drag.kind, DragKind::Pan) {
                let delta = response.drag_delta();
                let base_w = base.width().max(1.0);
                let base_h = base.height().max(1.0);
                state.pan_norm.0 += delta.x / base_w;
                state.pan_norm.1 += delta.y / base_h;
                clamp_pan(state, base);
            }
        }
        if response.drag_stopped() {
            let drag = state.drag.take().expect("drag present");
            let start = drag.start_norm;
            let end = drag.current_norm;
            action = match drag.kind {
                DragKind::Pan => None,
                DragKind::Draw => {
                    let rect = rect_from_drag(start, end);
                    if drag_rect_is_big_enough(rect, MIN_RECT_NORM) {
                        Some(CanvasAction::CommitNewBox(rect))
                    } else {
                        None // stray click while in draw tool: no box
                    }
                }
                DragKind::Move {
                    track,
                    grab_offset,
                    origin,
                } => {
                    let target = (end.0 - grab_offset.0, end.1 - grab_offset.1);
                    let moved = move_rect(origin, target);
                    if moved == origin {
                        None
                    } else {
                        Some(CanvasAction::CommitMove(track, moved))
                    }
                }
                DragKind::Resize {
                    track,
                    corner,
                    origin,
                } => {
                    let resized = resize_rect(origin, corner, end, MIN_RECT_NORM);
                    if resized == origin {
                        None
                    } else {
                        Some(CanvasAction::CommitResize(track, resized))
                    }
                }
            };
        }
    }

    // --- right-click context menu targeting ----------------------------------
    if response.secondary_clicked() {
        state.context_track = pointer_norm.and_then(|norm| {
            hit_test(
                norm,
                &data
                    .observations
                    .iter()
                    .map(|(t, _, r, _, _)| (*t, *r))
                    .collect::<Vec<_>>(),
                handle_size_norm(HANDLE_PX, draw_rect),
            )
            .map(|h| h.track)
        });
        if let Some(track) = state.context_track {
            action = Some(CanvasAction::SelectTrack(track));
        }
    }
    if let Some(ctx_track) = state.context_track {
        response.context_menu(|ui| {
            let class_name = data
                .observations
                .iter()
                .find(|(t, ..)| *t == ctx_track)
                .map(|(_, cid, ..)| data.class_map.name(*cid).unwrap_or("object"));
            let label = class_name
                .map(|name| format_track_label(name, ctx_track))
                .unwrap_or_else(|| format!("Object #{}", ctx_track.0));
            let takes_masks = class_name.is_none_or(blurcue_engine::overlay::class_takes_masks);
            ui.label(tokens::medium_at(label, tokens::TEXT_META));
            ui.separator();
            let mut pick =
                |ui: &mut egui::Ui, text: &str, shortcut: &str, cmd: CanvasContextCmd| {
                    if ui
                        .add(egui::Button::new(text).shortcut_text(shortcut))
                        .clicked()
                    {
                        action = Some(CanvasAction::ContextAction(ctx_track, cmd));
                        ui.close();
                    }
                };
            pick(
                ui,
                "Exclude this frame",
                "O",
                CanvasContextCmd::ExcludeFrame,
            );
            pick(
                ui,
                "Keep unblurred (whole clip)",
                "",
                CanvasContextCmd::KeepUnblurred,
            );
            ui.separator();
            if takes_masks {
                pick(ui, "Refine to mask", "M", CanvasContextCmd::RefineMask);
            }
            pick(ui, "Track forward", "T", CanvasContextCmd::TrackForward);
            pick(ui, "Track backward", "⇧T", CanvasContextCmd::TrackBackward);
            ui.separator();
            pick(ui, "Split object here", "", CanvasContextCmd::SplitHere);
            pick(ui, "End object here", "", CanvasContextCmd::EndHere);
            ui.separator();
            pick(
                ui,
                "Delete box on this frame",
                "Del",
                CanvasContextCmd::DeleteFrameBox,
            );
            pick(
                ui,
                "Delete entire object",
                "⇧Del",
                CanvasContextCmd::DeleteTrack,
            );
        });
    }

    // --- click selection -----------------------------------------------------
    if response.clicked() && action.is_none() && !state.is_dragging() {
        if let Some(norm) = pointer_norm {
            let hit = hit_test(
                norm,
                &data
                    .observations
                    .iter()
                    .map(|(t, _, r, _, _)| (*t, *r))
                    .collect::<Vec<_>>(),
                handle_size_norm(HANDLE_PX, draw_rect),
            );
            action = Some(match hit {
                Some(h) => CanvasAction::SelectTrack(h.track),
                None => CanvasAction::Deselect,
            });
        } else {
            action = Some(CanvasAction::Deselect);
        }
    }

    // --- painting --------------------------------------------------------------
    let painter = ui.painter_at(available);
    if let Some(tex) = data.texture {
        painter.image(
            tex.id(),
            draw_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.rect_filled(draw_rect, RADIUS, p.canvas_surround);
        painter.rect_stroke(
            draw_rect,
            RADIUS,
            Stroke::new(1.0, p.divider),
            egui::StrokeKind::Inside,
        );
        if data.preview_unavailable {
            painter.text(
                draw_rect.center(),
                egui::Align2::CENTER_CENTER,
                "No preview available for this video",
                egui::FontId::proportional(tokens::TEXT_BODY),
                p.text_faint,
            );
        }
    }

    // DrawBox crosshair: full-frame guides through the pointer, under the
    // annotations so no outline, label or handle is obscured. Hidden when no
    // video frame is displayed or while middle-dragging to pan. The painter's
    // clip keeps them inside the canvas when the frame is zoomed in.
    let is_panning = matches!(state.drag.as_ref().map(|d| &d.kind), Some(DragKind::Pan));
    if data.texture.is_some()
        && !is_panning
        && let Some(lines) =
            pointer_clamped.and_then(|pn| crosshair_lines(state.tool, pn, draw_rect))
    {
        for (a, b) in lines {
            // As for the class outlines: a dark understroke, so white reads
            // over bright footage and the halo over dark.
            painter.line_segment([a, b], Stroke::new(3.0, tokens::CANVAS_UNDERSTROKE));
            painter.line_segment([a, b], Stroke::new(1.0, Color32::WHITE));
        }
    }

    // Overlays: boxes, masks, selection, handles.
    if data.show_overlays {
        // The refine-to-mask candidate silhouette, over the video and under
        // the box outlines: the user accepts (or discards) what they see.
        if let Some(overlay) = &data.mask_overlay {
            let roi_screen = norm_rect_to_screen(overlay.roi, draw_rect);
            painter.image(
                overlay.texture.id(),
                roi_screen,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let hovered_track = data.pointer_norm.and_then(|pn| {
            let rects: Vec<(TrackId, NormalizedRect)> = data
                .observations
                .iter()
                .map(|(t, _, r, _, _)| (*t, *r))
                .collect();
            hit_test(pn, &rects, handle_size_norm(HANDLE_PX, draw_rect)).map(|hit| hit.track)
        });
        // Draw unselected boxes first so the active selection's handles and
        // identity label always paint on top.
        for draw_selected in [false, true] {
            for (track, class, rect, has_mask, origin) in data.observations {
                let is_selected = data.selected.map(|s| s == *track).unwrap_or(false);
                if is_selected != draw_selected {
                    continue;
                }
                let screen = norm_rect_to_screen(*rect, draw_rect);
                let class_name = data.class_map.name(*class).unwrap_or("unknown");
                let base_color = tokens::class_color_on_canvas(class_name);
                let color = match origin {
                    ObservationOrigin::Interpolated | ObservationOrigin::Recovery => {
                        base_color.gamma_multiply(0.82)
                    }
                    _ => base_color,
                };
                let is_hovered = hovered_track == Some(*track);
                if *has_mask {
                    // MASK shape: a tinted translucent fill under the outline
                    // (distinct from the unfilled box).
                    painter.rect_filled(screen, 0.0, color.gamma_multiply(0.22));
                }
                // A dark understroke, one pixel wider, so the class outline
                // reads over bright footage as well as dark.
                let width = if is_selected { 3.0 } else { 1.5 };
                painter.rect_stroke(
                    screen,
                    0.0,
                    Stroke::new(width + 2.0, tokens::CANVAS_UNDERSTROKE),
                    egui::StrokeKind::Middle,
                );
                painter.rect_stroke(
                    screen,
                    0.0,
                    Stroke::new(width, color),
                    egui::StrokeKind::Middle,
                );
                if is_selected {
                    // Resize handles (all four corners).
                    for corner in [
                        Corner::TopLeft,
                        Corner::TopRight,
                        Corner::BottomLeft,
                        Corner::BottomRight,
                    ] {
                        let (nx, ny) = corner_point(*rect, corner);
                        let p = norm_to_screen((nx, ny), draw_rect);
                        painter.rect_filled(
                            Rect::from_center_size(p, Vec2::splat(HANDLE_PX * 2.0)),
                            1.0,
                            Color32::WHITE,
                        );
                        painter.rect_stroke(
                            Rect::from_center_size(p, Vec2::splat(HANDLE_PX * 2.0)),
                            1.0,
                            Stroke::new(1.0, color),
                            egui::StrokeKind::Outside,
                        );
                    }
                }
                // Stable identity label ("Plate #17"): the SELECTED object
                // always, the hovered object as a second read, everything else
                // only with the opt-in rail toggle (dense footage stays legible;
                // labels never obscure neighboring boxes).
                if is_selected || is_hovered || data.show_all_labels {
                    let class_name = data.class_map.name(*class).unwrap_or("unknown");
                    let label = format_track_label(class_name, *track);
                    kit::box_label(
                        &painter,
                        screen,
                        &label,
                        class_name,
                        is_selected,
                        available,
                        p,
                    );
                }
            }
        }
    }

    // Mask inspector: the selected track's committed ROI mask resolved from
    // frame-local display pixels through the display transform onto the
    // zoomed/panned frame rect. The observation box above stays visible as
    // fallback geometry; the inspector chip states quality explicitly.
    if data.show_overlays {
        if let Some(inspect) = &state.mask_inspector {
            let overlay = MaskOverlay {
                mask: &inspect.mask,
                quality: inspect.quality,
            };
            mask_inspector::draw(&painter, &overlay, data.frame_size, draw_rect, available);
        }
    }

    // SAM snap preview: the mask-tight rectangle as a dashed overlay while
    // the user accepts or discards the adjustment (plan 3, second action).
    if let Some(tight) = data.snap_preview {
        let screen = norm_rect_to_screen(tight, draw_rect);
        draw_dashed_rect(&painter, screen, tokens::ORIGIN_RECOVERED, 2.0);
        let chip_pos = Pos2::new(
            screen.left().clamp(
                available.left() + 8.0,
                (available.right() - 184.0).max(available.left() + 8.0),
            ),
            (screen.top() - 24.0).max(available.top() + 8.0),
        );
        draw_chip(
            &painter,
            chip_pos,
            "Mask snap: accept or discard",
            tokens::ORIGIN_RECOVERED,
        );
    }

    // Burned-in text suggestions: dashed outlines with a numbered chip.
    for (i, region) in data.overlay_suggestions.iter().enumerate() {
        let screen = norm_rect_to_screen(*region, draw_rect);
        draw_dashed_rect(&painter, screen, tokens::ORIGIN_RECOVERED, 2.0);
        let chip_pos = Pos2::new(
            screen.left().clamp(
                available.left() + 8.0,
                (available.right() - 184.0).max(available.left() + 8.0),
            ),
            if screen.top() > available.top() + 32.0 {
                screen.top() - 24.0
            } else {
                screen.bottom() + 4.0
            },
        );
        draw_chip(
            &painter,
            chip_pos,
            &format!("Burned-in text {}", i + 1),
            tokens::ORIGIN_RECOVERED,
        );
    }

    // In-progress drag preview.
    if let Some(drag) = &state.drag {
        match &drag.kind {
            DragKind::Draw => {
                let rect = norm_rect_to_screen(
                    rect_from_drag(drag.start_norm, drag.current_norm),
                    draw_rect,
                );
                painter.rect_filled(rect, 0.0, tokens::ORIGIN_MANUAL.gamma_multiply(0.2));
                painter.rect_stroke(
                    rect,
                    0.0,
                    Stroke::new(1.5, tokens::ORIGIN_MANUAL),
                    egui::StrokeKind::Outside,
                );
            }
            DragKind::Move { origin, .. } => {
                let start = drag.start_norm;
                let end = drag.current_norm;
                let target = (
                    end.0 - (start.0 - origin.center().0),
                    end.1 - (start.1 - origin.center().1),
                );
                let moved = move_rect(*origin, target);
                let screen = norm_rect_to_screen(moved, draw_rect);
                painter.rect_stroke(
                    screen,
                    0.0,
                    Stroke::new(2.0, Color32::WHITE),
                    egui::StrokeKind::Outside,
                );
            }
            DragKind::Resize { origin, corner, .. } => {
                let resized = resize_rect(*origin, *corner, drag.current_norm, MIN_RECT_NORM);
                let screen = norm_rect_to_screen(resized, draw_rect);
                painter.rect_stroke(
                    screen,
                    0.0,
                    Stroke::new(2.0, Color32::WHITE),
                    egui::StrokeKind::Outside,
                );
            }
            DragKind::Pan => {}
        }
    }

    // Cursor feedback (CVAT / NLE standard: crosshair in DrawBox, diagonal
    // resize arrows on corners, grab/grabbing on move/pan).
    if let Some(drag) = &state.drag {
        let icon = match drag.kind {
            DragKind::Draw => egui::CursorIcon::Crosshair,
            DragKind::Pan | DragKind::Move { .. } => egui::CursorIcon::Grabbing,
            DragKind::Resize { corner, .. } => match corner {
                Corner::TopLeft | Corner::BottomRight => egui::CursorIcon::ResizeNwSe,
                Corner::TopRight | Corner::BottomLeft => egui::CursorIcon::ResizeNeSw,
            },
        };
        ui.ctx().set_cursor_icon(icon);
    } else if response.hovered() {
        let icon = if state.tool == Tool::DrawBox {
            egui::CursorIcon::Crosshair
        } else if let Some(pn) = pointer_norm {
            let rects: Vec<(TrackId, NormalizedRect)> = data
                .observations
                .iter()
                .map(|(t, _, r, _, _)| (*t, *r))
                .collect();
            match hit_test(pn, &rects, handle_size_norm(HANDLE_PX, draw_rect)) {
                Some(Hit {
                    zone: HitZone::Corner(Corner::TopLeft | Corner::BottomRight),
                    ..
                }) => egui::CursorIcon::ResizeNwSe,
                Some(Hit {
                    zone: HitZone::Corner(Corner::TopRight | Corner::BottomLeft),
                    ..
                }) => egui::CursorIcon::ResizeNeSw,
                Some(Hit {
                    zone: HitZone::Body,
                    ..
                }) => egui::CursorIcon::Grab,
                None => egui::CursorIcon::Default,
            }
        } else {
            egui::CursorIcon::Default
        };
        ui.ctx().set_cursor_icon(icon);
    }

    // NOTE: no `ui.set_height` here — `allocate_rect` above already consumed
    // exactly the canvas height; a set_height AFTER it would measure the
    // next widget space from the advanced cursor and double-count the full
    // height, expanding this scope (and the central panel) by another canvas
    // and pushing the timeline below the window.
    action
}

// ---------------------------------------------------------------------------
// View transforms
// ---------------------------------------------------------------------------

/// Effective drawn rect: the fitted frame scaled by zoom and shifted by pan.
fn draw_rect_for(state: &CanvasState, base: Rect) -> Rect {
    let scaled = base.size() * state.zoom;
    let offset = Vec2::new(
        state.pan_norm.0 * base.width(),
        state.pan_norm.1 * base.height(),
    );
    Rect::from_center_size(base.center() + offset, scaled)
}

/// Zoom keeping the normalized point under `anchor` fixed on screen.
pub fn zoom_at(state: &mut CanvasState, base: Rect, anchor: Pos2, factor: f32) {
    let before = draw_rect_for(state, base);
    let Some(norm) = screen_to_norm(anchor, before) else {
        // Anchor outside the frame: plain centered zoom.
        state.zoom = (state.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        clamp_pan(state, base);
        return;
    };
    state.zoom = (state.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
    let after = Rect::from_center_size(
        base.center()
            + Vec2::new(
                state.pan_norm.0 * base.width(),
                state.pan_norm.1 * base.height(),
            ),
        base.size() * state.zoom,
    );
    // Solve pan so `norm` lands back under the anchor.
    let px = anchor.x - base.center().x + after.width() / 2.0 - norm.0 * after.width();
    let py = anchor.y - base.center().y + after.height() / 2.0 - norm.1 * after.height();
    state.pan_norm = (px / base.width().max(1.0), py / base.height().max(1.0));
    clamp_pan(state, base);
}

/// Keep the drawn frame from wandering completely off the canvas.
fn clamp_pan(state: &mut CanvasState, base: Rect) {
    if state.zoom <= 1.0 + f32::EPSILON {
        state.zoom = 1.0;
        state.pan_norm = (0.0, 0.0);
        return;
    }
    // Max offset: frame edge may reach the canvas edge (half overdraw).
    let max_x = (base.width() * (state.zoom - 1.0) / 2.0) / base.width().max(1.0);
    let max_y = (base.height() * (state.zoom - 1.0) / 2.0) / base.height().max(1.0);
    state.pan_norm.0 = state.pan_norm.0.clamp(-max_x, max_x);
    state.pan_norm.1 = state.pan_norm.1.clamp(-max_y, max_y);
}

fn norm_rect_to_screen(rect: NormalizedRect, frame_rect: Rect) -> Rect {
    let min = norm_to_screen((rect.x, rect.y), frame_rect);
    let max = norm_to_screen((rect.right(), rect.bottom()), frame_rect);
    Rect::from_min_max(min, max)
}

fn screen_to_norm_clamped(p: Pos2, frame_rect: Rect) -> Option<(f32, f32)> {
    if frame_rect.width() <= 0.0 || frame_rect.height() <= 0.0 {
        return None;
    }
    let nx = ((p.x - frame_rect.min.x) / frame_rect.width()).clamp(0.0, 1.0);
    let ny = ((p.y - frame_rect.min.y) / frame_rect.height()).clamp(0.0, 1.0);
    Some((nx, ny))
}

/// A small dark chip over the video: 12 px text on a 55% wash of `color`.
fn draw_chip(painter: &egui::Painter, pos: Pos2, text: &str, color: Color32) {
    let font = egui::FontId::proportional(tokens::TEXT_META);
    let galley = painter.layout_no_wrap(text.to_owned(), font, Color32::WHITE);
    let pad = tokens::SPACE_XS;
    let rect = Rect::from_min_size(
        pos,
        Vec2::new(galley.size().x + pad * 2.0, galley.size().y + pad * 1.4),
    );
    painter.rect_filled(rect, RADIUS_XS, color.gamma_multiply(0.55));
    kit::paint_text(
        painter,
        rect.left() + pad,
        rect.center().y,
        galley,
        Color32::WHITE,
    );
}

/// One dashed line segment run from `a` to `b`.
fn draw_dashed_line(painter: &egui::Painter, a: Pos2, b: Pos2, color: Color32, width: f32) {
    let dash = 6.0;
    let gap = 4.0;
    let total = (b - a).length();
    let dir = (b - a).normalized();
    let mut t = 0.0;
    while t < total {
        let end = (t + dash).min(total);
        painter.line_segment([a + dir * t, a + dir * end], Stroke::new(width, color));
        t = end + gap;
    }
}

/// Dashed rectangle outline (used for the SAM snap preview so it is clearly
/// distinct from a committed box).
fn draw_dashed_rect(painter: &egui::Painter, rect: Rect, color: Color32, width: f32) {
    draw_dashed_line(painter, rect.left_top(), rect.right_top(), color, width);
    draw_dashed_line(painter, rect.right_top(), rect.right_bottom(), color, width);
    draw_dashed_line(
        painter,
        rect.right_bottom(),
        rect.left_bottom(),
        color,
        width,
    );
    draw_dashed_line(painter, rect.left_bottom(), rect.left_top(), color, width);
}

// ---------------------------------------------------------------------------
// Tests (pure math, no egui context needed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use blurcue_domain::NormalizedRect;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
        NormalizedRect::new(x, y, w, h).unwrap()
    }

    fn canvas_rect() -> Rect {
        Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(800.0, 600.0))
    }

    #[test]
    fn fit_frame_letterboxes() {
        let avail = canvas_rect();
        // 640x360 (16:9) into 800x600: scale = min(1.25, 1.667) = 1.25
        let r = fit_frame_rect(avail, 640, 360);
        assert_eq!(r.width(), 800.0);
        assert!((r.height() - 450.0).abs() < 1e-4);
        assert!((r.center().y - 300.0).abs() < 1e-4);
        // 4:3 into 16:9 canvas letterboxes horizontally.
        let r = fit_frame_rect(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 450.0)),
            640,
            480,
        );
        assert!((r.height() - 450.0).abs() < 1e-4);
        assert!((r.width() - 600.0).abs() < 1e-4);
        // Degenerate sizes do not panic.
        assert_eq!(fit_frame_rect(avail, 0, 0).area(), 0.0);
    }

    #[test]
    fn screen_norm_roundtrip() {
        let frame = Rect::from_min_max(Pos2::new(100.0, 50.0), Pos2::new(500.0, 250.0));
        for (nx, ny) in [(0.0, 0.0), (0.5, 0.25), (1.0, 1.0), (0.23, 0.77)] {
            let p = norm_to_screen((nx, ny), frame);
            let (bx, by) = screen_to_norm(p, frame).unwrap();
            assert!((bx - nx).abs() < 1e-5 && (by - ny).abs() < 1e-5);
        }
        assert!(screen_to_norm(Pos2::new(50.0, 50.0), frame).is_none());
    }

    #[test]
    fn hit_test_prefers_corners_and_smallest_body() {
        // Crowded frame: a small box fully inside a big box.
        let big = (TrackId(1), rect(0.0, 0.0, 0.8, 0.8));
        let small = (TrackId(2), rect(0.3, 0.3, 0.2, 0.2));
        let rects = vec![big, small];

        // Center of the small box -> small track (not the big neighbor).
        let hit = hit_test((0.4, 0.4), &rects, 0.01).unwrap();
        assert_eq!(hit.track, TrackId(2));
        assert_eq!(hit.zone, HitZone::Body);

        // Point only inside the big box -> big track.
        let hit = hit_test((0.1, 0.1), &rects, 0.01).unwrap();
        assert_eq!(hit.track, TrackId(1));

        // Corner of the small box (inside the big box) -> corner of small.
        let hit = hit_test((0.3, 0.3), &rects, 0.02).unwrap();
        assert_eq!(hit.track, TrackId(2));
        assert!(matches!(hit.zone, HitZone::Corner(Corner::TopLeft)));

        // Nothing contains the point.
        assert!(hit_test((0.99, 0.05), &rects, 0.01).is_none());
    }

    #[test]
    fn hit_test_corner_handles_wins_over_body_of_other_track() {
        // A corner handle of the big box that lies inside the small box.
        let small = (TrackId(2), rect(0.3, 0.3, 0.2, 0.2));
        let big = (TrackId(1), rect(0.28, 0.28, 0.5, 0.5)); // TL corner at 0.28,0.28 inside small
        let rects = vec![small, big];
        let hit = hit_test((0.28, 0.28), &rects, 0.015).unwrap();
        // Corner handles beat bodies regardless of ordering.
        assert_eq!(hit.track, TrackId(1));
        assert!(matches!(hit.zone, HitZone::Corner(_)));
    }

    #[test]
    fn rect_from_drag_normalizes_negative_direction() {
        let r = rect_from_drag((0.8, 0.7), (0.3, 0.2));
        assert_eq!(r, rect(0.3, 0.2, 0.5, 0.5));
        let r = rect_from_drag((0.1, 0.1), (0.4, 0.5));
        assert_eq!(r, rect(0.1, 0.1, 0.3, 0.4));
        // Clamped to the unit square.
        let r = rect_from_drag((-0.5, 1.2), (0.2, 0.4));
        assert_eq!(r, rect(0.0, 0.4, 0.2, 0.6));
    }

    #[test]
    fn resize_keeps_opposite_corner_and_min_size() {
        let orig = rect(0.2, 0.2, 0.4, 0.4);
        // Drag BR corner.
        let r = resize_rect(orig, Corner::BottomRight, (0.9, 0.9), 0.01);
        assert_eq!(r, rect(0.2, 0.2, 0.7, 0.7));
        // Drag BR corner inwards past the min size.
        let r = resize_rect(orig, Corner::BottomRight, (0.22, 0.22), 0.05);
        assert_eq!(r, rect(0.2, 0.2, 0.05, 0.05));
        // Drag TL corner outward: rect grows, clamped to the unit square.
        let r = resize_rect(orig, Corner::TopLeft, (0.0, 0.0), 0.05);
        assert_eq!(r.x, 0.0);
        assert_eq!(r.y, 0.0);
        assert!((r.w - 0.6).abs() < 1e-6);
        assert!((r.h - 0.6).abs() < 1e-6);
        // Drag TL corner past the opposite corner: clamped to min size.
        let r = resize_rect(orig, Corner::TopLeft, (0.58, 0.58), 0.05);
        assert!((r.x - 0.55).abs() < 1e-6);
        assert!((r.y - 0.55).abs() < 1e-6);
        assert!((r.w - 0.05).abs() < 1e-6);
        // Clamped to the unit square at the right edge.
        let r = resize_rect(orig, Corner::BottomRight, (1.4, 1.4), 0.01);
        assert!((r.right() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn move_rect_clamps_inside_frame() {
        let orig = rect(0.0, 0.0, 0.3, 0.3);
        let moved = move_rect(orig, (0.9, 0.9));
        assert!((moved.right() - 1.0).abs() < 1e-6);
        assert!((moved.bottom() - 1.0).abs() < 1e-6);
        let moved = move_rect(orig, (0.05, 0.05));
        assert_eq!(moved.x, 0.0);
        assert_eq!(moved.y, 0.0);
    }

    #[test]
    fn drag_min_size_filter() {
        assert!(!drag_rect_is_big_enough(rect(0.5, 0.5, 0.005, 0.2), 0.01));
        assert!(drag_rect_is_big_enough(rect(0.5, 0.5, 0.1, 0.2), 0.01));
    }

    #[test]
    fn handle_size_norm_scales_with_frame() {
        let frame = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 100.0));
        assert!((handle_size_norm(10.0, frame) - 0.01).abs() < 1e-6);
        // Never exceeds half the frame.
        assert!(handle_size_norm(1e9, frame) <= 0.5);
    }

    #[test]
    fn crosshair_spans_the_whole_frame_in_draw_box_only() {
        // A zoomed, panned frame: the guides run edge to edge of the FRAME,
        // not just the visible part of it.
        let frame = Rect::from_min_max(Pos2::new(-400.0, -225.0), Pos2::new(1200.0, 675.0));
        let [vertical, horizontal] = crosshair_lines(Tool::DrawBox, (0.25, 0.5), frame).unwrap();
        assert_eq!(vertical, (Pos2::new(0.0, -225.0), Pos2::new(0.0, 675.0)));
        assert_eq!(
            horizontal,
            (Pos2::new(-400.0, 225.0), Pos2::new(1200.0, 225.0))
        );
        // Any other tool: nothing is drawn.
        assert!(crosshair_lines(Tool::Select, (0.25, 0.5), frame).is_none());
    }

    #[test]
    fn pointer_in_the_surround_pins_to_the_frame_edge() {
        let frame = canvas_rect();
        // Over the frame: the exact position (so the crosshair sits on the
        // pointer, not beside it).
        assert_eq!(
            screen_to_norm_clamped(Pos2::new(400.0, 300.0), frame),
            Some((0.5, 0.5))
        );
        // Past the frame: pinned to the nearest edge, so the crosshair of a
        // draw drag running off the frame stays on the box preview's corner.
        assert_eq!(
            screen_to_norm_clamped(Pos2::new(950.0, -20.0), frame),
            Some((1.0, 0.0))
        );
        assert_eq!(
            screen_to_norm_clamped(Pos2::new(-5.0, 150.0), frame),
            Some((0.0, 0.25))
        );
    }
}
