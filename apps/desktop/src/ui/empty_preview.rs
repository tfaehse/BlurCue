//! The empty state's preview: a miniature of the editor, drawn in code from
//! the editor's own parts — kit buttons and icons, box labels, class dots,
//! lane colors, the timecode — so the first screen shows what the product
//! does: faces and plates found in a clip, redacted, a person's correction
//! on the timeline. No picture ships for it.
//!
//! Nothing here is a control: every part is painted, so there is nothing to
//! click, hover or focus by mistake. The footage is a flat illustration built
//! from simple shapes; the redaction follows the compositor's pixelation, a
//! frame-wide grid of cells each filled with the average of what lies under
//! it, applied to that illustration.

use std::sync::Arc;

use blurcue_domain::TrackId;
use egui::{Color32, FontId, Galley, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};

use super::kit::{self, Button, Icon};
use super::models::{format_hms, format_track_label};
use super::tokens::{self, Palette};

/// The preview at its design width (logical px). It shrinks as a whole on
/// narrower windows, down to [`MIN_WIDTH`].
pub const WIDTH: f32 = 640.0;
/// The narrowest the preview gets; below it the empty state stacks instead.
pub const MIN_WIDTH: f32 = 480.0;

const PAD: f32 = tokens::SPACE_M;
/// The rail and the transport row: a 28 px control with 4 px above and below.
const ROW_H: f32 = tokens::CONTROL_H + tokens::SPACE_XS * 2.0;
const RULER_H: f32 = tokens::SPACE_XL;
const LANE_H: f32 = tokens::SPACE_L;
/// The corner radius of the picture and of the timeline, inside the card.
const INNER_RADIUS: f32 = tokens::RADIUS_XS;

/// The clip the miniature stands for: 24 s at 30 fps, paused on the frame
/// where a person corrected the first face.
const FPS: f64 = 30.0;
const SECONDS: u32 = 24;
const FRAMES: u32 = (FPS * SECONDS as f64) as u32;
const PLAYHEAD: u32 = 224;
// The paused frame is inside the clip.
const _: () = assert!(PLAYHEAD < FRAMES);

// --- the illustration -------------------------------------------------------

/// The frame, in its own reference pixels (16:9). Every shape and every box
/// is expressed in these pixels and mapped onto the viewer.
const SCENE_W: f32 = 616.0;
const SCENE_H: f32 = SCENE_W * 9.0 / 16.0;
/// The pixelation's cell, in scene pixels: the default 24 px block of a
/// 1080p frame at this scale, the same for every object.
const CELL: f32 = 8.0;

// A street at dusk: cool surfaces, warm windows, two cars from behind and
// two people, one close to the camera.
const SKY: Color32 = Color32::from_rgb(0x2a, 0x30, 0x38);
const BUILDING_A: Color32 = Color32::from_rgb(0x23, 0x29, 0x30);
const BUILDING_B: Color32 = Color32::from_rgb(0x1f, 0x24, 0x2b);
const WINDOW_LIT: Color32 = Color32::from_rgb(0x6b, 0x5a, 0x3a);
const PAVEMENT: Color32 = Color32::from_rgb(0x1f, 0x23, 0x29);
const KERB: Color32 = Color32::from_rgb(0x30, 0x35, 0x3d);
const ROAD: Color32 = Color32::from_rgb(0x14, 0x16, 0x1a);
const MARK_FAR: Color32 = Color32::from_rgb(0x2c, 0x31, 0x38);
const MARK_NEAR: Color32 = Color32::from_rgb(0x30, 0x35, 0x3d);
const CAR_FAR: Color32 = Color32::from_rgb(0x39, 0x42, 0x4c);
const CAR_NEAR: Color32 = Color32::from_rgb(0x5a, 0x3b, 0x3b);
const BUMPER: Color32 = Color32::from_rgb(0x3a, 0x2a, 0x2a);
const GLASS: Color32 = Color32::from_rgb(0x1a, 0x1e, 0x24);
const TAIL_LIGHT: Color32 = Color32::from_rgb(0x8a, 0x3a, 0x34);
const TAIL_LIGHT_FAR: Color32 = Color32::from_rgb(0x7a, 0x36, 0x30);
const PLATE_BLANK: Color32 = Color32::from_rgb(0xc9, 0xcc, 0xd1);
const WHEEL: Color32 = Color32::from_rgb(0x0e, 0x0f, 0x11);
const SKIN: Color32 = Color32::from_rgb(0x9a, 0x85, 0x74);
const HAIR: Color32 = Color32::from_rgb(0x1c, 0x18, 0x15);
const EYE: Color32 = Color32::from_rgb(0x2a, 0x1d, 0x18);
const MOUTH: Color32 = Color32::from_rgb(0x6e, 0x50, 0x49);
const COAT_NEAR: Color32 = Color32::from_rgb(0x3d, 0x46, 0x50);
const COLLAR: Color32 = Color32::from_rgb(0x33, 0x3a, 0x43);
const COAT_MID: Color32 = Color32::from_rgb(0x5b, 0x4a, 0x3e);
const TROUSERS: Color32 = Color32::from_rgb(0x23, 0x26, 0x2c);

/// One flat shape of the illustration, in scene pixels.
enum SceneShape {
    Rect {
        x: [f32; 2],
        y: [f32; 2],
        color: Color32,
    },
    Round {
        x: [f32; 2],
        y: [f32; 2],
        radius: f32,
        color: Color32,
    },
    Circle {
        center: [f32; 2],
        radius: f32,
        color: Color32,
    },
}

const fn rect(x0: f32, y0: f32, x1: f32, y1: f32, color: Color32) -> SceneShape {
    SceneShape::Rect {
        x: [x0, x1],
        y: [y0, y1],
        color,
    }
}

const fn round(x0: f32, y0: f32, x1: f32, y1: f32, radius: f32, color: Color32) -> SceneShape {
    SceneShape::Round {
        x: [x0, x1],
        y: [y0, y1],
        radius,
        color,
    }
}

const fn circle(x: f32, y: f32, radius: f32, color: Color32) -> SceneShape {
    SceneShape::Circle {
        center: [x, y],
        radius,
        color,
    }
}

/// A lit window, 7 × 9 px.
const fn window(x: f32, y: f32) -> SceneShape {
    rect(x, y, x + 7.0, y + 9.0, WINDOW_LIT)
}

/// The illustration, back to front. The sky and the road carry the viewer's
/// rounded corners.
const SCENE: &[SceneShape] = &[
    round(0.0, 0.0, SCENE_W, SCENE_H, INNER_RADIUS, SKY),
    rect(0.0, 74.0, 112.0, 180.0, BUILDING_A),
    rect(112.0, 50.0, 206.0, 180.0, BUILDING_B),
    rect(206.0, 90.0, 334.0, 180.0, BUILDING_A),
    rect(334.0, 62.0, 440.0, 180.0, BUILDING_B),
    rect(440.0, 84.0, SCENE_W, 180.0, BUILDING_A),
    window(26.0, 96.0),
    window(54.0, 122.0),
    window(82.0, 150.0),
    window(128.0, 74.0),
    window(158.0, 74.0),
    window(178.0, 128.0),
    window(226.0, 110.0),
    window(296.0, 138.0),
    window(352.0, 84.0),
    window(410.0, 110.0),
    window(382.0, 166.0),
    window(466.0, 104.0),
    window(560.0, 130.0),
    window(530.0, 158.0),
    rect(0.0, 180.0, SCENE_W, 200.0, PAVEMENT),
    round(0.0, 200.0, SCENE_W, SCENE_H, INNER_RADIUS, ROAD),
    rect(0.0, 200.0, SCENE_W, 204.0, KERB),
    rect(262.0, 238.0, 286.0, 242.0, MARK_FAR),
    rect(332.0, 238.0, 356.0, 242.0, MARK_FAR),
    rect(402.0, 238.0, 426.0, 242.0, MARK_FAR),
    rect(120.0, 306.0, 160.0, 312.0, MARK_NEAR),
    rect(300.0, 306.0, 340.0, 312.0, MARK_NEAR),
    // The far car.
    round(318.0, 152.0, 418.0, 194.0, 6.0, CAR_FAR),
    round(330.0, 158.0, 406.0, 172.0, 3.0, GLASS),
    rect(324.0, 172.0, 335.0, 177.0, TAIL_LIGHT_FAR),
    rect(401.0, 172.0, 412.0, 177.0, TAIL_LIGHT_FAR),
    rect(354.0, 177.0, 380.0, 186.0, PLATE_BLANK),
    rect(322.0, 190.0, 338.0, 199.0, WHEEL),
    rect(398.0, 190.0, 414.0, 199.0, WHEEL),
    // The person on the far pavement.
    rect(51.0, 184.0, 60.0, 200.0, TROUSERS),
    rect(64.0, 184.0, 73.0, 200.0, TROUSERS),
    round(42.0, 150.0, 82.0, 188.0, 11.0, COAT_MID),
    circle(62.0, 139.0, 12.0, HAIR),
    circle(62.0, 147.0, 10.5, SKIN),
    // The near car.
    round(96.0, 140.0, 246.0, 266.0, 12.0, CAR_NEAR),
    round(118.0, 150.0, 224.0, 178.0, 6.0, GLASS),
    rect(108.0, 196.0, 130.0, 205.0, TAIL_LIGHT),
    rect(212.0, 196.0, 234.0, 205.0, TAIL_LIGHT),
    rect(146.0, 206.0, 196.0, 222.0, PLATE_BLANK),
    rect(100.0, 232.0, 242.0, 238.0, BUMPER),
    rect(104.0, 250.0, 130.0, 266.0, WHEEL),
    rect(212.0, 250.0, 238.0, 266.0, WHEEL),
    // The person close to the camera.
    rect(494.0, 126.0, 522.0, 160.0, SKIN),
    round(440.0, 152.0, 576.0, SCENE_H, 38.0, COAT_NEAR),
    round(478.0, 152.0, 538.0, 178.0, 13.0, COLLAR),
    circle(508.0, 76.0, 30.0, HAIR),
    circle(508.0, 100.0, 34.0, SKIN),
    rect(488.0, 111.0, 500.0, 116.0, EYE),
    rect(516.0, 111.0, 528.0, 116.0, EYE),
    rect(498.0, 124.0, 518.0, 128.0, MOUTH),
];

/// The color of the illustration at a scene point.
fn scene_at(x: f32, y: f32) -> Color32 {
    for shape in SCENE.iter().rev() {
        if shape.contains(x, y) {
            return shape.color();
        }
    }
    SKY
}

impl SceneShape {
    fn color(&self) -> Color32 {
        match self {
            SceneShape::Rect { color, .. }
            | SceneShape::Round { color, .. }
            | SceneShape::Circle { color, .. } => *color,
        }
    }

    /// Whether a scene point lies in the shape. A rounded rectangle is
    /// sampled as the square one (a cell that straddles a rounded corner
    /// blends it either way).
    fn contains(&self, px: f32, py: f32) -> bool {
        match self {
            SceneShape::Rect { x, y, .. } | SceneShape::Round { x, y, .. } => {
                px >= x[0] && px < x[1] && py >= y[0] && py < y[1]
            }
            SceneShape::Circle { center, radius, .. } => {
                (px - center[0]).powi(2) + (py - center[1]).powi(2) <= radius * radius
            }
        }
    }

    fn paint(&self, painter: &Painter, map: &SceneMap) {
        match self {
            SceneShape::Rect { x, y, color } => {
                painter.rect_filled(map.rect(x, y), 0.0, *color);
            }
            SceneShape::Round {
                x,
                y,
                radius,
                color,
            } => {
                painter.rect_filled(map.rect(x, y), radius * map.sx, *color);
            }
            SceneShape::Circle {
                center,
                radius,
                color,
            } => {
                painter.circle_filled(map.pt(center[0], center[1]), radius * map.sx, *color);
            }
        }
    }
}

/// Scene pixels onto the viewer.
struct SceneMap {
    origin: Pos2,
    sx: f32,
    sy: f32,
}

impl SceneMap {
    fn new(viewer: Rect) -> Self {
        SceneMap {
            origin: viewer.min,
            sx: viewer.width() / SCENE_W,
            sy: viewer.height() / SCENE_H,
        }
    }

    fn pt(&self, x: f32, y: f32) -> Pos2 {
        Pos2::new(self.origin.x + x * self.sx, self.origin.y + y * self.sy)
    }

    /// The scene rect that spans `x` and `y` (each a range).
    fn rect(&self, x: &[f32; 2], y: &[f32; 2]) -> Rect {
        Rect::from_min_max(self.pt(x[0], y[0]), self.pt(x[1], y[1]))
    }

    /// The scene rect between two scene points.
    fn span(&self, from: [f32; 2], to: [f32; 2]) -> Rect {
        Rect::from_min_max(self.pt(from[0], from[1]), self.pt(to[0], to[1]))
    }
}

/// The illustration's average color over a scene rect, sampled on a 4 × 4
/// grid: the same answer as averaging every pixel wherever the rect lies
/// inside one flat shape, an honest blend where it straddles an edge.
fn average(x0: f32, y0: f32, x1: f32, y1: f32) -> Color32 {
    const N: u32 = 4;
    let mut sum = [0u32; 3];
    for i in 0..N {
        for j in 0..N {
            let x = x0 + (x1 - x0) * (i as f32 + 0.5) / N as f32;
            let y = y0 + (y1 - y0) * (j as f32 + 0.5) / N as f32;
            let [r, g, b, _] = scene_at(x, y).to_array();
            sum[0] += r as u32;
            sum[1] += g as u32;
            sum[2] += b as u32;
        }
    }
    let n = N * N;
    Color32::from_rgb((sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8)
}

/// The compositor's pixelation as the preview applies it to a box: the cells
/// of a frame-wide `CELL` grid, each filled with its average color and
/// painted only where it lies inside the box. Scene pixels.
fn mosaic(bbox: [f32; 4]) -> Vec<([f32; 2], [f32; 2], Color32)> {
    let mut cells = Vec::new();
    let mut by0 = (bbox[1] / CELL).floor() * CELL;
    while by0 < bbox[3] {
        let mut bx0 = (bbox[0] / CELL).floor() * CELL;
        while bx0 < bbox[2] {
            let from = [bx0.max(bbox[0]), by0.max(bbox[1])];
            let to = [(bx0 + CELL).min(bbox[2]), (by0 + CELL).min(bbox[3])];
            cells.push((from, to, average(from[0], from[1], to[0], to[1])));
            bx0 += CELL;
        }
        by0 += CELL;
    }
    cells
}

// --- what the editor shows --------------------------------------------------

/// Where an object is on the timeline, and where those boxes came from.
struct Segment {
    from: u32,
    to: u32,
    color: Color32,
}

/// One tracked object: its box on the paused frame and its timeline.
struct Object {
    class: &'static str,
    track: u64,
    /// The box on the paused frame, in scene pixels: x0, y0, x1, y1.
    bbox: [f32; 4],
    selected: bool,
    segments: &'static [Segment],
    /// The frames where a person set or corrected the box.
    keyframes: &'static [u32],
}

impl Object {
    fn label(&self) -> String {
        format_track_label(self.class, TrackId(self.track))
    }

    /// Its box on the viewer.
    fn rect(&self, map: &SceneMap) -> Rect {
        map.rect(&[self.bbox[0], self.bbox[2]], &[self.bbox[1], self.bbox[3]])
    }
}

const OBJECTS: [Object; 4] = [
    Object {
        class: "face",
        track: 1,
        bbox: [472.0, 46.0, 544.0, 138.0],
        selected: true,
        // Drawn by a person on the paused frame, tracked both ways, corrected
        // again on 520.
        segments: &[Segment {
            from: 72,
            to: 640,
            color: tokens::ORIGIN_PROPAGATED,
        }],
        keyframes: &[PLAYHEAD, 520],
    },
    Object {
        class: "face",
        track: 2,
        bbox: [48.0, 126.0, 76.0, 160.0],
        selected: false,
        segments: &[Segment {
            from: 48,
            to: 540,
            color: tokens::ORIGIN_DETECTED,
        }],
        keyframes: &[],
    },
    Object {
        class: "plate",
        track: 3,
        bbox: [144.0, 204.0, 198.0, 224.0],
        selected: false,
        // Detected, then recovered by the tracker.
        segments: &[
            Segment {
                from: 24,
                to: 430,
                color: tokens::ORIGIN_DETECTED,
            },
            Segment {
                from: 430,
                to: 520,
                color: tokens::ORIGIN_RECOVERED,
            },
        ],
        keyframes: &[],
    },
    Object {
        class: "plate",
        track: 4,
        bbox: [350.0, 175.0, 384.0, 188.0],
        selected: false,
        // Drawn by a person twice; everything between is interpolated.
        segments: &[Segment {
            from: 300,
            to: 700,
            color: tokens::ORIGIN_INTERPOLATED,
        }],
        keyframes: &[300, 700],
    },
];

/// Where every face and every plate in the illustration is: the preview must
/// never show one without a box.
#[cfg(test)]
const TARGETS: [[f32; 2]; 4] = [
    [508.0, 104.0],
    [62.0, 148.0],
    [171.0, 214.0],
    [367.0, 181.0],
];

// --- layout -----------------------------------------------------------------

/// Where everything sits inside the preview, in its own coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    /// The tool buttons, over the viewer.
    rail: Rect,
    viewer: Rect,
    transport: Rect,
    /// Ruler and lanes: one surface step below the card.
    timeline: Rect,
    ruler: Rect,
    lanes: [Rect; OBJECTS.len()],
    size: Vec2,
}

/// The layout of a preview `width` wide.
fn layout(width: f32) -> Layout {
    let pad = PAD * width / WIDTH;
    let lane_h = (LANE_H * width / WIDTH).max(tokens::SPACE_M);
    let viewer_h = ((width - 2.0 * pad) * SCENE_H / SCENE_W).round();
    let full = |top: f32, height: f32| {
        Rect::from_min_max(Pos2::new(pad, top), Pos2::new(width - pad, top + height))
    };
    let rail = full(pad, ROW_H);
    let viewer = full(rail.bottom(), viewer_h);
    let transport = full(viewer.bottom(), ROW_H);
    let timeline_top = transport.bottom();
    let ruler = full(timeline_top + tokens::SPACE_XS, RULER_H);
    let mut lanes = [Rect::NOTHING; OBJECTS.len()];
    let mut top = ruler.bottom();
    for lane in &mut lanes {
        *lane = full(top, lane_h);
        top += lane_h + tokens::SPACE_XS;
    }
    Layout {
        rail,
        viewer,
        transport,
        timeline: Rect::from_min_max(Pos2::new(pad, timeline_top), Pos2::new(width - pad, top)),
        ruler,
        lanes,
        size: Vec2::new(width, top + pad),
    }
}

/// The height the preview takes at `width`.
pub fn height_for(width: f32) -> f32 {
    layout(width).size.y
}

// --- painting ---------------------------------------------------------------

/// Paint the preview in `rect`.
pub fn paint(painter: &Painter, rect: Rect, p: &Palette) {
    // The card: the raised surface with a hairline, and on light the soft
    // shadow of a window over the desktop.
    let card = egui::Frame::new()
        .fill(p.panel_elevated)
        .stroke(Stroke::new(1.0, p.divider))
        .corner_radius(tokens::RADIUS_CARD as u8)
        .shadow(p.floating_shadow);
    painter.add(card.paint(rect.shrink(1.0)));

    let layout = layout(rect.width());
    let at = |r: Rect| r.translate(rect.min.to_vec2());
    paint_rail(painter, at(layout.rail), p);
    paint_viewer(painter, at(layout.viewer), p);
    paint_transport(painter, at(layout.transport), p);
    paint_timeline(
        painter,
        at(layout.timeline),
        at(layout.ruler),
        layout.lanes.map(at),
        p,
    );
}

/// Lay one line out, without painting it, so a row can measure before it
/// decides what fits.
fn line(painter: &Painter, text: String, font: FontId, color: Color32) -> Arc<Galley> {
    painter.layout_no_wrap(text, font, color)
}

/// Paint a laid-out line with its left edge at `x`, centered on `y`;
/// returns its right edge.
fn put(painter: &Painter, galley: Arc<Galley>, x: f32, y: f32, color: Color32) -> f32 {
    let right = x + galley.size().x;
    kit::paint_text(painter, x, y, galley, color);
    right
}

/// Paint a laid-out line with its right edge at `x`; returns its left edge.
fn put_to_left(painter: &Painter, galley: Arc<Galley>, x: f32, y: f32, color: Color32) -> f32 {
    let left = x - galley.size().x;
    kit::paint_text(painter, left, y, galley, color);
    left
}

/// Paint a button with its left edge at `x`, centered on the row; returns
/// its right edge.
fn paint_in_row(button: Button, painter: &Painter, x: f32, row: Rect, p: &Palette) -> f32 {
    // Every button in these rows is a standard 28 px control.
    let width = button.width_in(painter);
    button.paint_at(
        painter,
        Rect::from_min_size(
            Pos2::new(x, row.center().y - tokens::CONTROL_H / 2.0),
            Vec2::new(width, tokens::CONTROL_H),
        ),
        p,
    );
    x + width
}

/// The tool rail: the Select tool on, the Draw box tool off, and the
/// redaction preview switched on — the picture is the exported frame.
fn paint_rail(painter: &Painter, rail: Rect, p: &Palette) {
    let x = paint_in_row(
        Button::new("Select").icon(Icon::Select).toggle(true),
        painter,
        rail.left() + tokens::SPACE_M,
        rail,
        p,
    ) + tokens::SPACE_S;
    paint_in_row(
        Button::new("Draw box").icon(Icon::DrawBox).toggle(false),
        painter,
        x,
        rail,
        p,
    );
    let preview = Button::new("Redaction preview")
        .icon(Icon::Mosaic)
        .toggle(true);
    let width = preview.width_in(painter);
    preview.paint_at(
        painter,
        Rect::from_min_size(
            Pos2::new(
                rail.right() - tokens::SPACE_M - width,
                rail.top() + tokens::SPACE_XS,
            ),
            Vec2::new(width, tokens::CONTROL_H),
        ),
        p,
    );
}

/// The paused frame: the illustration, the redaction, the boxes.
fn paint_viewer(painter: &Painter, viewer: Rect, p: &Palette) {
    let painter = painter.with_clip_rect(viewer);
    let map = SceneMap::new(viewer);
    for shape in SCENE {
        shape.paint(&painter, &map);
    }

    // One mesh, so adjacent cells share edges and no seam shows between them.
    let mut mesh = egui::Mesh::default();
    for object in &OBJECTS {
        for (from, to, color) in mosaic(object.bbox) {
            mesh.add_colored_rect(map.span(from, to), color);
        }
    }
    painter.add(Shape::Mesh(mesh.into()));

    for object in &OBJECTS {
        let rect = object.rect(&map);
        let color = tokens::class_color_on_canvas(object.class);
        // A dark understroke, one pixel wider, as on the canvas, so the class
        // outline reads over bright footage as well as dark.
        let width = if object.selected { 3.0 } else { 1.5 };
        for stroke in [
            Stroke::new(width + 2.0, tokens::CANVAS_UNDERSTROKE),
            Stroke::new(width, color),
        ] {
            painter.rect_stroke(rect, 0.0, stroke, StrokeKind::Middle);
        }
        if object.selected {
            for corner in [
                rect.left_top(),
                rect.right_top(),
                rect.left_bottom(),
                rect.right_bottom(),
            ] {
                let handle = Rect::from_center_size(corner, Vec2::splat(10.0));
                painter.rect_filled(handle, 1.0, Color32::WHITE);
                painter.rect_stroke(handle, 1.0, Stroke::new(1.0, color), StrokeKind::Outside);
            }
        }
        kit::box_label(
            &painter,
            rect,
            &object.label(),
            object.class,
            object.selected,
            viewer,
            p,
        );
    }
}

/// What a transport row `width` wide holds next to its buttons and timecode:
/// whether the frame-rate readout fits, and whether the frame readout does.
/// `left` reaches from the row's left edge to just past the timecode.
fn transport_parts(width: f32, left: f32, frame: f32, zoom: f32, fps: f32) -> (bool, bool) {
    // The right group, read from the right edge: [fps] | [zoom].
    let divider = tokens::SPACE_S * 2.0 + 1.0;
    let right = |with_fps: bool| zoom + if with_fps { divider + fps } else { 0.0 };
    let fits = |used: f32| used + tokens::SPACE_M <= width - tokens::SPACE_M;
    let show_fps = fits(left + right(true));
    let show_frame = fits(left + frame + right(show_fps));
    (show_fps, show_frame)
}

/// The transport: step, play, step; the timecode and frame; zoom and frame
/// rate. The time is the real presentation time of the paused frame. Like
/// the transport at laptop widths, the row yields the frame rate first and
/// then the frame readout when the preview is narrow.
fn paint_transport(painter: &Painter, row: Rect, p: &Palette) {
    let y = row.center().y;
    let mono = FontId::monospace(tokens::TEXT_META);
    // Measured before anything is painted: the widths decide what fits.
    let current = line(
        painter,
        format_hms(PLAYHEAD as f64 / FPS),
        tokens::timecode_font(),
        p.text,
    );
    let total = line(
        painter,
        format!("/ {}", format_hms(FRAMES as f64 / FPS)),
        tokens::timecode_font(),
        p.text_muted,
    );
    let frame = line(
        painter,
        format!("Frame {PLAYHEAD} / {}", FRAMES - 1),
        mono.clone(),
        p.text_muted,
    );
    let zoom = line(painter, "100%".to_owned(), mono.clone(), p.text_muted);
    let fps = line(painter, format!("{:.0} fps", FPS), mono, p.text_muted);

    let mut x = row.left() + tokens::SPACE_M;
    for icon in [Icon::StepBack, Icon::Play, Icon::StepForward] {
        x = paint_in_row(kit::icon_button(icon), painter, x, row, p) + tokens::SPACE_XS;
    }
    x += tokens::SPACE_XS;
    x = put(painter, current, x, y, p.text) + tokens::SPACE_XS;
    x = put(painter, total, x, y, p.text_muted) + tokens::SPACE_S;
    let left = x - row.left();
    let (show_fps, show_frame) = transport_parts(
        row.width(),
        left,
        frame.size().x,
        zoom.size().x,
        fps.size().x,
    );
    if show_frame {
        put(painter, frame, x, y, p.text_muted);
    }

    let zoom = put_to_left(
        painter,
        zoom,
        row.right() - tokens::SPACE_M,
        y,
        p.text_muted,
    );
    if show_fps {
        let divider = zoom - tokens::SPACE_S;
        painter.line_segment(
            [
                Pos2::new(divider, y - tokens::SPACE_S),
                Pos2::new(divider, y + tokens::SPACE_S),
            ],
            Stroke::new(1.0, p.divider),
        );
        put_to_left(painter, fps, divider - tokens::SPACE_S, y, p.text_muted);
    }
}

/// The timeline: a tick every two seconds, one lane per object with its
/// runs by origin and its keyframes, the selected lane named, the playhead
/// on the corrected keyframe.
fn paint_timeline(
    painter: &Painter,
    zone: Rect,
    ruler: Rect,
    lanes: [Rect; OBJECTS.len()],
    p: &Palette,
) {
    painter.rect_filled(zone, INNER_RADIUS, p.panel);
    let left = zone.left();
    let width = zone.width();
    let x_of = |frame: u32| left + frame as f32 / FRAMES as f32 * width;

    // Ruler: a major tick every 8 s, a minor one every 2 s.
    for seconds in (0..=SECONDS).step_by(2) {
        let x = x_of(seconds * (FRAMES / SECONDS));
        let major = seconds % 8 == 0;
        painter.line_segment(
            [
                Pos2::new(x, ruler.bottom()),
                Pos2::new(x, ruler.bottom() - if major { 6.0 } else { 3.0 }),
            ],
            Stroke::new(1.0, if major { p.text_faint } else { p.divider }),
        );
        // The product's compact ruler format: m:ss.
        if major && seconds < SECONDS {
            put(
                painter,
                line(
                    painter,
                    format!("{}:{:02}", seconds / 60, seconds % 60),
                    FontId::monospace(tokens::TEXT_META),
                    p.text_muted,
                ),
                x + tokens::SPACE_XS,
                ruler.center().y,
                p.text_muted,
            );
        }
    }

    for (object, lane) in OBJECTS.iter().zip(lanes) {
        // With a selection, the other lanes fall back, as on the timeline.
        let muted = !object.selected;
        let bg = if muted {
            p.panel.gamma_multiply(0.75)
        } else {
            p.selection
        };
        painter.rect_filled(lane, tokens::RADIUS_XS, bg);
        for segment in object.segments {
            let mut color = segment.color;
            if muted {
                color = color.gamma_multiply(0.42);
            }
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(x_of(segment.from), lane.top() + 2.0),
                    Pos2::new(x_of(segment.to), lane.bottom() - 2.0),
                ),
                3.0,
                color.gamma_multiply(0.85),
            );
        }
        // A human keyframe: the amber square.
        for frame in object.keyframes {
            let square =
                Rect::from_center_size(Pos2::new(x_of(*frame), lane.center().y), Vec2::splat(10.0));
            painter.rect_filled(square, 1.5, p.keyframe_human);
            painter.rect_stroke(
                square,
                1.5,
                Stroke::new(1.0, tokens::MARKER_OUTLINE),
                StrokeKind::Inside,
            );
        }
        // The class dot on its backing, so it reads over any run.
        let backing = Pos2::new(lane.left() + 10.0, lane.center().y);
        painter.circle_filled(backing, 6.0, bg);
        let mut dot = tokens::class_color(object.class, p);
        if muted {
            dot = dot.gamma_multiply(0.55);
        }
        painter.circle_filled(backing, 4.0, dot);
        // The selected lane is named.
        if object.selected {
            let galley = painter.layout_no_wrap(
                object.label(),
                FontId::monospace(tokens::TEXT_META),
                p.on_selection,
            );
            let label = Rect::from_min_size(
                Pos2::new(lane.left() + 20.0, lane.center().y - galley.size().y / 2.0),
                galley.size() + Vec2::new(tokens::SPACE_S, 0.0),
            );
            painter.rect_filled(label, tokens::RADIUS_XS, bg.gamma_multiply(0.92));
            kit::paint_text(
                painter,
                lane.left() + 24.0,
                lane.center().y,
                galley,
                p.on_selection,
            );
        }
    }
    // The playhead, on the pixel grid, with its marker in the ruler.
    let x = (x_of(PLAYHEAD) - 0.5).round() + 0.5;
    painter.line_segment(
        [Pos2::new(x, zone.top()), Pos2::new(x, zone.bottom())],
        Stroke::new(2.0, p.playhead),
    );
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(x - 5.0, zone.top() + 1.0),
            Pos2::new(x + 5.0, zone.top() + 1.0),
            Pos2::new(x, zone.top() + 9.0),
        ],
        p.playhead,
        Stroke::NONE,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 0.01
    }

    #[test]
    fn the_layout_stacks_rail_viewer_transport_and_timeline_without_a_gap() {
        let l = layout(WIDTH);
        assert!(close(l.rail.top(), PAD));
        assert!(close(l.viewer.top(), l.rail.bottom()));
        assert!(close(l.transport.top(), l.viewer.bottom()));
        assert!(close(l.timeline.top(), l.transport.bottom()));
        assert!(close(l.size.x, WIDTH));
        assert!(close(l.size.y, l.timeline.bottom() + PAD));
        // The picture keeps the frame's 16:9.
        let ratio = l.viewer.width() / l.viewer.height();
        assert!((ratio - 16.0 / 9.0).abs() < 0.01, "{ratio}");
        assert!(close(l.ruler.top(), l.timeline.top() + tokens::SPACE_XS));
        let last = l.lanes[OBJECTS.len() - 1];
        assert!(close(last.bottom() + tokens::SPACE_XS, l.timeline.bottom()));
        for pair in l.lanes.windows(2) {
            assert!(close(pair[1].top(), pair[0].bottom() + tokens::SPACE_XS));
        }
    }

    #[test]
    fn the_layout_shrinks_as_a_whole_down_to_the_minimum_width() {
        let full = layout(WIDTH);
        let small = layout(MIN_WIDTH);
        assert!(small.size.y < full.size.y);
        assert!(close(small.size.x, MIN_WIDTH));
        let ratio = small.viewer.width() / small.viewer.height();
        assert!((ratio - 16.0 / 9.0).abs() < 0.01, "{ratio}");
        // Lanes never get too thin to hold a dot and a name.
        assert!(small.lanes[0].height() >= tokens::SPACE_M);
        assert!(small.rail.height() >= tokens::CONTROL_H);
    }

    #[test]
    fn the_pixelation_tiles_each_box_on_the_frame_grid() {
        for object in &OBJECTS {
            let [x0, y0, x1, y1] = object.bbox;
            let cells = mosaic(object.bbox);
            assert!(!cells.is_empty(), "{}", object.label());
            let mut area = 0.0;
            for (from, to, _) in &cells {
                // Inside the box…
                assert!(from[0] >= x0 && from[1] >= y0 && to[0] <= x1 && to[1] <= y1);
                // …and on the grid, except where the box cuts the cell off.
                for (edge, low, high) in [(from[0], x0, x1), (to[0], x0, x1)] {
                    assert!(
                        close(edge % CELL, 0.0) || close(edge, low) || close(edge, high),
                        "{}: {edge}",
                        object.label()
                    );
                }
                area += (to[0] - from[0]) * (to[1] - from[1]);
            }
            // Together the cells are exactly the box.
            assert!(close(area, (x1 - x0) * (y1 - y0)), "{}", object.label());
        }
    }

    #[test]
    fn the_transport_yields_the_frame_rate_and_then_the_frame() {
        // Widths as laid out at the design scale: the row up to the
        // timecode, then the frame readout, the zoom and the frame rate.
        let parts = |width: f32| transport_parts(width, 275.0, 108.0, 29.0, 43.0);
        assert_eq!(parts(WIDTH), (true, true));
        // The narrowest preview: no room for the frame readout.
        assert_eq!(parts(MIN_WIDTH), (true, false));
        // Narrower still: the frame rate goes too.
        assert_eq!(parts(360.0), (false, false));
    }

    #[test]
    fn scene_points_map_onto_the_viewer_by_axis() {
        let map = SceneMap::new(Rect::from_min_max(
            Pos2::new(100.0, 200.0),
            Pos2::new(716.0, 546.5),
        ));
        assert_eq!(map.pt(0.0, 0.0), Pos2::new(100.0, 200.0));
        assert_eq!(map.pt(SCENE_W, SCENE_H), Pos2::new(716.0, 546.5));
        let span = map.span([8.0, 16.0], [16.0, 24.0]);
        assert_eq!(
            span,
            Rect::from_min_max(Pos2::new(108.0, 216.0), Pos2::new(116.0, 224.0))
        );
        assert_eq!(map.rect(&[8.0, 16.0], &[16.0, 24.0]), span);
    }

    #[test]
    fn a_cell_inside_one_flat_shape_takes_exactly_its_color() {
        assert_eq!(scene_at(508.0, 120.0), SKIN);
        assert_eq!(average(504.0, 118.0, 512.0, 122.0), SKIN);
        assert_eq!(scene_at(508.0, 60.0), HAIR);
        assert_eq!(average(500.0, 56.0, 516.0, 64.0), HAIR);
    }

    #[test]
    fn every_face_and_plate_in_the_picture_has_a_box() {
        for target in TARGETS {
            let boxes: Vec<&Object> = OBJECTS
                .iter()
                .filter(|o| {
                    target[0] >= o.bbox[0]
                        && target[0] <= o.bbox[2]
                        && target[1] >= o.bbox[1]
                        && target[1] <= o.bbox[3]
                })
                .collect();
            assert_eq!(boxes.len(), 1, "{target:?} is in {} boxes", boxes.len());
        }
        assert_eq!(TARGETS.len(), OBJECTS.len());
    }

    #[test]
    fn the_playhead_rests_on_a_frame_a_person_corrected() {
        assert!(OBJECTS[0].keyframes.contains(&PLAYHEAD));
    }

    #[test]
    fn the_timeline_covers_the_clip_and_names_the_objects_the_editor_way() {
        // The playhead is on the selected object's lane.
        assert_eq!(OBJECTS.iter().filter(|o| o.selected).count(), 1);
        assert!(OBJECTS[0].selected);
        for object in &OBJECTS {
            for segment in object.segments {
                assert!(
                    segment.from < segment.to && segment.to <= FRAMES,
                    "{}",
                    object.label()
                );
            }
            assert!(object.keyframes.iter().all(|f| *f < FRAMES));
        }
        assert_eq!(OBJECTS[0].label(), "Face #1");
        assert_eq!(OBJECTS[3].label(), "Plate #4");
        assert_eq!(format_hms(PLAYHEAD as f64 / FPS), "0:07.467");
        assert_eq!(format_hms(SECONDS as f64), "0:24.000");
    }
}
