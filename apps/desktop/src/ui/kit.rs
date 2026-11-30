//! The widget kit: the few controls the interface is built from, drawn from
//! the tokens so every button, icon, keycap and dot is the same everywhere.
//!
//! - one line-icon set (16 px, 1.5 px stroke) drawn with the painter — no
//!   emoji or text glyphs stand in for icons
//! - buttons in four styles with one height and one radius
//! - keycaps for keyboard shortcuts
//! - the class dot (the product's signature: periwinkle for faces, teal for
//!   plates) wherever an object is named

use egui::{
    Color32, FontId, Pos2, Response, RichText, Sense, Shape, Stroke, StrokeKind, Ui, WidgetInfo,
    WidgetType,
};

use super::tokens::{self, Palette};

/// The line icons. Drawn, never typed: every one is 16 px with a 1.5 px stroke
/// and takes the color of the text it sits next to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Play,
    Pause,
    StepBack,
    StepForward,
    ChevronLeft,
    ChevronDown,
    ChevronUp,
    PrevKeyframe,
    NextKeyframe,
    Search,
    ZoomIn,
    ZoomOut,
    Fit,
    Select,
    DrawBox,
    TrackBoth,
    ArrowLeft,
    ArrowRight,
    JumpTo,
    Warning,
    Folder,
    Reveal,
    /// A pixel mosaic: the redaction itself.
    Mosaic,
}

impl Icon {
    /// The control's name for assistive technology.
    pub fn name(self) -> &'static str {
        match self {
            Icon::Play => "Play",
            Icon::Pause => "Pause",
            Icon::StepBack => "Step back one frame",
            Icon::StepForward => "Step forward one frame",
            Icon::ChevronLeft => "Back",
            Icon::ChevronDown => "Show more",
            Icon::ChevronUp => "Show fewer",
            Icon::PrevKeyframe => "Previous keyframe",
            Icon::NextKeyframe => "Next keyframe",
            Icon::Search => "Search",
            Icon::ZoomIn => "Zoom in",
            Icon::ZoomOut => "Zoom out",
            Icon::Fit => "Fit",
            Icon::Select => "Select tool",
            Icon::DrawBox => "Draw box tool",
            Icon::TrackBoth => "Track both directions",
            Icon::ArrowLeft => "Backward",
            Icon::ArrowRight => "Forward",
            Icon::JumpTo => "Jump to",
            Icon::Warning => "Warning",
            Icon::Folder => "Browse",
            Icon::Reveal => "Reveal in file manager",
            Icon::Mosaic => "Redaction preview",
        }
    }

    /// Paint the icon centered on `center` in `color`.
    pub fn paint(self, painter: &egui::Painter, center: Pos2, color: Color32) {
        let s = |x: f32, y: f32| Pos2::new(center.x + x - 8.0, center.y + y - 8.0);
        let stroke = Stroke::new(tokens::ICON_STROKE, color);
        let line = |pts: &[(f32, f32)]| {
            painter.add(Shape::line(
                pts.iter().map(|&(x, y)| s(x, y)).collect(),
                stroke,
            ));
        };
        let closed = |pts: &[(f32, f32)]| {
            painter.add(Shape::closed_line(
                pts.iter().map(|&(x, y)| s(x, y)).collect(),
                stroke,
            ));
        };
        let dot = |x: f32, y: f32, r: f32| painter.circle_filled(s(x, y), r, color);
        let corners = || {
            line(&[(2.5, 5.5), (2.5, 2.5), (5.5, 2.5)]);
            line(&[(10.5, 2.5), (13.5, 2.5), (13.5, 5.5)]);
            line(&[(13.5, 10.5), (13.5, 13.5), (10.5, 13.5)]);
            line(&[(5.5, 13.5), (2.5, 13.5), (2.5, 10.5)]);
        };
        let lens = |plus: Option<bool>| {
            painter.circle_stroke(s(7.0, 7.0), 4.2, stroke);
            line(&[(10.2, 10.2), (13.5, 13.5)]);
            if plus == Some(true) {
                line(&[(5.4, 7.0), (8.6, 7.0)]);
                line(&[(7.0, 5.4), (7.0, 8.6)]);
            } else if plus == Some(false) {
                line(&[(5.4, 7.0), (8.6, 7.0)]);
            }
        };
        match self {
            Icon::Play => closed(&[(5.5, 3.5), (12.5, 8.0), (5.5, 12.5)]),
            Icon::Pause => {
                line(&[(5.5, 3.5), (5.5, 12.5)]);
                line(&[(10.5, 3.5), (10.5, 12.5)]);
            }
            Icon::StepBack => {
                line(&[(4.0, 3.5), (4.0, 12.5)]);
                closed(&[(12.5, 3.5), (12.5, 12.5), (6.0, 8.0)]);
            }
            Icon::StepForward => {
                line(&[(12.0, 3.5), (12.0, 12.5)]);
                closed(&[(3.5, 3.5), (10.0, 8.0), (3.5, 12.5)]);
            }
            Icon::ChevronLeft => line(&[(10.0, 3.5), (5.5, 8.0), (10.0, 12.5)]),
            Icon::ChevronDown => line(&[(3.5, 6.0), (8.0, 10.5), (12.5, 6.0)]),
            Icon::ChevronUp => line(&[(3.5, 10.0), (8.0, 5.5), (12.5, 10.0)]),
            Icon::PrevKeyframe => {
                line(&[(5.5, 4.5), (2.5, 8.0), (5.5, 11.5)]);
                closed(&[(11.0, 4.5), (14.5, 8.0), (11.0, 11.5), (7.5, 8.0)]);
            }
            Icon::NextKeyframe => {
                line(&[(10.5, 4.5), (13.5, 8.0), (10.5, 11.5)]);
                closed(&[(5.0, 4.5), (8.5, 8.0), (5.0, 11.5), (1.5, 8.0)]);
            }
            Icon::Search => lens(None),
            Icon::ZoomIn => lens(Some(true)),
            Icon::ZoomOut => lens(Some(false)),
            Icon::Fit => corners(),
            Icon::Select => closed(&[
                (4.0, 2.5),
                (4.0, 12.0),
                (6.7, 9.7),
                (8.5, 13.3),
                (10.3, 12.4),
                (8.5, 8.9),
                (12.0, 8.6),
            ]),
            Icon::DrawBox => {
                corners();
                line(&[(8.0, 6.0), (8.0, 10.0)]);
                line(&[(6.0, 8.0), (10.0, 8.0)]);
            }
            Icon::TrackBoth => {
                line(&[(2.5, 8.0), (13.5, 8.0)]);
                line(&[(5.5, 4.8), (2.3, 8.0), (5.5, 11.2)]);
                line(&[(10.5, 4.8), (13.7, 8.0), (10.5, 11.2)]);
            }
            Icon::ArrowLeft => {
                line(&[(13.0, 8.0), (3.0, 8.0)]);
                line(&[(6.5, 4.5), (3.0, 8.0), (6.5, 11.5)]);
            }
            Icon::ArrowRight => {
                line(&[(3.0, 8.0), (13.0, 8.0)]);
                line(&[(9.5, 4.5), (13.0, 8.0), (9.5, 11.5)]);
            }
            Icon::JumpTo => {
                line(&[(4.0, 3.0), (4.0, 9.0), (10.5, 9.0)]);
                line(&[(8.0, 6.5), (10.8, 9.0), (8.0, 11.5)]);
                line(&[(3.0, 13.5), (13.0, 13.5)]);
            }
            Icon::Warning => {
                closed(&[(8.0, 2.5), (14.0, 13.0), (2.0, 13.0)]);
                line(&[(8.0, 6.5), (8.0, 9.5)]);
                dot(8.0, 11.4, 0.8);
            }
            Icon::Folder => closed(&[
                (2.0, 4.5),
                (6.5, 4.5),
                (8.0, 6.0),
                (14.0, 6.0),
                (14.0, 13.0),
                (2.0, 13.0),
            ]),
            Icon::Reveal => {
                line(&[(3.0, 7.0), (3.0, 13.0), (12.5, 13.0), (12.5, 7.0)]);
                line(&[(8.0, 9.5), (14.0, 3.5)]);
                line(&[(10.5, 3.5), (14.0, 3.5), (14.0, 7.0)]);
            }
            Icon::Mosaic => {
                for (x, y) in [(3.0, 3.0), (9.0, 3.0), (3.0, 9.0), (9.0, 9.0)] {
                    painter.rect_stroke(
                        egui::Rect::from_min_size(s(x, y), egui::vec2(4.0, 4.0)),
                        0.0,
                        stroke,
                        StrokeKind::Middle,
                    );
                }
            }
        }
    }

    /// Paint the icon centered inside `rect`.
    pub fn paint_in(self, painter: &egui::Painter, rect: egui::Rect, color: Color32) {
        self.paint(painter, rect.center(), color);
    }
}

/// How a button reads. One `Primary` per screen; everything else stays quiet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonStyle {
    /// The one emphasized action: solid accent, accent ink.
    Primary,
    /// A resting control: the raised surface with a hairline.
    Secondary,
    /// A toolbar control with no fill until hovered.
    Quiet,
    /// A toggle that is on, or a selected item: the selection surface.
    Selected,
}

/// A kit button. Start with [`button`] or [`icon_button`], then chain.
pub struct Button {
    text: String,
    icon: Option<Icon>,
    style: ButtonStyle,
    height: f32,
    min_width: f32,
    full_width: bool,
    tooltip: Option<String>,
    /// Accessible name; defaults to the label or the icon's name.
    name: Option<String>,
    /// Optional overrides (a destructive confirm wears the error color).
    ink: Option<Color32>,
    stroke_color: Option<Color32>,
}

/// A standard 28 px button in the `Secondary` style.
pub fn button(ui: &mut Ui, text: impl Into<String>) -> Button {
    let _ = ui;
    Button::new(text)
}

/// A square icon-only button.
pub fn icon_button(icon: Icon) -> Button {
    Button {
        text: String::new(),
        icon: Some(icon),
        style: ButtonStyle::Quiet,
        height: tokens::CONTROL_H,
        min_width: tokens::CONTROL_H,
        full_width: false,
        tooltip: None,
        name: Some(icon.name().to_owned()),
        ink: None,
        stroke_color: None,
    }
}

impl Button {
    /// A standard 28 px button in the `Secondary` style, without a `Ui`: for
    /// measuring and painting one where no control lives.
    pub fn new(text: impl Into<String>) -> Self {
        Button {
            text: text.into(),
            icon: None,
            style: ButtonStyle::Secondary,
            height: tokens::CONTROL_H,
            min_width: 0.0,
            full_width: false,
            tooltip: None,
            name: None,
            ink: None,
            stroke_color: None,
        }
    }

    pub fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }
    pub fn style(mut self, style: ButtonStyle) -> Self {
        self.style = style;
        self
    }
    /// A toggle: `Selected` when on, `Quiet` when off.
    pub fn toggle(self, on: bool) -> Self {
        self.style(if on {
            ButtonStyle::Selected
        } else {
            ButtonStyle::Quiet
        })
    }
    /// Compact height for dense rows (24 px, 12 px label).
    pub fn small(mut self) -> Self {
        self.height = tokens::CHIP_H;
        self
    }
    /// An explicit height (navigation rows are 32 px).
    pub fn height(mut self, height: f32) -> Self {
        self.height = height;
        self
    }
    pub fn min_width(mut self, w: f32) -> Self {
        self.min_width = w;
        self
    }
    pub fn full_width(mut self) -> Self {
        self.full_width = true;
        self
    }
    pub fn tooltip(mut self, tooltip: impl Into<String>) -> Self {
        self.tooltip = Some(tooltip.into());
        self
    }
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    /// Override the label and icon color.
    pub fn ink(mut self, color: Color32) -> Self {
        self.ink = Some(color);
        self
    }
    /// Override the outline color.
    pub fn stroke_color(mut self, color: Color32) -> Self {
        self.stroke_color = Some(color);
        self
    }

    /// The width this button will take in `ui` (icon, label, padding).
    pub fn width(&self, ui: &Ui) -> f32 {
        self.width_in(ui.painter())
    }

    /// [`Self::width`], measured with a painter alone.
    pub fn width_in(&self, painter: &egui::Painter) -> f32 {
        let small = self.height < tokens::CONTROL_H;
        let font = FontId::proportional(if small {
            tokens::TEXT_META
        } else {
            tokens::TEXT_BODY
        });
        let pad_x = if small {
            tokens::SPACE_S
        } else {
            tokens::SPACE_M
        };
        let text_w = if self.text.is_empty() {
            0.0
        } else {
            painter
                .layout_no_wrap(self.text.clone(), font, Color32::PLACEHOLDER)
                .size()
                .x
        };
        let icon_w = if self.icon.is_some() {
            tokens::ICON_SIZE + tokens::ICON_GAP
        } else {
            0.0
        };
        (pad_x * 2.0 + icon_w + text_w).max(self.min_width)
    }

    /// Paint the button at rest inside `rect`: exactly what a live control
    /// looks like, with nothing to click, hover or focus. For pictures of
    /// the interface (the empty state's preview); a control goes through
    /// [`Self::ui`].
    pub fn paint_at(self, painter: &egui::Painter, rect: egui::Rect, p: &Palette) {
        self.paint(painter, rect, p, false, false);
    }

    /// The label and icon color of the style, before any override.
    fn ink_of(&self, p: &Palette) -> Color32 {
        match self.style {
            ButtonStyle::Primary => p.accent_text,
            ButtonStyle::Secondary | ButtonStyle::Quiet => p.text,
            ButtonStyle::Selected => p.on_selection,
        }
    }

    /// Lay the button out and return its response.
    pub fn ui(self, ui: &mut Ui, p: &Palette) -> Response {
        let mut button = self;
        let tooltip = button.tooltip.take();
        let width = if button.full_width {
            ui.available_width()
        } else {
            button.width(ui)
        };
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, button.height), Sense::click());
        let name = button.name.clone().unwrap_or_else(|| button.text.clone());
        resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, name.clone()));
        if ui.is_rect_visible(rect) {
            let hovered = ui.is_enabled() && resp.hovered();
            let pressed = hovered && resp.is_pointer_button_down_on();
            let painter = ui.painter_at(rect);
            // A disabled control wears the grayed-out ink of its style.
            if !ui.is_enabled() {
                let gray = ui
                    .visuals()
                    .gray_out(button.ink.unwrap_or_else(|| button.ink_of(p)));
                button = button.ink(gray);
            }
            let height = button.height;
            button.paint(&painter, rect, p, hovered, pressed);
            if resp.has_focus() {
                // Keyboard focus ring.
                let radius = if height < tokens::CONTROL_H {
                    tokens::RADIUS_XS
                } else {
                    tokens::RADIUS_CONTROL
                };
                painter.rect_stroke(rect, radius, Stroke::new(2.0, p.accent), StrokeKind::Inside);
            }
        }
        match tooltip {
            Some(text) => resp.on_hover_text(text),
            None => resp,
        }
    }

    fn paint(
        self,
        painter: &egui::Painter,
        rect: egui::Rect,
        p: &Palette,
        hovered: bool,
        pressed: bool,
    ) {
        let ink = self.ink.unwrap_or_else(|| self.ink_of(p));
        let small = self.height < tokens::CONTROL_H;
        let font = FontId::proportional(if small {
            tokens::TEXT_META
        } else {
            tokens::TEXT_BODY
        });
        let galley = painter.layout_no_wrap(self.text.clone(), font, Color32::PLACEHOLDER);
        let icon_w = if self.icon.is_some() {
            tokens::ICON_SIZE + tokens::ICON_GAP
        } else {
            0.0
        };
        let pad_x = if small {
            tokens::SPACE_S
        } else {
            tokens::SPACE_M
        };
        let radius = if small {
            tokens::RADIUS_XS
        } else {
            tokens::RADIUS_CONTROL
        };
        let hairline = Stroke::new(1.0, p.divider);
        let (mut fill, stroke) = match self.style {
            ButtonStyle::Primary => (p.accent, Stroke::NONE),
            ButtonStyle::Secondary => (p.panel_elevated, hairline),
            ButtonStyle::Quiet => (Color32::TRANSPARENT, Stroke::NONE),
            ButtonStyle::Selected => (p.selection, hairline),
        };
        let stroke = match self.stroke_color {
            Some(color) if stroke != Stroke::NONE => Stroke::new(1.0, color),
            _ => stroke,
        };
        if pressed {
            fill = match self.style {
                ButtonStyle::Primary => p.accent.linear_multiply(0.9),
                _ => p.hover.linear_multiply(0.94),
            };
        } else if hovered {
            fill = match self.style {
                ButtonStyle::Primary => p.accent.linear_multiply(1.06),
                _ => p.hover,
            };
        }
        if fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, radius, fill);
        }
        if stroke != Stroke::NONE {
            painter.rect_stroke(rect, radius, stroke, StrokeKind::Inside);
        }
        let left = rect.left() + pad_x;
        if let Some(icon) = self.icon {
            let center = if self.text.is_empty() {
                rect.center()
            } else {
                Pos2::new(left + tokens::ICON_SIZE / 2.0, rect.center().y)
            };
            icon.paint(painter, center, ink);
        }
        if !self.text.is_empty() {
            // The label is laid out with the placeholder color, so the
            // fallback IS its color: it must be real.
            paint_text(painter, left + icon_w, rect.center().y, galley, ink);
        }
    }
}

/// A filter chip: compact, `Selected` when on.
pub fn chip(ui: &mut Ui, p: &Palette, text: &str, selected: bool) -> Response {
    button(ui, text)
        .small()
        .style(if selected {
            ButtonStyle::Selected
        } else {
            ButtonStyle::Secondary
        })
        .ui(ui, p)
}

/// A small keycap for one shortcut key ("T", "Cmd", "[").
pub fn keycap(ui: &mut Ui, p: &Palette, key: &str) -> Response {
    let galley = ui.painter().layout_no_wrap(
        key.to_owned(),
        FontId::monospace(tokens::TEXT_META),
        p.text_muted,
    );
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(
            galley.size().x + tokens::SPACE_S + 2.0,
            tokens::CHIP_H - tokens::SPACE_XS,
        ),
        Sense::hover(),
    );
    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, tokens::RADIUS_XS, p.panel_elevated);
        painter.rect_stroke(
            rect,
            tokens::RADIUS_XS,
            Stroke::new(1.0, p.divider),
            StrokeKind::Inside,
        );
        paint_text(
            &painter,
            rect.left() + (tokens::SPACE_S + 2.0) / 2.0,
            rect.center().y,
            galley,
            p.text_muted,
        );
    }
    resp
}

/// A row of keycaps for one shortcut ("Cmd" + "E").
pub fn keycaps(ui: &mut Ui, p: &Palette, keys: &[impl AsRef<str>]) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
        for key in keys {
            keycap(ui, p, key.as_ref());
        }
    });
}

/// The keys of a shortcut as keycap labels, in the platform's words
/// ("Cmd" on macOS, "Ctrl" elsewhere): `["Cmd", "T"]`.
pub fn shortcut_keys(modifiers: egui::Modifiers, key: &str) -> Vec<String> {
    let mut keys = Vec::new();
    if modifiers.command {
        keys.push(if is_mac() { "Cmd" } else { "Ctrl" }.to_owned());
    }
    if modifiers.alt {
        keys.push("Alt".to_owned());
    }
    if modifiers.shift {
        keys.push("Shift".to_owned());
    }
    keys.push(key.to_owned());
    keys
}

/// Paint a laid-out line of text with its left edge at `left_x`, vertically
/// centered on `center_y`. (`Painter::galley` takes the galley's top-left
/// corner; passing a center there drops every line to the bottom of its box.)
pub fn paint_text(
    painter: &egui::Painter,
    left_x: f32,
    center_y: f32,
    galley: std::sync::Arc<egui::Galley>,
    fallback: Color32,
) {
    let pos = Pos2::new(left_x, center_y - galley.size().y / 2.0);
    painter.galley(pos, galley, fallback);
}

/// The class dot: periwinkle for a face, teal for a plate.
pub fn paint_class_dot(
    painter: &egui::Painter,
    center: Pos2,
    class_name: &str,
    p: &Palette,
    d: f32,
) {
    painter.circle_filled(center, d / 2.0, tokens::class_color(class_name, p));
}

/// A class dot that takes its own square of layout (the icon column of a row).
pub fn class_dot(ui: &mut Ui, p: &Palette, class_name: &str, d: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(d, d), Sense::hover());
    if ui.is_rect_visible(rect) {
        paint_class_dot(ui.painter(), rect.center(), class_name, p, d);
    }
    resp
}

/// An object's name on the video: a dark chip above its box, with the class
/// dot ("Face #1"), outlined with the accent while the object is selected.
/// The chip stays inside `bounds`; above a box at the top edge it moves
/// into the box instead of leaving the picture.
pub fn box_label(
    painter: &egui::Painter,
    box_rect: egui::Rect,
    text: &str,
    class_name: &str,
    selected: bool,
    bounds: egui::Rect,
    p: &Palette,
) {
    let font = FontId::proportional(tokens::TEXT_META);
    let galley = painter.layout_no_wrap(text.to_owned(), font, Color32::WHITE);
    let dot = 6.0;
    let pad_x = tokens::SPACE_XS + 2.0;
    let pad_y = tokens::SPACE_XS / 2.0;
    let size = egui::Vec2::new(
        pad_x * 2.0 + dot + tokens::SPACE_XS + galley.size().x,
        galley.size().y + pad_y * 2.0,
    );
    let mut min = Pos2::new(box_rect.left(), box_rect.top() - size.y - 2.0);
    if min.y < bounds.top() {
        min.y = box_rect.top() + 2.0; // inside the box when clipped at the top
    }
    min.x = min
        .x
        .clamp(bounds.left(), (bounds.right() - size.x).max(bounds.left()));
    let rect = egui::Rect::from_min_size(min, size);
    painter.rect_filled(rect, tokens::RADIUS_XS, tokens::CANVAS_LABEL_BG);
    if selected {
        painter.rect_stroke(
            rect,
            tokens::RADIUS_XS,
            Stroke::new(1.0, p.accent),
            StrokeKind::Inside,
        );
    }
    painter.circle_filled(
        Pos2::new(rect.left() + pad_x + dot / 2.0, rect.center().y),
        dot / 2.0,
        tokens::class_color_on_canvas(class_name),
    );
    paint_text(
        painter,
        rect.left() + pad_x + dot + tokens::SPACE_XS,
        rect.center().y,
        galley,
        Color32::WHITE,
    );
}

/// A label and its right-aligned value on one row (the key–value rows of the
/// inspector, the result panel and the export preflight).
pub fn value_row(ui: &mut Ui, p: &Palette, label: &str, value: RichText) {
    ui.horizontal(|ui| {
        ui.label(tokens::meta(label, p));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(value);
        });
    });
}

/// The name of a key as the platform writes it (⌘ on macOS, Ctrl elsewhere).
pub fn shortcut(ctx: &egui::Context, modifiers: egui::Modifiers, key: egui::Key) -> String {
    ctx.format_shortcut(&egui::KeyboardShortcut::new(modifiers, key))
}

/// `true` on macOS, where shortcuts are written with the Command key.
pub fn is_mac() -> bool {
    cfg!(target_os = "macos")
}

/// A 1 px hairline across the top of the row being laid out (the separator
/// between stacked bars).
pub fn top_hairline(ui: &Ui, p: &Palette) {
    let rect = ui.max_rect();
    // Half a pixel in, so a 1 px line lands on one device row at 1x.
    ui.painter().hline(
        rect.left()..=rect.right(),
        rect.top() + 0.5,
        Stroke::new(1.0, p.divider),
    );
}

/// The timecode readout: the current time in primary ink, the total in muted
/// ink, both in the tabular mono.
pub fn timecode(ui: &mut Ui, p: &Palette, current: &str, total: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_XS;
        ui.label(tokens::timecode(current.to_owned()).color(p.text));
        ui.label(tokens::timecode(format!("/ {total}")).color(p.text_muted));
    });
}

/// A status row centered in its parent (for centered columns, where a plain
/// row would fall to the left edge).
pub fn status_centered(ui: &mut Ui, text: impl Into<String>, color: Color32) -> Response {
    let text = text.into();
    let width = ui
        .painter()
        .layout_no_wrap(text.clone(), FontId::proportional(tokens::TEXT_META), color)
        .size()
        .x
        + tokens::ICON_SIZE
        + tokens::SPACE_S;
    ui.allocate_ui_with_layout(
        egui::vec2(width, tokens::SPACE_XXL),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| status(ui, text, color),
    )
    .inner
}

/// A small status dot and its text (live, complete, failed).
pub fn status(ui: &mut Ui, text: impl Into<String>, color: Color32) -> Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        let (rect, resp) =
            ui.allocate_exact_size(egui::vec2(tokens::SPACE_S, tokens::SPACE_S), Sense::hover());
        ui.painter().circle_filled(rect.center(), 3.0, color);
        ui.label(tokens::meta(text, &Palette::of(ui.ctx())));
        resp
    })
    .inner
}

/// A section label inside a panel: 12 px medium muted, closer to its own
/// items (4 px) than to the section above it (16 px).
pub fn section_label(ui: &mut Ui, p: &Palette, title: &str) {
    ui.add_space(tokens::SPACE_L);
    ui.label(tokens::medium_at(title, tokens::TEXT_META).color(p.text_muted));
}

/// A tooltip that explains the action and ends with its shortcut as keycaps.
pub fn tooltip_with_keys(
    resp: Response,
    p: &Palette,
    text: impl Into<String>,
    keys: &[String],
) -> Response {
    let text = text.into();
    resp.on_hover_ui(|ui| {
        ui.set_max_width(280.0);
        ui.add(egui::Label::new(egui::RichText::new(text).color(p.text)).wrap());
        ui.add_space(tokens::SPACE_XS);
        keycaps(ui, p, keys);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::tokens;

    /// A context with the BlurCue theme.
    fn themed() -> (egui::Context, Palette) {
        let ctx = egui::Context::default();
        tokens::install(&ctx, tokens::AppearancePreference::Dark);
        let p = Palette::of(&ctx);
        (ctx, p)
    }

    /// Lay one button out with `events` this frame (a fresh `Ui` every
    /// frame, as in the app); returns its rect and every color painted
    /// inside it.
    fn paint(
        ctx: &egui::Context,
        p: &Palette,
        button: Button,
        events: Vec<egui::Event>,
        disabled: bool,
    ) -> (egui::Rect, Vec<Color32>) {
        let mut rect = egui::Rect::NAN;
        // `run` takes a closure it may call more than once.
        let mut button = Some(button);
        let full = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    Pos2::ZERO,
                    egui::vec2(400.0, 300.0),
                )),
                events,
                time: Some(1.0),
                predicted_dt: 1.0 / 60.0,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let mut ui = ui.new_child(egui::UiBuilder::new().max_rect(
                        egui::Rect::from_min_size(Pos2::new(100.0, 100.0), egui::vec2(200.0, 60.0)),
                    ));
                    if disabled {
                        ui.disable();
                    }
                    rect = button.take().expect("one call").ui(&mut ui, p).rect;
                });
            },
        );
        let mut colors = Vec::new();
        for primitive in ctx.tessellate(full.shapes, 1.0) {
            if let egui::epaint::Primitive::Mesh(mesh) = &primitive.primitive {
                for vertex in &mesh.vertices {
                    // Inside the button, clear of its 1 px hairline.
                    if rect.shrink(2.0).contains(vertex.pos) {
                        colors.push(vertex.color);
                    }
                }
            }
        }
        (rect, colors)
    }

    fn sorted(mut colors: Vec<Color32>) -> Vec<Color32> {
        colors.sort_by_key(|c| c.to_array());
        colors
    }

    /// The brightest channel of the label's paint (text vertices carry the
    /// ink, modulated by glyph coverage); the fill's own color is left out.
    /// Light ink reads high.
    fn label_peak(colors: &[Color32], fill: Color32) -> u8 {
        colors
            .iter()
            .filter(|c| **c != fill && c.a() > 0)
            .map(|c| c.r().max(c.g()).max(c.b()))
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn a_button_takes_its_fill_from_the_pointer() {
        let (ctx, p) = themed();
        let resting = Button::new("Continue");
        let primary = || Button::new("Continue").style(ButtonStyle::Primary);
        let (rect, _) = paint(&ctx, &p, resting, vec![], false);
        let over = rect.center();
        let away = Pos2::new(20.0, 20.0);
        let press = |pressed| egui::Event::PointerButton {
            pos: over,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };

        // Resting: the raised surface, the text ink, no hover.
        let colors = paint(
            &ctx,
            &p,
            Button::new("Continue"),
            vec![egui::Event::PointerMoved(away)],
            false,
        )
        .1;
        assert!(colors.contains(&p.panel_elevated), "{colors:?}");
        assert!(!colors.contains(&p.hover), "{colors:?}");
        assert!(label_peak(&colors, p.panel_elevated) >= 0x80, "{colors:?}");

        // Hovered: the hover surface.
        let colors = paint(
            &ctx,
            &p,
            Button::new("Continue"),
            vec![egui::Event::PointerMoved(over)],
            false,
        )
        .1;
        assert!(colors.contains(&p.hover), "{colors:?}");

        // Pressed, then released while still over it.
        let pressed = paint(&ctx, &p, Button::new("Continue"), vec![press(true)], false).1;
        assert!(
            pressed.contains(&p.hover.linear_multiply(0.94)),
            "{pressed:?}"
        );
        let released = paint(&ctx, &p, Button::new("Continue"), vec![press(false)], false).1;
        assert!(released.contains(&p.hover), "{released:?}");

        // A primary action lightens under the pointer.
        let colors = paint(
            &ctx,
            &p,
            primary(),
            vec![egui::Event::PointerMoved(over)],
            false,
        )
        .1;
        assert!(
            colors.contains(&p.accent.linear_multiply(1.06)),
            "{colors:?}"
        );

        // A disabled control ignores the pointer: with the pointer over it,
        // it paints exactly what it paints with the pointer away. (egui fades
        // everything a disabled `Ui` paints; that is not the button's doing.)
        let pointer_away = paint(
            &ctx,
            &p,
            Button::new("Continue"),
            vec![egui::Event::PointerMoved(away)],
            true,
        )
        .1;
        let pointer_over = paint(
            &ctx,
            &p,
            Button::new("Continue"),
            vec![egui::Event::PointerMoved(over)],
            true,
        )
        .1;
        assert_eq!(sorted(pointer_away), sorted(pointer_over));
    }
}
