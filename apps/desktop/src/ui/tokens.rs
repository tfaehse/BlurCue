//! Design tokens: the single visual system for the editor (type, spacing,
//! radii, surfaces, text roles, semantic hues), the egui theme installer, and
//! the user's appearance preference (System / Dark / Light).
//!
//! The design system: IBM Plex Sans and Mono (bundled, so every platform
//! renders the same type) on a 4 px grid; neutral panels with fine dividers
//! and ONE blue accent, reserved for the primary action, the selection and the
//! focus ring. Rich colour belongs to the product's own content — class
//! outlines on the canvas, origin colours on the timeline lanes — never to
//! the chrome. System is the shipping default; an explicit Dark or Light
//! choice persists app-wide (a small JSON next to settings.json), and
//! switching appearance keeps playback, selection and drafts. Canvas/track
//! colors always come from here — no inline Color32 constants elsewhere.

use blurcue_domain::ObservationOrigin;
use egui::{
    Color32, Context, FontData, FontDefinitions, FontFamily, FontId, Margin, RichText, Vec2,
    Visuals,
};
use std::sync::Arc;

/// The user's appearance preference. `System` follows the OS and is the
/// shipping default; Dark/Light persist once chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AppearancePreference {
    #[default]
    System,
    Dark,
    Light,
}

impl AppearancePreference {
    /// The egui theme preference this maps to.
    pub fn to_egui(self) -> egui::ThemePreference {
        match self {
            AppearancePreference::System => egui::ThemePreference::System,
            AppearancePreference::Dark => egui::ThemePreference::Dark,
            AppearancePreference::Light => egui::ThemePreference::Light,
        }
    }

    /// The current effective preference (what the Settings control shows).
    pub fn of(ctx: &Context) -> Self {
        match ctx.options(|o| o.theme_preference) {
            egui::ThemePreference::Light => AppearancePreference::Light,
            egui::ThemePreference::Dark => AppearancePreference::Dark,
            egui::ThemePreference::System => AppearancePreference::System,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "system" => Some(AppearancePreference::System),
            "dark" => Some(AppearancePreference::Dark),
            "light" => Some(AppearancePreference::Light),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            AppearancePreference::System => "system",
            AppearancePreference::Dark => "dark",
            AppearancePreference::Light => "light",
        }
    }
}

/// Apply a preference to the running app (both token palettes stay
/// installed; this only switches which one resolves).
pub fn set_appearance(ctx: &Context, pref: AppearancePreference) {
    ctx.set_theme(pref.to_egui());
}

/// App-wide appearance preference store: a two-byte JSON file in the SAME
/// user data dir as settings.json. A missing or unreadable file means System.
pub fn preference_file_path() -> Option<std::path::PathBuf> {
    Some(blurcue_engine::resources::user_data_dir().join("appearance.json"))
}

/// Load the stored appearance preference (`None` -> file absent/unreadable;
/// callers keep `System`).
pub fn load_appearance() -> Option<AppearancePreference> {
    let path = preference_file_path()?;
    let bytes = std::fs::read(path).ok()?;
    let s: String = serde_json::from_slice(&bytes).ok()?;
    AppearancePreference::parse(&s)
}

/// Store the appearance preference atomically (temp file + rename, the same
/// discipline as settings.json). Best-effort: a failed write logs and keeps
/// the session-local choice.
pub fn store_appearance(pref: AppearancePreference) {
    let Some(path) = preference_file_path() else {
        return;
    };
    let json = pref.as_str();
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, format!("\"{json}\"")).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
        log::info!("appearance preference saved: {json}");
    } else {
        log::warn!("could not persist appearance preference");
    }
}

/// Semantic palette, resolved per appearance mode.
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    // Surfaces (top bar, activity, dock, timeline band, canvas surround).
    pub surface: Color32,
    pub panel: Color32,
    pub panel_elevated: Color32,
    pub divider: Color32,
    pub canvas_surround: Color32,
    // Text.
    pub text: Color32,
    pub text_muted: Color32,
    pub text_faint: Color32,
    // Actions / selection.
    pub accent: Color32,
    pub accent_text: Color32,
    pub accent_border: Color32,
    pub selection: Color32,
    /// Text ON a selection fill (readable in BOTH appearances — the
    /// light-mode pale selection needs dark ink, not the default text ramp).
    pub on_selection: Color32,
    pub hover: Color32,
    // Classes (Face periwinkle, Plate teal — distinguishable inside the
    // concept's restrained blue system).
    pub face: Color32,
    pub plate: Color32,
    pub stale: Color32,
    pub review: Color32,
    pub error: Color32,
    pub ok: Color32,
    // Timeline marks.
    pub keyframe_human: Color32,
    pub keyframe_detector: Color32,
    pub playhead: Color32,
    pub retrack_pending: Color32,
    pub suppressed: Color32,
    /// Soft neutral shadow for surfaces floating over other UI (toasts,
    /// popovers, dialogs). None in dark, where depth comes from surface steps.
    pub floating_shadow: egui::epaint::Shadow,
}

/// Dark mode (the concept's charcoal + restrained blue accent; hex values
/// from the concept's token table, warn/good from its mockup CSS).
const DARK: Palette = Palette {
    surface: Color32::from_rgb(0x17, 0x19, 0x1c), // background #17191c
    panel: Color32::from_rgb(0x20, 0x23, 0x28),   // panel #202328
    panel_elevated: Color32::from_rgb(0x2b, 0x2f, 0x35), // control #2b2f35
    divider: Color32::from_rgb(0x37, 0x3c, 0x43), // divider #373c43
    canvas_surround: Color32::from_rgb(0x10, 0x12, 0x14), // the mock's viewer surround
    text: Color32::from_rgb(0xe9, 0xeb, 0xef),    // text #e9ebef
    text_muted: Color32::from_rgb(0xa5, 0xae, 0xb9), // secondary #a5aeb9
    text_faint: Color32::from_rgb(0x8e, 0x98, 0xa5), // >= 4.5:1 on every surface
    accent: Color32::from_rgb(0x83, 0xb9, 0xff),  // accent #83b9ff
    accent_text: Color32::from_rgb(0x15, 0x24, 0x3a), // the mock's --buttontext on dark
    accent_border: Color32::from_rgb(0x5c, 0x8f, 0xd6),
    selection: Color32::from_rgb(0x29, 0x3d, 0x56), // selected surface #293d56
    on_selection: Color32::from_rgb(0xd9, 0xe6, 0xf6), // the mock's key-marker ink on selection
    hover: Color32::from_rgb(0x26, 0x2b, 0x31),     // the mock's stage surround
    face: Color32::from_rgb(0xa8, 0xd0, 0xff),      // the mock's box blue
    plate: Color32::from_rgb(0x80, 0xc6, 0xab),     // the mock's --good
    stale: Color32::from_rgb(0xe8, 0xb3, 0x5c),     // the mock's gap band border
    review: Color32::from_rgb(0xff, 0xc3, 0x94),
    error: Color32::from_rgb(0xdf, 0x66, 0x5d), // the mock's .error
    ok: Color32::from_rgb(0x80, 0xc6, 0xab),    // good #80c6ab
    keyframe_human: Color32::from_rgb(0xf2, 0xbe, 0x68),
    keyframe_detector: Color32::from_rgb(0x83, 0xb9, 0xff),
    playhead: Color32::from_rgb(0xea, 0xf3, 0xff), // the mock's playhead line
    retrack_pending: Color32::from_rgb(0x64, 0xc8, 0xdc),
    suppressed: Color32::from_rgb(0x8c, 0x8c, 0x8c),
    floating_shadow: egui::epaint::Shadow::NONE,
};

/// Light mode: same semantics on the concept's paper ramp (readable
/// contrast for the deep blue accent).
const LIGHT: Palette = Palette {
    surface: Color32::from_rgb(0xe9, 0xec, 0xf0), // background #e9ecf0
    panel: Color32::from_rgb(0xf8, 0xf9, 0xfb),   // panel #f8f9fb
    panel_elevated: Color32::from_rgb(0xff, 0xff, 0xff), // control #ffffff
    divider: Color32::from_rgb(0xcd, 0xd3, 0xdc), // divider #cdd3dc
    canvas_surround: Color32::from_rgb(0x10, 0x12, 0x14), // neutral dark viewer in BOTH themes (concept)
    text: Color32::from_rgb(0x20, 0x26, 0x30),            // text #202630
    text_muted: Color32::from_rgb(0x58, 0x65, 0x76),      // secondary #586576
    text_faint: Color32::from_rgb(0x60, 0x6b, 0x7c),      // >= 4.5:1 on every surface
    accent: Color32::from_rgb(0x16, 0x5e, 0xa9),          // accent #165ea9
    accent_text: Color32::from_rgb(0xff, 0xff, 0xff),
    accent_border: Color32::from_rgb(0x0e, 0x4a, 0x86),
    selection: Color32::from_rgb(0xe0, 0xeb, 0xf9), // selected surface #e0ebf9
    on_selection: Color32::from_rgb(0x10, 0x2c, 0x45), // the mock's box-label ink
    hover: Color32::from_rgb(0xee, 0xf1, 0xf6),
    face: Color32::from_rgb(0x16, 0x5e, 0xa9),
    plate: Color32::from_rgb(0x23, 0x6d, 0x55), // good #236d55
    stale: Color32::from_rgb(0x8a, 0x57, 0x0b),
    review: Color32::from_rgb(0x9a, 0x50, 0x1e),
    error: Color32::from_rgb(0xb3, 0x30, 0x30),
    ok: Color32::from_rgb(0x23, 0x6d, 0x55),
    keyframe_human: Color32::from_rgb(0x8a, 0x57, 0x0b),
    keyframe_detector: Color32::from_rgb(0x16, 0x5e, 0xa9),
    playhead: Color32::from_rgb(0x20, 0x26, 0x30),
    retrack_pending: Color32::from_rgb(0x1e, 0x7a, 0x8a),
    suppressed: Color32::from_rgb(0x6a, 0x74, 0x72),
    floating_shadow: egui::epaint::Shadow {
        offset: [0, 4],
        blur: 16,
        spread: 0,
        color: Color32::from_black_alpha(24),
    },
};

impl Palette {
    /// Test-only accessor (the real painter code resolves via `of(ctx)`).
    #[cfg(test)]
    pub fn of_test_dark() -> Palette {
        DARK
    }

    /// Palette for the current egui theme (dark when egui's dark mode is on).
    pub fn of(ctx: &Context) -> Palette {
        if ctx.theme() == egui::Theme::Light {
            LIGHT
        } else {
            DARK
        }
    }
}

/// Class color for a redaction-target class ON THE CHROME (dock dots,
/// lane marks, labels). Unrecognized classes fall back by name so new classes
/// stay readable.
pub fn class_color(name: &str, p: &Palette) -> Color32 {
    let n = name.to_ascii_lowercase();
    if n.contains("face") {
        p.face
    } else if n.contains("plate") {
        p.plate
    } else {
        p.keyframe_detector
    }
}

/// Class colors for outlines drawn OVER FOOTAGE. The viewer is dark in both
/// appearances, so these are the bright values in both — the light chrome
/// values (#165ea9 / #236d55) sit at 2.6–3.0:1 on dark footage.
pub const CANVAS_FACE: Color32 = Color32::from_rgb(0xa8, 0xd0, 0xff);
pub const CANVAS_PLATE: Color32 = Color32::from_rgb(0x80, 0xc6, 0xab);
pub const CANVAS_OTHER: Color32 = Color32::from_rgb(0x83, 0xb9, 0xff);

/// Class color for a redaction-target class on the canvas.
pub fn class_color_on_canvas(name: &str) -> Color32 {
    let n = name.to_ascii_lowercase();
    if n.contains("face") {
        CANVAS_FACE
    } else if n.contains("plate") {
        CANVAS_PLATE
    } else {
        CANVAS_OTHER
    }
}

/// Dark understroke drawn beneath every class outline on the canvas, so a
/// box reads over bright footage as well as dark.
pub const CANVAS_UNDERSTROKE: Color32 = Color32::from_black_alpha(140);
/// The dark chip behind a box label over the video.
pub const CANVAS_LABEL_BG: Color32 = Color32::from_black_alpha(200);
/// The mask inspector's teal: a committed mask over the video.
pub const MASK_INSPECT: Color32 = Color32::from_rgb(64, 224, 200);
/// The outline that keeps a timeline marker readable over any run color.
pub const MARKER_OUTLINE: Color32 = Color32::from_black_alpha(160);

// ---------------------------------------------------------------------------
// Origin colors (timeline lanes): each color says where a box came from
// ---------------------------------------------------------------------------

pub const ORIGIN_MANUAL: Color32 = Color32::from_rgb(0xf2, 0xbe, 0x68); // drawn by a person (amber)
pub const ORIGIN_ADJUSTED: Color32 = Color32::from_rgb(0xff, 0xd4, 0x8a); // a person moved a machine box
pub const ORIGIN_DETECTED: Color32 = Color32::from_rgb(0x83, 0xb9, 0xff); // detector
pub const ORIGIN_RECOVERED: Color32 = Color32::from_rgb(0xb7, 0x9c, 0xf2); // visual tracker recovery
pub const ORIGIN_INTERPOLATED: Color32 = Color32::from_rgb(0x80, 0xc6, 0xab); // interpolated between anchors
pub const ORIGIN_PROPAGATED: Color32 = Color32::from_rgb(0xcb, 0xb9, 0xf8); // tracked from a seed box

/// Timeline lane color for the origin of a run of boxes.
pub fn origin_color(origin: ObservationOrigin) -> Color32 {
    match origin {
        ObservationOrigin::Manual => ORIGIN_MANUAL,
        ObservationOrigin::ManualAdjust => ORIGIN_ADJUSTED,
        ObservationOrigin::Detection => ORIGIN_DETECTED,
        ObservationOrigin::Recovery => ORIGIN_RECOVERED,
        ObservationOrigin::Interpolated => ORIGIN_INTERPOLATED,
        ObservationOrigin::Propagation => ORIGIN_PROPAGATED,
    }
}

// ---------------------------------------------------------------------------
// Spacing: 4 px grid
// ---------------------------------------------------------------------------

pub const SPACE_XS: f32 = 4.0;
pub const SPACE_S: f32 = 8.0;
pub const SPACE_M: f32 = 12.0;
pub const SPACE_L: f32 = 16.0;
pub const SPACE_XL: f32 = 20.0;
pub const SPACE_XXL: f32 = 24.0;
pub const SPACE_32: f32 = 32.0;

/// Standard control height (buttons, fields, comboboxes).
pub const CONTROL_H: f32 = 28.0;
/// Compact controls inside dense rows (filter chips, row actions).
pub const CHIP_H: f32 = 24.0;
/// List and navigation rows.
pub const ROW_H: f32 = 32.0;

/// Corner radii, nested: a keycap or chip, a control, a card, a window.
pub const RADIUS_XS: f32 = 4.0;
pub const RADIUS_CONTROL: f32 = 6.0;
pub const RADIUS_CARD: f32 = 12.0;
pub const RADIUS_PANEL: f32 = 12.0;

/// One icon size and one stroke, everywhere.
pub const ICON_SIZE: f32 = 16.0;
pub const ICON_STROKE: f32 = 1.5;
/// Fixed gap between an icon box and its label.
pub const ICON_GAP: f32 = 8.0;

// ---------------------------------------------------------------------------
// Type: IBM Plex, five sizes, two weights (400 regular, 500 medium)
// ---------------------------------------------------------------------------

/// Meta, captions, counts.
pub const TEXT_META: f32 = 12.0;
/// Body, labels, buttons.
pub const TEXT_BODY: f32 = 14.0;
/// Section and panel titles.
pub const TEXT_TITLE: f32 = 16.0;
/// Dialog and result headings.
pub const TEXT_HEADING: f32 = 20.0;
/// The one figure that matters (the empty-state headline, a result count).
pub const TEXT_FIGURE: f32 = 28.0;

pub const META: f32 = TEXT_META;

const PLEX_SANS: &str = "plex-sans";
const PLEX_SANS_MEDIUM: &str = "plex-sans-medium";
const PLEX_MONO: &str = "plex-mono";
const PLEX_MONO_MEDIUM: &str = "plex-mono-medium";
/// Monochrome fallbacks egui ships, for the few symbols Plex lacks.
const EMOJI_FALLBACKS: [&str; 2] = ["NotoEmoji-Regular", "emoji-icon-font"];

/// The 500-weight interface family.
pub fn medium_family() -> FontFamily {
    FontFamily::Name(PLEX_SANS_MEDIUM.into())
}

fn mono_medium_family() -> FontFamily {
    FontFamily::Name(PLEX_MONO_MEDIUM.into())
}

fn font_definitions() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    for key in ["Ubuntu-Light", "Hack"] {
        fonts.font_data.remove(key);
    }
    fonts.font_data.insert(
        PLEX_SANS.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/IBMPlexSans-Regular.ttf"
        ))),
    );
    fonts.font_data.insert(
        PLEX_SANS_MEDIUM.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/IBMPlexSans-Medium.ttf"
        ))),
    );
    fonts.font_data.insert(
        PLEX_MONO.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/IBMPlexMono-Regular.ttf"
        ))),
    );
    fonts.font_data.insert(
        PLEX_MONO_MEDIUM.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/IBMPlexMono-Medium.ttf"
        ))),
    );
    let chain = |lead: &str, second: &str| {
        let mut family = vec![lead.to_owned(), second.to_owned()];
        family.extend(EMOJI_FALLBACKS.iter().map(|f| (*f).to_owned()));
        family
    };
    fonts
        .families
        .insert(FontFamily::Proportional, chain(PLEX_SANS, PLEX_SANS));
    fonts
        .families
        .insert(FontFamily::Monospace, chain(PLEX_MONO, PLEX_SANS));
    fonts
        .families
        .insert(medium_family(), chain(PLEX_SANS_MEDIUM, PLEX_SANS));
    fonts
        .families
        .insert(mono_medium_family(), chain(PLEX_MONO_MEDIUM, PLEX_MONO));
    fonts
}

/// Medium-weight (500) body text: a title or an emphasized label.
pub fn medium(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::new(TEXT_BODY, medium_family()))
}

/// Medium-weight text at `size`.
pub fn medium_at(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, medium_family()))
}

/// 12 px muted metadata.
pub fn meta(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text).size(TEXT_META).color(p.text_muted)
}

/// 12 px faint text: hints and placeholders only.
pub fn faint(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text).size(TEXT_META).color(p.text_faint)
}

/// 12 px monospace: counts, revisions, paths, hashes.
pub fn mono(text: impl Into<String>) -> RichText {
    RichText::new(text).monospace().size(TEXT_META)
}

/// Muted monospace meta.
pub fn mono_muted(text: impl Into<String>, p: &Palette) -> RichText {
    mono(text).color(p.text_muted)
}

/// The timecode readout's font: 14 px medium monospace.
pub fn timecode_font() -> FontId {
    FontId::new(TEXT_BODY, mono_medium_family())
}

/// The timecode readout: 14 px medium monospace.
pub fn timecode(text: impl Into<String>) -> RichText {
    RichText::new(text).font(timecode_font())
}

/// The one figure that matters: 28 px medium monospace, tabular by construction.
pub fn figure(text: impl Into<std::string::String>) -> RichText {
    RichText::new(text).font(FontId::new(TEXT_FIGURE, mono_medium_family()))
}

/// Install the BlurCue theme: fonts, token-driven visuals for BOTH modes (the
/// user may flip the system appearance at runtime — egui re-queries
/// `Palette::of` per frame), tabular mono figures for the time readouts,
/// platform conventions. `pref` seeds the appearance preference (the
/// persisted choice, or System).
pub fn install(ctx: &Context, pref: AppearancePreference) {
    ctx.set_fonts(font_definitions());
    ctx.set_theme(pref.to_egui());

    // One type ramp for both modes.
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(SPACE_S, SPACE_XS);
        // 14 px Plex has an 18.2 px line box: +5 px top and bottom = 28 px.
        style.spacing.button_padding = Vec2::new(SPACE_M, 5.0);
        style.spacing.menu_margin = Margin::same(SPACE_S as i8);
        style.spacing.window_margin = Margin::same(SPACE_XL as i8);
        style.spacing.indent = SPACE_L;
        // Checkboxes and icons: one 16 px box, an 8 px gap to the label.
        style.spacing.icon_width = ICON_SIZE;
        style.spacing.icon_width_inner = 9.0;
        style.spacing.icon_spacing = ICON_GAP;
        style
            .text_styles
            .insert(egui::TextStyle::Body, egui::FontId::proportional(TEXT_BODY));
        style.text_styles.insert(
            egui::TextStyle::Button,
            egui::FontId::proportional(TEXT_BODY),
        );
        style.text_styles.insert(
            egui::TextStyle::Small,
            egui::FontId::proportional(TEXT_META),
        );
        style.text_styles.insert(
            egui::TextStyle::Heading,
            FontId::new(TEXT_TITLE, medium_family()),
        );
        style.text_styles.insert(
            egui::TextStyle::Monospace,
            egui::FontId::monospace(TEXT_META),
        );
        // One easing and one duration for hover, press, toggles and popups.
        style.animation_time = 0.12;
        style.visuals.interact_cursor = Some(egui::CursorIcon::PointingHand);
    });

    for theme in [egui::Theme::Dark, egui::Theme::Light] {
        let p = if theme == egui::Theme::Light {
            &LIGHT
        } else {
            &DARK
        };
        ctx.set_visuals_of(theme, visuals_of(p, theme == egui::Theme::Light));
        ctx.style_mut_of(theme, |style| {
            let v = &mut style.visuals;
            v.window_fill = p.panel_elevated;
            v.panel_fill = p.panel;
            v.extreme_bg_color = if theme == egui::Theme::Light {
                p.panel_elevated
            } else {
                p.canvas_surround
            };
            v.faint_bg_color = p.hover;
            v.selection.bg_fill = p.selection;
            v.selection.stroke = egui::Stroke::new(1.0, p.accent_border);
            // A focused control wears a 2 px accent ring (egui 0.33 maps focus
            // and press to `active`), readable in both appearances.
            v.widgets.active.bg_stroke = egui::Stroke::new(2.0, p.accent);
        });
    }
}

/// The egui visuals for one palette. `strong` text is PRIMARY TEXT, never the
/// accent — the accent is reserved for the primary action, the selection and
/// the focus ring. Hover is a surface step with a hairline, never an accent
/// border. All controls share the control radius; windows and menus are larger.
fn visuals_of(p: &Palette, light: bool) -> Visuals {
    let mut v = if light {
        Visuals::light()
    } else {
        Visuals::dark()
    };
    let hairline = egui::Stroke::new(1.0, p.divider);
    v.override_text_color = Some(p.text);
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.stale;
    v.error_fg_color = p.error;
    v.selection.bg_fill = p.selection;
    v.selection.stroke = egui::Stroke::new(1.0, p.accent_border);
    v.panel_fill = p.panel;
    v.window_fill = p.panel_elevated;
    v.window_stroke = hairline;
    v.window_shadow = p.floating_shadow;
    v.popup_shadow = p.floating_shadow;
    v.window_corner_radius = egui::CornerRadius::same(RADIUS_PANEL as u8);
    v.menu_corner_radius = egui::CornerRadius::same(RADIUS_CONTROL as u8 + 2);
    v.extreme_bg_color = if light {
        p.panel_elevated
    } else {
        p.canvas_surround
    };
    v.faint_bg_color = p.hover;
    let radius = egui::CornerRadius::same(RADIUS_CONTROL as u8);
    // Non-interactive: frames, separators, labels.
    v.widgets.noninteractive.bg_fill = p.panel;
    v.widgets.noninteractive.weak_bg_fill = p.panel;
    v.widgets.noninteractive.bg_stroke = hairline;
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, p.text_muted);
    // Inactive: a resting control — the raised surface with a hairline.
    v.widgets.inactive.bg_fill = p.panel_elevated;
    v.widgets.inactive.weak_bg_fill = p.panel_elevated;
    v.widgets.inactive.bg_stroke = hairline;
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, p.text);
    // Hovered: one surface step up, same hairline.
    v.widgets.hovered.bg_fill = p.hover;
    v.widgets.hovered.weak_bg_fill = p.hover;
    v.widgets.hovered.bg_stroke = hairline;
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, p.text);
    // Active (focused or pressed): selection surface, primary text, accent ring.
    v.widgets.active.bg_fill = p.selection;
    v.widgets.active.weak_bg_fill = p.selection;
    v.widgets.active.bg_stroke = egui::Stroke::new(2.0, p.accent);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, p.text);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
    ] {
        w.corner_radius = radius;
        w.expansion = 0.0;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_colors_match_semantics() {
        let p = Palette::of_test_dark();
        assert_eq!(class_color("Face", &p), p.face);
        assert_eq!(class_color("plate", &p), p.plate);
        assert_eq!(class_color("vehicle", &p), p.keyframe_detector);
    }

    #[test]
    fn modes_differ_on_surfaces_only() {
        // Semantic hues keep their meaning across modes (same identity, both
        // readable): accent differs in value, surfaces differ clearly.
        assert_ne!(DARK.surface, LIGHT.surface);
        assert_ne!(DARK.text, LIGHT.text);
    }

    #[test]
    fn concept_palette_hex_values() {
        // The approved concept's token table, verbatim (a drift here would
        // silently change the shipped look away from the approved design).
        assert_eq!(DARK.surface, Color32::from_rgb(0x17, 0x19, 0x1c));
        assert_eq!(DARK.panel, Color32::from_rgb(0x20, 0x23, 0x28));
        assert_eq!(DARK.panel_elevated, Color32::from_rgb(0x2b, 0x2f, 0x35));
        assert_eq!(DARK.divider, Color32::from_rgb(0x37, 0x3c, 0x43));
        assert_eq!(DARK.text, Color32::from_rgb(0xe9, 0xeb, 0xef));
        assert_eq!(DARK.text_muted, Color32::from_rgb(0xa5, 0xae, 0xb9));
        assert_eq!(DARK.selection, Color32::from_rgb(0x29, 0x3d, 0x56));
        assert_eq!(DARK.accent, Color32::from_rgb(0x83, 0xb9, 0xff));
        assert_eq!(LIGHT.surface, Color32::from_rgb(0xe9, 0xec, 0xf0));
        assert_eq!(LIGHT.panel, Color32::from_rgb(0xf8, 0xf9, 0xfb));
        assert_eq!(LIGHT.panel_elevated, Color32::from_rgb(0xff, 0xff, 0xff));
        assert_eq!(LIGHT.divider, Color32::from_rgb(0xcd, 0xd3, 0xdc));
        assert_eq!(LIGHT.text, Color32::from_rgb(0x20, 0x26, 0x30));
        assert_eq!(LIGHT.text_muted, Color32::from_rgb(0x58, 0x65, 0x76));
        assert_eq!(LIGHT.selection, Color32::from_rgb(0xe0, 0xeb, 0xf9));
        assert_eq!(LIGHT.accent, Color32::from_rgb(0x16, 0x5e, 0xa9));
    }

    #[test]
    fn appearance_preference_roundtrip() {
        for pref in [
            AppearancePreference::System,
            AppearancePreference::Dark,
            AppearancePreference::Light,
        ] {
            assert_eq!(AppearancePreference::parse(pref.as_str()), Some(pref));
        }
        assert_eq!(AppearancePreference::parse("nonsense"), None);
        assert_eq!(
            AppearancePreference::default(),
            AppearancePreference::System
        );
    }

    fn lum(c: Color32) -> f64 {
        let lin = |v: u8| {
            let v = v as f64 / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    }

    fn contrast(a: Color32, b: Color32) -> f64 {
        let (la, lb) = (lum(a), lum(b));
        let (hi, lo) = (la.max(lb), la.min(lb));
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn text_roles_stay_readable_on_every_surface() {
        // WCAG AA for text: 4.5:1, on every surface each role is drawn on.
        for p in [DARK, LIGHT] {
            for surface in [p.surface, p.panel, p.panel_elevated] {
                for (role, color) in [
                    ("text", p.text),
                    ("text_muted", p.text_muted),
                    // Faint text (hints) is only ever placed on the plain surfaces.
                    ("text_faint", p.text_faint),
                    ("accent as text", p.accent),
                ] {
                    assert!(
                        contrast(color, surface) >= 4.5,
                        "{role} on {surface:?}: {:.2}",
                        contrast(color, surface)
                    );
                }
            }
            // On the selection surface only primary, muted and selection ink appear.
            for (role, color) in [
                ("text", p.text),
                ("text_muted", p.text_muted),
                ("on_selection", p.on_selection),
                ("accent as text", p.accent),
            ] {
                assert!(
                    contrast(color, p.selection) >= 4.5,
                    "{role} on selection: {:.2}",
                    contrast(color, p.selection)
                );
            }
            assert!(contrast(p.accent_text, p.accent) >= 4.5);
        }
    }

    #[test]
    fn canvas_class_colors_clear_the_dark_viewer_in_both_appearances() {
        // The viewer stays dark in Light too: outlines must not use the light chrome values.
        for color in [CANVAS_FACE, CANVAS_PLATE, CANVAS_OTHER] {
            assert!(contrast(color, DARK.canvas_surround) >= 7.0);
        }
        assert_ne!(CANVAS_FACE, LIGHT.face);
        assert_ne!(CANVAS_PLATE, LIGHT.plate);
    }

    #[test]
    fn origin_colors_are_distinct_and_named() {
        use blurcue_domain::ObservationOrigin::*;
        let all = [
            Manual,
            ManualAdjust,
            Detection,
            Recovery,
            Interpolated,
            Propagation,
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(origin_color(*a), origin_color(*b));
            }
        }
        // A person's marks are amber; the machine's tracking is violet.
        assert_eq!(origin_color(Manual), ORIGIN_MANUAL);
        assert_eq!(origin_color(Propagation), ORIGIN_PROPAGATED);
    }
}
