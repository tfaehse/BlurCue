//! The ONE Settings page (the approved design): a dialog in the mock's
//! layout — category nav at the left (Detection opens first), one section's
//! controls at the right, and a footer carrying the live status message,
//! Cancel and Save settings. Reached from the toolbar and the native menu,
//! ⌘, on macOS / Ctrl+, elsewhere (including when the canvas has focus).
//!
//! Every current control is mapped to its owner (the approved concept's
//! full inventory):
//! - Detection (10): redaction-target classes, detector confidence, box
//!   margin, tiling schedule (view selector with dormant tile fields),
//!   duplicate merge IoU.
//! - Tracking (15): ByteTrack association, UETrack recovery (variant
//!   choice, gap, confidence, fail limit, visible fraction, cross IoU),
//!   offline reverse pass (backfill enable/budget/seed side).
//! - Editor & masks (3): draw-snap default, mask refinement availability,
//!   overlays-on-open default (live toggles stay on the tool rail).
//! - Models & device: requested device, actual provider, pack inventory
//!   with verified download/retry/offline import.
//! - Redaction & export (6): effect (with dependent radius/block), encoder
//!   CRF + preset (actual x264 names), project-output default.
//! - Appearance (1): System (default) / Dark / Light — applies immediately
//!   and persists app-wide; never part of the draft.
//!
//! Save validates the WHOLE draft, focuses the first invalid field and
//! persists atomically (bridge side); Cancel/Escape discards AND restores
//! the opener's focus (same as Escape, including over an Export draft).
//! Jobs snapshot the settings at start, so a running job keeps its frozen
//! values.

use super::kit::{self, ButtonStyle, Icon};
use super::models::DETECTOR_OPTIONS;
use super::tokens::{self, Palette};
use blurcue_engine::runtime::{
    CapabilitiesUi, DeliveryPhaseUi, DetectorVariantUi, DeviceChoiceUi, EffectUi,
    PackDeliveryStatusUi, ScheduleModeUi, ShapeUi, TrackerVariantUi, UserSettings,
};

/// Actual libx264 presets (encoding-speed / compression trade-off), fastest
/// first. The engine passes the string through to the encoder unchanged;
/// these are the names FFmpeg's x264 wrapper accepts.
pub const X264_PRESETS: [&str; 10] = [
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
];

/// The Appearance control's draft state, the SAME rules as every other
/// preference: the choice previews immediately, Cancel/Escape restores
/// `original`, Save persists. (A UI preference, never a job setting.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppearanceDraft {
    pub original: tokens::AppearancePreference,
    pub current: tokens::AppearancePreference,
}

#[derive(Clone, Debug, Default)]
pub struct SettingsPageState {
    pub open: bool,
    /// The editable draft (discarded on Cancel/Escape).
    pub draft: Option<UserSettings>,
    /// Settings as they were when the dialog opened (drives the
    /// "Unsaved changes" footer message).
    opened_from: Option<UserSettings>,
    /// Appearance draft (None while closed; set by `open_with`).
    pub appearance: Option<AppearanceDraft>,
    /// Active nav section (Detection = 0 opens first, per the design).
    pub active: usize,
    /// First validation error (Save is refused until fixed).
    pub error: Option<ValidationError>,
    /// The category the operator last visited (restored on reopen; the
    /// FIRST open ever lands on Detection).
    pub last_category: Option<usize>,
    /// True while a background GPU batch-size probe is running.
    pub batch_probe_running: bool,
    /// Latest status/result message from the batch-size probe.
    pub batch_probe_note: Option<String>,
}

impl SettingsPageState {
    /// Open with a fresh draft from the live mirror and the CURRENT
    /// appearance (the restore target for Cancel/Escape).
    pub fn open_with(&mut self, live: UserSettings, appearance: tokens::AppearancePreference) {
        self.open = true;
        self.draft = Some(live.clone());
        self.opened_from = Some(live);
        self.appearance = Some(AppearanceDraft {
            original: appearance,
            current: appearance,
        });
        self.error = None;
        // Detection opens FIRST; afterwards the last visited category is
        // restored (the repeated journey resumes where it left off).
        self.active = self.last_category.unwrap_or(0);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SettingsAction {
    /// Commit the validated draft (app maps to bridge.set_settings) and
    /// persist the appearance choice when it changed in the draft.
    Save(UserSettings, Option<tokens::AppearancePreference>),
    Discard,
    /// Download / cancel / offline-import a model pack (Models & device).
    DownloadPack(String),
    CancelPackDownload(String),
    ImportPackDir(String),
    Diagnostics,
    /// Probe the maximum safe GPU batch size for the selected model + device.
    ProbeBatchSize(DetectorVariantUi, DeviceChoiceUi),
}

/// A validation failure: which nav section holds the field, which widget to
/// focus (by `id_salt`), and the plain-language reason.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidationError {
    pub section: usize,
    pub focus_field: Option<&'static str>,
    pub message: String,
}

/// The six categories in the mock's order (Detection first; Appearance
/// last — the concept's requested addition).
pub const SECTIONS: [&str; 6] = [
    "Detection",
    "Tracking",
    "Editor & masks",
    "Models & device",
    "Redaction & export",
    "Appearance",
];

/// Validate the whole draft; the FIRST failure wins (its section is
/// navigated to and its field focused).
pub fn validate(s: &UserSettings) -> Result<(), ValidationError> {
    // Detection -------------------------------------------------------------
    if s.engine.detector.selected_classes.is_empty() {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-classes"),
            message: "Select faces or plates to run detection".into(),
        });
    }
    if s.engine.detector.low_score_threshold > s.engine.detector.high_score_threshold {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-low"),
            message: "Low threshold must be at or below the high threshold".into(),
        });
    }
    // Tile values are validated whenever present (they persist as dormant
    // preferences under Full frame only, so they must stay usable for the
    // next Automatic switch).
    if s.engine.detector.tile_size_px < 64 {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-tile"),
            message: "Tile size must be at least 64 px".into(),
        });
    }
    if !(0.0..0.9).contains(&s.engine.detector.tile_overlap) {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-overlap"),
            message: "Tile overlap must be below 0.9 (tiles would not advance).".into(),
        });
    }
    if s.engine.detector.min_full_frame_dim < 1 {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-threshold-dim"),
            message: "The tiling threshold must be at least 1 px".into(),
        });
    }
    if !(0.0..=1.0).contains(&s.engine.detector.merge_iou) {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-merge"),
            message: "Duplicate merge IoU must be between 0 and 1".into(),
        });
    }
    // Tracking --------------------------------------------------------------
    if s.engine.tracking.high_gate_distance > 1.0 || s.engine.tracking.low_gate_distance > 1.0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-highgate"),
            message: "Match distances are association costs (1 − IoU) and cannot exceed 1".into(),
        });
    }
    if s.engine.tracking.low_gate_distance > s.engine.tracking.high_gate_distance {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-lowgate"),
            message: "The low-score gate must not be looser than the high-score gate".into(),
        });
    }
    if s.engine.tracking.max_age_frames == 0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-age"),
            message: "Tracking lifetime must be at least 1 frame".into(),
        });
    }
    if s.engine.tracking.min_hits == 0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-hits"),
            message: "Minimum hits must be at least 1".into(),
        });
    }
    if s.engine.recovery.enabled {
        if s.engine.recovery.max_recovery_gap_frames == 0 {
            return Err(ValidationError {
                section: 1,
                focus_field: Some("f-gap"),
                message: "Recovery gap must be at least 1 frame".into(),
            });
        }
        if s.engine.recovery.max_failed_attempts == 0 {
            return Err(ValidationError {
                section: 1,
                focus_field: Some("f-fail"),
                message: "Consecutive failed attempts must be at least 1".into(),
            });
        }
    }
    if s.engine.backfill.enabled && s.engine.backfill.min_seed_side_px == 0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-seed"),
            message: "Minimum seed side must be at least 1 px".into(),
        });
    }
    // Redaction & export -----------------------------------------------------
    if s.engine.export.video_crf > 51 {
        return Err(ValidationError {
            section: 4,
            focus_field: Some("f-crf"),
            message: "Encoder CRF must be within 0..=51".into(),
        });
    }
    if !X264_PRESETS.contains(&s.engine.export.video_preset.as_str()) {
        return Err(ValidationError {
            section: 4,
            focus_field: Some("f-preset"),
            message: "Encoder preset must be one of the x264 preset names".into(),
        });
    }
    Ok(())
}

/// Draw the settings window; returns the action (if any). `job_note` is the
/// one-line summary of a running job (the same job the activity row shows —
/// reflected here while Settings is open).
pub fn show(
    ctx: &egui::Context,
    state: &mut SettingsPageState,
    p: &Palette,
    caps: &CapabilitiesUi,
    delivery_statuses: &[PackDeliveryStatusUi],
    job_note: Option<&str>,
) -> Option<SettingsAction> {
    if !state.open {
        return None;
    }
    let mut action: Option<SettingsAction> = None;
    let mut open = true;
    let mut edited = false;

    egui::Window::new("Settings")
        .open(&mut open)
        .resizable(true)
        .collapsible(false)
        // Navigation (200) + gap (8) + content pane (644): the window fits its content.
        .default_size([852.0, 640.0])
        // Never taller than the app window (the resize handle stays reachable).
        .max_height((ctx.content_rect().height() - 40.0).max(400.0))
        .show(ctx, |ui| {
            // (No repeated heading: the WINDOW title is the mockup's
            // "Settings" header; its X is the mock's "Close".)
            ui.add_space(tokens::SPACE_XS);

            // Nav + content (the mock's two-pane body). BOTH panes get an
            // explicit allocation: a width-filling ScrollArea inside a
            // floating window grows the window during egui's sizing pass
            // (the pane bounds must not depend on the window size).
            // NARROW widths use a category CHOOSER above a full-width form
            // (never a horizontally clipped or scrolled form).
            let narrow = ui.available_width() < 720.0;
            if narrow {
                let chooser = egui::ComboBox::from_id_salt("settings-category")
                    .selected_text(SECTIONS[state.active])
                    .width(ui.available_width() - 40.0)
                    .show_ui(ui, |ui| {
                        for (i, name) in SECTIONS.iter().enumerate() {
                            let label = if state
                                .error
                                .as_ref()
                                .map(|e| e.section == i)
                                .unwrap_or(false)
                            {
                                format!("{name} (needs attention)")
                            } else {
                                (*name).to_string()
                            };
                            if ui.selectable_label(state.active == i, label).clicked() {
                                state.active = i;
                                state.error = None;
                            }
                        }
                    });
                let _ = chooser;
            }
            ui.horizontal(|ui| {
                // --- Nav column ------------------------------------------------
                // allocate_ui copies the parent's layout; INSIDE a horizontal
                // row that would lay every pane out left-to-right — pass an
                // explicit top-down layout for both panes.
                let nav_column = !narrow;
                if nav_column {
                    ui.allocate_ui_with_layout(
                        egui::vec2(200.0, 200.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            egui::Frame::new()
                                .fill(p.surface)
                                .corner_radius(tokens::RADIUS_CARD as u8)
                                .inner_margin(egui::Margin::same(tokens::SPACE_S as i8))
                                .show(ui, |ui| {
                                    ui.set_width(184.0);
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = tokens::SPACE_XS;
                                        for (i, name) in SECTIONS.iter().enumerate() {
                                            let selected = state.active == i;
                                            // Validation errors steer the operator to the
                                            // offending section.
                                            let has_error = state
                                                .error
                                                .as_ref()
                                                .map(|e| e.section == i)
                                                .unwrap_or(false);
                                            let mut item = kit::button(ui, *name)
                                                .toggle(selected)
                                                .full_width()
                                                .height(tokens::ROW_H);
                                            if has_error {
                                                item = item.icon(Icon::Warning).ink(if selected {
                                                    p.on_selection
                                                } else {
                                                    p.review
                                                });
                                            }
                                            if item.ui(ui, p).clicked() {
                                                state.active = i;
                                                state.error = None;
                                            }
                                        }
                                    });
                                });
                        },
                    );
                }

                // --- Content pane (follows the window height, so dragging the
                // window's edge makes it taller; the ScrollArea shrinks to the
                // pane) — full width when narrow. 90 px stay free for the
                // footer: a pane that left less would grow the window by
                // itself every frame. ------------------------------------
                let pane_h = (ui.available_height() - 90.0).max(220.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(
                        if narrow {
                            ui.available_width() - 28.0
                        } else {
                            644.0
                        },
                        pane_h,
                    ),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        egui::Frame::new()
                            .fill(p.panel)
                            .stroke(egui::Stroke::new(1.0, p.divider))
                            .corner_radius(tokens::RADIUS_CARD as u8)
                            .inner_margin(egui::Margin::same(tokens::SPACE_L as i8))
                            .show(ui, |ui| {
                                egui::ScrollArea::vertical()
                                    .max_height((pane_h - tokens::SPACE_32).max(180.0))
                                    .show(ui, |ui| {
                                        let Some(draft) = state.draft.as_mut() else {
                                            return;
                                        };
                                        let err = state.error.clone();
                                        // The appearance draft is a Copy cell
                                        // (sections borrow `draft`; the
                                        // appearance section mutates this).
                                        let mut appearance = state.appearance;
                                        let probe_running = state.batch_probe_running;
                                        let probe_note = state.batch_probe_note.as_deref();
                                        edited = match state.active {
                                            0 => detection_section(
                                                ui,
                                                p,
                                                draft,
                                                err.as_ref(),
                                                probe_running,
                                                probe_note,
                                                &mut action,
                                            ),
                                            1 => tracking_section(ui, p, draft, err.as_ref()),
                                            2 => editor_section(ui, p, draft),
                                            3 => models_section(
                                                ui,
                                                p,
                                                draft,
                                                caps,
                                                delivery_statuses,
                                                &mut action,
                                            ),
                                            4 => export_section(ui, p, draft, err.as_ref()),
                                            _ => appearance_section(
                                                ui,
                                                p,
                                                ctx,
                                                &mut appearance,
                                                &mut action,
                                            ),
                                        };
                                        state.appearance = appearance;
                                        // Field focus happens inside the section
                                        // (the invalid widget's own response).
                                    });
                            });
                    },
                );
            }); // nav + content row

            // --- Footer (message · Cancel · Save) -------------------------------
            ui.add_space(tokens::SPACE_S);
            ui.separator();
            ui.horizontal(|ui| {
                let saved = state.opened_from.as_ref();
                let appearance_changed = state
                    .appearance
                    .map(|a| a.current != a.original)
                    .unwrap_or(false);
                let dirty = match (saved, state.draft.as_ref()) {
                    (Some(a), Some(b)) => a != b,
                    _ => false,
                } || appearance_changed;
                let message = if let Some(err) = &state.error {
                    (err.message.clone(), true)
                } else if dirty {
                    ("Unsaved changes".to_string(), false)
                } else {
                    ("Changes apply to future jobs".to_string(), false)
                };
                ui.colored_label(if message.1 { p.error } else { p.text_muted }, message.0);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                    let save_resp = kit::button(ui, "Save settings")
                        .style(ButtonStyle::Primary)
                        .ui(ui, p);
                    if save_resp.clicked() {
                        if let Some(draft) = state.draft.as_ref() {
                            match validate(draft) {
                                Ok(()) => {
                                    state.error = None;
                                    state.last_category = Some(state.active);
                                    // Persist the appearance choice only when
                                    // the draft actually changed it.
                                    let appearance = state
                                        .appearance
                                        .filter(|a| a.current != a.original)
                                        .map(|a| a.current);
                                    action = Some(SettingsAction::Save(draft.clone(), appearance));
                                }
                                Err(e) => {
                                    // Navigate to the offending section; the
                                    // field is focused on the next frame.
                                    state.active = e.section;
                                    state.error = Some(e);
                                }
                            }
                        }
                    }
                    if kit::button(ui, "Cancel").ui(ui, p).clicked() {
                        action = Some(SettingsAction::Discard);
                    }
                });
            });
            if let Some(job) = job_note {
                ui.label(meta(
                    format!("Running: {job}. It keeps the settings it started with"),
                    p,
                ));
            } else {
                ui.label(meta(
                    "Jobs already running keep the settings they started with",
                    p,
                ));
            }
        });
    // Escape is OWNED by the app's dialog stack (app.rs close_owned_dialog
    // discards the draft and restores the opener's focus) — this window
    // never reads global keys, so one Escape can only ever close the
    // frontmost dialog.
    if !open {
        // Closed via the title bar X: discard the draft (same as Cancel).
        state.last_category = Some(state.active);
        action = Some(SettingsAction::Discard);
    }
    state.open = open;
    if edited && state.error.is_some() {
        // An edit clears the error (the operator is fixing it or moved on).
        state.error = None;
    }
    action
}

mod detection;
mod sections;
use detection::detection_section;
use sections::{
    appearance_section, editor_section, export_section, models_section, tracking_section,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The requested-device combobox against the draft (Models & device's one
/// editable control; the section view above shows provider facts).
fn device_combo(ui: &mut egui::Ui, d: &mut UserSettings) -> bool {
    let current = match d.preferences.device {
        blurcue_engine::runtime::DeviceChoiceUi::Auto => "Automatic",
        blurcue_engine::runtime::DeviceChoiceUi::Cpu => "CPU",
    };
    egui::ComboBox::from_id_salt("f-device")
        .selected_text(current)
        .width(140.0)
        .show_ui(ui, |ui| {
            let mut changed = false;
            for (v, label) in [
                (blurcue_engine::runtime::DeviceChoiceUi::Auto, "Automatic"),
                (blurcue_engine::runtime::DeviceChoiceUi::Cpu, "CPU"),
            ] {
                if ui
                    .selectable_label(d.preferences.device == v, label)
                    .clicked()
                {
                    d.preferences.device = v;
                    changed = true;
                }
            }
            changed
        })
        .inner
        .unwrap_or(false)
}

fn subheading(ui: &mut egui::Ui, p: &Palette, text: &str) {
    kit::section_label(ui, p, text);
    ui.add_space(tokens::SPACE_XS);
}

/// A shared two-column grid for a settings block: LABEL + help occupy the
/// left column, the field (with unit) sits right-aligned in the second —
/// every section shares the same columns, so labels, help text and values
/// align across the whole form (the mockup's formrow).
fn settings_grid<R>(ui: &mut egui::Ui, id: &str, body: impl FnOnce(&mut egui::Ui) -> R) -> R {
    // A FIXED shared label column: every section's grid resolves to the
    // same two columns (labels/help capped at 380 px), so rows align across
    // the whole form and the value column never overflows the pane.
    egui::Grid::new(egui::Id::new(id))
        .num_columns(2)
        .min_col_width(200.0)
        .show(ui, body)
        .inner
}

/// One aligned row: label + help text in the left cell, the FIELD
/// right-aligned in the second cell. Returns whatever the field produces
/// (a Response, a bool, …).
fn form_row<R>(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    help: &str,
    field: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.vertical(|ui| {
        ui.set_max_width(380.0);
        ui.label(label);
        if !help.is_empty() {
            ui.label(meta(help, p));
        }
    });
    let out = field(ui);
    ui.end_row();
    out
}

/// One checkbox row (visible-but-disabled when `enabled` is false).
fn check_row(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    help: &str,
    enabled: bool,
    value: &mut bool,
) -> egui::Response {
    ui.vertical(|ui| {
        ui.set_max_width(380.0);
        ui.label(label);
        if !help.is_empty() {
            ui.label(meta(help, p));
        }
    });
    let resp = ui.add_enabled(enabled, egui::Checkbox::new(value, ""));
    ui.end_row();
    resp
}

/// One numeric row (visible-but-disabled when `enabled` is false); returns
/// the field's Response so the caller can record focus and edits.
fn number_row(
    ui: &mut egui::Ui,
    p: &Palette,
    label: &str,
    help: &str,
    enabled: bool,
    field: impl FnOnce(&mut egui::Ui) -> egui::Response,
) -> egui::Response {
    ui.vertical(|ui| {
        ui.set_max_width(380.0);
        ui.label(label);
        if !help.is_empty() {
            ui.label(meta(help, p));
        }
    });
    let resp = ui.add_enabled_ui(enabled, |ui| field(ui)).inner;
    ui.end_row();
    resp
}

/// One confidence-threshold slider row's field (the detection Advanced
/// disclosure); focuses itself when validation flags it.
fn threshold_slider(ui: &mut egui::Ui, value: &mut f32, focused: bool) -> egui::Response {
    let resp = ui
        .add_sized(
            [190.0, 0.0],
            egui::Slider::new(value, 0.01..=0.95).smart_aim(false),
        )
        .on_hover_text("Click or drag; the value is validated against the other threshold on Save");
    if focused {
        resp.request_focus();
    }
    resp
}

fn meta(text: impl Into<String>, p: &Palette) -> egui::RichText {
    egui::RichText::new(text.into())
        .size(tokens::META)
        .color(p.text_muted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_orders_thresholds() {
        let mut s = UserSettings::default();
        assert!(validate(&s).is_ok());
        s.engine.detector.low_score_threshold = 0.9;
        s.engine.detector.high_score_threshold = 0.5;
        let err = validate(&s).unwrap_err();
        assert_eq!(err.section, 0);
        assert_eq!(err.focus_field, Some("f-low"));
    }

    #[test]
    fn validation_requires_one_class() {
        let mut s = UserSettings::default();
        s.engine.detector.selected_classes.clear();
        let err = validate(&s).unwrap_err();
        assert_eq!(err.section, 0);
        assert_eq!(err.focus_field, Some("f-classes"));
        assert!(err.message.contains("faces or plates"));
    }

    #[test]
    fn validation_bounds_crf_and_tiles() {
        let mut s = UserSettings::default();
        s.engine.export.video_crf = 60;
        assert_eq!(validate(&s).unwrap_err().section, 4);
        s.engine.export.video_crf = 20;
        // Tile values validate even while the mode is Full frame only
        // (they persist as dormant preferences).
        let set_tile = |tile: Option<u32>, overlap: Option<f32>, s: &mut UserSettings| {
            if let Some(t) = tile {
                s.engine.detector.tile_size_px = t;
            }
            if let Some(o) = overlap {
                s.engine.detector.tile_overlap = o;
            }
        };
        set_tile(Some(16), None, &mut s);
        assert!(validate(&s).is_err());
        set_tile(Some(1080), Some(0.95), &mut s);
        assert!(validate(&s).is_err());
        set_tile(None, Some(0.15), &mut s);
        assert!(validate(&s).is_ok());
        // Mode switches never disturb the stored values.
        s.engine.detector.schedule_mode = ScheduleModeUi::FullFrameOnly;
        assert_eq!(s.engine.detector.tile_size_px, 1080);
        assert_eq!(s.engine.detector.tile_overlap, 0.15);
    }

    #[test]
    fn validation_covers_tracking_and_backfill() {
        let mut s = UserSettings::default();
        s.engine.tracking.max_age_frames = 0;
        assert_eq!(validate(&s).unwrap_err().section, 1);
        s.engine.tracking.max_age_frames = 30;
        s.engine.recovery.max_failed_attempts = 0;
        assert_eq!(validate(&s).unwrap_err().section, 1);
        s.engine.recovery.max_failed_attempts = 2;
        s.engine.backfill.min_seed_side_px = 0;
        assert_eq!(validate(&s).unwrap_err().section, 1);
        s.engine.backfill.min_seed_side_px = 8;
        s.engine.export.video_preset = "nonsense".into();
        assert_eq!(validate(&s).unwrap_err().section, 4);
        s.engine.export.video_preset = "veryfast".into();
        assert!(validate(&s).is_ok());
    }

    #[test]
    fn defaults_match_shipped_config() {
        // The mirror defaults MUST equal config/desktop.toml so a fresh
        // install behaves like the documented default configuration.
        let s = UserSettings::default();
        assert!((s.engine.detector.high_score_threshold - 0.5).abs() < 1e-6);
        assert!((s.engine.detector.low_score_threshold - 0.3).abs() < 1e-6);
        assert_eq!(s.engine.detector.selected_classes, vec!["face", "plate"]);
        assert!(!s.engine.detector.roi_zoom_refine);
        assert_eq!(s.engine.detector.max_batch_size, 8);
        assert_eq!(s.engine.tracking.high_gate_distance, 0.8);
        assert_eq!(s.engine.tracking.low_gate_distance, 0.5);
        assert_eq!(s.engine.tracking.max_age_frames, 30);
        assert_eq!(s.engine.tracking.min_hits, 3);
        assert_eq!(s.engine.recovery.max_recovery_gap_frames, 45);
        assert!((s.engine.recovery.min_confidence - 0.10).abs() < 1e-6);
        assert_eq!(s.engine.recovery.max_failed_attempts, 2);
        assert!((s.engine.recovery.min_visible_fraction - 0.35).abs() < 1e-6);
        assert!((s.engine.recovery.max_cross_iou - 0.7).abs() < 1e-6);
        assert!(s.engine.backfill.enabled);
        assert_eq!(s.engine.backfill.max_frames_per_track, 0);
        assert_eq!(s.engine.backfill.min_seed_side_px, 8);
        assert!(s.engine.masks.enabled);
        assert!(s.preferences.snap_new_boxes);
        assert!(s.engine.render.review_overlays_default);
        assert_eq!(s.engine.export.video_preset, "veryfast");
        assert_eq!(s.engine.export.video_crf, 20);
    }

    #[test]
    fn sections_are_in_mock_order() {
        assert_eq!(SECTIONS[0], "Detection");
        assert_eq!(SECTIONS[4], "Redaction & export");
        assert_eq!(SECTIONS[5], "Appearance");
    }
}
