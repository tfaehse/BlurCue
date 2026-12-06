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
use crate::bridge::{
    CapabilitiesUi, DeliveryPhaseUi, DetectorVariantUi, DeviceChoiceUi, EffectUi,
    PackDeliveryStatusUi, ScheduleModeUi, SettingsUi, TrackerVariantUi,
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
    pub draft: Option<SettingsUi>,
    /// Settings as they were when the dialog opened (drives the
    /// "Unsaved changes" footer message).
    opened_from: Option<SettingsUi>,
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
    pub fn open_with(&mut self, live: SettingsUi, appearance: tokens::AppearancePreference) {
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
    Save(SettingsUi, Option<tokens::AppearancePreference>),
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
pub fn validate(s: &SettingsUi) -> Result<(), ValidationError> {
    // Detection -------------------------------------------------------------
    if s.detector.selected_classes.is_empty() {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-classes"),
            message: "Select faces or plates to run detection".into(),
        });
    }
    if s.detector.low_score_threshold > s.detector.high_score_threshold {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-low"),
            message: "Low threshold must be at or below the high threshold".into(),
        });
    }
    // Tile values are validated whenever present (they persist as dormant
    // preferences under Full frame only, so they must stay usable for the
    // next Automatic switch).
    if s.detector.tile_size_px < 64 {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-tile"),
            message: "Tile size must be at least 64 px".into(),
        });
    }
    if !(0.0..0.9).contains(&s.detector.tile_overlap) {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-overlap"),
            message: "Tile overlap must be below 0.9 (tiles would not advance).".into(),
        });
    }
    if s.detector.min_full_frame_dim < 1 {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-threshold-dim"),
            message: "The tiling threshold must be at least 1 px".into(),
        });
    }
    if !(0.0..=1.0).contains(&s.detector.merge_iou) {
        return Err(ValidationError {
            section: 0,
            focus_field: Some("f-merge"),
            message: "Duplicate merge IoU must be between 0 and 1".into(),
        });
    }
    // Tracking --------------------------------------------------------------
    if s.tracking.high_gate_distance > 1.0 || s.tracking.low_gate_distance > 1.0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-highgate"),
            message: "Match distances are association costs (1 − IoU) and cannot exceed 1".into(),
        });
    }
    if s.tracking.low_gate_distance > s.tracking.high_gate_distance {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-lowgate"),
            message: "The low-score gate must not be looser than the high-score gate".into(),
        });
    }
    if s.tracking.max_age_frames == 0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-age"),
            message: "Tracking lifetime must be at least 1 frame".into(),
        });
    }
    if s.tracking.min_hits == 0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-hits"),
            message: "Minimum hits must be at least 1".into(),
        });
    }
    if s.recovery.enabled {
        if s.recovery.max_recovery_gap_frames == 0 {
            return Err(ValidationError {
                section: 1,
                focus_field: Some("f-gap"),
                message: "Recovery gap must be at least 1 frame".into(),
            });
        }
        if s.recovery.max_failed_attempts == 0 {
            return Err(ValidationError {
                section: 1,
                focus_field: Some("f-fail"),
                message: "Consecutive failed attempts must be at least 1".into(),
            });
        }
    }
    if s.backfill.enabled && s.backfill.min_seed_side_px == 0 {
        return Err(ValidationError {
            section: 1,
            focus_field: Some("f-seed"),
            message: "Minimum seed side must be at least 1 px".into(),
        });
    }
    // Redaction & export -----------------------------------------------------
    if s.export.video_crf > 51 {
        return Err(ValidationError {
            section: 4,
            focus_field: Some("f-crf"),
            message: "Encoder CRF must be within 0..=51".into(),
        });
    }
    if !X264_PRESETS.contains(&s.export.video_preset.as_str()) {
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

                // --- Content pane (capped to viewport height; the ScrollArea
                // shrinks to the pane) — full width when narrow ----------
                let pane_h = (ui.available_height() - 60.0).clamp(220.0, 520.0);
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

// ---------------------------------------------------------------------------
// Sections (each returns whether anything was edited)
// ---------------------------------------------------------------------------

fn detection_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut SettingsUi,
    err: Option<&ValidationError>,
    probe_running: bool,
    probe_note: Option<&str>,
    action: &mut Option<SettingsAction>,
) -> bool {
    let mut edited = false;
    let err_field = err.map(|e| e.focus_field.unwrap_or(""));
    ui.heading("Detection");
    ui.label(meta(
        "Choose what automatic annotation looks for and how each frame is searched",
        p,
    ));
    ui.add_space(tokens::SPACE_S);

    // ---- Targets FIRST: all 5 detector classes, face & plate active by default.
    subheading(ui, p, "Redaction targets");
    settings_grid(ui, "det-targets", |ui| {
        for (label, name, hint) in [
            ("Detect faces", "face", "Faces are selected for redaction"),
            (
                "Detect license plates",
                "plate",
                "License plates are selected for redaction",
            ),
            (
                "Detect people",
                "person",
                "Full-body people are selected for redaction",
            ),
            (
                "Detect vehicles",
                "vehicle",
                "Vehicles (cars, trucks, buses) are selected for redaction",
            ),
            (
                "Detect bicycles",
                "bicycle",
                "Bicycles are selected for redaction",
            ),
        ] {
            let mut on = d.detector.selected_classes.iter().any(|c| c == name);
            // Name/value/error linked for assistive tech: the hint text
            // rides the same widget (tooltip + AccessKit description).
            let changed = form_row(ui, p, label, hint, |ui| {
                ui.checkbox(&mut on, "").on_hover_text(hint).changed()
            });
            if changed {
                edited = true;
                if on {
                    if !d.detector.selected_classes.iter().any(|c| c == name) {
                        d.detector.selected_classes.push(name.to_string());
                    }
                } else {
                    d.detector.selected_classes.retain(|c| c != name);
                }
            }
        }
    });

    subheading(ui, p, "Detector model");
    settings_grid(ui, "det-variant", |ui| {
        let changed = form_row(
            ui,
            p,
            "RF-DETR model",
            "Choose a detector model based on your hardware speed and accuracy needs",
            |ui| {
                let current = match d.detector.variant {
                    DetectorVariantUi::Auto => "Automatic (best installed)",
                    DetectorVariantUi::Large => DETECTOR_OPTIONS[0].1,
                    DetectorVariantUi::Medium => DETECTOR_OPTIONS[1].1,
                    DetectorVariantUi::Nano => DETECTOR_OPTIONS[2].1,
                };
                egui::ComboBox::from_id_salt("f-det-variant")
                    .selected_text(current)
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for (v, label) in [
                            (DetectorVariantUi::Auto, "Automatic (best installed)"),
                            (DetectorVariantUi::Large, DETECTOR_OPTIONS[0].1),
                            (DetectorVariantUi::Medium, DETECTOR_OPTIONS[1].1),
                            (DetectorVariantUi::Nano, DETECTOR_OPTIONS[2].1),
                        ] {
                            if ui
                                .selectable_label(d.detector.variant == v, label)
                                .clicked()
                            {
                                d.detector.variant = v;
                                changed = true;
                            }
                        }
                        changed
                    })
                    .inner
                    .unwrap_or(false)
            },
        );
        if changed {
            edited = true;
        }
    });

    // ---- Detection mode: the two choices stay VISIBLE (radios are
    // individually focusable); stored SEPARATELY from the tile parameters,
    // so reselecting the current mode never resets tuning and Full frame
    // only keeps the values dormant — never erases them.
    subheading(ui, p, "Detection mode");
    let mut mode_changed = false;
    settings_grid(ui, "det-mode", |ui| {
        form_row(
            ui,
            p,
            "Detection mode",
            "How each frame is searched",
            |ui| {
                ui.vertical(|ui| {
                    if ui
                        .radio(
                            d.detector.schedule_mode == ScheduleModeUi::Auto,
                            "Automatic tiling",
                        )
                        .on_hover_text("Adds views on large frames to find small objects")
                        .clicked()
                    {
                        if d.detector.schedule_mode != ScheduleModeUi::Auto {
                            d.detector.schedule_mode = ScheduleModeUi::Auto;
                        }
                        mode_changed = true;
                    }
                    if ui
                        .radio(
                            d.detector.schedule_mode == ScheduleModeUi::FullFrameOnly,
                            "Full frame only",
                        )
                        .on_hover_text("One detector view per frame")
                        .clicked()
                    {
                        if d.detector.schedule_mode != ScheduleModeUi::FullFrameOnly {
                            d.detector.schedule_mode = ScheduleModeUi::FullFrameOnly;
                        }
                        mode_changed = true;
                    }
                });
            },
        );
    });
    if mode_changed {
        edited = true;
    }

    // ---- Under Automatic: one-line summary + Tile settings… disclosure ---
    // Editable always; DORMANT under Full frame only (the values persist
    // and take effect again when Automatic returns).
    let tiled = d.detector.schedule_mode == ScheduleModeUi::Auto;
    if tiled {
        ui.label(meta(
            format!(
                "Large frames are searched in {} px tiles ({}% overlap) once the longer edge exceeds {} px",
                d.detector.tile_size_px,
                (d.detector.tile_overlap * 100.0).round() as i32,
                d.detector.min_full_frame_dim
            ),
            p,
        ));
    } else {
        ui.label(meta(
            "Full frame only — the tile values below are kept and apply again when you switch back to Automatic",
            p,
        ));
    }
    egui::CollapsingHeader::new(tokens::medium("Tile settings…"))
        .id_salt("det-tiles")
        .default_open(tiled)
        .show(ui, |ui| {
            settings_grid(ui, "tile-settings", |ui| {
                let changed = form_row(
                    ui,
                    p,
                    "Tile side",
                    "Side length of each detector tile",
                    |ui| {
                        let resp = ui.add(
                            egui::DragValue::new(&mut d.detector.tile_size_px)
                                .range(64..=4096)
                                .suffix(" px"),
                        );
                        if err_field == Some("f-tile") {
                            resp.request_focus();
                        }
                        resp.changed()
                    },
                );
                if changed {
                    edited = true;
                }
                let changed = form_row(
                    ui,
                    p,
                    "Tile overlap",
                    "Fraction shared with the neighboring tile",
                    |ui| {
                        // Percentages: stored as a fraction, shown as %.
                        let mut pct = d.detector.tile_overlap * 100.0;
                        let resp = ui.add(
                            egui::DragValue::new(&mut pct)
                                .range(0.0..=90.0)
                                .speed(1.0)
                                .suffix("%"),
                        );
                        if resp.changed() {
                            d.detector.tile_overlap = (pct / 100.0).clamp(0.0, 0.9);
                        }
                        if err_field == Some("f-overlap") {
                            resp.request_focus();
                        }
                        resp.changed()
                    },
                );
                if changed {
                    edited = true;
                }
                let changed = form_row(
                    ui,
                    p,
                    "Longer-edge threshold",
                    "Tiling engages strictly above this dimension",
                    |ui| {
                        let resp = ui.add(
                            egui::DragValue::new(&mut d.detector.min_full_frame_dim)
                                .range(1..=8192)
                                .suffix(" px"),
                        );
                        if err_field == Some("f-threshold-dim") {
                            resp.request_focus();
                        }
                        resp.changed()
                    },
                );
                if changed {
                    edited = true;
                }
                let changed = form_row(
                    ui,
                    p,
                    "Max GPU batch size",
                    "Maximum tiles/frames processed together in one GPU call (lower if you hit GPU out-of-memory; 1 disables batching)",
                    |ui| {
                        ui.horizontal(|ui| {
                            let drag_changed = ui
                                .add(
                                    egui::DragValue::new(&mut d.detector.max_batch_size)
                                        .range(1..=64)
                                        .speed(1.0),
                                )
                                .changed();
                            let btn_label = if probe_running {
                                "Probing…"
                            } else {
                                "Auto-detect"
                            };
                            if ui
                                .add_enabled(
                                    !probe_running,
                                    egui::Button::new(btn_label),
                                )
                                .on_hover_text(
                                    "Test ascending batch sizes for the selected model until GPU memory limit and pick a safe setting (CoreML/CPU uses 1)",
                                )
                                .clicked()
                            {
                                *action = Some(SettingsAction::ProbeBatchSize(
                                    d.detector.variant,
                                    d.device,
                                ));
                            }
                            drag_changed
                        })
                        .inner
                    },
                );
                if changed {
                    edited = true;
                }
                if let Some(note) = probe_note {
                    ui.label("");
                    ui.label(meta(note, p));
                    ui.end_row();
                }
                let changed = form_row(
                    ui,
                    p,
                    "ROI zoom refinement",
                    "Run extra zoomed-in crops around small or low-confidence objects (improves distant recall at the cost of extra detector calls)",
                    |ui| {
                        ui.checkbox(&mut d.detector.roi_zoom_refine, "")
                            .on_hover_text(
                                "Schedules up to 4 centered square zoom crops around small active tracks and low-confidence detections",
                            )
                            .changed()
                    },
                );
                if changed {
                    edited = true;
                }
            });
        });

    // ---- Advanced: confidence, duplicate merging, geometry tuning --------
    egui::CollapsingHeader::new(tokens::medium("Advanced"))
        .id_salt("det-advanced")
        .show(ui, |ui| {
            // Score thresholds under their CONSEQUENCE names. The
            // continuation minimum may not exceed the start minimum —
            // warned inline here and enforced on Save (the error focuses
            // the offending field).
            let low_exceeds = d.detector.low_score_threshold > d.detector.high_score_threshold;
            if low_exceeds {
                ui.colored_label(
                    p.error,
                    "The continuation minimum is above the start minimum — detections would keep tracks alive that are not allowed to start",
                );
            }
            settings_grid(ui, "det-advanced", |ui| {
                form_row(
                    ui,
                    p,
                    "Start a track at",
                    "Detections at or above this score can start a new track",
                    |ui| {
                        threshold_slider(ui, &mut d.detector.high_score_threshold, err_field == Some("f-high"))
                    },
                );
                form_row(
                    ui,
                    p,
                    "Continue a track down to",
                    "Weaker detections can keep an existing track alive down to this score",
                    |ui| {
                        threshold_slider(ui, &mut d.detector.low_score_threshold, err_field == Some("f-low"))
                    },
                );
                let changed = form_row(
                    ui,
                    p,
                    "Duplicate merge IoU",
                    "Overlap threshold for merging same-class boxes across views",
                    |ui| {
                        ui.add(
                            egui::DragValue::new(&mut d.detector.merge_iou)
                                .range(0.0..=1.0)
                                .speed(0.01)
                        )
                        .changed()
                    },
                );
                if changed {
                    edited = true;
                }
                let changed = form_row(
                    ui,
                    p,
                    "Box margin",
                    "Extra redaction coverage around a detected box, as a fraction",
                    |ui| {
                        ui.add(
                            egui::DragValue::new(&mut d.detector.box_margin)
                                .range(0.0..=0.5)
                                .speed(0.01)
                        )
                        .changed()
                    },
                );
                if changed {
                    edited = true;
                }
                let changed = form_row(
                    ui,
                    p,
                    "Max GPU batch size",
                    "Maximum tiles/frames processed together in one GPU call (lower if you hit GPU out-of-memory; 1 disables batching)",
                    |ui| {
                        ui.horizontal(|ui| {
                            let drag_changed = ui
                                .add(
                                    egui::DragValue::new(&mut d.detector.max_batch_size)
                                        .range(1..=64)
                                        .speed(1.0),
                                )
                                .changed();
                            let btn_label = if probe_running {
                                "Probing…"
                            } else {
                                "Auto-detect"
                            };
                            if ui
                                .add_enabled(
                                    !probe_running,
                                    egui::Button::new(btn_label),
                                )
                                .on_hover_text(
                                    "Test ascending batch sizes for the selected model until GPU memory limit and pick a safe setting (CoreML/CPU uses 1)",
                                )
                                .clicked()
                            {
                                *action = Some(SettingsAction::ProbeBatchSize(
                                    d.detector.variant,
                                    d.device,
                                ));
                            }
                            drag_changed
                        })
                        .inner
                    },
                );
                if changed {
                    edited = true;
                }
                if let Some(note) = probe_note {
                    ui.label("");
                    ui.label(meta(note, p));
                    ui.end_row();
                }
                let changed = form_row(
                    ui,
                    p,
                    "ROI zoom refinement",
                    "Run extra zoomed-in crops around small or low-confidence objects (improves distant recall at the cost of extra detector calls)",
                    |ui| {
                        ui.checkbox(&mut d.detector.roi_zoom_refine, "")
                            .on_hover_text(
                                "Schedules up to 4 centered square zoom crops around small active tracks and low-confidence detections",
                            )
                            .changed()
                    },
                );
                if changed {
                    edited = true;
                }
            });
        });
    edited
}

fn tracking_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut SettingsUi,
    err: Option<&ValidationError>,
) -> bool {
    let mut edited = false;
    let err_field = err.map(|e| e.focus_field.unwrap_or(""));
    ui.heading("Tracking");
    ui.label(meta(
        "Tune how detections become tracks and how the visual tracker fills missed frames",
        p,
    ));
    ui.add_space(tokens::SPACE_S);

    subheading(ui, p, "ByteTrack association");
    settings_grid(ui, "track-grid", |ui| {
        let resp = number_row(
            ui,
            p,
            "High-score match distance",
            "Maximum association cost for strong detections (1 − IoU)",
            true,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.tracking.high_gate_distance)
                        .range(0.0..=1.0)
                        .speed(0.01),
                )
            },
        );
        if err_field == Some("f-highgate") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Low-score match distance",
            "Maximum association cost for weaker detections",
            true,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.tracking.low_gate_distance)
                        .range(0.0..=1.0)
                        .speed(0.01),
                )
            },
        );
        if err_field == Some("f-lowgate") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Maximum age",
            "Unmatched track lifetime",
            true,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.tracking.max_age_frames)
                        .range(1..=600)
                        .suffix(" frames"),
                )
            },
        );
        if err_field == Some("f-age") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Minimum hits",
            "Matches required to confirm a track",
            true,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.tracking.min_hits).range(1..=30),
                )
            },
        );
        if err_field == Some("f-hits") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
    });

    subheading(ui, p, "Visual recovery");
    settings_grid(ui, "recovery-grid", |ui| {
        let resp = check_row(
            ui,
            p,
            "Recover missing boxes",
            "Uses the visual tracker during a bounded detection loss",
            true,
            &mut d.recovery.enabled,
        );
        if resp.changed() {
            edited = true;
        }
        let changed = form_row(
            ui,
            p,
            "UETrack model",
            "Automatic prefers Base and falls back to an installed Small pack",
            |ui| {
                let current = match d.recovery.variant {
                    TrackerVariantUi::Auto => "Automatic",
                    TrackerVariantUi::Base => "Base only",
                    TrackerVariantUi::Small => "Small only",
                };
                egui::ComboBox::from_id_salt("f-variant")
                    .selected_text(current)
                    .width(140.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for (v, label) in [
                            (TrackerVariantUi::Auto, "Automatic"),
                            (TrackerVariantUi::Base, "Base only"),
                            (TrackerVariantUi::Small, "Small only"),
                        ] {
                            if ui
                                .selectable_label(d.recovery.variant == v, label)
                                .clicked()
                            {
                                d.recovery.variant = v;
                                changed = true;
                            }
                        }
                        changed
                    })
                    .inner
                    .unwrap_or(false)
            },
        );
        if changed {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Maximum recovery gap",
            "Stops a recovery attempt at this limit",
            d.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.recovery.max_recovery_gap_frames)
                        .range(1..=600)
                        .suffix(" frames"),
                )
            },
        );
        if err_field == Some("f-gap") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Minimum tracker confidence",
            "Minimum score for accepting a recovered box",
            d.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.recovery.min_confidence)
                        .range(0.0..=1.0)
                        .speed(0.01),
                )
            },
        );
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Consecutive failed attempts",
            "Stops recovery after this many rejected attempts",
            d.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.recovery.max_failed_attempts).range(1..=20),
                )
            },
        );
        if err_field == Some("f-fail") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Minimum visible fraction",
            "Stops at the edge when too little of the box remains",
            d.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.recovery.min_visible_fraction)
                        .range(0.01..=1.0)
                        .speed(0.01),
                )
            },
        );
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Other-track overlap limit",
            "Stops when IoU with another track exceeds this value",
            d.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.recovery.max_cross_iou)
                        .range(0.0..=1.0)
                        .speed(0.01),
                )
            },
        );
        if resp.changed() {
            edited = true;
        }
    });

    subheading(ui, p, "Offline reverse pass");
    settings_grid(ui, "backfill-grid", |ui| {
        let resp = check_row(
            ui,
            p,
            "Recover missed beginnings",
            "Offline reverse pass from a reliable box (kept on by default)",
            true,
            &mut d.backfill.enabled,
        );
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Reverse limit per track",
            "Zero allows tracking to the start of the clip",
            d.backfill.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.backfill.max_frames_per_track)
                        .range(0..=100_000)
                        .suffix(" frames"),
                )
            },
        );
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Minimum seed side",
            "Skips seeds with a shorter side below this size",
            d.backfill.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.backfill.min_seed_side_px)
                        .range(1..=512)
                        .suffix(" px"),
                )
            },
        );
        if err_field == Some("f-seed") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
    });
    edited
}

fn editor_section(ui: &mut egui::Ui, p: &Palette, d: &mut SettingsUi) -> bool {
    let mut edited = false;
    ui.heading("Editor & masks");
    ui.label(meta(
        "Set the starting behavior for drawing and inspecting annotations. \
         The live switches stay on the tool rail above the canvas.",
        p,
    ));
    ui.add_space(tokens::SPACE_S);
    settings_grid(ui, "editor-grid", |ui| {
        let resp = check_row(
            ui,
            p,
            "Snap newly drawn boxes",
            "Uses mask refinement to fit a manually drawn box (start state)",
            true,
            &mut d.editor.snap_new_boxes,
        );
        if resp.changed() {
            edited = true;
        }
        let resp = check_row(
            ui,
            p,
            "Enable mask refinement",
            "Requires the optional EfficientViT-SAM-L0 pack. With it off, Refine to mask explains itself as disabled",
            true,
            &mut d.masks_enabled,
        );
        if resp.changed() {
            edited = true;
        }
        let resp = check_row(
            ui,
            p,
            "Show annotation overlays on open",
            "Default for the live overlay control when the editor opens",
            true,
            &mut d.editor.show_review_overlays,
        );
        if resp.changed() {
            edited = true;
        }
    });
    ui.add_space(tokens::SPACE_XS);
    ui.label(meta(
        "Draw-snap and overlays are on the tool rail while a project is open; \
         these values are the defaults each session starts from",
        p,
    ));
    edited
}

fn models_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut SettingsUi,
    caps: &CapabilitiesUi,
    delivery_statuses: &[PackDeliveryStatusUi],
    action: &mut Option<SettingsAction>,
) -> bool {
    ui.heading("Models & device");
    ui.label(meta(
        "Installed packs work offline. The inventory below is queried from this machine",
        p,
    ));
    ui.add_space(tokens::SPACE_S);
    // Requested device (job-start default; the export dialog can override).
    // The ACTIVE provider is reported, not chosen — Automatic resolves at
    // job start and the report names what actually ran.
    let mut edited = false;
    settings_grid(ui, "device-grid", |ui| {
        if form_row(
            ui,
            p,
            "Requested device",
            "Automatic selects an available provider at job start",
            |ui| device_combo(ui, d),
        ) {
            edited = true;
        }
        let provider = if caps.accelerated {
            format!(
                "{} (accelerated)",
                crate::ui::models::friendly_provider(&caps.actual_provider)
            )
        } else {
            "CPU".to_owned()
        };
        form_row(
            ui,
            p,
            "Active provider",
            "What the last job actually ran on (reported, not chosen)",
            |ui| ui.label(provider),
        );
        false
    });
    ui.add_space(tokens::SPACE_S);
    subheading(ui, p, "Model packs");
    let det_large_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Large,
    );
    let det_medium_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Medium,
    );
    let det_nano_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Nano,
    );
    let packs: [(&str, &str, Option<&str>, &str); 6] = [
        (
            "detection",
            "RF-DETR Large 704",
            det_large_sha.as_deref(),
            "Face and plate detection · highest accuracy (704×704)",
        ),
        (
            "detection-medium",
            "RF-DETR Medium 576",
            det_medium_sha.as_deref(),
            "Face and plate detection · balanced hardware option (576×576)",
        ),
        (
            "detection-nano",
            "RF-DETR Nano 384",
            det_nano_sha.as_deref(),
            "Face and plate detection · fast / low-resource option (384×384)",
        ),
        (
            "tracking-base",
            "UETrack-B",
            if caps.tracking.available
                && caps
                    .tracking
                    .pack_revision
                    .as_deref()
                    .is_some_and(|r| r.starts_with("uetrack-b-"))
            {
                Some(caps.tracking.pack_revision.as_deref().unwrap_or(""))
            } else {
                None
            },
            "Visual tracking · preferred default",
        ),
        (
            "tracking",
            "UETrack-S",
            if caps.tracking.available
                && caps
                    .tracking
                    .pack_revision
                    .as_deref()
                    .is_some_and(|r| r.starts_with("uetrack-s-"))
            {
                Some(caps.tracking.pack_revision.as_deref().unwrap_or(""))
            } else {
                None
            },
            "Visual tracking · low-resource option",
        ),
        (
            "segmentation",
            "EfficientViT-SAM-L0",
            if caps.segmentation.available {
                Some(caps.segmentation.pack_revision.as_deref().unwrap_or(""))
            } else {
                None
            },
            "Snapping and mask refinement",
        ),
    ];
    for (pack_id, title, installed_rev, absent_reason) in packs {
        let status = delivery_statuses
            .iter()
            .find(|s| s.pack_id == pack_id)
            .cloned()
            .unwrap_or(PackDeliveryStatusUi {
                pack_id: pack_id.to_owned(),
                phase: DeliveryPhaseUi::Idle,
                done_bytes: 0,
                total_bytes: 0,
                current_file: None,
                revision: None,
                error: None,
            });
        if let Some(a) = crate::ui::model_delivery::draw_settings_pack_row(
            ui,
            pack_id,
            title,
            installed_rev,
            Some(absent_reason),
            &status,
        ) {
            *action = Some(match a {
                crate::ui::model_delivery::SettingsDeliveryAction::Download(id) => {
                    SettingsAction::DownloadPack(id)
                }
                crate::ui::model_delivery::SettingsDeliveryAction::Cancel(id) => {
                    SettingsAction::CancelPackDownload(id)
                }
                crate::ui::model_delivery::SettingsDeliveryAction::Import(id) => {
                    SettingsAction::ImportPackDir(id)
                }
            });
        }
        ui.add_space(tokens::SPACE_XS);
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
        if kit::button(ui, "Diagnostics…").ui(ui, p).clicked() {
            *action = Some(SettingsAction::Diagnostics);
        }
    });
    ui.label(meta(
        "Pack management includes verified downloads, offline import and retry.",
        p,
    ));
    edited
}

fn export_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut SettingsUi,
    err: Option<&ValidationError>,
) -> bool {
    let mut edited = false;
    let err_field = err.map(|e| e.focus_field.unwrap_or(""));
    ui.heading("Redaction & export");
    ui.label(meta(
        "These defaults prefill the next export. Each export can override them",
        p,
    ));
    ui.add_space(tokens::SPACE_S);

    settings_grid(ui, "export-grid", |ui| {
        let changed = form_row(
            ui,
            p,
            "Redaction effect",
            "Choose the initial rendering method",
            |ui| {
                let current = d.render.effect;
                egui::ComboBox::from_id_salt("f-effect")
                    .selected_text(match current {
                        EffectUi::Blur => "Blur",
                        EffectUi::Pixelate => "Pixelate",
                        EffectUi::Blackout => "Blackout",
                    })
                    .width(132.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for (v, label) in [
                            (EffectUi::Blur, "Blur"),
                            (EffectUi::Pixelate, "Pixelate"),
                            (EffectUi::Blackout, "Blackout"),
                        ] {
                            if ui.selectable_label(current == v, label).clicked() {
                                d.render.effect = v;
                                changed = true;
                            }
                        }
                        changed
                    })
                    .inner
                    .unwrap_or(false)
            },
        );
        if changed {
            edited = true;
        }
        // Dependent fields stay VISIBLE but disabled when their effect is
        // not active (the plan's dependent-control rule; the value
        // persists so a switch back re-enables the previous number).
        let blur_on = d.render.effect == EffectUi::Blur;
        let pixel_on = d.render.effect == EffectUi::Pixelate;
        let resp = number_row(
            ui,
            p,
            "Blur radius",
            "Measured at a reference image height of 1080 px",
            blur_on,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.render.blur_radius_px)
                        .range(1..=200)
                        .suffix(" px"),
                )
            },
        );
        if !blur_on {
            resp.clone()
                .on_disabled_hover_text("Applies to the Blur effect — pick Blur to edit");
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Pixel block size",
            "Larger blocks hide more detail",
            pixel_on,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.render.pixelate_block_px)
                        .range(1..=200)
                        .suffix(" px"),
                )
            },
        );
        if !pixel_on {
            resp.clone()
                .on_disabled_hover_text("Applies to the Pixelate effect — pick Pixelate to edit");
        }
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Video quality (CRF)",
            "Lower values request higher quality and larger files",
            true,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.export.video_crf).range(0..=51),
                )
            },
        );
        if err_field == Some("f-crf") {
            resp.request_focus();
        }
        if resp.changed() {
            edited = true;
        }
        let changed = form_row(
            ui,
            p,
            "Encoder preset",
            "Encoding speed and compression trade-off",
            |ui| {
                egui::ComboBox::from_id_salt("f-preset")
                    .selected_text(d.export.video_preset.clone())
                    .width(132.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for preset in X264_PRESETS {
                            if ui
                                .selectable_label(d.export.video_preset == preset, preset)
                                .clicked()
                            {
                                d.export.video_preset = preset.to_string();
                                changed = true;
                            }
                        }
                        changed
                    })
                    .inner
                    .unwrap_or(false)
            },
        );
        if changed {
            edited = true;
        }
        let resp = check_row(
            ui,
            p,
            "Also save an editable project",
            "Default for direct automatic export (per-export override stays in the dialog)",
            true,
            &mut d.export.also_save_project,
        );
        if resp.changed() {
            edited = true;
        }
    });
    edited
}

/// The Appearance category (the concept's requested addition): System
/// (default, follows the OS), Dark and Light. The DRAFT rules of every
/// other preference apply: choosing previews immediately, Cancel/Escape
/// restores the original, Save persists.
fn appearance_section(
    ui: &mut egui::Ui,
    p: &Palette,
    ctx: &egui::Context,
    appearance: &mut Option<AppearanceDraft>,
    action: &mut Option<SettingsAction>,
) -> bool {
    let Some(ap) = appearance.as_mut() else {
        return false;
    };
    ui.heading("Appearance");
    ui.label(meta(
        "Choose how BlurCue looks. Footage always keeps its original colors",
        p,
    ));
    ui.add_space(tokens::SPACE_S);
    settings_grid(ui, "appearance-grid", |ui| {
        for (pref, label, help) in [
            (
                tokens::AppearancePreference::System,
                "System",
                "Follow the operating system appearance (default)",
            ),
            (
                tokens::AppearancePreference::Dark,
                "Dark",
                "Always dark surfaces",
            ),
            (
                tokens::AppearancePreference::Light,
                "Light",
                "Always light surfaces",
            ),
        ] {
            let selected = ap.current == pref;
            // The option NAME rides the radio (the mock's value cell shows
            // the chosen option; the label also gives assistive tech a
            // named, pressable control).
            let clicked = form_row(ui, p, label, help, |ui| ui.radio(selected, label).clicked());
            if clicked && !selected {
                ap.current = pref;
                // PREVIEW immediately (the draft is still cancelable).
                super::tokens::set_appearance(ctx, pref);
                // Persist only on Save (the action carries the choice).
                let _ = &mut *action;
            }
        }
    });
    ui.add_space(tokens::SPACE_XS);
    ui.label(meta(
        "The choice previews immediately; Save keeps it for future launches. \
         Cancel or Escape restores the appearance this dialog opened with. \
         Playback position, selection and unsaved drafts survive a switch.",
        p,
    ));
    false
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The requested-device combobox against the draft (Models & device's one
/// editable control; the section view above shows provider facts).
fn device_combo(ui: &mut egui::Ui, d: &mut SettingsUi) -> bool {
    let current = match d.device {
        crate::bridge::DeviceChoiceUi::Auto => "Automatic",
        crate::bridge::DeviceChoiceUi::Cpu => "CPU",
    };
    egui::ComboBox::from_id_salt("f-device")
        .selected_text(current)
        .width(140.0)
        .show_ui(ui, |ui| {
            let mut changed = false;
            for (v, label) in [
                (crate::bridge::DeviceChoiceUi::Auto, "Automatic"),
                (crate::bridge::DeviceChoiceUi::Cpu, "CPU"),
            ] {
                if ui.selectable_label(d.device == v, label).clicked() {
                    d.device = v;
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
        let mut s = SettingsUi::default();
        assert!(validate(&s).is_ok());
        s.detector.low_score_threshold = 0.9;
        s.detector.high_score_threshold = 0.5;
        let err = validate(&s).unwrap_err();
        assert_eq!(err.section, 0);
        assert_eq!(err.focus_field, Some("f-low"));
    }

    #[test]
    fn validation_requires_one_class() {
        let mut s = SettingsUi::default();
        s.detector.selected_classes.clear();
        let err = validate(&s).unwrap_err();
        assert_eq!(err.section, 0);
        assert_eq!(err.focus_field, Some("f-classes"));
        assert!(err.message.contains("faces or plates"));
    }

    #[test]
    fn validation_bounds_crf_and_tiles() {
        let mut s = SettingsUi::default();
        s.export.video_crf = 60;
        assert_eq!(validate(&s).unwrap_err().section, 4);
        s.export.video_crf = 20;
        // Tile values validate even while the mode is Full frame only
        // (they persist as dormant preferences).
        let set_tile = |tile: Option<u32>, overlap: Option<f32>, s: &mut SettingsUi| {
            if let Some(t) = tile {
                s.detector.tile_size_px = t;
            }
            if let Some(o) = overlap {
                s.detector.tile_overlap = o;
            }
        };
        set_tile(Some(16), None, &mut s);
        assert!(validate(&s).is_err());
        set_tile(Some(1080), Some(0.95), &mut s);
        assert!(validate(&s).is_err());
        set_tile(None, Some(0.15), &mut s);
        assert!(validate(&s).is_ok());
        // Mode switches never disturb the stored values.
        s.detector.schedule_mode = ScheduleModeUi::FullFrameOnly;
        assert_eq!(s.detector.tile_size_px, 1080);
        assert_eq!(s.detector.tile_overlap, 0.15);
    }

    #[test]
    fn validation_covers_tracking_and_backfill() {
        let mut s = SettingsUi::default();
        s.tracking.max_age_frames = 0;
        assert_eq!(validate(&s).unwrap_err().section, 1);
        s.tracking.max_age_frames = 30;
        s.recovery.max_failed_attempts = 0;
        assert_eq!(validate(&s).unwrap_err().section, 1);
        s.recovery.max_failed_attempts = 2;
        s.backfill.min_seed_side_px = 0;
        assert_eq!(validate(&s).unwrap_err().section, 1);
        s.backfill.min_seed_side_px = 8;
        s.export.video_preset = "nonsense".into();
        assert_eq!(validate(&s).unwrap_err().section, 4);
        s.export.video_preset = "veryfast".into();
        assert!(validate(&s).is_ok());
    }

    #[test]
    fn defaults_match_shipped_config() {
        // The mirror defaults MUST equal config/desktop.toml so a fresh
        // install behaves like the documented default configuration.
        let s = SettingsUi::default();
        assert!((s.detector.high_score_threshold - 0.5).abs() < 1e-6);
        assert!((s.detector.low_score_threshold - 0.3).abs() < 1e-6);
        assert_eq!(s.detector.selected_classes, vec!["face", "plate"]);
        assert!(!s.detector.roi_zoom_refine);
        assert_eq!(s.detector.max_batch_size, 8);
        assert_eq!(s.tracking.high_gate_distance, 0.8);
        assert_eq!(s.tracking.low_gate_distance, 0.5);
        assert_eq!(s.tracking.max_age_frames, 30);
        assert_eq!(s.tracking.min_hits, 3);
        assert_eq!(s.recovery.max_recovery_gap_frames, 45);
        assert!((s.recovery.min_confidence - 0.10).abs() < 1e-6);
        assert_eq!(s.recovery.max_failed_attempts, 2);
        assert!((s.recovery.min_visible_fraction - 0.35).abs() < 1e-6);
        assert!((s.recovery.max_cross_iou - 0.7).abs() < 1e-6);
        assert!(s.backfill.enabled);
        assert_eq!(s.backfill.max_frames_per_track, 0);
        assert_eq!(s.backfill.min_seed_side_px, 8);
        assert!(s.masks_enabled);
        assert!(s.editor.snap_new_boxes);
        assert!(s.editor.show_review_overlays);
        assert_eq!(s.export.video_preset, "veryfast");
        assert_eq!(s.export.video_crf, 20);
    }

    #[test]
    fn sections_are_in_mock_order() {
        assert_eq!(SECTIONS[0], "Detection");
        assert_eq!(SECTIONS[4], "Redaction & export");
        assert_eq!(SECTIONS[5], "Appearance");
    }
}
