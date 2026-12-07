use super::*;

// ---------------------------------------------------------------------------
// Sections (each returns whether anything was edited)
// ---------------------------------------------------------------------------

pub(super) fn detection_section(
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
                                    "Benchmark ascending batch sizes for the selected model and pick the fastest safe setting (CoreML/CPU uses 1)",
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
                                    "Benchmark ascending batch sizes for the selected model and pick the fastest safe setting (CoreML/CPU uses 1)",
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
