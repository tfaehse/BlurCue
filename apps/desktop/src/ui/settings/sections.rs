use super::*;

pub(super) fn tracking_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut UserSettings,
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
                    egui::DragValue::new(&mut d.engine.tracking.high_gate_distance)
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
                    egui::DragValue::new(&mut d.engine.tracking.low_gate_distance)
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
                    egui::DragValue::new(&mut d.engine.tracking.max_age_frames)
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
                    egui::DragValue::new(&mut d.engine.tracking.min_hits).range(1..=30),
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
            &mut d.engine.recovery.enabled,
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
                let current = match d.engine.recovery.variant {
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
                                .selectable_label(d.engine.recovery.variant == v, label)
                                .clicked()
                            {
                                d.engine.recovery.variant = v;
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
            d.engine.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.recovery.max_recovery_gap_frames)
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
            d.engine.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.recovery.min_confidence)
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
            d.engine.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.recovery.max_failed_attempts).range(1..=20),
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
            d.engine.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.recovery.min_visible_fraction)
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
            d.engine.recovery.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.recovery.max_cross_iou)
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
            &mut d.engine.backfill.enabled,
        );
        if resp.changed() {
            edited = true;
        }
        let resp = number_row(
            ui,
            p,
            "Reverse limit per track",
            "Zero allows tracking to the start of the clip",
            d.engine.backfill.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.backfill.max_frames_per_track)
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
            d.engine.backfill.enabled,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.backfill.min_seed_side_px)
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

pub(super) fn editor_section(ui: &mut egui::Ui, p: &Palette, d: &mut UserSettings) -> bool {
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
            &mut d.preferences.snap_new_boxes,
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
            &mut d.engine.masks.enabled,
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
            &mut d.engine.render.review_overlays_default,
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

pub(super) fn models_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut UserSettings,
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
    let det_large_1280_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Large1280,
    );
    let det_large_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Large,
    );
    let det_medium_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Medium,
    );
    let det_nano_sha = crate::ui::model_delivery::installed_detector_pack_sha(
        blurcue_engine::settings::DetectorVariantChoice::Nano,
    );
    let packs: [(&str, &str, Option<&str>, &str); 7] = [
        (
            "detection-large-1280",
            "RF-DETR Large 1280",
            det_large_1280_sha.as_deref(),
            "Face and plate detection · ultra detail for small/distant targets (1280×1280)",
        ),
        (
            "detection",
            "RF-DETR Large 704",
            det_large_sha.as_deref(),
            "Face and plate detection · high accuracy default (704×704)",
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

pub(super) fn export_section(
    ui: &mut egui::Ui,
    p: &Palette,
    d: &mut UserSettings,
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
                let current = d.engine.render.effect;
                egui::ComboBox::from_id_salt("f-effect")
                    .selected_text(current.as_str())
                    .width(132.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for v in EffectUi::ALL {
                            if ui.selectable_label(current == v, v.as_str()).clicked() {
                                d.engine.render.effect = v;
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
        let changed = form_row(
            ui,
            p,
            "Box shape",
            "Auto: ovals for faces, rectangles for plates and everything else. Masks keep their own outline",
            |ui| {
                let current = d.engine.render.shape;
                egui::ComboBox::from_id_salt("f-shape")
                    .selected_text(current.as_str())
                    .width(132.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for v in [ShapeUi::Auto, ShapeUi::Ellipse, ShapeUi::Rectangle] {
                            if ui.selectable_label(current == v, v.as_str()).clicked() {
                                d.engine.render.shape = v;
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
        // not active (the value persists so a switch back re-enables the previous number).
        let blur_on = d.engine.render.effect.is_blur();
        let pixel_on = d.engine.render.effect == EffectUi::Pixelate;
        let resp = number_row(
            ui,
            p,
            "Blur radius",
            "Minimum at 1080 px height; large boxes blur harder automatically",
            blur_on,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.render.blur_radius_px)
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
            "Minimum size; large boxes never show more than 8 blocks across",
            pixel_on,
            |ui| {
                ui.add_sized(
                    [90.0, 0.0],
                    egui::DragValue::new(&mut d.engine.render.pixelate_block_px)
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
                    egui::DragValue::new(&mut d.engine.export.video_crf).range(0..=51),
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
                    .selected_text(d.engine.export.video_preset.clone())
                    .width(132.0)
                    .show_ui(ui, |ui| {
                        let mut changed = false;
                        for preset in X264_PRESETS {
                            if ui
                                .selectable_label(d.engine.export.video_preset == preset, preset)
                                .clicked()
                            {
                                d.engine.export.video_preset = preset.to_string();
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
            &mut d.engine.export.also_save_project,
        );
        if resp.changed() {
            edited = true;
        }
        let resp = check_row(
            ui,
            p,
            "Mute / strip audio on export",
            "Omit all source audio streams from exported videos for audio privacy",
            true,
            &mut d.engine.export.strip_audio,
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
pub(super) fn appearance_section(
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
