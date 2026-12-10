use super::*;

impl BlurCueApp {
    /// Propagate modal: direction/extent/mode with an
    /// apply-on-confirm summary; the apply is ONE undoable edit command.
    pub(super) fn draw_propagate_dialog(&mut self, ctx: &egui::Context) {
        if !self.dialogs.propagate.open {
            return;
        }
        let Some(track) = self.selection.selected else {
            self.dialogs.propagate.open = false;
            return;
        };
        let Some(anchor) = self.dialogs.propagate_anchor else {
            self.dialogs.propagate.open = false;
            return;
        };
        let anchors = self.doc.manual_anchor_frames(track);
        let track_end = self
            .doc
            .tracks
            .iter()
            .find(|t| t.id == track)
            .and_then(|t| t.end_frame())
            .map(|f| f.0);
        let caps = self.cached_caps.clone();
        let class_name = self
            .doc
            .class_map
            .name(
                self.doc
                    .tracks
                    .iter()
                    .find(|t| t.id == track)
                    .map(|t| t.class)
                    .unwrap_or(self.selection.draw_class),
            )
            .unwrap_or("unknown")
            .to_owned();
        let inputs = PropagateInputs {
            anchor,
            manual_anchors: &anchors,
            track_end,
            frame_count: self.frame_count_u32(),
            tracker_available: caps.tracking.available,
            anchor_is_manual: anchors.contains(&anchor),
        };
        let cx = PropagateContext {
            track,
            track_label: format_track_label(&class_name, track),
            inputs,
        };
        let mut state = std::mem::take(&mut self.dialogs.propagate);
        let action = propagate::show_dialog(ctx, &mut state, &cx);
        self.dialogs.propagate = state;
        match action {
            Some(PropagateAction::Apply(plan)) => {
                // Close on success; on conflict the dialog stays so the user
                // can retry after the refreshed state.
                if self.commit_edit(plan.command, plan.describe).is_some() {
                    self.dialogs.propagate.open = false;
                }
            }
            Some(PropagateAction::ApplyTracker {
                track,
                anchor,
                forward,
                max_frames,
            }) => {
                // Tracker propagation via the primary walk action (the dialog
                // exposes it as one of the named actions; the buttons in the
                // inspector are the primary entry).
                let Some(rect) = self
                    .bridge
                    .observations_at(blurcue_domain::FrameKey::new(
                        blurcue_domain::SourceId(1),
                        blurcue_domain::FrameIndex(anchor),
                    ))
                    .ok()
                    .and_then(|obs| obs.iter().find(|o| o.track == track).map(|o| o.rect))
                else {
                    self.dialogs.propagate.open = false;
                    return;
                };
                let request = if forward {
                    blurcue_engine::runtime::WalkRequestUi::Forward {
                        max_frames,
                        until_loss: false,
                    }
                } else {
                    blurcue_engine::runtime::WalkRequestUi::Backward {
                        max_frames,
                        until_loss: false,
                    }
                };
                match self.bridge.start_track_walk(
                    track,
                    blurcue_domain::FrameIndex(anchor),
                    rect,
                    request,
                ) {
                    Ok(job) => {
                        self.dialogs.propagate.open = false;
                        self.jobs.known.insert(job);
                        self.jobs.push_started(JobRecord::started(
                            job,
                            JobKindUi::Propagation,
                            format!(
                                "Track {} from Object #{}",
                                if forward { "forward" } else { "backward" },
                                track.0
                            ),
                            Some(max_frames as u64),
                            self.doc.project_label(),
                        ));
                        self.toast("Tracking started", ToastKind::Info);
                    }
                    Err(e) => {
                        self.toast(format!("Tracking could not start: {e}"), ToastKind::Error)
                    }
                }
            }
            Some(PropagateAction::Close) => self.dialogs.propagate.open = false,
            None => {}
        }
    }

    /// Refine-to-mask preview modal: the probed candidate's exact metrics;
    /// Accept applies ONE undoable AcceptMask, Discard keeps the box.
    pub(super) fn draw_snap_dialog(&mut self, ctx: &egui::Context) {
        let Some(preview) = self.dialogs.mask_preview.as_ref() else {
            return;
        };
        let p = Palette::of(ctx);
        let name = self
            .doc
            .tracks
            .iter()
            .find(|t| t.id == preview.track)
            .map(|t| format_track_label(self.doc.class_map.name(t.class).unwrap_or("object"), t.id))
            .unwrap_or_else(|| format!("Object #{}", preview.track.0));
        let frame = preview.frame.index.0;
        let mut action: Option<bool> = None; // Some(true)=accept, Some(false)=discard
        let mut open = true;
        let accept_tip = format!(
            "Apply the mask ({})",
            kit::shortcut(ctx, egui::Modifiers::NONE, egui::Key::Enter)
        );
        egui::Window::new("Refine to mask")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(tokens::medium_at(
                    format!("Mask candidate for {name}"),
                    tokens::TEXT_TITLE,
                ));
                ui.label(tokens::meta(format!("Frame {frame}"), &p));
                ui.add_space(tokens::SPACE_S);
                ui.label(tokens::mono_muted(
                    format!(
                        "Box {:.3} × {:.3} · IoU {:.2} · covers {:.0}% of the box",
                        preview.box_rect.w,
                        preview.box_rect.h,
                        preview.candidate.iou,
                        preview.candidate.coverage * 100.0,
                    ),
                    &p,
                ));
                ui.add_space(tokens::SPACE_S);
                ui.add(
                    egui::Label::new(tokens::meta(
                        "The mask follows the object's outline. Accept applies it; Discard keeps \
                         the box. You can undo either way.",
                        &p,
                    ))
                    .wrap(),
                );
                ui.add_space(tokens::SPACE_S);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                    if kit::button(ui, "Accept mask")
                        .style(kit::ButtonStyle::Primary)
                        .tooltip(&accept_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        action = Some(true);
                    }
                    if kit::button(ui, "Discard").ui(ui, &p).clicked() {
                        action = Some(false);
                    }
                });
            });
        match action {
            Some(true) => self.accept_mask_preview(),
            Some(false) => self.discard_mask_preview(),
            None => {}
        }
        if !open && self.dialogs.mask_preview.is_some() {
            // Window closed via the title bar X: treat as discard.
            self.discard_mask_preview();
        }
    }

    /// Burned-in text suggestions (dashcam date / speed / GPS): the regions
    /// are outlined on the video; Redact applies the ticked ones for the
    /// whole clip as ONE undoable edit, Not now changes nothing.
    pub(super) fn draw_overlay_dialog(&mut self, ctx: &egui::Context) {
        let Some(preview) = self.dialogs.overlay_preview.as_mut() else {
            return;
        };
        let p = Palette::of(ctx);
        let mut action: Option<bool> = None; // Some(true)=redact, Some(false)=dismiss
        let mut open = true;
        let n = preview.regions.len();
        egui::Window::new("Burned-in text")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(tokens::medium_at(
                    if n == 1 {
                        "1 text overlay found".to_owned()
                    } else {
                        format!("{n} text overlays found")
                    },
                    tokens::TEXT_TITLE,
                ));
                ui.add_space(tokens::SPACE_S);
                ui.add(
                    egui::Label::new(tokens::meta(
                        "Text that stays in place for the whole video, usually the camera's \
                         date, time, speed or GPS position. Redacting adds one box per region \
                         over every frame; you can undo it in one step.",
                        &p,
                    ))
                    .wrap(),
                );
                ui.add_space(tokens::SPACE_S);
                for (i, (rect, chosen)) in preview
                    .regions
                    .iter()
                    .zip(preview.chosen.iter_mut())
                    .enumerate()
                {
                    ui.checkbox(
                        chosen,
                        format!(
                            "Region {} · {} · {:.0}% × {:.0}% of the frame",
                            i + 1,
                            describe_position(rect),
                            rect.w * 100.0,
                            rect.h * 100.0
                        ),
                    );
                }
                ui.add_space(tokens::SPACE_S);
                let count = preview.chosen.iter().filter(|c| **c).count();
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                    let label = match count {
                        0 => "Redact".to_owned(),
                        1 => "Redact 1 region".to_owned(),
                        c => format!("Redact {c} regions"),
                    };
                    let redact = kit::button(ui, &label).style(kit::ButtonStyle::Primary);
                    if ui
                        .add_enabled_ui(count > 0, |ui| redact.ui(ui, &p))
                        .inner
                        .clicked()
                    {
                        action = Some(true);
                    }
                    if kit::button(ui, "Not now").ui(ui, &p).clicked() {
                        action = Some(false);
                    }
                });
            });
        match action {
            Some(true) => self.apply_overlay_preview(),
            Some(false) => self.dialogs.overlay_preview = None,
            None => {}
        }
        if !open {
            self.dialogs.overlay_preview = None;
        }
    }

    fn apply_overlay_preview(&mut self) {
        let Some(preview) = self.dialogs.overlay_preview.take() else {
            return;
        };
        if self.doc.document_id() != Some(preview.document_id.as_str()) {
            return;
        }
        let regions: Vec<NormalizedRect> = preview
            .regions
            .iter()
            .zip(&preview.chosen)
            .filter(|(_, c)| **c)
            .map(|(r, _)| *r)
            .collect();
        let base = match self.bridge.head_revision() {
            Ok(r) => r,
            Err(e) => {
                self.toast(format!("Could not redact: {e}"), ToastKind::Error);
                return;
            }
        };
        match self.bridge.redact_overlays(&regions, base) {
            Ok(_) => {
                self.dialogs.mark_saved();
                self.refresh();
                self.toast(
                    if regions.len() == 1 {
                        "Burned-in text redacted for the whole video".to_owned()
                    } else {
                        format!(
                            "{} burned-in text regions redacted for the whole video",
                            regions.len()
                        )
                    },
                    ToastKind::Info,
                );
            }
            Err(e) => self.toast(format!("Could not redact: {e}"), ToastKind::Error),
        }
    }

    /// The ONE Settings page: draft edit with explicit Save (validated,
    /// committed to the bridge mirror) / Cancel / Escape. Opening snapshot
    /// the live mirror; a running job keeps its frozen start-time values.
    pub(super) fn draw_settings_page(&mut self, ctx: &egui::Context) {
        if !self.dialogs.settings_page.open && self.dialogs.batch_probe_rx.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        let caps = self.cached_caps.clone();
        if let Some(rx) = &self.dialogs.batch_probe_rx {
            match rx.try_recv() {
                Ok(Ok(report)) => {
                    if let Some(draft) = self.dialogs.settings_page.draft.as_mut() {
                        draft.engine.detector.max_batch_size = report.recommended.clamp(1, 64);
                    }
                    self.dialogs.settings_page.batch_probe_running = false;
                    self.dialogs.settings_page.batch_probe_note = Some(report.detail);
                    self.dialogs.batch_probe_rx = None;
                }
                Ok(Err(err)) => {
                    self.dialogs.settings_page.batch_probe_running = false;
                    self.dialogs.settings_page.batch_probe_note =
                        Some(format!("Auto-detect failed: {err}"));
                    self.dialogs.batch_probe_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.dialogs.settings_page.batch_probe_running = false;
                    self.dialogs.settings_page.batch_probe_note =
                        Some("Auto-detect probe stopped unexpectedly".into());
                    self.dialogs.batch_probe_rx = None;
                }
            }
        }
        let mut page = std::mem::take(&mut self.dialogs.settings_page);
        let statuses = self.bridge.delivery_statuses();
        // The same job the activity row shows, reflected here while Settings
        // is open (the approved design keeps one job surface).
        let job_note = self
            .jobs
            .active
            .iter()
            .find(|j| j.finished.is_none())
            .map(|j| {
                format!(
                    "{} · {} ({})",
                    j.kind.as_str(),
                    j.label,
                    j.kind.stage_label()
                )
            });
        let action =
            crate::ui::settings::show(ctx, &mut page, &p, &caps, &statuses, job_note.as_deref());
        self.dialogs.settings_page = page;
        match action {
            Some(crate::ui::settings::SettingsAction::Save(settings, appearance)) => {
                match self.bridge.set_settings(settings.clone()) {
                    Ok(()) => {
                        self.model_settings = settings.clone();
                        self.refresh_capabilities();
                        // Editor defaults take effect for THIS session too
                        // (the tool-rail toggles stay live overrides).
                        self.selection.auto_snap = settings.preferences.snap_new_boxes;
                        // The appearance choice was previewing live; the
                        // save makes it durable (Cancel/Escape would have
                        // restored the original instead).
                        if let Some(pref) = appearance {
                            crate::ui::tokens::store_appearance(pref);
                        }
                        self.dialogs.settings_page.open = false;
                        self.dialogs.settings_page.error = None;
                        // Save closes the dialog: restore focus to the
                        // opener exactly like Escape does.
                        self.restore_focus_after_dialog(OwnedDialog::Settings, ctx);
                        self.toast("Settings saved. New jobs use them", ToastKind::Info);
                    }
                    Err(e) => {
                        // The draft stays open with every edit intact; the
                        // previous settings remain authoritative everywhere.
                        self.dialogs.settings_page.open = true;
                        self.toast(
                            format!(
                                "Settings were not saved: {e}. Your changes are still in the dialog"
                            ),
                            ToastKind::Error,
                        );
                    }
                }
            }
            Some(crate::ui::settings::SettingsAction::Discard) => {
                // The appearance draft previewed live: restore what the
                // dialog OPENED with (same rules as every other draft).
                if let Some(ap) = self.dialogs.settings_page.appearance {
                    crate::ui::tokens::set_appearance(ctx, ap.original);
                }
                self.dialogs.settings_page.draft = None;
                self.dialogs.settings_page.open = false;
                self.dialogs.settings_page.error = None;
                // Cancel closes the dialog: restore focus to the opener
                // exactly like Escape does.
                self.restore_focus_after_dialog(OwnedDialog::Settings, ctx);
            }
            Some(crate::ui::settings::SettingsAction::DownloadPack(id)) => {
                if let Err(e) = self.bridge.request_pack_download(&[id.as_str()]) {
                    self.toast(
                        format!("The download could not start: {e}"),
                        ToastKind::Error,
                    );
                }
            }
            Some(crate::ui::settings::SettingsAction::CancelPackDownload(id)) => {
                self.bridge.cancel_pack_download(&id);
            }
            Some(crate::ui::settings::SettingsAction::ImportPackDir(id)) => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title(format!(
                        "Choose the verified {} pack folder",
                        crate::ui::models::pack_title(&id)
                    ))
                    .pick_folder()
                {
                    match self.bridge.import_pack_dir(&dir, &id) {
                        Ok(caps) => {
                            self.cached_caps = caps;
                            self.refresh();
                            self.toast(
                                format!(
                                    "{} verified and installed",
                                    crate::ui::models::pack_title(&id)
                                ),
                                ToastKind::Info,
                            );
                        }
                        Err(e) => self.toast(
                            format!(
                                "{} could not be imported: {e}",
                                crate::ui::models::pack_title(&id)
                            ),
                            ToastKind::Error,
                        ),
                    }
                }
            }
            Some(crate::ui::settings::SettingsAction::Diagnostics) => {
                self.dialogs.show_diagnostics = true;
                self.push_dialog(OwnedDialog::Diagnostics, self.ctx_focus());
            }
            Some(crate::ui::settings::SettingsAction::ProbeBatchSize(variant, device)) => {
                self.dialogs.settings_page.batch_probe_running = true;
                self.dialogs.settings_page.batch_probe_note =
                    Some("Probing safe GPU batch size…".into());
                self.dialogs.batch_probe_rx =
                    Some(self.bridge.start_batch_size_probe(variant, device));
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            None => {}
        }
    }

    pub(super) fn draw_diagnostics(&mut self, ctx: &egui::Context) {
        if !self.dialogs.show_diagnostics {
            return;
        }
        let mut open = self.dialogs.show_diagnostics;
        let p = Palette::of(ctx);
        let label = |text: &str| tokens::meta(text, &p);
        let mono = |text: String| tokens::mono(text);
        egui::Window::new("Diagnostics")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                let caps = self.cached_caps.clone();
                kit::section_label(ui, &p, "Build");
                egui::Grid::new("diag-grid").num_columns(2).show(ui, |ui| {
                    ui.label(label("App version"));
                    ui.label(env!("CARGO_PKG_VERSION"));
                    ui.end_row();
                    ui.label(label("Revision"));
                    ui.label(mono(
                        option_env!("BLURCUE_REVISION")
                            .unwrap_or("Unknown")
                            .to_owned(),
                    ));
                    ui.end_row();
                    ui.label(label("Platform"));
                    ui.label(format!("{} {}", caps.platform_os, caps.platform_arch));
                    ui.end_row();
                    ui.label(label("Provider"));
                    ui.label(mono(crate::ui::models::friendly_provider(
                        &caps.actual_provider,
                    )));
                    ui.end_row();
                    ui.label(label("Accelerated"));
                    ui.label(if caps.accelerated { "Yes" } else { "No" });
                    ui.end_row();
                    ui.label(label("Detector SHA-256"));
                    ui.monospace(&caps.model_sha256);
                    ui.end_row();
                    ui.label(label("Tracking pack"));
                    ui.label(if caps.tracking.available {
                        format!(
                            "{} ({})",
                            caps.tracking.pack_revision.clone().unwrap_or_default(),
                            caps.tracking
                                .pack_sha256
                                .as_deref()
                                .map(short_sha)
                                .unwrap_or_default()
                        )
                    } else {
                        format!(
                            "absent — {}",
                            caps.tracking
                                .unavailable_reason
                                .as_deref()
                                .unwrap_or("unknown")
                        )
                    });
                    ui.end_row();
                    ui.label(label("Mask pack"));
                    ui.label(if caps.segmentation.available {
                        format!(
                            "{} ({})",
                            caps.segmentation.pack_revision.clone().unwrap_or_default(),
                            caps.segmentation
                                .pack_sha256
                                .as_deref()
                                .map(short_sha)
                                .unwrap_or_default()
                        )
                    } else {
                        format!(
                            "absent — {}",
                            caps.segmentation
                                .unavailable_reason
                                .as_deref()
                                .unwrap_or("unknown")
                        )
                    });
                    ui.end_row();
                    if let Some(p) = &self.doc.project {
                        ui.label(label("Document"));
                        ui.label(format!("{} ({})", p.document_id, p.path.display()));
                        ui.end_row();
                        ui.label(label("Source"));
                        ui.label(p.source.path.display().to_string());
                        ui.end_row();
                        ui.label(label("Head revision"));
                        ui.label(format!(
                            "{}",
                            self.bridge.head_revision().map(|r| r.0).unwrap_or(0)
                        ));
                        ui.end_row();
                        ui.label(label("Frames"));
                        ui.label(format!("{}", p.frame_count));
                        ui.end_row();
                        ui.label(label("Objects"));
                        ui.label(format!("{}", self.doc.tracks.len()));
                        ui.end_row();
                    }
                });

                kit::section_label(ui, &p, "Editor latency (this session)");
                egui::Grid::new("latency-grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        let fmt = |v: Option<f64>| match v {
                            Some(x) => format!("{x:.1} ms"),
                            None => "—".into(),
                        };
                        ui.label(label("Drag frame, input to paint (p50 / p95)"));
                        ui.label(format!(
                            "{} / {} ({} samples while dragging)",
                            fmt(LatencyLog::p50(&self.jobs.latency.drag_frame_ms)),
                            fmt(LatencyLog::p95(&self.jobs.latency.drag_frame_ms)),
                            self.jobs.latency.drag_frame_ms.len()
                        ));
                        ui.end_row();
                        ui.label(label("Box snap (inference / total)"));
                        let snap_inf: Vec<f64> =
                            self.jobs.latency.snap.iter().map(|s| s.0 as f64).collect();
                        let snap_tot: Vec<f64> =
                            self.jobs.latency.snap.iter().map(|s| s.1 as f64).collect();
                        ui.label(format!(
                            "{} / {} (cold first, then warm; {} snaps)",
                            fmt(LatencyLog::p95(&snap_inf)),
                            fmt(LatencyLog::p95(&snap_tot)),
                            self.jobs.latency.snap.len()
                        ));
                        ui.end_row();
                        ui.label(label("Track walk (inference / total), p95"));
                        let walk_inf: Vec<f64> =
                            self.jobs.latency.walk.iter().map(|s| s.0 as f64).collect();
                        let walk_tot: Vec<f64> =
                            self.jobs.latency.walk.iter().map(|s| s.1 as f64).collect();
                        ui.label(format!(
                            "{} / {} ({} walks)",
                            fmt(LatencyLog::p95(&walk_inf)),
                            fmt(LatencyLog::p95(&walk_tot)),
                            self.jobs.latency.walk.len()
                        ));
                        ui.end_row();
                        ui.label(label("Edit to updated span (p50 / p95)"));
                        let spans: Vec<f64> = self
                            .jobs
                            .latency
                            .edit_to_span
                            .iter()
                            .map(|s| *s as f64)
                            .collect();
                        ui.label(format!(
                            "{} / {} ({} retracks measured)",
                            fmt(LatencyLog::p50(&spans)),
                            fmt(LatencyLog::p95(&spans)),
                            self.jobs.latency.edit_to_span.len()
                        ));
                        ui.end_row();
                    });

                kit::section_label(ui, &p, "Effective settings");
                let s = self.bridge.settings();
                ui.add(egui::Label::new(tokens::mono_muted(
                    format!(
                        "Effect {} · blur {} px · pixelate {} px · CRF {}",
                        s.engine.render.effect.as_str(),
                        s.engine.render.blur_radius_px,
                        s.engine.render.pixelate_block_px,
                        s.engine.export.video_crf
                    ),
                    &p,
                )));
                ui.add(egui::Label::new(tokens::mono_muted(
                    format!(
                        "Classes {} · high {:.2} · low {:.2} · margin {:.2}",
                        s.engine.detector.selected_classes.join(","),
                        s.engine.detector.high_score_threshold,
                        s.engine.detector.low_score_threshold,
                        s.engine.detector.box_margin
                    ),
                    &p,
                )));

                kit::section_label(ui, &p, "Job history");
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .show(ui, |ui| {
                        egui::Grid::new("job-history")
                            .num_columns(5)
                            .striped(true)
                            .show(ui, |ui| {
                                for job in self
                                    .jobs
                                    .history
                                    .iter()
                                    .rev()
                                    .chain(self.jobs.active.iter().rev())
                                {
                                    ui.label(mono(format!("#{}", job.id)));
                                    ui.label(mono(job.kind.as_str().to_owned()));
                                    ui.label(job.label.clone());
                                    ui.label(mono(format!(
                                        "{} / {}",
                                        job.completed,
                                        job.total
                                            .map(|t| t.to_string())
                                            .unwrap_or_else(|| "?".into())
                                    )));
                                    ui.label(match &job.finished {
                                        Some(JobOutcomeUi::Completed(r)) => {
                                            crate::ui::export::count(
                                                r.frames_written,
                                                "frame written",
                                                "frames written",
                                            )
                                        }
                                        Some(JobOutcomeUi::Cancelled) => "Cancelled".into(),
                                        Some(JobOutcomeUi::Failed(e)) => format!("Failed: {e}"),
                                        None => format!(
                                            "Running {:.0} s",
                                            job.started.elapsed().as_secs_f64()
                                        ),
                                    });
                                    ui.end_row();
                                }
                            });
                    });
            });
        self.dialogs.show_diagnostics = open;
    }

    pub(super) fn draw_export_dialog(&mut self, ctx: &egui::Context) {
        if !self.dialogs.export_dialog.open {
            return;
        }
        let p = Palette::of(ctx);
        let source_video = self
            .doc
            .source_info()
            .map(|s| s.path.clone())
            .unwrap_or_default();
        let geometry_summary = crate::ui::export::geometry_summary(
            self.doc.geometry_obs_count,
            self.doc.geometry_mask_count,
            self.doc.suppressions.len(),
        );
        // Each exclusion names its object (with the class, for the class dot).
        let exclusions: Vec<crate::ui::export::ExclusionLine> = self
            .doc
            .suppressions
            .iter()
            .map(|s| {
                let track = self.doc.tracks.iter().find(|t| t.id == s.track);
                let class_name = track
                    .map(|t| self.doc.class_map.name(t.class).unwrap_or("object"))
                    .unwrap_or("object")
                    .to_owned();
                let label = track
                    .map(|t| format_track_label(&class_name, t.id))
                    .unwrap_or_else(|| format!("Object #{}", s.track.0));
                crate::ui::export::ExclusionLine {
                    class_name,
                    label,
                    from: s.from.0,
                    to: s.to.0,
                }
            })
            .collect();
        let cx = ExportContext {
            project: self.doc.project.as_ref(),
            source_video,
            settings: &self.model_settings.engine,
            stale: &self.doc.stale,
            retrack_in_flight: !self.jobs.updating_spans.is_empty(),
            geometry_summary: &geometry_summary,
            exclusions: &exclusions,
        };
        let mut dialog = std::mem::take(&mut self.dialogs.export_dialog);
        let action = crate::ui::export::show(ctx, &mut dialog, &p, &cx);
        self.dialogs.export_dialog = dialog;
        match action {
            Some(ExportDialogAction::Start(request)) => self.start_export(*request),
            Some(ExportDialogAction::CancelJob(id)) => {
                self.bridge.cancel_job(id);
                self.toast("Cancelling…", ToastKind::Warn);
            }
            Some(ExportDialogAction::RevealFile(path)) => {
                reveal_in_file_manager(&path);
            }
            Some(ExportDialogAction::JumpToFirstStale) => {
                // Select the first stale span's track and jump to its start;
                // the fix itself is the dock's Track action (or undo).
                if let Some(first) = self.doc.stale.iter().min_by_key(|s| s.from) {
                    self.selection.selected = Some(first.track);
                    self.selection.dock.sync_defaults(first.from.0);
                    self.set_playhead(first.from.0);
                    self.reveal_selected_lane();
                }
            }
            None => {}
        }
    }

    /// Keyboard shortcuts cheatsheet modal (`?` or `Edit → Keyboard shortcuts…`).
    pub(super) fn draw_shortcuts_dialog(&mut self, ctx: &egui::Context) {
        if !self.dialogs.show_shortcuts {
            return;
        }
        let p = Palette::of(ctx);
        let mut open = self.dialogs.show_shortcuts;
        let cmd = if cfg!(target_os = "macos") {
            "⌘"
        } else {
            "Ctrl+"
        };
        egui::Window::new("Keyboard shortcuts")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .default_width(500.0)
            .show(ctx, |ui| {
                let section = |ui: &mut egui::Ui, title: &str, rows: &[(&str, String)]| {
                    kit::section_label(ui, &p, title);
                    egui::Grid::new(format!("shortcuts-{title}"))
                        .num_columns(2)
                        .spacing([tokens::SPACE_L, tokens::SPACE_XS])
                        .show(ui, |ui| {
                            for (desc, keys) in rows {
                                ui.label(tokens::meta(*desc, &p));
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(tokens::mono(keys.clone()));
                                    },
                                );
                                ui.end_row();
                            }
                        });
                    ui.add_space(tokens::SPACE_S);
                };

                section(
                    ui,
                    "Playback & navigation",
                    &[
                        ("Play / Pause", "Space".into()),
                        ("Step 1 frame / 10 frames", "← / →  (⇧ + ← / →)".into()),
                        ("Jump to start / end", "Home / End".into()),
                        ("Previous / next keyframe", "[ / ]".into()),
                        ("Next / previous issue or object", "N / ⇧N".into()),
                        ("Cycle objects", "Tab / ⇧Tab".into()),
                    ],
                );
                section(
                    ui,
                    "Selection & editing",
                    &[
                        ("Select / Draw box tool", "V / B".into()),
                        ("Switch class (Face / Plate)", "1 / 2".into()),
                        (
                            "Nudge selected box 1 px / 5 px",
                            "Alt+Arrows / ⇧Alt+Arrows".into(),
                        ),
                        ("Exclude object on current frame", "O".into()),
                        ("Delete box on frame / whole object", "Del / ⇧Del".into()),
                        ("Undo / Redo", format!("{cmd}Z / {cmd}⇧Z")),
                    ],
                );
                section(
                    ui,
                    "Tracking, masks & view",
                    &[
                        (
                            "Track forward / backward / both",
                            format!("T / ⇧T / {cmd}T"),
                        ),
                        ("Refine selected box to mask", "M".into()),
                        ("Toggle redaction preview", "R".into()),
                        ("Hold to peek raw/redacted", "\\ (hold)".into()),
                        ("Toggle box overlays", "H".into()),
                        ("Reset canvas zoom", "0".into()),
                        (
                            "Export / Settings / Shortcuts",
                            format!("{cmd}E / {cmd}, / ?"),
                        ),
                    ],
                );
            });
        self.dialogs.show_shortcuts = open;
    }

    /// Quitting while jobs run: ask first, then cancel the jobs and wait for
    /// them to clean up their staged files before the window closes.
    pub(super) fn handle_close_request(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.viewport().close_requested()) {
            return;
        }
        if self.dialogs.quit_confirmed {
            self.bridge.shutdown(std::time::Duration::from_secs(10));
            return;
        }
        let running = self.bridge.running_user_jobs();
        if running == 0 {
            self.bridge.shutdown(std::time::Duration::from_secs(10));
            return;
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        self.dialogs.quit_confirm = Some(running);
    }

    pub(super) fn draw_quit_confirm(&mut self, ctx: &egui::Context) {
        let Some(running) = self.dialogs.quit_confirm else {
            return;
        };
        let p = Palette::of(ctx);
        let mut decision: Option<bool> = None;
        egui::Window::new("Quit BlurCue?")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .default_width(380.0)
            .show(ctx, |ui| {
                let jobs = if running == 1 {
                    "A job is still running".to_owned()
                } else {
                    format!("{running} jobs are still running")
                };
                ui.label(tokens::medium(jobs));
                ui.label(tokens::meta(
                    "Quitting cancels them. Unfinished exports are not written and \
                     the project keeps its last saved state.",
                    &p,
                ));
                ui.add_space(tokens::SPACE_S);
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new(
                            egui::RichText::new("Cancel jobs and quit").color(p.error),
                        ))
                        .clicked()
                    {
                        decision = Some(true);
                    }
                    if ui.button("Keep working").clicked() {
                        decision = Some(false);
                    }
                });
            });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            decision = Some(false);
        }
        match decision {
            Some(true) => {
                self.dialogs.quit_confirm = None;
                self.dialogs.quit_confirmed = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Some(false) => self.dialogs.quit_confirm = None,
            None => {}
        }
    }
}

/// "top left", "bottom right", ... for a normalized region.
fn describe_position(r: &NormalizedRect) -> &'static str {
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    match (cy < 0.5, cx < 1.0 / 3.0, cx > 2.0 / 3.0) {
        (true, true, _) => "top left",
        (true, _, true) => "top right",
        (true, _, _) => "top",
        (false, true, _) => "bottom left",
        (false, _, true) => "bottom right",
        (false, _, _) => "bottom",
    }
}
