use super::*;

impl BlurCueApp {
    /// The top bar: project name + real save state at left; Open,
    /// Auto-annotate, Export at right. It shares the menu bar's surface; the
    /// hairline under the tool rail closes the header block.
    pub(super) fn draw_topbar(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let project_name = self.doc.project.as_ref().map(|proj| {
            proj.path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| proj.path.display().to_string())
        });
        // The save line reads the OPEN document: revision from its saved
        // head (refresh() keeps it current), recency from this session's
        // autosave mark — cleared on every project switch, so B can never
        // display A's revision.
        let save = match (&self.doc.project, &self.dialogs.autosave) {
            (None, _) => SaveState::None,
            (Some(p), None) => SaveState::Saved {
                revision: p.head_revision.0,
                secs_ago: None,
            },
            (Some(p), Some(mark)) => SaveState::Saved {
                revision: p.head_revision.0,
                secs_ago: Some(mark.at.elapsed().as_secs_f32()),
            },
        };
        let spotlight_annotate = self.doc.project.is_some() && self.doc.tracks.is_empty();
        let spotlight_export = self.doc.project.is_some() && !self.doc.tracks.is_empty();
        let reviewed_available = self.doc.project.is_some() && self.doc.analysis_generation > 0;
        let data = TopBarData {
            project_name: project_name.as_deref(),
            save,
            spotlight_annotate,
            spotlight_export,
            reviewed_available,
        };
        let action = egui::TopBottomPanel::top("topbar")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(0, tokens::SPACE_S as i8)),
            )
            .show(ctx, |ui| topbar::show(ui, &p, &data))
            .inner;
        match action {
            Some(TopBarAction::Open) => self.open_video_dialog(),
            Some(TopBarAction::AutoAnnotate) => self.start_analysis(),
            Some(TopBarAction::Export) => self.open_export_dialog(None),
            Some(TopBarAction::Settings) => self.open_settings_dialog(ctx),
            None => {}
        }
    }

    /// The Activity strip: shown only when a job is active, recently finished,
    /// or a model download is running (recovers 36px of canvas height when idle).
    pub(super) fn draw_activity(&mut self, ctx: &egui::Context) {
        // The pending "Track both directions" run (held by the engine).
        let pending_both = self.bridge.pending_both_directions();
        let has_activity = !self.jobs.active.is_empty() || pending_both.is_some();
        if !has_activity {
            return;
        }
        let p = Palette::of(ctx);
        let panel = egui::TopBottomPanel::top("activity")
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(egui::Margin::symmetric(0, 0)),
            )
            .exact_height(crate::ui::jobs::ACTIVITY_H);
        panel.show(ctx, |ui| {
            // Active rows + at most ONE kept finished row (the pinned
            // surface owns completion: outcome, Reveal file, Retry).
            // "Track both directions" is ONE activity entry: its two leg
            // jobs are hidden and an aggregate row (combined units, the
            // legs still running as the stage) stands in for them.
            let both_legs: [u64; 2] = pending_both
                .map(|p| [p.forward, p.backward])
                .unwrap_or([0, 0]);
            let both_active = pending_both.is_some();
            // The aggregate stage string ("forward · backward" — the legs
            // still running) lives long enough for the row's borrow.
            let both_stage_string: Option<String> = pending_both.map(|pending| {
                let legs: Vec<&JobRecord> = self
                    .jobs
                    .active
                    .iter()
                    .filter(|j| both_legs.contains(&j.id))
                    .collect();
                let remaining = [
                    (
                        pending.backward,
                        legs.iter()
                            .find(|j| j.id == pending.backward)
                            .map(|j| j.finished.is_some())
                            .unwrap_or(false),
                        "backward",
                    ),
                    (
                        pending.forward,
                        legs.iter()
                            .find(|j| j.id == pending.forward)
                            .map(|j| j.finished.is_some())
                            .unwrap_or(false),
                        "forward",
                    ),
                ];
                remaining
                    .iter()
                    .filter(|(_, done, _)| !done)
                    .map(|(_, _, name)| *name)
                    .collect::<Vec<_>>()
                    .join(" · ")
            });
            let both_stage: Option<&str> = both_stage_string.as_deref();
            let labeled: Vec<(String, &JobRecord)> = self
                .jobs
                .active
                .iter()
                .filter(|j| j.finished.is_none())
                .filter(|j| !(both_active && both_legs.contains(&j.id)))
                .map(|j| (self.job_display_label(j), j))
                .collect::<Vec<_>>();
            let mut rows: Vec<JobRow> = labeled
                .iter()
                .map(|(display, j)| JobRow {
                    id: j.id,
                    kind: j.kind,
                    label: display.as_str(),
                    completed: j.completed,
                    total: j.total,
                    stage: j.stage.as_deref(),
                    elapsed_secs: j.started.elapsed().as_secs_f64(),
                    finished: false,
                    outcome: None,
                    output: None,
                })
                .collect();
            if let Some(pending) = pending_both {
                let legs: Vec<&JobRecord> = self
                    .jobs
                    .active
                    .iter()
                    .filter(|j| both_legs.contains(&j.id))
                    .collect();
                let completed: u64 = legs.iter().map(|j| j.completed).sum();
                let total = match (
                    legs.first().and_then(|j| j.total),
                    legs.get(1).and_then(|j| j.total),
                ) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
                rows.insert(
                    0,
                    JobRow {
                        id: pending.forward,
                        kind: JobKindUi::Propagation,
                        label: "Track both directions",
                        completed,
                        total,
                        stage: both_stage,
                        elapsed_secs: legs
                            .first()
                            .map(|j| j.started.elapsed().as_secs_f64())
                            .unwrap_or(0.0),
                        finished: false,
                        outcome: None,
                        output: None,
                    },
                );
            }
            let finished_label: Option<String> = self
                .jobs
                .active
                .iter()
                .find(|j| j.finished.is_some())
                .map(|j| self.job_display_label(j));
            if let Some(j) = self.jobs.active.iter().find(|j| j.finished.is_some()) {
                let outcome = match j.finished {
                    Some(JobOutcomeUi::Failed(_)) => crate::ui::jobs::RowOutcome::Failed,
                    Some(JobOutcomeUi::Cancelled) => crate::ui::jobs::RowOutcome::Cancelled,
                    _ => crate::ui::jobs::RowOutcome::Complete,
                };
                rows.push(JobRow {
                    id: j.id,
                    kind: j.kind,
                    label: finished_label.as_deref().unwrap_or(&j.label),
                    completed: j.completed,
                    total: j.total,
                    stage: None,
                    elapsed_secs: j.started.elapsed().as_secs_f64(),
                    finished: true,
                    outcome: Some(outcome),
                    output: j.output.as_deref(),
                });
            }
            let data = JobsStripData {
                rows: &rows,
                expanded: self.jobs.activity_expanded,
            };
            match jobs::show(ui, &p, &data) {
                Some(JobStripAction::Cancel(id)) => {
                    // Cancelling either leg of "Track both directions"
                    // cancels both and discards the WHOLE operation in the
                    // engine (nothing lands alone).
                    self.bridge.cancel_job(id);
                    self.toast("Cancelling…", ToastKind::Warn);
                }
                Some(JobStripAction::ToggleExpand) => {
                    self.jobs.activity_expanded = !self.jobs.activity_expanded;
                }
                Some(JobStripAction::Reveal(path)) => {
                    reveal_in_file_manager(&path);
                }
                Some(JobStripAction::RetryAnalysis) => {
                    self.jobs.active.retain(|j| j.finished.is_none());
                    self.start_analysis();
                }
                Some(JobStripAction::DismissFinished) => {
                    self.jobs.active.retain(|j| j.finished.is_none());
                }
                None => {}
            }
        });
    }

    /// The tool rail (the row above the canvas): the Select and Draw tools
    /// with a visible on state, the Snap toggle, and — separated at the right
    /// edge — the overlay (boxes) and Redaction preview switches so "hide
    /// boxes" can never be confused with "disable redaction". The rail also
    /// states what is drawn on the video (overlays off, or masks on this
    /// frame), so nothing needs to sit over the footage itself.
    pub(super) fn draw_tool_rail(&mut self, ctx: &egui::Context) {
        if self.doc.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        let masks_here = self
            .observations_here()
            .iter()
            .filter(|o| o.mask.is_some())
            .count();
        let key = |modifiers, key| kit::shortcut(ctx, modifiers, key);
        let select_tip = format!(
            "Click a box to select it; drag to move, use the handles to resize ({})",
            key(egui::Modifiers::NONE, egui::Key::V)
        );
        let draw_tip = format!(
            "Draw a new box on the video; it snaps to the object ({})",
            key(egui::Modifiers::NONE, egui::Key::B)
        );
        let preview_tip = format!(
            "Show the redacted picture, as the exported video will look ({})",
            key(egui::Modifiers::NONE, egui::Key::R)
        );
        egui::TopBottomPanel::top("tool-rail")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(0, tokens::SPACE_S as i8)),
            )
            .show(ctx, |ui| {
                kit::top_hairline(ui, &p);
                if self.selection.result_mode {
                    self.result_rail_row(ui, &p);
                    return;
                }
                ui.horizontal(|ui| {
                    ui.add_space(tokens::SPACE_M);
                    if kit::button(ui, "Select")
                        .icon(kit::Icon::Select)
                        .toggle(self.selection.canvas.tool == Tool::Select)
                        .tooltip(&select_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        self.selection.canvas.tool = Tool::Select;
                    }
                    // Active tool: the class and the snap toggle sit right next
                    // to it while drawing.
                    let draw_active = self.selection.canvas.tool == Tool::DrawBox;
                    if kit::button(ui, "Draw box")
                        .icon(kit::Icon::DrawBox)
                        .toggle(draw_active)
                        .tooltip(&draw_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        self.selection.canvas.tool = Tool::DrawBox;
                    }
                    if draw_active {
                        egui::ComboBox::from_id_salt("draw-class")
                            .selected_text(
                                self.doc
                                    .class_map
                                    .name(self.selection.draw_class)
                                    .unwrap_or("?"),
                            )
                            .width(96.0)
                            .show_ui(ui, |ui| {
                                for (i, name) in self.doc.class_map.names().iter().enumerate() {
                                    if ui
                                        .selectable_label(
                                            self.selection.draw_class.0 == i as u8,
                                            name,
                                        )
                                        .clicked()
                                    {
                                        self.selection.draw_class = ClassId(i as u8);
                                    }
                                }
                            });
                        // Automatic box snapping is an opt-out product default.
                        if ui.checkbox(&mut self.selection.auto_snap, "Snap").changed() {
                            log::info!(
                                "auto-snap {}",
                                if self.selection.auto_snap {
                                    "on"
                                } else {
                                    "off"
                                }
                            );
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(tokens::SPACE_M);
                        // The REDACTION PREVIEW switch: renders the actual
                        // composited output instead of the raw frame.
                        let preview_on = self.playback.preview_redaction;
                        if kit::button(ui, "Redaction preview")
                            .icon(kit::Icon::Mosaic)
                            .toggle(preview_on)
                            .tooltip(&preview_tip)
                            .ui(ui, &p)
                            .clicked()
                        {
                            self.playback.preview_redaction = !preview_on;
                            self.playback.requested_image = None;
                        }
                        // Dense footage first: box identity labels follow the
                        // selection and the pointer; every label is opt-in.
                        ui.checkbox(&mut self.selection.show_all_labels, "All labels")
                            .on_hover_text(
                                "Name every box (off: only the selected and hovered boxes)",
                            );
                        // The eye controls ONLY annotation visibility — it
                        // never changes what gets redacted or exported.
                        ui.checkbox(&mut self.selection.show_overlays, "Boxes")
                            .on_hover_text("Show or hide the boxes (never affects the export)");
                        // What is drawn on the video, stated here instead of
                        // over the picture.
                        if !self.selection.show_overlays {
                            ui.label(tokens::faint("Overlays off", &p));
                        } else if masks_here > 0 {
                            ui.label(tokens::faint(
                                match masks_here {
                                    1 => "1 mask on this frame".to_owned(),
                                    n => format!("{n} masks on this frame"),
                                },
                                &p,
                            ));
                        }
                    });
                });
            });
    }

    /// The result first screen's rail row: the job outcome status at left,
    /// Edit annotations and the Redacted switch at right.
    pub(super) fn result_rail_row(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let preview_tip = format!(
            "Show the redacted picture ({})",
            kit::shortcut(ui.ctx(), egui::Modifiers::NONE, egui::Key::R)
        );
        ui.horizontal(|ui| {
            ui.add_space(tokens::SPACE_M);
            // Status line from the REAL outcome + enabled classes.
            let status = match self.jobs.analysis_result.as_ref() {
                Some(crate::ui::dock::ResultOutcome::Succeeded) => {
                    if self.doc.tracks.is_empty() {
                        crate::ui::dock::zero_detection_message(
                            &self.model_settings.engine.detector.selected_classes,
                        )
                    } else {
                        "Auto-annotate complete".to_string()
                    }
                }
                Some(crate::ui::dock::ResultOutcome::Failed(_)) => "Auto-annotate failed".into(),
                Some(crate::ui::dock::ResultOutcome::Cancelled) => "Auto-annotate cancelled".into(),
                None => "Auto-annotate complete".to_string(),
            };
            let failed = matches!(
                self.jobs.analysis_result,
                Some(crate::ui::dock::ResultOutcome::Failed(_))
            );
            kit::status(ui, status, if failed { p.error } else { p.ok });

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(tokens::SPACE_M);
                // The way into editing.
                if kit::button(ui, "Edit annotations")
                    .tooltip("Leave the result view and adjust the boxes")
                    .ui(ui, p)
                    .clicked()
                {
                    self.selection.result_mode = false;
                    self.selection.dock.details_focus = false;
                }
                // The Redacted toggle: the result/preview switch.
                let preview_on = self.playback.preview_redaction;
                if kit::button(ui, if preview_on { "Redacted" } else { "Original" })
                    .icon(kit::Icon::Mosaic)
                    .toggle(preview_on)
                    .tooltip(&preview_tip)
                    .ui(ui, p)
                    .clicked()
                {
                    self.playback.preview_redaction = !preview_on;
                    self.playback.requested_image = None;
                }
            });
        });
    }

    /// Transport row drawn INSIDE the central panel, directly under the
    /// canvas (the mock's `.transport`): step + play, real-PTS time, seek
    /// slider, distinctly named keyframe/issue jump groups.
    /// The transport: its OWN bottom panel, registered before the timeline
    /// panel so it claims the window's bottom edge first. egui measures the
    /// panel's content, so the reserved height is the REAL measured height
    /// of the whole row (buttons + labels + padding + separator) — the
    /// timeline can never paint into it and no transport target is
    /// partially hidden (painting, focus and hit-testing share one rect).
    pub(super) fn draw_transport_panel(&mut self, ctx: &egui::Context) {
        if self.doc.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        egui::TopBottomPanel::bottom("transport")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(0, tokens::SPACE_S as i8)),
            )
            .show(ctx, |ui| {
                kit::top_hairline(ui, &p);
                // One row, exactly one target each: the panel clips at its
                // own edge, so a control's visible bounds are its live
                // bounds.
                self.transport_row(ui, &p);
            });
    }

    pub(super) fn transport_row(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let duration = self.doc.source_info().map(|s| s.duration_seconds);
        let data = TransportData {
            playhead: self.playback.playhead,
            frame_count: self.frame_count(),
            media_time: self.doc.media_time_at(self.playback.playhead),
            duration_seconds: duration,
            playing: self.playback.playing,
            speed: self.playback.speed,
            decoding: self.playback.decoding,
            canvas_zoom: (self.selection.canvas.zoom * 100.0).round() as u32,
        };
        let action = show_transport(ui, p, &data);
        if let Some(action) = action {
            self.handle_transport_action(action);
        }
    }

    pub(super) fn handle_transport_action(&mut self, action: TransportAction) {
        match action {
            TransportAction::PlayPause => self.toggle_play(),
            TransportAction::StepBack => self.step(-1),
            TransportAction::StepForward => self.step(1),
            TransportAction::SetSpeed(s) => self.playback.set_speed(s),
            TransportAction::JumpPrevKeyframe => self.jump_keyframe(false),
            TransportAction::JumpNextKeyframe => self.jump_keyframe(true),
        }
    }

    /// The right dock: Tracks / Review tabs above the selected-track details
    /// (the single side panel of the redesign; replaces the old left track
    /// list + right inspector pair).
    pub(super) fn draw_dock(&mut self, ctx: &egui::Context) {
        if self.doc.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        egui::SidePanel::right("dock")
            .resizable(true)
            .default_width(300.0)
            // At the width limit the canvas stays the primary surface
            // (1024-wide windows keep ≥ 60% of the frame visible).
            .width_range(240.0..=(ctx.content_rect().width() * 0.4).clamp(280.0, 420.0))
            .min_width(240.0)
            .frame(
                egui::Frame::new()
                    .fill(p.panel)
                    .inner_margin(egui::Margin::symmetric(
                        tokens::SPACE_M as i8,
                        tokens::SPACE_S as i8,
                    )),
            )
            .show(ctx, |ui| {
                let selected_id = self.selection.selected;
                let track = selected_id.and_then(|id| self.doc.tracks.iter().find(|t| t.id == id));
                let is_manual = track.map(|t| t.is_manual()).unwrap_or(false);
                let obs_here = selected_id.and_then(|id| {
                    self.observations_here()
                        .iter()
                        .find(|o| o.track == id)
                        .cloned()
                });
                let caps = self.cached_caps.clone();
                let effect = self.model_settings.engine.render.effect;
                let redaction_label = effect.as_str();
                // The post-analysis FIRST SCREEN: the dock shows the result
                // panel (cloned outcome — the panel borrows only classes).
                let outcome = self.jobs.analysis_result.clone();
                let result = if self.selection.result_mode {
                    outcome.map(|outcome| {
                        let duration_seconds = self.doc.source_info().map(|s| s.duration_seconds);
                        crate::ui::dock::ResultPanel {
                            outcome,
                            classes: self.model_settings.engine.detector.selected_classes.clone(),
                            tracks: self.doc.tracks.len(),
                            revision: self
                                .doc
                                .project
                                .as_ref()
                                .map(|p| p.head_revision.0)
                                .unwrap_or(0),
                            duration_seconds,
                        }
                    })
                } else {
                    None
                };
                // Compact WINDOW (≈1024 wide): the inspector may fill the
                // dock; 1440×900 and wider keep the list+details layout.
                let compact = ctx.content_rect().width() < 1200.0;
                let data = DockData {
                    tracks: &self.doc.tracks,
                    spans: &self.doc.spans,
                    class_map: &self.doc.class_map,
                    selected: self.selection.selected,
                    hidden: &self.selection.hidden,
                    playhead: self.playback.playhead,
                    observation_here: obs_here.as_ref(),
                    suppressions: &self.doc.suppressions,
                    stale: &self.doc.stale,
                    times: &self.doc.times,
                    caps: &caps,
                    masks_enabled: self.model_settings.engine.masks.enabled,
                    redaction_label,
                    manual_track: is_manual,
                    compact,
                    result,
                };
                let mut dock = std::mem::take(&mut self.selection.dock);
                let action = crate::ui::dock::show(ui, &mut dock, &p, &data);
                self.selection.dock = dock;
                if let Some(a) = action {
                    self.apply_dock_action(a);
                }
            });
    }

    pub(super) fn draw_central(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        // File drops land on the whole window; classify by extension.
        let dropped = dropped_file_path(ctx);
        let dropped_is_project = dropped.as_ref().is_some_and(|path| {
            path.extension()
                .map(|e| e.to_string_lossy().eq_ignore_ascii_case("blurcue"))
                .unwrap_or(false)
        });
        // No project: the centered Open target owns the window.
        if self.doc.project.is_none() {
            let caps = self.cached_caps.clone();
            let det_variant = self.model_settings.engine.detector.variant;
            let statuses = self.bridge.delivery_statuses();
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(p.surface))
                .show(ctx, |ui| {
                    // A drop acts immediately; the buttons open the dialogs.
                    let dropped_action = if dropped.is_some() {
                        Some(if dropped_is_project {
                            EmptyAction::DroppedProject
                        } else {
                            EmptyAction::DroppedVideo
                        })
                    } else {
                        None
                    };
                    match empty::show(
                        ui,
                        &p,
                        dropped_action,
                        &caps,
                        det_variant,
                        &statuses,
                        &self.recent_projects,
                    ) {
                        Some(EmptyAction::OpenVideo) => self.open_video_dialog(),
                        Some(EmptyAction::DroppedVideo) => {
                            if let Some(path) = dropped {
                                self.open_video_at(&path);
                            }
                        }
                        Some(EmptyAction::OpenProject) => self.open_project_dialog(),
                        Some(EmptyAction::DroppedProject) => {
                            if let Some(path) = dropped {
                                self.open_project_at(&path);
                            }
                        }
                        Some(EmptyAction::OpenRecent(path)) => {
                            self.open_project_at(&path);
                        }
                        Some(EmptyAction::SelectDetectorVariant(v)) => {
                            let mut next = self.bridge.settings();
                            next.engine.detector.variant = v;
                            if let Err(e) = self.bridge.set_settings(next.clone()) {
                                self.toast(
                                    format!("Settings could not be saved: {e}"),
                                    ToastKind::Error,
                                );
                            } else {
                                self.model_settings = next;
                                self.refresh();
                            }
                        }
                        Some(EmptyAction::DownloadCoreModels(ids)) => {
                            let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
                            match self.bridge.request_pack_download(&refs) {
                                Ok(()) => self.toast(
                                    format!(
                                        "Downloading {}…",
                                        crate::ui::export::count(
                                            ids.len(),
                                            "model pack",
                                            "model packs"
                                        )
                                    ),
                                    ToastKind::Info,
                                ),
                                Err(e) => self.toast(
                                    format!("The download could not start: {e}"),
                                    ToastKind::Error,
                                ),
                            }
                        }
                        Some(EmptyAction::OpenModelSettings) => {
                            self.dialogs.settings_page.last_category = Some(3);
                            self.open_settings_dialog(ctx);
                        }
                        None => {}
                    }
                });
            return;
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.canvas_surround))
            .show(ctx, |ui| {
                // The canvas fills the central panel: the transport and the
                // timeline own measured panels below it (never a hardcoded
                // reservation the row can overflow).
                let obs = self.canvas_observations();
                let mask_inspector = self.mask_inspector_payload();
                let images_ok = self.bridge.images_available();
                let preview_unavailable = !images_ok && !self.playback.decoding;
                let texture = self.playback.texture.as_ref();
                let frame_size = self
                    .doc
                    .source_info()
                    .map(|s| (s.display_width, s.display_height))
                    .unwrap_or((16, 9));
                // The refine-to-mask candidate overlays the video while the user
                // decides — only when the previewed frame is the displayed one
                // (the bitmap lives in that frame's pixel coordinates). The
                // silhouette texture is built lazily on first paint.
                if let Some(preview) = self.dialogs.mask_preview.as_mut() {
                    if preview.overlay_texture.is_none() {
                        preview.overlay_texture =
                            Self::candidate_texture(ui.ctx(), &preview.candidate);
                    }
                }
                let mask_overlay = self.dialogs.mask_preview.as_ref().and_then(|preview| {
                    let displayed = self
                        .playback
                        .displayed_frame
                        .unwrap_or(frame_key_at(self.playback.playhead));
                    if displayed != preview.frame {
                        return None;
                    }
                    let c = &preview.candidate;
                    Some(MaskSilhouette {
                        texture: preview.overlay_texture.as_ref()?,
                        roi: NormalizedRect::new(
                            c.roi_x as f32 / c.frame_width.max(1) as f32,
                            c.roi_y as f32 / c.frame_height.max(1) as f32,
                            c.width as f32 / c.frame_width.max(1) as f32,
                            c.height as f32 / c.frame_height.max(1) as f32,
                        )
                        .expect("candidate roi rect"),
                    })
                });
                let overlay_suggestions: Vec<NormalizedRect> = self
                    .dialogs
                    .overlay_preview
                    .as_ref()
                    .map(|p| {
                        p.regions
                            .iter()
                            .zip(&p.chosen)
                            .filter(|(_, c)| **c)
                            .map(|(r, _)| *r)
                            .collect()
                    })
                    .unwrap_or_default();
                let data = CanvasData {
                    observations: &obs,
                    class_map: &self.doc.class_map,
                    selected: self.selection.selected,
                    show_overlays: self.selection.show_overlays,
                    // Hover labels use the previous frame's pointer (one
                    // frame behind at worst; labels are advisory).
                    pointer_norm: self.selection.canvas.last_pointer_norm,
                    show_all_labels: self.selection.show_all_labels,
                    frame_size,
                    texture,
                    preview_unavailable,
                    // Snapping is automatic now: no pending-preview overlay.
                    snap_preview: None,
                    overlay_suggestions: &overlay_suggestions,
                    mask_overlay,
                };
                let mut canvas_state = std::mem::take(&mut self.selection.canvas);
                canvas_state.mask_inspector = mask_inspector;
                let action = canvas::show(ui, &mut canvas_state, &p, &data);
                self.selection.canvas = canvas_state;
                match action {
                    Some(CanvasAction::SelectTrack(id)) => {
                        // Clicking a box is an editing act: leave the result
                        // first screen, keep the frame, show the tracking
                        // controls (compact: inspector forward).
                        self.selection.result_mode = false;
                        self.selection.selected = Some(id);
                        self.selection.dock.sync_defaults(self.playback.playhead);
                        self.selection.canvas.tool = Tool::Select;
                        self.selection.dock.details_focus = true;
                        self.reveal_selected_lane();
                    }
                    Some(CanvasAction::Deselect) => self.selection.selected = None,
                    Some(CanvasAction::CommitNewBox(rect)) => {
                        let frame = self.edit_frame();
                        let cmd = EditCommand::CreateManualTrack {
                            frame,
                            class: self.selection.draw_class,
                            rect,
                        };
                        // Keep DrawBox mode sticky (CVAT/Label Studio parity:
                        // Esc or V returns to Select).
                        self.commit_canvas_edit(cmd, "Box drawn");
                    }
                    Some(CanvasAction::CommitMove(track, rect)) => {
                        self.commit_canvas_edit(
                            EditCommand::SetObservationRect {
                                track,
                                frame: self.edit_frame(),
                                rect,
                            },
                            "Box moved",
                        );
                    }
                    Some(CanvasAction::CommitResize(track, rect)) => {
                        self.commit_canvas_edit(
                            EditCommand::SetObservationRect {
                                track,
                                frame: self.edit_frame(),
                                rect,
                            },
                            "Box resized",
                        );
                    }
                    Some(CanvasAction::ContextAction(track, cmd)) => {
                        use crate::ui::canvas::CanvasContextCmd;
                        self.selection.result_mode = false;
                        self.selection.selected = Some(track);
                        let frame = self.edit_frame();
                        match cmd {
                            CanvasContextCmd::ExcludeFrame => {
                                let span = FrameSpan::new(frame.index, frame.index);
                                self.commit_edit(
                                    EditCommand::SuppressSpan { track, span },
                                    "Frame excluded",
                                );
                            }
                            CanvasContextCmd::KeepUnblurred => {
                                self.apply_dock_action(DockAction::ExcludeWholeTrack(track));
                            }
                            CanvasContextCmd::RefineMask => self.start_mask_refine(track),
                            CanvasContextCmd::TrackForward => self.start_track_action(
                                true,
                                self.selection.dock.until_loss,
                                self.selection.dock.propagate_span.max(1),
                            ),
                            CanvasContextCmd::TrackBackward => self.start_track_action(
                                false,
                                self.selection.dock.until_loss,
                                self.selection.dock.propagate_span.max(1),
                            ),
                            CanvasContextCmd::SplitHere => {
                                self.apply_dock_action(DockAction::SplitAt(frame.index.0));
                            }
                            CanvasContextCmd::EndHere => {
                                self.apply_dock_action(DockAction::EndHere(frame.index.0));
                            }
                            CanvasContextCmd::DeleteFrameBox => {
                                self.commit_edit(
                                    EditCommand::DeleteObservation { track, frame },
                                    "Box removed",
                                );
                            }
                            CanvasContextCmd::DeleteTrack => {
                                self.commit_edit(
                                    EditCommand::DeleteTrack { track },
                                    "Object deleted",
                                );
                                self.selection.selected = None;
                            }
                        }
                    }
                    None => {}
                }
            });
    }

    /// The timeline: its own panel spanning the FULL window width (the dock
    /// stops above it), with vertically scrollable, click-selectable lanes.
    pub(super) fn draw_timeline_panel(&mut self, ctx: &egui::Context) {
        if self.doc.project.is_none() {
            return;
        }
        let p = Palette::of(ctx);
        // Splitter travel is CONSTRAINED against the window: the ruler and
        // the lane band must survive at their limits while the canvas keeps
        // enough room to stay the review surface (1024×700: max ≈ 45% of
        // the height, never under the 120 px minimum).
        let timeline_max = (ctx.content_rect().height() * 0.45).clamp(160.0, 420.0);
        // Default height scales with the window; the timeline spans the
        // FOOTAGE column only (the dock is full height), so it no longer
        // competes with the inspector for vertical space.
        let timeline_default = (ctx.content_rect().height() * 0.30).clamp(120.0, 210.0);
        egui::TopBottomPanel::bottom("timeline")
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::same(0)),
            )
            .resizable(true)
            .default_height(timeline_default)
            .min_height(120.0)
            .max_height(timeline_max)
            .show(ctx, |ui| {
                // Lazy thumbnail requests for the visible window (bounded
                // batch per frame; replies matched by slot in the drain).
                if self.selection.timeline.thumbs.enabled && self.frame_count() > 0 {
                    let view = self
                        .selection
                        .timeline
                        .view
                        .unwrap_or(crate::ui::models::TimelineView::new(0, 16));
                    let visible = (
                        view.first_index,
                        view.first_index
                            .saturating_add(view.frames_visible.saturating_sub(1)),
                    );
                    for slot in self.selection.timeline.thumbs.drain_requests(
                        visible,
                        self.playback.playhead,
                        self.frame_count(),
                    ) {
                        self.playback.thumb_tag += 1;
                        self.bridge.request_image(
                            frame_key_at(slot),
                            ImageKind::Thumbnail { slot },
                            self.playback.thumb_tag,
                        );
                    }
                }
                let timeline_data = TimelineData {
                    frame_count: self.frame_count(),
                    playhead: self.playback.playhead,
                    lanes: &self.doc.lanes,
                    suppressions: &self.doc.suppressions,
                    selected: self.selection.selected,
                    keyframes: &self.doc.keyframes,
                    updating_spans: &self.jobs.updating_spans,
                    stale_spans: &self.doc.stale,
                    times: &self.doc.times,
                    playing: self.playback.playing,
                };
                let mut timeline_state = std::mem::take(&mut self.selection.timeline);
                let action = timeline::show(ui, &mut timeline_state, &p, &timeline_data);
                self.selection.timeline = timeline_state;
                match action {
                    Some(TimelineAction::Seek(idx)) => self.set_playhead(idx),
                    Some(TimelineAction::SelectTrack(id)) => {
                        // Clicking a lane selects the same track everywhere
                        // (canvas, dock, timeline share one selection) and
                        // leaves the result first screen.
                        self.selection.result_mode = false;
                        self.selection.selected = Some(id);
                        self.selection.dock.sync_defaults(self.playback.playhead);
                        self.selection.dock.details_focus = true;
                        self.reveal_selected_lane();
                    }
                    Some(TimelineAction::KeyframeJump(frame, id)) => {
                        // Clicking a keyframe glyph jumps to its TRUE frame
                        // and selects its track (glyph clicks take precedence
                        // over the lane's plain select).
                        self.selection.result_mode = false;
                        if self.selection.selected != Some(id) {
                            self.selection.selected = Some(id);
                            self.selection.dock.sync_defaults(self.playback.playhead);
                            self.selection.dock.details_focus = true;
                            self.reveal_selected_lane();
                        }
                        self.set_playhead(frame);
                    }
                    None => {}
                }
            });
    }

    /// The toast: a neutral surface, a semantic dot, 180 ms fade and a 6 px
    /// rise in, a 200 ms fade out before it goes.
    pub(super) fn draw_toast(&mut self, ctx: &egui::Context) {
        let Some(toast) = &self.dialogs.toast else {
            return;
        };
        let elapsed = toast.at.elapsed().as_secs_f64();
        if elapsed > TOAST_TTL {
            self.dialogs.toast = None;
            return;
        }
        let p = Palette::of(ctx);
        let t_in = (elapsed / 0.18).min(1.0);
        let t_out = ((TOAST_TTL - elapsed) / 0.2).min(1.0);
        let opacity = t_in.min(t_out) as f32;
        let rise = (1.0 - t_in as f32) * 6.0;
        let dot = match toast.kind {
            ToastKind::Info => p.accent,
            ToastKind::Warn => p.stale,
            ToastKind::Error => p.error,
        };
        egui::Area::new(egui::Id::new("toast"))
            .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -40.0 + rise])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_opacity(opacity);
                egui::Frame::new()
                    .fill(p.panel_elevated)
                    .stroke(egui::Stroke::new(1.0, p.divider))
                    .corner_radius(tokens::RADIUS_CONTROL as u8)
                    .inner_margin(egui::Margin::symmetric(
                        tokens::SPACE_L as i8,
                        tokens::SPACE_S as i8,
                    ))
                    .shadow(p.floating_shadow)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = tokens::SPACE_S;
                            let (rect, _) = ui.allocate_exact_size(
                                egui::vec2(tokens::SPACE_S, tokens::SPACE_S),
                                egui::Sense::hover(),
                            );
                            ui.painter().circle_filled(rect.center(), 3.0, dot);
                            ui.add(egui::Label::new(
                                egui::RichText::new(&toast.message).color(p.text),
                            ));
                        });
                    });
            });
    }
}
