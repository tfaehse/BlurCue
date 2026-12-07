use super::*;

impl BlurCueApp {
    // -----------------------------------------------------------------------
    // Frame update
    // -----------------------------------------------------------------------

    pub(super) fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        use egui::Key;
        // Drop stack entries whose dialog closed itself this frame (Save,
        // Cancel, Apply, title-bar X). Pushing happens in the open helpers.
        self.sync_dialog_stack();
        // ⌘, opens Settings from ANYWHERE — including over the Export
        // dialog and from the canvas. The popup then owns input until it
        // closes; Escape returns to whatever was under it.
        if ctx.input(|i| i.key_pressed(Key::Comma) && i.modifiers.command) {
            self.open_settings_dialog(ctx);
        }
        let top = self.dialog_stack.last().map(|(d, _)| *d);
        if let Some(dialog) = top {
            // THE dialog owns input: Escape closes exactly the top entry —
            // even when one of its fields holds keyboard focus — and every
            // other key is swallowed so nothing edits the document.
            let esc = ctx.input(|i| i.key_pressed(Key::Escape));
            let wants = ctx.wants_keyboard_input();
            log::debug!("[dialog] top={dialog:?} esc={esc} wants_kbd={wants}");
            if esc {
                self.close_owned_dialog(dialog, ctx);
            }
            return;
        }
        // A focused text/numeric field owns the keyboard entirely (typing,
        // arrows, Enter); no global shortcut may act.
        if ctx.wants_keyboard_input() {
            return;
        }

        // Read all inputs in one immutable pass, then mutate.
        let (
            space,
            right,
            left,
            comma,
            period,
            delete,
            z,
            y,
            b,
            p,
            t,
            m,
            e,
            v,
            o,
            r,
            h,
            tab,
            home,
            end,
            num0,
            num1,
            num2,
            enter,
            escape,
            cmd,
            shift,
        ) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::Comma),
                i.key_pressed(Key::Period),
                i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace),
                i.key_pressed(Key::Z),
                i.key_pressed(Key::Y),
                i.key_pressed(Key::B),
                i.key_pressed(Key::P),
                i.key_pressed(Key::T),
                i.key_pressed(Key::M),
                i.key_pressed(Key::E),
                i.key_pressed(Key::V),
                i.key_pressed(Key::O),
                i.key_pressed(Key::R),
                i.key_pressed(Key::H),
                i.key_pressed(Key::Tab),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
                i.key_pressed(Key::Num0),
                i.key_pressed(Key::Num1),
                i.key_pressed(Key::Num2),
                i.key_pressed(Key::Enter),
                i.key_pressed(Key::Escape),
                // `command` = Cmd on macOS, Ctrl elsewhere — the platform
                // shortcut convention (egui's `ctrl` is the physical Ctrl).
                i.modifiers.command,
                i.modifiers.shift,
            )
        });
        if space {
            self.toggle_play();
        }
        if right || period {
            self.step(if shift && right { 10 } else { 1 });
        }
        if left || (comma && !cmd) {
            self.step(if shift && left { -10 } else { -1 });
        }
        if home && !cmd {
            self.set_playhead(0);
        }
        if end && !cmd {
            let last = self.frame_count().saturating_sub(1).min(u32::MAX as u64) as u32;
            self.set_playhead(last);
        }
        // Safe Delete: plain Delete/Backspace removes the selected box on the
        // CURRENT frame; Shift+Delete removes the entire track (undoable).
        if delete {
            if let Some(track) = self.selected {
                if shift {
                    self.commit_edit(EditCommand::DeleteTrack { track }, "Object deleted");
                    self.selected = None;
                } else {
                    let frame = self.edit_frame();
                    self.commit_edit(
                        EditCommand::DeleteObservation { track, frame },
                        "Box removed",
                    );
                }
            }
        }
        if z && cmd && !shift {
            self.undo();
        }
        if (z && cmd && shift) || (y && cmd) {
            self.redo();
        }
        if b && !cmd {
            self.canvas.tool = if self.canvas.tool == Tool::DrawBox {
                Tool::Select
            } else {
                Tool::DrawBox
            };
        }
        // V: the Select tool (distinct from Draw; Escape also lands here).
        if v && !cmd {
            self.canvas.tool = Tool::Select;
        }
        // Tab / Shift+Tab: cycle through tracks (auto-seeks if off-frame).
        if tab && !cmd {
            self.cycle_track(!shift);
        }
        // O (plain): CVAT-style "Outside / Exclude this frame" on selected track.
        // Cmd+O: Open video or project.
        if o && cmd {
            self.open_video_dialog();
        } else if o && !cmd {
            if let Some(track) = self.selected {
                let at = self.playhead;
                let span = FrameSpan::new(FrameIndex(at), FrameIndex(at));
                self.commit_edit(EditCommand::SuppressSpan { track, span }, "Frame excluded");
            }
        }
        // R: quick toggle Redaction preview (verify blur coverage).
        if r && !cmd {
            self.preview_redaction = !self.preview_redaction;
            self.requested_image = None;
        }
        // H: quick toggle Boxes overlay.
        if h && !cmd {
            self.show_overlays = !self.show_overlays;
            self.requested_image = None;
        }
        // 0 / Cmd+0: reset canvas zoom & pan.
        if num0 {
            self.canvas.reset_view();
        }
        // 1 / 2: quick class switch (Face / Plate) on selected track or draw tool.
        if (num1 || num2) && !cmd {
            let target_name = if num1 { "face" } else { "plate" };
            if let Some(cid) = self.class_map.id_of(target_name) {
                if let Some(track) = self.selected {
                    self.commit_edit(
                        EditCommand::SetTrackClass { track, class: cid },
                        "Class changed",
                    );
                } else {
                    self.draw_class = cid;
                }
            }
        }
        if p && !cmd {
            self.open_propagate_dialog();
        }
        // T / Shift+T: track the selected box forwards/backwards from its
        // displayed frame (the same direct action as the inspector buttons).
        if t && !cmd && !shift {
            self.start_track_action(true, self.dock.until_loss, self.dock.propagate_span.max(1));
        }
        if t && !cmd && shift {
            self.start_track_action(false, self.dock.until_loss, self.dock.propagate_span.max(1));
        }
        // Cmd/Ctrl+T: track BOTH directions from the displayed box (the
        // dock's primary action; two independent walks, one undoable edit).
        if t && cmd && !shift {
            self.start_track_both(self.dock.until_loss, self.dock.propagate_span.max(1));
        }
        // M: explicit refine-to-mask probe on the selected box.
        if m && !cmd {
            if let Some(track) = self.selected {
                self.start_mask_refine(track);
            }
        }
        // Enter: accept the open mask preview (Escape discards).
        if enter && self.mask_preview.is_some() {
            self.accept_mask_preview();
        }
        // Cmd+E (Ctrl+E elsewhere): open the reviewed export dialog.
        if e && cmd {
            self.open_export_dialog(Some(ExportMode::Reviewed));
        }
        // [ / ]: previous/next protected keyframe (selected track when set).
        if ctx.input(|i| i.key_pressed(Key::OpenBracket)) {
            self.jump_keyframe(false);
        }
        if ctx.input(|i| i.key_pressed(Key::CloseBracket)) {
            self.jump_keyframe(true);
        }
        if escape {
            // Plain Escape (no dialog open): deselect and land on Select.
            self.selected = None;
            self.canvas.tool = Tool::Select;
        }
    }

    /// Cycle through tracks (`Tab` / `Shift+Tab`), seeking to the track's
    /// first appearance if it has no box at the current playhead.
    pub(super) fn cycle_track(&mut self, forward: bool) {
        if self.tracks.is_empty() {
            return;
        }
        let idx = self
            .selected
            .and_then(|sel| self.tracks.iter().position(|t| t.id == sel));
        let next_idx = match (idx, forward) {
            (None, true) => 0,
            (None, false) => self.tracks.len() - 1,
            (Some(i), true) => (i + 1) % self.tracks.len(),
            (Some(i), false) => (i + self.tracks.len() - 1) % self.tracks.len(),
        };
        let track = self.tracks[next_idx].id;
        self.result_mode = false;
        self.selected = Some(track);
        self.dock.sync_defaults(self.playhead);
        let on_frame = self.observations_here().iter().any(|o| o.track == track);
        if !on_frame {
            if let Some((_, Some((first, _)))) = self.spans.iter().find(|(t, _)| *t == track) {
                self.set_playhead(*first);
            }
        }
        self.reveal_selected_lane();
    }

    /// Reconcile the owned-dialog stack with the dialogs' own open flags:
    /// entries whose dialog is gone are dropped (they may close themselves
    /// via Save/Cancel/Apply/X; this never pushes).
    pub(super) fn sync_dialog_stack(&mut self) {
        self.dialog_stack.retain(|(dialog, _)| match dialog {
            OwnedDialog::Export => self.export_dialog.open,
            OwnedDialog::Settings => self.settings_page.open,
            OwnedDialog::Propagate => self.propagate.open,
            OwnedDialog::MaskPreview => self.mask_preview.is_some(),
            OwnedDialog::Relink => self.relink.is_some(),
            OwnedDialog::Diagnostics => self.show_diagnostics,
        });
    }

    /// Push a dialog onto the ownership stack with the CURRENTLY focused
    /// widget recorded as the restore target. Pushing an already-open
    /// dialog is a no-op (it stays where it is in the stack).
    pub(super) fn push_dialog(&mut self, dialog: OwnedDialog, focus: Option<egui::Id>) {
        if !self.dialog_stack.iter().any(|(d, _)| *d == dialog) {
            self.dialog_stack.push((dialog, focus));
        }
    }

    /// Open the ONE Settings page above whatever is open (⌘, and every
    /// Settings button route through here). `ctx` supplies the CURRENT
    /// appearance — the Cancel/Escape restore target.
    pub(super) fn open_settings_dialog(&mut self, ctx: &egui::Context) {
        if self.settings_page.open {
            return;
        }
        let live = self.bridge.settings();
        self.settings_page
            .open_with(live, crate::ui::tokens::AppearancePreference::of(ctx));
        self.push_dialog(OwnedDialog::Settings, self.ctx_focus());
    }

    /// Close exactly the TOP dialog (the input owner) and restore focus to
    /// the control that opened it (or nowhere when the canvas had focus).
    pub(super) fn close_owned_dialog(&mut self, dialog: OwnedDialog, ctx: &egui::Context) {
        match dialog {
            OwnedDialog::Settings => {
                // Discard the draft (same as Cancel) — including the
                // appearance draft's live preview.
                if let Some(ap) = self.settings_page.appearance {
                    crate::ui::tokens::set_appearance(ctx, ap.original);
                }
                self.settings_page.draft = None;
                self.settings_page.open = false;
                self.settings_page.error = None;
            }
            OwnedDialog::Export => {
                // A running export keeps its dialog (progress + cancel);
                // Escape must not orphan a running job surface.
                if self.export_dialog.running_job.is_none() {
                    self.export_dialog.close();
                } else {
                    return; // stay open: the stack entry stays too
                }
            }
            OwnedDialog::Propagate => {
                self.propagate.open = false;
                self.propagate_anchor = None;
            }
            OwnedDialog::MaskPreview => self.discard_mask_preview(),
            OwnedDialog::Relink => self.relink = None,
            OwnedDialog::Diagnostics => self.show_diagnostics = false,
        }
        // Restore focus to the recorded opener (a vanished widget simply
        // does not take focus; the canvas is the fallback).
        if let Some((_, Some(id))) = self.dialog_stack.pop() {
            ctx.memory_mut(|mem| mem.request_focus(id));
        }
    }

    /// Drop a dialog's stack entry and restore focus to the control that
    /// opened it (the Save/Cancel route — Escape goes through
    /// `close_owned_dialog`, which pops the same entry).
    pub(super) fn restore_focus_after_dialog(&mut self, dialog: OwnedDialog, ctx: &egui::Context) {
        if let Some(pos) = self.dialog_stack.iter().position(|(d, _)| *d == dialog) {
            let (_, focus) = self.dialog_stack.remove(pos);
            if let Some(id) = focus {
                ctx.memory_mut(|mem| mem.request_focus(id));
            }
        }
    }

    /// The currently focused widget (the dialog opener's restore target):
    /// the value captured last frame, i.e. the widget under focus BEFORE
    /// the dialog opened.
    pub(super) fn ctx_focus(&self) -> Option<egui::Id> {
        self.last_focus
    }

    /// True while the background presentation-index pass is running (the
    /// known timeline grows underneath playback).
    pub(super) fn indexing_in_progress(&self) -> bool {
        self.jobs
            .iter()
            .any(|j| j.kind == JobKindUi::Indexing && j.finished.is_none())
    }

    pub(super) fn advance_playback(&mut self) {
        if !self.playing {
            return;
        }
        if self.times.is_empty() {
            self.playing = false;
            return;
        }
        let Some(anchor) = self.play_anchor else {
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: self.playhead,
            });
            return;
        };
        let elapsed = anchor.started.elapsed().as_secs_f64() * self.speed as f64;
        let target = advance_index_by(anchor.index, elapsed, &self.times);
        let last = self.frame_count_u32().saturating_sub(1);
        if target >= last {
            if self.indexing_in_progress() && target == last {
                // The presentation index is still growing: park at the
                // frontier and keep playing (re-anchored so the playhead
                // resumes smoothly once more times arrive, without a
                // catch-up jump).
                self.playhead = last;
                self.play_anchor = Some(PlayAnchor {
                    started: Instant::now(),
                    index: last,
                });
                self.requested_image = None;
            } else {
                self.playhead = last;
                self.playing = false;
                self.play_anchor = None;
                self.requested_image = None;
            }
        } else if target != self.playhead {
            self.playhead = target;
            // Re-anchor to avoid drift accumulation across variable steps.
            self.play_anchor = Some(PlayAnchor {
                started: Instant::now(),
                index: target,
            });
            self.requested_image = None;
        }
    }

    pub(super) fn draw_menu(&mut self, ctx: &egui::Context) {
        let cmd = egui::Modifiers::COMMAND;
        let key = |modifiers, key| kit::shortcut(ctx, modifiers, key);
        egui::TopBottomPanel::top("menu")
            .frame(
                egui::Frame::new()
                    .fill(Palette::of(ctx).surface)
                    .inner_margin(egui::Margin::symmetric(tokens::SPACE_XS as i8, 0)),
            )
            .show(ctx, |ui| {
                egui::MenuBar::new().ui(ui, |ui| {
                    // One menu item = a button with its shortcut at the right.
                    let item = |ui: &mut egui::Ui, label: &str, shortcut: String| {
                        ui.add(egui::Button::new(label).shortcut_text(shortcut))
                            .clicked()
                    };
                    ui.menu_button("File", |ui| {
                        if item(ui, "Open video…", key(cmd, egui::Key::O)) {
                            self.open_video_dialog();
                        }
                        if item(ui, "Open project…", String::new()) {
                            self.open_project_dialog();
                        }
                        ui.separator();
                        if item(ui, "Save", String::new()) {
                            // The project document writes transactionally on
                            // every committed edit; nothing to flush.
                            self.toast("Every edit is saved automatically", ToastKind::Info);
                        }
                        if item(ui, "Save as…", String::new()) {
                            self.save_as_dialog();
                        }
                        ui.separator();
                        if item(ui, "Auto-annotate", String::new()) {
                            self.start_analysis();
                        }
                        if item(ui, "Refine all boxes to masks…", String::new()) {
                            self.start_mask_batch();
                        }
                        if item(ui, "Export video…", String::new()) {
                            self.open_export_dialog(None);
                        }
                        if item(ui, "Export with current edits…", key(cmd, egui::Key::E)) {
                            self.open_export_dialog(Some(ExportMode::Reviewed));
                        }
                        if item(ui, "Export automatically…", String::new()) {
                            self.open_export_dialog(Some(ExportMode::Direct));
                        }
                        ui.separator();
                        if item(ui, "Settings…", key(cmd, egui::Key::Comma)) {
                            self.open_settings_dialog(ctx);
                        }
                        if item(ui, "Diagnostics…", String::new()) {
                            self.show_diagnostics = true;
                            self.push_dialog(OwnedDialog::Diagnostics, self.ctx_focus());
                        }
                    });
                    ui.menu_button("View", |ui| {
                        ui.checkbox(&mut self.show_overlays, "Annotation overlays")
                            .on_hover_text(format!(
                                "Show or hide the boxes ({})",
                                key(egui::Modifiers::NONE, egui::Key::H)
                            ));
                        ui.checkbox(&mut self.preview_redaction, "Redaction preview")
                            .on_hover_text(format!(
                                "Show the redacted picture ({})",
                                key(egui::Modifiers::NONE, egui::Key::R)
                            ));
                        if item(
                            ui,
                            "Reset video zoom",
                            key(egui::Modifiers::NONE, egui::Key::Num0),
                        ) {
                            self.canvas.reset_view();
                        }
                        if item(ui, "Fit timeline", String::new()) {
                            self.timeline.view = None;
                        }
                    });
                });
            });
    }

    pub(super) fn open_export_dialog(&mut self, mode: Option<ExportMode>) {
        let settings = self.bridge.settings();
        // The preflight speaks about THIS document: name and saved revision
        // snapshotted now, revalidated at Start (never inherited from a
        // previously open document).
        self.export_dialog.opened_project = self.project_label();
        self.export_dialog.preflight_revision = self
            .project
            .as_ref()
            .map(|p| p.head_revision.0)
            .unwrap_or(0);
        self.export_dialog.revision_moved = None;
        // Absolute default next to the source video — a CWD-relative path
        // would land somewhere the operator cannot find (the receipt's
        // Reveal file must open the real file).
        let default_output = self
            .source_info()
            .and_then(|s| {
                let stem = s.path.file_stem()?.to_string_lossy().to_string();
                let parent = s
                    .path
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                Some(parent.join(format!("{stem}-anonymized.mp4")))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("output-anonymized.mp4"));
        // Route default: the result the operator just reviewed. Any
        // stored analysis generation (even with edit revision ZERO — no
        // manual edits yet) renders as "Use current edits"; a fresh video
        // with nothing stored defaults to the automatic route. The other
        // route is always one explicit click away in the dialog.
        let default_mode = mode.unwrap_or(default_export_route(self.analysis_generation));
        self.export_dialog.open = true;
        self.push_dialog(OwnedDialog::Export, self.ctx_focus());
        self.export_dialog.mode = Some(default_mode);
        self.export_dialog.output_video = default_output.display().to_string();
        self.export_dialog.also_save_project = settings.export.also_save_project;
        self.export_dialog.project_output = String::new();
        self.export_dialog.effect = settings.render.effect;
        self.export_dialog.blur_radius_px = settings.render.blur_radius_px;
        self.export_dialog.pixelate_block_px = settings.render.pixelate_block_px;
        self.export_dialog.crf = settings.export.video_crf;
        // The saved requested device is the export dialog's default (the
        // dialog keeps its own per-export override).
        self.export_dialog.device = settings.device;
        self.export_dialog.receipt = None;
        self.export_dialog.error = None;
    }

    /// Open a dropped VIDEO file: create the project next to it (same stem)
    /// so the journey never stalls on a save dialog.
    pub(super) fn open_video_at(&mut self, video: &std::path::Path) {
        let stem = video
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "project".into());
        let project_path = video
            .parent()
            .map(|parent| parent.join(format!("{stem}.blurcue")))
            .unwrap_or_else(|| std::path::PathBuf::from(format!("{stem}.blurcue")));
        match self.bridge.create_project_for_video(video, &project_path) {
            Ok(info) => {
                self.reset_view_state();
                self.refresh();
                self.toast(
                    format!(
                        "Opened {} ({} frames)",
                        info.path.display(),
                        info.frame_count
                    ),
                    ToastKind::Info,
                );
            }
            Err(e) => {
                self.toast(format!("Could not open: {e}"), ToastKind::Error);
            }
        }
    }

    /// Propagate modal (plan 3, third action): direction/extent/mode with an
    /// apply-on-confirm summary; the apply is ONE undoable edit command.
    pub(super) fn draw_propagate_dialog(&mut self, ctx: &egui::Context) {
        if !self.propagate.open {
            return;
        }
        let Some(track) = self.selected else {
            self.propagate.open = false;
            return;
        };
        let Some(anchor) = self.propagate_anchor else {
            self.propagate.open = false;
            return;
        };
        let anchors = self.manual_anchor_frames(track);
        let track_end = self
            .tracks
            .iter()
            .find(|t| t.id == track)
            .and_then(|t| t.end_frame())
            .map(|f| f.0);
        let caps = self.bridge.capabilities();
        let class_name = self
            .class_map
            .name(
                self.tracks
                    .iter()
                    .find(|t| t.id == track)
                    .map(|t| t.class)
                    .unwrap_or(self.draw_class),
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
        let mut state = std::mem::take(&mut self.propagate);
        let action = propagate::show_dialog(ctx, &mut state, &cx);
        self.propagate = state;
        match action {
            Some(PropagateAction::Apply(plan)) => {
                // Close on success; on conflict the dialog stays so the user
                // can retry after the refreshed state.
                if self.commit_edit(plan.command, plan.describe).is_some() {
                    self.propagate.open = false;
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
                    self.propagate.open = false;
                    return;
                };
                let request = if forward {
                    crate::bridge::WalkRequestUi::Forward {
                        max_frames,
                        until_loss: false,
                    }
                } else {
                    crate::bridge::WalkRequestUi::Backward {
                        max_frames,
                        until_loss: false,
                    }
                };
                match self.bridge.start_track_walk(
                    track,
                    blurcue_domain::FrameIndex(anchor),
                    rect,
                    request,
                    false,
                ) {
                    Ok(job) => {
                        self.propagate.open = false;
                        self.known_jobs.insert(job);
                        self.jobs.push(JobRecord {
                            id: job,
                            kind: JobKindUi::Propagation,
                            label: format!(
                                "Track {} from Object #{}",
                                if forward { "forward" } else { "backward" },
                                track.0
                            ),
                            completed: 0,
                            total: Some(max_frames as u64),
                            stage: None,
                            started: Instant::now(),
                            finished: None,
                            finished_at: None,
                            project: None,
                            output: None,
                        });
                        let job_project = self.project_label();
                        if let Some(j) = self.jobs.last_mut() {
                            j.project = job_project;
                        }
                        self.toast("Tracking started", ToastKind::Info);
                    }
                    Err(e) => {
                        self.toast(format!("Tracking could not start: {e}"), ToastKind::Error)
                    }
                }
            }
            Some(PropagateAction::Close) => self.propagate.open = false,
            None => {}
        }
    }

    /// Refine-to-mask preview modal: the probed candidate's exact metrics;
    /// Accept applies ONE undoable AcceptMask, Discard keeps the box.
    pub(super) fn draw_snap_dialog(&mut self, ctx: &egui::Context) {
        let Some(preview) = self.mask_preview.as_ref() else {
            return;
        };
        let p = Palette::of(ctx);
        let name = self
            .tracks
            .iter()
            .find(|t| t.id == preview.track)
            .map(|t| format_track_label(self.class_map.name(t.class).unwrap_or("object"), t.id))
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
        if !open && self.mask_preview.is_some() {
            // Window closed via the title bar X: treat as discard.
            self.discard_mask_preview();
        }
    }

    /// The top bar: project name + real save state at left; Open,
    /// Auto-annotate, Export at right. It shares the menu bar's surface; the
    /// hairline under the tool rail closes the header block.
    pub(super) fn draw_topbar(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let project_name = self.project.as_ref().map(|proj| {
            proj.path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| proj.path.display().to_string())
        });
        // The save line reads the OPEN document: revision from its saved
        // head (refresh() keeps it current), recency from this session's
        // autosave mark — cleared on every project switch, so B can never
        // display A's revision.
        let save = match (&self.project, &self.autosave) {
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
        let spotlight_annotate = self.project.is_some() && self.tracks.is_empty();
        let spotlight_export = self.project.is_some() && !self.tracks.is_empty();
        let reviewed_available = self.project.is_some() && self.analysis_generation > 0;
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
        let has_activity = !self.jobs.is_empty() || self.pending_both.is_some();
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
            let both_legs: [u64; 2] = self
                .pending_both
                .as_ref()
                .map(|p| [p.fwd_job, p.bwd_job])
                .unwrap_or([0, 0]);
            let both_active = self.pending_both.is_some();
            // The aggregate stage string ("forward · backward" — the legs
            // still running) lives long enough for the row's borrow.
            let both_stage_string: Option<String> = self.pending_both.as_ref().map(|pending| {
                let legs: Vec<&JobRecord> = self
                    .jobs
                    .iter()
                    .filter(|j| both_legs.contains(&j.id))
                    .collect();
                let remaining = [
                    (
                        pending.bwd_job,
                        legs.iter()
                            .find(|j| j.id == pending.bwd_job)
                            .map(|j| j.finished.is_some())
                            .unwrap_or(false),
                        "backward",
                    ),
                    (
                        pending.fwd_job,
                        legs.iter()
                            .find(|j| j.id == pending.fwd_job)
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
            if let Some(pending) = self.pending_both.as_ref() {
                let legs: Vec<&JobRecord> = self
                    .jobs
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
                        id: pending.fwd_job,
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
                .iter()
                .find(|j| j.finished.is_some())
                .map(|j| self.job_display_label(j));
            if let Some(j) = self.jobs.iter().find(|j| j.finished.is_some()) {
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
                expanded: self.activity_expanded,
            };
            match jobs::show(ui, &p, &data) {
                Some(JobStripAction::Cancel(id)) => {
                    self.bridge.cancel_job(id);
                    // Cancelling either leg of "Track both directions"
                    // discards the WHOLE operation (the Terminal handler
                    // drops every held result — nothing lands alone).
                    if let Some(pending) = self.pending_both.as_ref() {
                        let ids = [pending.fwd_job, pending.bwd_job];
                        if ids.contains(&id) {
                            for other in ids {
                                self.bridge.cancel_job(other);
                            }
                        }
                    }
                    self.toast("Cancelling…", ToastKind::Warn);
                }
                Some(JobStripAction::ToggleExpand) => {
                    self.activity_expanded = !self.activity_expanded;
                }
                Some(JobStripAction::Reveal(path)) => {
                    reveal_in_file_manager(&path);
                }
                Some(JobStripAction::RetryAnalysis) => {
                    self.jobs.retain(|j| j.finished.is_none());
                    self.start_analysis();
                }
                Some(JobStripAction::DismissFinished) => {
                    self.jobs.retain(|j| j.finished.is_none());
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
        if self.project.is_none() {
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
                if self.result_mode {
                    self.result_rail_row(ui, &p);
                    return;
                }
                ui.horizontal(|ui| {
                    ui.add_space(tokens::SPACE_M);
                    if kit::button(ui, "Select")
                        .icon(kit::Icon::Select)
                        .toggle(self.canvas.tool == Tool::Select)
                        .tooltip(&select_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        self.canvas.tool = Tool::Select;
                    }
                    // Active tool: the class and the snap toggle sit right next
                    // to it while drawing.
                    let draw_active = self.canvas.tool == Tool::DrawBox;
                    if kit::button(ui, "Draw box")
                        .icon(kit::Icon::DrawBox)
                        .toggle(draw_active)
                        .tooltip(&draw_tip)
                        .ui(ui, &p)
                        .clicked()
                    {
                        self.canvas.tool = Tool::DrawBox;
                    }
                    if draw_active {
                        egui::ComboBox::from_id_salt("draw-class")
                            .selected_text(self.class_map.name(self.draw_class).unwrap_or("?"))
                            .width(96.0)
                            .show_ui(ui, |ui| {
                                for (i, name) in self.class_map.names().iter().enumerate() {
                                    if ui
                                        .selectable_label(self.draw_class.0 == i as u8, name)
                                        .clicked()
                                    {
                                        self.draw_class = ClassId(i as u8);
                                    }
                                }
                            });
                        // Automatic box snapping is an opt-out product default.
                        if ui.checkbox(&mut self.auto_snap, "Snap").changed() {
                            log::info!("auto-snap {}", if self.auto_snap { "on" } else { "off" });
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(tokens::SPACE_M);
                        // The REDACTION PREVIEW switch: renders the actual
                        // composited output instead of the raw frame.
                        let preview_on = self.preview_redaction;
                        if kit::button(ui, "Redaction preview")
                            .icon(kit::Icon::Mosaic)
                            .toggle(preview_on)
                            .tooltip(&preview_tip)
                            .ui(ui, &p)
                            .clicked()
                        {
                            self.preview_redaction = !preview_on;
                            self.requested_image = None;
                        }
                        // Dense footage first: box identity labels follow the
                        // selection and the pointer; every label is opt-in.
                        ui.checkbox(&mut self.show_all_labels, "All labels")
                            .on_hover_text(
                                "Name every box (off: only the selected and hovered boxes)",
                            );
                        // The eye controls ONLY annotation visibility — it
                        // never changes what gets redacted or exported.
                        let boxes_resp = ui
                            .checkbox(&mut self.show_overlays, "Boxes")
                            .on_hover_text("Show or hide the boxes (never affects the export)");
                        if boxes_resp.changed() {
                            self.requested_image = None;
                        }
                        // What is drawn on the video, stated here instead of
                        // over the picture.
                        if !self.show_overlays {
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
            let status = match self.analysis_result.as_ref() {
                Some(crate::ui::dock::ResultOutcome::Succeeded) => {
                    if self.tracks.is_empty() {
                        crate::ui::dock::zero_detection_message(
                            &self.model_settings.detector.selected_classes,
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
                self.analysis_result,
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
                    self.result_mode = false;
                    self.dock.details_focus = false;
                }
                // The Redacted toggle: the result/preview switch.
                let preview_on = self.preview_redaction;
                if kit::button(ui, if preview_on { "Redacted" } else { "Original" })
                    .icon(kit::Icon::Mosaic)
                    .toggle(preview_on)
                    .tooltip(&preview_tip)
                    .ui(ui, p)
                    .clicked()
                {
                    self.preview_redaction = !preview_on;
                    self.requested_image = None;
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
        if self.project.is_none() {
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
        let duration = self.source_info().map(|s| s.duration_seconds);
        let data = TransportData {
            playhead: self.playhead,
            frame_count: self.frame_count(),
            media_time: self.media_time_at(self.playhead),
            duration_seconds: duration,
            playing: self.playing,
            speed: self.speed,
            decoding: self.decoding,
            canvas_zoom: (self.canvas.zoom * 100.0).round() as u32,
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
            TransportAction::SetSpeed(s) => {
                self.speed = s;
                self.play_anchor = Some(PlayAnchor {
                    started: Instant::now(),
                    index: self.playhead,
                });
            }
            TransportAction::JumpPrevKeyframe => self.jump_keyframe(false),
            TransportAction::JumpNextKeyframe => self.jump_keyframe(true),
        }
    }

    /// The right dock: Tracks / Review tabs above the selected-track details
    /// (the single side panel of the redesign; replaces the old left track
    /// list + right inspector pair).
    pub(super) fn draw_dock(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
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
                let selected_id = self.selected;
                let track = selected_id.and_then(|id| self.tracks.iter().find(|t| t.id == id));
                let is_manual = track.map(|t| t.is_manual()).unwrap_or(false);
                let obs_here = selected_id.and_then(|id| {
                    self.observations_here()
                        .iter()
                        .find(|o| o.track == id)
                        .cloned()
                });
                let caps = self.bridge.capabilities();
                let effect = self.model_settings.render.effect;
                let redaction_label = match effect {
                    crate::bridge::EffectUi::Blur => "Blur",
                    crate::bridge::EffectUi::Pixelate => "Pixelate",
                    crate::bridge::EffectUi::Blackout => "Blackout",
                };
                // The post-analysis FIRST SCREEN: the dock shows the result
                // panel (cloned outcome — the panel borrows only classes).
                let outcome = self.analysis_result.clone();
                let result = if self.result_mode {
                    outcome.map(|outcome| {
                        let duration_seconds = self.source_info().map(|s| s.duration_seconds);
                        crate::ui::dock::ResultPanel {
                            outcome,
                            classes: self.model_settings.detector.selected_classes.clone(),
                            tracks: self.tracks.len(),
                            revision: self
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
                    tracks: &self.tracks,
                    spans: &self.spans,
                    class_map: &self.class_map,
                    selected: self.selected,
                    hidden: &self.hidden,
                    playhead: self.playhead,
                    observation_here: obs_here.as_ref(),
                    suppressions: &self.suppressions,
                    caps: &caps,
                    masks_enabled: self.model_settings.masks_enabled,
                    redaction_label,
                    manual_track: is_manual,
                    compact,
                    result,
                };
                let mut dock = std::mem::take(&mut self.dock);
                let action = crate::ui::dock::show(ui, &mut dock, &p, &data);
                self.dock = dock;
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
        if self.project.is_none() {
            let caps = self.bridge.capabilities();
            let det_variant = self.model_settings.detector.variant;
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
                    match empty::show(ui, &p, dropped_action, &caps, det_variant, &statuses) {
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
                        Some(EmptyAction::SelectDetectorVariant(v)) => {
                            let mut next = self.bridge.settings();
                            next.detector.variant = v;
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
                            self.settings_page.last_category = Some(3);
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
                let preview_unavailable = !images_ok && !self.decoding;
                let texture = self.texture.as_ref();
                let frame_size = self
                    .source_info()
                    .map(|s| (s.display_width, s.display_height))
                    .unwrap_or((16, 9));
                // The refine-to-mask candidate overlays the video while the user
                // decides — only when the previewed frame is the displayed one
                // (the bitmap lives in that frame's pixel coordinates). The
                // silhouette texture is built lazily on first paint.
                if let Some(preview) = self.mask_preview.as_mut() {
                    if preview.overlay_texture.is_none() {
                        preview.overlay_texture =
                            Self::candidate_texture(ui.ctx(), &preview.candidate);
                    }
                }
                let mask_overlay = self.mask_preview.as_ref().and_then(|preview| {
                    let displayed = self
                        .displayed_frame
                        .unwrap_or(bridge::frame_key_at(self.playhead));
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
                let data = CanvasData {
                    observations: &obs,
                    class_map: &self.class_map,
                    selected: self.selected,
                    show_overlays: self.show_overlays,
                    // Hover labels use the previous frame's pointer (one
                    // frame behind at worst; labels are advisory).
                    pointer_norm: self.canvas.last_pointer_norm,
                    show_all_labels: self.show_all_labels,
                    frame_size,
                    texture,
                    preview_unavailable,
                    // Snapping is automatic now: no pending-preview overlay.
                    snap_preview: None,
                    mask_overlay,
                };
                let mut canvas_state = std::mem::take(&mut self.canvas);
                canvas_state.mask_inspector = mask_inspector;
                let action = canvas::show(ui, &mut canvas_state, &p, &data);
                self.canvas = canvas_state;
                match action {
                    Some(CanvasAction::SelectTrack(id)) => {
                        // Clicking a box is an editing act: leave the result
                        // first screen, keep the frame, show the tracking
                        // controls (compact: inspector forward).
                        self.result_mode = false;
                        self.selected = Some(id);
                        self.dock.sync_defaults(self.playhead);
                        self.canvas.tool = Tool::Select;
                        self.dock.details_focus = true;
                        self.reveal_selected_lane();
                    }
                    Some(CanvasAction::Deselect) => self.selected = None,
                    Some(CanvasAction::CommitNewBox(rect)) => {
                        let frame = self.edit_frame();
                        let cmd = EditCommand::CreateManualTrack {
                            frame,
                            class: self.draw_class,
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
                    None => {}
                }
            });
    }

    /// The timeline: its own panel spanning the FULL window width (the dock
    /// stops above it), with vertically scrollable, click-selectable lanes.
    pub(super) fn draw_timeline_panel(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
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
                if self.timeline.thumbs.enabled && self.frame_count() > 0 {
                    let view = self
                        .timeline
                        .view
                        .unwrap_or(crate::ui::models::TimelineView::new(0, 16));
                    let visible = (
                        view.first_index,
                        view.first_index
                            .saturating_add(view.frames_visible.saturating_sub(1)),
                    );
                    for slot in self.timeline.thumbs.drain_requests(
                        visible,
                        self.playhead,
                        self.frame_count(),
                    ) {
                        self.thumb_tag += 1;
                        self.bridge.request_image(
                            bridge::frame_key_at(slot),
                            ImageKind::Thumbnail { slot },
                            self.thumb_tag,
                        );
                    }
                }
                let timeline_data = TimelineData {
                    frame_count: self.frame_count(),
                    playhead: self.playhead,
                    lanes: &self.lanes,
                    suppressions: &self.suppressions,
                    selected: self.selected,
                    keyframes: &self.keyframes,
                    updating_spans: &self.updating_spans,
                    stale_spans: &self.stale,
                    times: &self.times,
                };
                let mut timeline_state = std::mem::take(&mut self.timeline);
                let action = timeline::show(ui, &mut timeline_state, &p, &timeline_data);
                self.timeline = timeline_state;
                match action {
                    Some(TimelineAction::Seek(idx)) => self.set_playhead(idx),
                    Some(TimelineAction::SelectTrack(id)) => {
                        // Clicking a lane selects the same track everywhere
                        // (canvas, dock, timeline share one selection) and
                        // leaves the result first screen.
                        self.result_mode = false;
                        self.selected = Some(id);
                        self.dock.sync_defaults(self.playhead);
                        self.dock.details_focus = true;
                        self.reveal_selected_lane();
                    }
                    Some(TimelineAction::KeyframeJump(frame, id)) => {
                        // Clicking a keyframe glyph jumps to its TRUE frame
                        // and selects its track (glyph clicks take precedence
                        // over the lane's plain select).
                        self.result_mode = false;
                        if self.selected != Some(id) {
                            self.selected = Some(id);
                            self.dock.sync_defaults(self.playhead);
                            self.dock.details_focus = true;
                            self.reveal_selected_lane();
                        }
                        self.set_playhead(frame);
                    }
                    None => {}
                }
            });
    }

    /// The ONE Settings page: draft edit with explicit Save (validated,
    /// committed to the bridge mirror) / Cancel / Escape. Opening snapshot
    /// the live mirror; a running job keeps its frozen start-time values.
    pub(super) fn draw_settings_page(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let caps = self.bridge.capabilities();
        if let Some(rx) = &self.batch_probe_rx {
            match rx.try_recv() {
                Ok(Ok(report)) => {
                    if let Some(draft) = self.settings_page.draft.as_mut() {
                        draft.detector.max_batch_size = report.recommended.clamp(1, 64);
                    }
                    self.settings_page.batch_probe_running = false;
                    self.settings_page.batch_probe_note = Some(report.detail);
                    self.batch_probe_rx = None;
                }
                Ok(Err(err)) => {
                    self.settings_page.batch_probe_running = false;
                    self.settings_page.batch_probe_note =
                        Some(format!("Auto-detect failed: {err}"));
                    self.batch_probe_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.settings_page.batch_probe_running = false;
                    self.settings_page.batch_probe_note =
                        Some("Auto-detect probe stopped unexpectedly".into());
                    self.batch_probe_rx = None;
                }
            }
        }
        let mut page = std::mem::take(&mut self.settings_page);
        let statuses = self.bridge.delivery_statuses();
        // The same job the activity row shows, reflected here while Settings
        // is open (the approved design keeps one job surface).
        let job_note = self.jobs.iter().find(|j| j.finished.is_none()).map(|j| {
            format!(
                "{} · {} ({})",
                j.kind.as_str(),
                j.label,
                j.kind.stage_label()
            )
        });
        let action =
            crate::ui::settings::show(ctx, &mut page, &p, &caps, &statuses, job_note.as_deref());
        self.settings_page = page;
        match action {
            Some(crate::ui::settings::SettingsAction::Save(settings, appearance)) => {
                match self.bridge.set_settings(settings.clone()) {
                    Ok(()) => {
                        self.model_settings = settings.clone();
                        // Editor defaults take effect for THIS session too
                        // (the tool-rail toggles stay live overrides).
                        self.auto_snap = settings.editor.snap_new_boxes;
                        // The appearance choice was previewing live; the
                        // save makes it durable (Cancel/Escape would have
                        // restored the original instead).
                        if let Some(pref) = appearance {
                            crate::ui::tokens::store_appearance(pref);
                        }
                        self.settings_page.open = false;
                        self.settings_page.error = None;
                        // Save closes the dialog: restore focus to the
                        // opener exactly like Escape does.
                        self.restore_focus_after_dialog(OwnedDialog::Settings, ctx);
                        self.toast("Settings saved. New jobs use them", ToastKind::Info);
                    }
                    Err(e) => {
                        // The draft stays open with every edit intact; the
                        // previous settings remain authoritative everywhere.
                        self.settings_page.open = true;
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
                if let Some(ap) = self.settings_page.appearance {
                    crate::ui::tokens::set_appearance(ctx, ap.original);
                }
                self.settings_page.draft = None;
                self.settings_page.open = false;
                self.settings_page.error = None;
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
                        Ok(_) => {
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
                self.show_diagnostics = true;
                self.push_dialog(OwnedDialog::Diagnostics, self.ctx_focus());
            }
            Some(crate::ui::settings::SettingsAction::ProbeBatchSize(variant, device)) => {
                self.settings_page.batch_probe_running = true;
                self.settings_page.batch_probe_note = Some("Probing safe GPU batch size…".into());
                self.batch_probe_rx = Some(self.bridge.start_batch_size_probe(variant, device));
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            None => {}
        }
    }

    pub(super) fn draw_diagnostics(&mut self, ctx: &egui::Context) {
        if !self.show_diagnostics {
            return;
        }
        let mut open = self.show_diagnostics;
        let p = Palette::of(ctx);
        let label = |text: &str| tokens::meta(text, &p);
        let mono = |text: String| tokens::mono(text);
        egui::Window::new("Diagnostics")
            .open(&mut open)
            .default_width(560.0)
            .show(ctx, |ui| {
                let caps = self.bridge.capabilities();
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
                    if let Some(p) = &self.project {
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
                        ui.label(format!("{}", self.tracks.len()));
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
                            fmt(LatencyLog::p50(&self.latency.drag_frame_ms)),
                            fmt(LatencyLog::p95(&self.latency.drag_frame_ms)),
                            self.latency.drag_frame_ms.len()
                        ));
                        ui.end_row();
                        ui.label(label("Box snap (inference / total)"));
                        let snap_inf: Vec<f64> =
                            self.latency.snap.iter().map(|s| s.0 as f64).collect();
                        let snap_tot: Vec<f64> =
                            self.latency.snap.iter().map(|s| s.1 as f64).collect();
                        ui.label(format!(
                            "{} / {} (cold first, then warm; {} snaps)",
                            fmt(LatencyLog::p95(&snap_inf)),
                            fmt(LatencyLog::p95(&snap_tot)),
                            self.latency.snap.len()
                        ));
                        ui.end_row();
                        ui.label(label("Track walk (inference / total), p95"));
                        let walk_inf: Vec<f64> =
                            self.latency.walk.iter().map(|s| s.0 as f64).collect();
                        let walk_tot: Vec<f64> =
                            self.latency.walk.iter().map(|s| s.1 as f64).collect();
                        ui.label(format!(
                            "{} / {} ({} walks)",
                            fmt(LatencyLog::p95(&walk_inf)),
                            fmt(LatencyLog::p95(&walk_tot)),
                            self.latency.walk.len()
                        ));
                        ui.end_row();
                        ui.label(label("Edit to updated span (p50 / p95)"));
                        let spans: Vec<f64> = self
                            .latency
                            .edit_to_span
                            .iter()
                            .map(|s| *s as f64)
                            .collect();
                        ui.label(format!(
                            "{} / {} ({} retracks measured)",
                            fmt(LatencyLog::p50(&spans)),
                            fmt(LatencyLog::p95(&spans)),
                            self.latency.edit_to_span.len()
                        ));
                        ui.end_row();
                    });

                kit::section_label(ui, &p, "Effective settings");
                let s = self.bridge.settings();
                ui.add(egui::Label::new(tokens::mono_muted(
                    format!(
                        "Effect {} · blur {} px · pixelate {} px · CRF {}",
                        s.render.effect.as_str(),
                        s.render.blur_radius_px,
                        s.render.pixelate_block_px,
                        s.export.video_crf
                    ),
                    &p,
                )));
                ui.add(egui::Label::new(tokens::mono_muted(
                    format!(
                        "Classes {} · high {:.2} · low {:.2} · margin {:.2}",
                        s.detector.selected_classes.join(","),
                        s.detector.high_score_threshold,
                        s.detector.low_score_threshold,
                        s.detector.box_margin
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
                                for job in
                                    self.job_history.iter().rev().chain(self.jobs.iter().rev())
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
        self.show_diagnostics = open;
    }

    /// The toast: a neutral surface, a semantic dot, 180 ms fade and a 6 px
    /// rise in, a 200 ms fade out before it goes.
    pub(super) fn draw_toast(&mut self, ctx: &egui::Context) {
        let Some(toast) = &self.toast else { return };
        let elapsed = toast.at.elapsed().as_secs_f64();
        if elapsed > TOAST_TTL {
            self.toast = None;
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

    pub(super) fn draw_export_dialog(&mut self, ctx: &egui::Context) {
        let p = Palette::of(ctx);
        let source_video = self
            .source_info()
            .map(|s| s.path.clone())
            .unwrap_or_default();
        let geometry_summary = crate::ui::export::geometry_summary(
            self.geometry_obs_count,
            self.geometry_mask_count,
            self.suppressions.len(),
        );
        // Each exclusion names its object (with the class, for the class dot).
        let exclusions: Vec<crate::ui::export::ExclusionLine> = self
            .suppressions
            .iter()
            .map(|s| {
                let track = self.tracks.iter().find(|t| t.id == s.track);
                let class_name = track
                    .map(|t| self.class_map.name(t.class).unwrap_or("object"))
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
            project: self.project.as_ref(),
            source_video,
            settings: &self.model_settings,
            stale: &self.stale,
            retrack_in_flight: !self.updating_spans.is_empty(),
            geometry_summary: &geometry_summary,
            exclusions: &exclusions,
        };
        let mut dialog = std::mem::take(&mut self.export_dialog);
        let action = crate::ui::export::show(ctx, &mut dialog, &p, &cx);
        self.export_dialog = dialog;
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
                if let Some(first) = self.stale.iter().min_by_key(|s| s.from) {
                    self.selected = Some(first.track);
                    self.dock.sync_defaults(first.from.0);
                    self.set_playhead(first.from.0);
                    self.reveal_selected_lane();
                }
            }
            None => {}
        }
    }
}
