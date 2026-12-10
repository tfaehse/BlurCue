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
            if self.peek_active {
                self.peek_active = false;
                self.preview_redaction = !self.preview_redaction;
                self.requested_image = None;
            }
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
            if self.peek_active {
                self.peek_active = false;
                self.preview_redaction = !self.preview_redaction;
                self.requested_image = None;
            }
            return;
        }

        // Hold-to-Peek (`\`): temporarily flip raw/redacted preview while held.
        let backslash_down = ctx.input(|i| i.key_down(Key::Backslash) && !i.modifiers.command);
        if backslash_down != self.peek_active {
            self.peek_active = backslash_down;
            self.preview_redaction = !self.preview_redaction;
            self.requested_image = None;
        }

        // Read all inputs in one immutable pass, then mutate.
        let (
            space,
            right,
            left,
            up,
            down,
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
            n,
            question,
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
            alt,
        ) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::ArrowDown),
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
                i.key_pressed(Key::N),
                i.key_pressed(Key::Questionmark)
                    || (i.key_pressed(Key::Slash) && i.modifiers.shift),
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
                i.modifiers.alt,
            )
        });
        if space {
            self.toggle_play();
        }
        // Precision nudging: Alt+Arrows moves the selected box by 1 px
        // (Shift+Alt+Arrows by 5 px) on the displayed frame.
        if alt && !cmd && (left || right || up || down) {
            if let Some(track) = self.selected {
                let frame = self.edit_frame();
                if let Some(obs) = self
                    .observations_here()
                    .iter()
                    .find(|o| o.track == track)
                    .cloned()
                {
                    let (dw, dh) = self
                        .source_info()
                        .map(|s| {
                            (
                                s.display_width.max(1) as f32,
                                s.display_height.max(1) as f32,
                            )
                        })
                        .unwrap_or((1920.0, 1080.0));
                    let px_step = if shift { 5.0 } else { 1.0 };
                    let dx = ((right as i32 - left as i32) as f32) * px_step / dw;
                    let dy = ((down as i32 - up as i32) as f32) * px_step / dh;
                    let nx = (obs.rect.x + dx).clamp(0.0, (1.0 - obs.rect.w).max(0.0));
                    let ny = (obs.rect.y + dy).clamp(0.0, (1.0 - obs.rect.h).max(0.0));
                    if let Ok(rect) = NormalizedRect::new(nx, ny, obs.rect.w, obs.rect.h) {
                        self.commit_edit(
                            EditCommand::SetObservationRect { track, frame, rect },
                            "Box nudged",
                        );
                    }
                }
            }
        } else {
            if right || period {
                self.step(if shift && right { 10 } else { 1 });
            }
            if left || (comma && !cmd) {
                self.step(if shift && left { -10 } else { -1 });
            }
        }
        // N / Shift+N: jump to next/previous stale span (or object entrance).
        if n && !cmd {
            self.jump_issue(!shift);
        }
        // ?: open the keyboard shortcuts cheatsheet.
        if question && !cmd {
            self.show_shortcuts = true;
            self.push_dialog(OwnedDialog::Shortcuts, self.ctx_focus());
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
                let at = self.edit_frame().index;
                let span = FrameSpan::new(at, at);
                self.commit_edit(EditCommand::SuppressSpan { track, span }, "Frame excluded");
            }
        }
        // R: quick toggle Redaction preview (verify blur coverage).
        if r && !cmd {
            self.preview_redaction = !self.preview_redaction;
            self.requested_image = None;
        }
        // H: quick toggle Boxes overlay (client-side painter flag; no re-decode).
        if h && !cmd {
            self.show_overlays = !self.show_overlays;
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
            OwnedDialog::OverlayPreview => self.overlay_preview.is_some(),
            OwnedDialog::Relink => self.relink.is_some(),
            OwnedDialog::Diagnostics => self.show_diagnostics,
            OwnedDialog::Shortcuts => self.show_shortcuts,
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
            OwnedDialog::OverlayPreview => self.overlay_preview = None,
            OwnedDialog::Relink => self.relink = None,
            OwnedDialog::Diagnostics => self.show_diagnostics = false,
            OwnedDialog::Shortcuts => self.show_shortcuts = false,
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
                        if !self.recent_projects.is_empty() {
                            let recents = self.recent_projects.clone();
                            ui.menu_button("Open recent", |ui| {
                                for path in &recents {
                                    let name = path
                                        .file_name()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| path.display().to_string());
                                    if ui
                                        .button(name)
                                        .on_hover_text(path.display().to_string())
                                        .clicked()
                                    {
                                        self.open_project_at(path);
                                        ui.close();
                                    }
                                }
                                ui.separator();
                                if ui.button("Clear recent").clicked() {
                                    self.clear_recent_projects();
                                    ui.close();
                                }
                            });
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
                        if item(ui, "Find burned-in text…", String::new()) {
                            self.start_overlay_scan();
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
                    ui.menu_button("Edit", |ui| {
                        let has_doc = self.project.is_some();
                        let has_sel = self.selected.is_some();
                        if ui
                            .add_enabled(
                                has_doc,
                                egui::Button::new("Undo").shortcut_text(key(cmd, egui::Key::Z)),
                            )
                            .clicked()
                        {
                            self.undo();
                            ui.close();
                        }
                        if ui
                            .add_enabled(
                                has_doc,
                                egui::Button::new("Redo")
                                    .shortcut_text(key(cmd | egui::Modifiers::SHIFT, egui::Key::Z)),
                            )
                            .clicked()
                        {
                            self.redo();
                            ui.close();
                        }
                        ui.separator();
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new("Exclude object on current frame")
                                    .shortcut_text(key(egui::Modifiers::NONE, egui::Key::O)),
                            )
                            .clicked()
                        {
                            if let Some(track) = self.selected {
                                let at = self.edit_frame().index;
                                let span = FrameSpan::new(at, at);
                                self.commit_edit(
                                    EditCommand::SuppressSpan { track, span },
                                    "Frame excluded",
                                );
                            }
                            ui.close();
                        }
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new("Keep object unblurred (whole clip)"),
                            )
                            .clicked()
                        {
                            if let Some(track) = self.selected {
                                self.apply_dock_action(DockAction::ExcludeWholeTrack(track));
                            }
                            ui.close();
                        }
                        ui.separator();
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new("Delete box on current frame")
                                    .shortcut_text(key(egui::Modifiers::NONE, egui::Key::Delete)),
                            )
                            .clicked()
                        {
                            if let Some(track) = self.selected {
                                let frame = self.edit_frame();
                                self.commit_edit(
                                    EditCommand::DeleteObservation { track, frame },
                                    "Box removed",
                                );
                            }
                            ui.close();
                        }
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new("Delete entire object")
                                    .shortcut_text(key(egui::Modifiers::SHIFT, egui::Key::Delete)),
                            )
                            .clicked()
                        {
                            if let Some(track) = self.selected {
                                self.commit_edit(
                                    EditCommand::DeleteTrack { track },
                                    "Object deleted",
                                );
                                self.selected = None;
                            }
                            ui.close();
                        }
                        ui.separator();
                        if item(ui, "Keyboard shortcuts…", "?".into()) {
                            self.show_shortcuts = true;
                            self.push_dialog(OwnedDialog::Shortcuts, self.ctx_focus());
                            ui.close();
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
        self.export_dialog.also_save_project = settings.engine.export.also_save_project;
        self.export_dialog.project_output = String::new();
        self.export_dialog.effect = settings.engine.render.effect;
        self.export_dialog.blur_radius_px = settings.engine.render.blur_radius_px;
        self.export_dialog.pixelate_block_px = settings.engine.render.pixelate_block_px;
        self.export_dialog.crf = settings.engine.export.video_crf;
        self.export_dialog.strip_audio = settings.engine.export.strip_audio;
        // The saved requested device is the export dialog's default (the
        // dialog keeps its own per-export override).
        self.export_dialog.device = settings.preferences.device;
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
                self.record_recent_project(&project_path);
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
}
