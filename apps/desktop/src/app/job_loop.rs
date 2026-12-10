use super::*;

impl BlurCueApp {
    // -----------------------------------------------------------------------
    // Async draining (images + jobs) — never blocks
    // -----------------------------------------------------------------------

    /// Apply a canvas edit; if the frame is still decoding, hold it until
    /// the requested pixels arrive (deferred-draw rule) instead of binding
    /// to a frame the user is no longer looking at. Returns the ack on
    /// immediate success (None when queued or failed).
    pub(super) fn commit_canvas_edit(
        &mut self,
        cmd: EditCommand,
        describe: &'static str,
    ) -> Option<EditAck> {
        if self.playback.decoding && self.playback.requested_image.is_some() {
            let target = frame_key_at(self.playback.playhead);
            self.playback.pending_canvas_edit = Some((target, cmd, describe));
            self.toast(
                "The edit is queued until the frame is displayed",
                ToastKind::Info,
            );
            return None;
        }
        self.commit_edit(cmd, describe)
    }

    pub(super) fn pump_images(&mut self, ctx: &egui::Context) {
        // Frame display needs a working image path (mock bridge or, once it
        // lands, the engine preview facade).
        if !self.bridge.images_available() {
            self.playback.decoding = false;
            self.playback.requested_image = None;
            return;
        }
        // Issue a request when the desired (frame, kind) changed.
        if let Some(desired) = self.desired_image() {
            if self.playback.requested_image != Some(desired) {
                self.playback.image_tag += 1;
                self.bridge
                    .request_image(desired.0, desired.1, self.playback.image_tag);
                self.playback.requested_image = Some(desired);
                self.playback.decoding = true;
            }
        } else {
            self.playback.requested_image = None;
        }
        // Drain replies; only a reply answering the LATEST tag, for the
        // CURRENT frame, from the CURRENT document, may paint. Composited
        // previews resolved at an older revision are stale after an edit and
        // dropped as well (raw frames are revision-independent).
        while let Some(reply) = self.bridge.poll_image() {
            // Thumbnail replies bypass the display stale-protection: they
            // are matched by slot + document identity, not display tag.
            if let blurcue_engine::runtime::ImageKind::Thumbnail { slot } = reply.kind {
                let doc_id = self.doc.document_id();
                if doc_id != Some(reply.document_id.as_str()) {
                    continue;
                }
                if reply.error.is_none() && !reply.pixels.is_empty() {
                    self.selection.timeline.thumbs.provide(
                        slot,
                        crate::ui::thumbnails::ThumbPixels {
                            rgb: reply.pixels,
                            width: reply.width,
                            height: reply.height,
                        },
                    );
                } else {
                    self.selection.timeline.thumbs.mark_unavailable(slot);
                }
                continue;
            }
            let latest = self.desired_image();
            let head = self.bridge.head_revision().map(|r| r.0).unwrap_or(0);
            let doc_id = self.doc.project.as_ref().map(|p| p.document_id.clone());
            let ok = latest
                .map(|(key, kind)| {
                    accept_image_reply(self.playback.image_tag, key, &reply)
                        && doc_id.as_deref() == Some(reply.document_id.as_str())
                        && (kind == ImageKind::Raw || reply.document_revision >= head)
                })
                .unwrap_or(false);
            if ok {
                self.playback.decoding = false;
                if let Some(err) = reply.error {
                    self.playback.texture = None;
                    self.toast(
                        format!("Frame {}: {err}", reply.key.index.0),
                        ToastKind::Warn,
                    );
                } else {
                    // The pixels on screen are now authoritative for edits.
                    self.playback.displayed_frame = Some(reply.key);
                    self.apply_texture(ctx, &reply);
                }
            }
        }
        // A gesture that completed mid-seek stays queued while the target
        // frame is still decoding; once displayed, commit it. Only drop if
        // the user actually navigated away to a different frame.
        if let Some((target, _, _)) = &self.playback.pending_canvas_edit {
            let target = *target;
            if frame_key_at(self.playback.playhead) != target {
                self.playback.pending_canvas_edit = None;
                self.toast(
                    "The edit was discarded because you moved to another frame",
                    ToastKind::Warn,
                );
            } else if !self.playback.decoding && self.playback.displayed_frame == Some(target) {
                if let Some((_, cmd, describe)) = self.playback.pending_canvas_edit.take() {
                    self.commit_edit(cmd, describe);
                }
            }
        }
        // Nothing pending anymore (e.g. project closed): clear decode state.
        if self.playback.requested_image.is_none() {
            self.playback.decoding = false;
        }
    }

    pub(super) fn apply_texture(
        &mut self,
        ctx: &egui::Context,
        reply: &blurcue_engine::runtime::ImageReply,
    ) {
        let image = egui::ColorImage::from_rgb(
            [reply.width as usize, reply.height as usize],
            &reply.pixels,
        );
        match &mut self.playback.texture {
            Some(tex) => tex.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.playback.texture =
                    Some(ctx.load_texture("source-frame", image, egui::TextureOptions::LINEAR));
            }
        }
        if let Some(info) = self.doc.project.as_mut() {
            // Cache the actual decoded dimensions (display space).
            info.source.display_width = reply.width;
            info.source.display_height = reply.height;
        }
    }

    pub(super) fn pump_jobs(&mut self) {
        // Jobs the bridge itself started (frame-index pass) register once so
        // their events drain through the same bookkeeping.
        for (id, kind, label) in self.bridge.bridge_started_jobs() {
            if self.jobs.known.insert(id) {
                self.jobs.push_started(JobRecord::started(
                    id,
                    kind,
                    label,
                    None,
                    self.doc.project_label(),
                ));
            }
        }
        for id in self.jobs.running_ids() {
            while let Some(event) = self.bridge.poll_job_event(id) {
                self.handle_job_event(id, event);
            }
        }
        self.jobs.retire_finished();
    }

    pub(super) fn handle_job_event(&mut self, id: u64, event: JobEventUi) {
        match event {
            JobEventUi::Progress {
                completed,
                total,
                stage,
                ..
            } => {
                if let Some(job) = self.jobs.active.iter_mut().find(|j| j.id == id) {
                    job.completed = completed;
                    job.total = total;
                    job.stage = stage;
                }
                if self.dialogs.export_dialog.running_job == Some(id) {
                    self.dialogs.export_dialog.progress_completed = completed;
                    self.dialogs.export_dialog.progress_total = total;
                }
            }
            // Bridge-internal staged-analysis handoff: consumed by the real
            // bridge's poll loop; the UI never sees it.
            JobEventUi::StagedReady { .. } => {}
            JobEventUi::OverlaysFound {
                job: _,
                document_id,
                regions,
            } => {
                // Regions describe the source video, not a revision: only a
                // document switch invalidates them.
                if self.doc.document_id() != Some(document_id.as_str()) {
                    return;
                }
                if regions.is_empty() {
                    self.toast(
                        "No burned-in text found (overlays are only detected in moving footage)",
                        ToastKind::Info,
                    );
                    return;
                }
                self.push_dialog(OwnedDialog::OverlayPreview, self.ctx_focus());
                self.dialogs.overlay_preview = Some(OverlayPreviewState {
                    chosen: vec![true; regions.len()],
                    regions,
                    document_id,
                });
            }
            // Engine-internal raw editor results never surface here.
            JobEventUi::EditorRaw(_) => {}
            // A snap / walk / retrack / both-direction run settled in the
            // engine (pin-checked and, when current, committed as one
            // undoable edit): present it.
            JobEventUi::EditorResult { result, .. } => self.present_editor_result(id, result),
            // Refine-to-mask probe: open the explicit preview; nothing is
            // applied until the user accepts.
            JobEventUi::MaskReady {
                job: _,
                document_id,
                base_revision,
                track,
                frame,
                candidate,
            } => {
                if !self.doc.result_pin_matches(&document_id, base_revision) {
                    log::info!("late mask probe dropped (document moved)");
                    return;
                }
                let box_rect = self
                    .bridge
                    .observations_at(frame)
                    .ok()
                    .and_then(|rows| rows.into_iter().find(|o| o.track == track))
                    .map(|o| o.rect)
                    .unwrap_or_default();
                self.push_dialog(OwnedDialog::MaskPreview, self.ctx_focus());
                self.dialogs.mask_preview = Some(MaskPreviewState {
                    track,
                    frame,
                    box_rect,
                    candidate,
                    document_id,
                    base_revision,
                    // The silhouette texture builds lazily on first paint
                    // (the job-drain path has no egui context).
                    overlay_texture: None,
                });
            }
            JobEventUi::Terminal { outcome, .. } => {
                let kind = self.jobs.finish(id, &outcome);
                let was_analysis = kind == Some(JobKindUi::Analyze);
                // A snap job that failed keeps the drawn box (the drawn box
                // is the committed geometry; snap is an optimization).
                if kind == Some(JobKindUi::MaskRefine) {
                    self.jobs.clear_updating_span(id);
                    if let JobOutcomeUi::Failed(msg) = &outcome {
                        // Snap/refine failures explain themselves: empty
                        // mask → the box is kept by rule.
                        if !msg.contains("empty mask") {
                            self.toast(
                                format!("The box was kept: snapping failed ({msg})"),
                                ToastKind::Warn,
                            );
                        } else {
                            self.toast("The mask was empty, so the box was kept", ToastKind::Info);
                        }
                    }
                }
                if kind == Some(JobKindUi::Propagation)
                    && !matches!(outcome, JobOutcomeUi::Completed(_))
                {
                    // A cancelled or failed span retrack must never silently
                    // leave stale coverage: the dependent rows stay flagged
                    // stale in the document (persisted), the timeline keeps
                    // them hatched, and a reviewed export refuses the exact
                    // range until a retrack lands or the edit is undone.
                    let range = self
                        .jobs
                        .updating_spans
                        .iter()
                        .find(|(_, j, _)| *j == id)
                        .map(|(t, _, (lo, hi))| format!("Object #{}, frames {}–{}", t.0, lo, hi));
                    self.jobs.clear_updating_span(id);
                    if let JobOutcomeUi::Cancelled = outcome {
                        if let Some(range) = range {
                            self.toast(
                                format!("Retrack cancelled. {range} stays flagged"),
                                ToastKind::Warn,
                            );
                        }
                    }
                }
                if self.dialogs.export_dialog.running_job == Some(id) {
                    self.dialogs.export_dialog.running_job = None;
                    self.dialogs.export_dialog.started_at = None;
                    match &outcome {
                        JobOutcomeUi::Completed(receipt) => {
                            // The Activity strip's Reveal file uses the real
                            // output path from the receipt.
                            if let Some(job) = self.jobs.active.iter_mut().find(|j| j.id == id) {
                                job.output = receipt.outputs.first().map(|p| p.to_path_buf());
                            }
                            self.dialogs.export_dialog.receipt = Some(receipt.clone());
                        }
                        JobOutcomeUi::Cancelled => {
                            self.dialogs.export_dialog.error =
                                Some("cancelled — partial output discarded".into());
                        }
                        JobOutcomeUi::Failed(msg) => {
                            self.dialogs.export_dialog.error = Some(msg.clone());
                        }
                    }
                } else if kind == Some(JobKindUi::Indexing) {
                    // The frame-index pass reports through the same jobs
                    // system; a clean completion RECEDES into the Activity
                    // strip with no toast: indexing is routine bookkeeping
                    // the operator never has to acknowledge. Failures and
                    // repairs still speak, via poll_index in `update`.
                } else if was_analysis {
                    // The analysis FIRST SCREEN owns the outcome (distinct
                    // completed / failed / cancelled panels) — no generic
                    // terminal toast here.
                    match &outcome {
                        JobOutcomeUi::Completed(_) => {}
                        JobOutcomeUi::Cancelled => log::info!("[jobs] {id} cancelled"),
                        JobOutcomeUi::Failed(msg) => log::warn!("[jobs] {id} failed: {msg}"),
                    }
                } else if kind != Some(JobKindUi::MaskRefine) {
                    // The snap flow communicates through its own dialog; no
                    // generic terminal toast for it.
                    match &outcome {
                        JobOutcomeUi::Completed(receipt) => self.toast(
                            format!(
                                "{} finished: {} — {}",
                                receipt.kind.as_str(),
                                crate::ui::export::count(receipt.frames_written, "frame", "frames"),
                                receipt
                                    .outputs
                                    .first()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_default()
                            ),
                            ToastKind::Info,
                        ),
                        JobOutcomeUi::Cancelled => {
                            log::info!("[jobs] {id} cancelled");
                            self.toast("Job cancelled", ToastKind::Warn);
                        }
                        JobOutcomeUi::Failed(msg) => {
                            log::warn!("[jobs] {id} failed: {msg}");
                            self.toast(format!("Job failed: {msg}"), ToastKind::Error);
                        }
                    }
                }
                // ONE-PROJECT ANALYSIS: the analysis published its staged
                // generation into the SAME open document (the bridge performs
                // the atomic publish while draining this job's Terminal). The
                // document-reloaded flag drives the full cache refresh in
                // update(); a stale or failed analysis reports through the
                // outcome message above and keeps the prior generation.
                if was_analysis {
                    self.refresh();
                    // The FIRST SCREEN after Auto-annotate (the approved
                    // concept's overview): the redacted result with Export
                    // video as the primary action, "Edit annotations" one
                    // click away, the track bar and scrub slider staying
                    // put. Failure and cancellation land on their own
                    // distinct panels; the zero-detection wording comes
                    // from the enabled detection classes.
                    self.jobs.analysis_result = Some(match &outcome {
                        JobOutcomeUi::Completed(_) => crate::ui::dock::ResultOutcome::Succeeded,
                        JobOutcomeUi::Cancelled => crate::ui::dock::ResultOutcome::Cancelled,
                        JobOutcomeUi::Failed(msg) => {
                            crate::ui::dock::ResultOutcome::Failed(msg.clone())
                        }
                    });
                    if matches!(outcome, JobOutcomeUi::Completed(_)) {
                        // Show the rendered result (the operator can toggle
                        // back to the raw frame at any time).
                        self.playback.preview_redaction = true;
                        self.playback.requested_image = None;
                    }
                    self.selection.result_mode = true;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Jobs started from UI
    // -----------------------------------------------------------------------

    pub(super) fn start_export(&mut self, request: ExportRequest) {
        // Revalidate identity at Start: the head may have moved while the
        // dialog was open. The revision shown in the preflight IS the one
        // exported (the engine pins the saved head when the job starts);
        // a moved head is surfaced before the export is authorized.
        let current_head = self
            .doc
            .project
            .as_ref()
            .map(|p| p.head_revision.0)
            .unwrap_or(0);
        if self.dialogs.export_dialog.revision_moved.is_none()
            && self.dialogs.export_dialog.preflight_revision != current_head
        {
            self.dialogs.export_dialog.revision_moved = Some(current_head);
            self.dialogs.export_dialog.preflight_revision = current_head;
            self.toast(
                format!(
                    "The document moved to revision {current_head}. Start exports that revision; press Start again"
                ),
                ToastKind::Warn,
            );
            return;
        }
        match request.mode {
            ExportMode::Reviewed => {
                // Finish valid pending work first: a retrack in flight would
                // pin the pre-recompute revision. The engine refuses stale
                // ranges outright; this names them before the job starts.
                if !self.jobs.updating_spans.is_empty() {
                    let ranges = self
                        .jobs
                        .updating_spans
                        .iter()
                        .map(|(t, _, (lo, hi))| {
                            if lo == hi {
                                format!("Object #{}, frame {}", t.0, lo)
                            } else {
                                format!("Object #{}, frames {}–{}", t.0, lo, hi)
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    self.toast(
                        format!(
                            "Export blocked: a retrack is running on {ranges}. Wait for it or cancel it"
                        ),
                        ToastKind::Warn,
                    );
                    return;
                }
                if !self.doc.stale.is_empty() {
                    self.toast(
                        format!(
                            "Export blocked: stale coverage on {}",
                            blurcue_engine::pipeline::render::format_stale_ranges(&self.doc.stale)
                        ),
                        ToastKind::Warn,
                    );
                    return;
                }
                let opts = ReviewedExportUi {
                    project_path: self
                        .doc
                        .project
                        .as_ref()
                        .map(|p| p.path.clone())
                        .unwrap_or_else(|| std::path::PathBuf::from(&request.output_video)),
                    output_video: request.output_video.clone(),
                    settings: request.settings.clone(),
                };
                match self.bridge.start_reviewed_export(opts) {
                    Ok(id) => self.register_job(id, JobKindUi::Render, request),
                    Err(e) => {
                        self.toast(format!("The export could not start: {e}"), ToastKind::Error)
                    }
                }
            }
            ExportMode::Direct => {
                let opts = DirectExportUi {
                    source_video: self
                        .doc
                        .source_info()
                        .map(|s| s.path.clone())
                        .unwrap_or_default(),
                    output_video: request.output_video.clone(),
                    also_save_project: request.also_save_project,
                    project_output: request.project_output.clone(),
                    settings: request.settings.clone(),
                    device: request.device,
                };
                match self.bridge.start_direct_export(opts) {
                    Ok(id) => self.register_job(id, JobKindUi::DirectExport, request),
                    Err(e) => {
                        self.toast(format!("The export could not start: {e}"), ToastKind::Error)
                    }
                }
            }
        }
        // Freeze the dialog state for the running job. The receipt label
        // binds the finished export to the exact project + revision it
        // consumed (a receipt outlives its dialog and still says what it
        // exported).
        self.dialogs.export_dialog.running_job = self.jobs.active.last().map(|j| j.id);
        self.dialogs.export_dialog.started_at = Some(std::time::Instant::now());
        self.dialogs.export_dialog.receipt = None;
        self.dialogs.export_dialog.error = None;
        self.dialogs.export_dialog.progress_completed = 0;
        self.dialogs.export_dialog.progress_total = Some(self.frame_count());
        self.dialogs.export_dialog.receipt_label = Some(format!(
            "{} at saved rev {}",
            self.doc.project_label().unwrap_or_else(|| "project".into()),
            current_head
        ));
    }

    pub(super) fn register_job(&mut self, id: u64, kind: JobKindUi, request: ExportRequest) {
        self.jobs.known.insert(id);
        self.jobs.push_started(JobRecord::started(
            id,
            kind,
            request.output_video.display().to_string(),
            Some(self.frame_count()),
            self.doc.project_label(),
        ));
    }

    /// One-click batch refinement of every unmasked box observation into an
    /// accepted mask (pack-gated on segmentation; progress in the job strip).
    /// Scan the open video for burned-in on-screen text (dashcam date,
    /// speed, GPS). Model-free: no packs needed.
    pub(super) fn start_overlay_scan(&mut self) {
        match self.bridge.start_overlay_scan() {
            Ok(id) => {
                self.jobs.known.insert(id);
                self.jobs.push_started(JobRecord::started(
                    id,
                    JobKindUi::OverlayScan,
                    "Find burned-in text".into(),
                    None,
                    self.doc.project_label(),
                ));
            }
            Err(e) => self.toast(
                format!("Could not look for burned-in text: {e}"),
                ToastKind::Error,
            ),
        }
    }

    pub(super) fn start_mask_batch(&mut self) {
        let caps = self.bridge.capabilities();
        if !caps.segmentation.available {
            let missing = Self::missing_packs_for_session(
                &caps,
                false,
                false,
                true,
                self.jobs.delivery.tracking_base_declined,
            );
            if !missing.is_empty() {
                self.defer_for_packs(
                    "Refine all boxes to masks",
                    missing,
                    crate::ui::model_delivery::PendingIntent::MaskBatch,
                );
                return;
            }
        }
        match self.bridge.start_mask_batch() {
            Ok(id) => {
                self.jobs.known.insert(id);
                self.jobs.push_started(JobRecord::started(
                    id,
                    JobKindUi::MaskBatch,
                    "Refine all boxes to masks".into(),
                    None,
                    self.doc.project_label(),
                ));
                self.toast("Batch mask refinement started", ToastKind::Info);
            }
            Err(e) => self.toast(
                format!("Batch mask refinement failed: {e}"),
                ToastKind::Error,
            ),
        }
    }

    pub(super) fn start_analysis(&mut self) {
        // Derive the requirement from the job configuration: automatic
        // annotation needs the detector AND the tracking pack.
        let caps = self.bridge.capabilities();
        let det_variant = self.bridge.settings().engine.detector.variant;
        let missing = Self::missing_packs_for_session_with_detector(
            &caps,
            true,
            true,
            false,
            self.jobs.delivery.tracking_base_declined,
            det_variant,
        );
        if !missing.is_empty() {
            self.defer_for_packs(
                "Auto-annotate",
                missing,
                crate::ui::model_delivery::PendingIntent::Analysis,
            );
            return;
        }
        match self.bridge.start_analysis() {
            Ok(id) => {
                // A new run retires the previous result panel (its outcome
                // is superseded the moment this job publishes).
                self.jobs.analysis_result = None;
                self.jobs.known.insert(id);
                self.jobs.push_started(JobRecord::started(
                    id,
                    JobKindUi::Analyze,
                    "Auto-annotate".into(),
                    Some(self.frame_count()),
                    self.doc.project_label(),
                ));
                self.toast("Auto-annotate started", ToastKind::Info);
            }
            Err(e) => self.toast(format!("Auto-annotate failed: {e}"), ToastKind::Error),
        }
    }

    // -----------------------------------------------------------------------
    // Document open/create/save-as
    // -----------------------------------------------------------------------

    pub(super) fn open_project_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("BlurCue project", crate::ui::PROJECT_EXTENSIONS)
            .add_filter("All files", &["*"])
            .pick_file()
        {
            self.open_project_at(&path);
        }
    }

    /// Open the project at `path` (menu flow and the startup CLI argument).
    pub(super) fn open_project_at(&mut self, path: &std::path::Path) {
        match self.bridge.open_project(path) {
            Ok(info) => {
                self.record_recent_project(path);
                self.reset_view_state();
                let hdr = info.source.hdr_tone_mapped;
                self.doc.project = Some(info);
                self.refresh();
                if hdr {
                    self.toast(
                        format!(
                            "Opened {}. {}",
                            path.display(),
                            crate::ui::export::HDR_NOTICE
                        ),
                        ToastKind::Warn,
                    );
                } else {
                    self.toast(format!("Opened {}", path.display()), ToastKind::Info);
                }
                self.check_source_fingerprint();
            }
            Err(e) => self.toast(format!("Could not open: {e}"), ToastKind::Error),
        }
    }

    /// Fingerprint-checked relink: after a successful open, probe the stored
    /// source. A mismatch or unreadable file opens the relink dialog — the
    /// recorded path is never silently replaced.
    pub(super) fn check_source_fingerprint(&mut self) {
        let Some(info) = self.doc.project.as_ref() else {
            return;
        };
        let stored = crate::ui::relink::StoredSource {
            path: info.source.path.clone(),
            fingerprint: info.source.fingerprint.clone(),
        };
        match self.bridge.probe_fingerprint(&stored.path) {
            Ok(fp) if fp == stored.fingerprint => {} // fine
            Ok(fp) => {
                let mut d = crate::ui::relink::RelinkDialog::missing(stored.clone());
                d.set_candidate_result(
                    crate::ui::relink::Candidate {
                        path: stored.path.clone(),
                        fingerprint: Some(fp),
                    },
                    None,
                );
                self.push_dialog(OwnedDialog::Relink, self.ctx_focus());
                self.dialogs.relink = Some(d);
            }
            Err(e) => {
                let mut d = crate::ui::relink::RelinkDialog::missing(stored.clone());
                d.set_candidate_result(
                    crate::ui::relink::Candidate {
                        path: stored.path.clone(),
                        fingerprint: None,
                    },
                    Some(e.to_string()),
                );
                self.push_dialog(OwnedDialog::Relink, self.ctx_focus());
                self.dialogs.relink = Some(d);
            }
        }
    }

    /// Relink decision handling (H-RELINK). A verified relink restores the
    /// source; an unverified relink requires the dialog's explicit mismatch
    /// confirmation and updates the recorded fingerprint.
    pub(super) fn handle_relink(&mut self, ctx: &egui::Context) {
        let Some(dialog) = self.dialogs.relink.as_mut() else {
            return;
        };
        let Some(action) = crate::ui::relink::show_relink_dialog(ctx, dialog) else {
            return;
        };
        match action {
            crate::ui::relink::RelinkAction::ProbeCandidate(path) => {
                let fp = self.bridge.probe_fingerprint(&path);
                if let Some(d) = self.dialogs.relink.as_mut() {
                    d.set_candidate_result(
                        crate::ui::relink::Candidate {
                            fingerprint: fp.as_ref().ok().cloned(),
                            path,
                        },
                        fp.err().map(|e| e.to_string()),
                    );
                }
            }
            crate::ui::relink::RelinkAction::RelinkVerified(path) => {
                // The fingerprint already verified against the record; the
                // engine re-verifies with the stored value.
                let stored = self
                    .dialogs
                    .relink
                    .as_ref()
                    .map(|d| d.stored.fingerprint.clone());
                match self.bridge.relink_source(&path, stored.as_deref(), false) {
                    Ok(_) => {
                        self.dialogs.relink = None;
                        self.refresh();
                        self.toast("Source relinked. The file is the same", ToastKind::Info);
                    }
                    Err(e) => self.toast(format!("Relink failed: {e}"), ToastKind::Error),
                }
            }
            crate::ui::relink::RelinkAction::RelinkUnverified(path) => {
                let cand = self
                    .dialogs
                    .relink
                    .as_ref()
                    .and_then(|d| d.candidate.clone());
                let Some(cand) = cand else {
                    return;
                };
                match self
                    .bridge
                    .relink_source(&path, cand.fingerprint.as_deref(), true)
                {
                    Ok(_) => {
                        self.dialogs.relink = None;
                        self.refresh();
                        self.toast(
                            "Source relinked to a different file. The recorded fingerprint was updated",
                            ToastKind::Warn,
                        );
                    }
                    Err(e) => self.toast(format!("Relink failed: {e}"), ToastKind::Error),
                }
            }
            crate::ui::relink::RelinkAction::Cancel => {
                self.dialogs.relink = None;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Model delivery: combined requests, progress, deferred actions
    // -----------------------------------------------------------------------

    /// The catalog packs this action requires that are currently absent.
    /// Requirements derive from the actual job configuration, not a fixed
    /// list.
    pub(super) fn missing_packs_for(
        caps: &blurcue_engine::runtime::CapabilitiesUi,
        need_detection: bool,
        need_tracking: bool,
        need_segmentation: bool,
    ) -> Vec<crate::ui::model_delivery::RequestedPack> {
        Self::missing_packs_for_session_with_detector(
            caps,
            need_detection,
            need_tracking,
            need_segmentation,
            false,
            blurcue_engine::runtime::DetectorVariantUi::Auto,
        )
    }

    /// `tracking_base_declined` suppresses the one-time UETrack-B request
    /// after the user chose to keep working with the installed fallback.
    pub(super) fn missing_packs_for_session(
        caps: &blurcue_engine::runtime::CapabilitiesUi,
        need_detection: bool,
        need_tracking: bool,
        need_segmentation: bool,
        tracking_base_declined: bool,
    ) -> Vec<crate::ui::model_delivery::RequestedPack> {
        Self::missing_packs_for_session_with_detector(
            caps,
            need_detection,
            need_tracking,
            need_segmentation,
            tracking_base_declined,
            blurcue_engine::runtime::DetectorVariantUi::Auto,
        )
    }

    pub(super) fn missing_packs_for_session_with_detector(
        caps: &blurcue_engine::runtime::CapabilitiesUi,
        need_detection: bool,
        need_tracking: bool,
        need_segmentation: bool,
        tracking_base_declined: bool,
        detector_variant: blurcue_engine::runtime::DetectorVariantUi,
    ) -> Vec<crate::ui::model_delivery::RequestedPack> {
        let mut missing = Vec::new();
        let det_pack_id = detector_variant.catalog_pack_id();
        let detector_current = caps.detector_available
            && match detector_variant {
                blurcue_engine::runtime::DetectorVariantUi::Auto => {
                    crate::ui::model_delivery::detector_matches_any_catalog(&caps.model_sha256)
                }
                _ => crate::ui::model_delivery::detector_matches_catalog_pack(
                    det_pack_id,
                    &caps.model_sha256,
                ),
            };
        if need_detection && !detector_current {
            if let Some(m) = crate::ui::model_delivery::catalog_pack_meta(det_pack_id) {
                missing.push(m);
            }
        }
        if need_tracking {
            // UETrack-B is the preferred variant: missing entirely → one
            // explicit request; only Small installed → one explicit request
            // with the installed fallback surfaced (never a silent default).
            let tracking_small_only = caps.tracking.available
                && caps
                    .tracking
                    .pack_revision
                    .as_deref()
                    .is_some_and(|r| r.starts_with("uetrack-s-"));
            if !caps.tracking.available {
                if let Some(m) = crate::ui::model_delivery::catalog_pack_meta("tracking-base") {
                    missing.push(m);
                }
            } else if tracking_small_only && !tracking_base_declined {
                if let Some(m) = crate::ui::model_delivery::catalog_pack_meta("tracking-base") {
                    missing.push(m.with_fallback(
                        "UETrack-S is installed - the action runs with it until \
                         UETrack-B is downloaded.",
                    ));
                }
            }
        }
        if need_segmentation && !caps.segmentation.available {
            if let Some(m) = crate::ui::model_delivery::catalog_pack_meta("segmentation") {
                missing.push(m);
            }
        }
        missing
    }

    /// Open the combined request for `missing`, deferring `intent` until the
    /// packs arrive. The context names the action in the dialog.
    pub(super) fn defer_for_packs(
        &mut self,
        context: &str,
        missing: Vec<crate::ui::model_delivery::RequestedPack>,
        intent: crate::ui::model_delivery::PendingIntent,
    ) {
        self.toast(
            format!(
                "{context} needs a model pack. Download or import it to continue ({})",
                intent.describe()
            ),
            ToastKind::Warn,
        );
        self.jobs.delivery.pending = Some(intent);
        self.jobs.delivery.request = Some(crate::ui::model_delivery::MissingPackRequest {
            context: context.to_owned(),
            packs: missing,
        });
    }

    /// Drain delivery events, refresh capabilities on completion, and resume
    /// the deferred action when its context still matches.
    pub(super) fn handle_delivery(&mut self, ctx: &egui::Context) {
        let mut installed: Vec<(String, String)> = Vec::new();
        let mut failed: Vec<(String, String, String)> = Vec::new();
        for event in self.bridge.poll_delivery_events() {
            match event {
                blurcue_engine::runtime::DeliveryEventUi::Started { pack_id } => {
                    log::info!("delivery started: {pack_id}");
                }
                blurcue_engine::runtime::DeliveryEventUi::Verifying { .. } => {}
                blurcue_engine::runtime::DeliveryEventUi::Installed {
                    pack_id, revision, ..
                } => {
                    self.refresh_capabilities();
                    installed.push((pack_id, revision));
                }
                blurcue_engine::runtime::DeliveryEventUi::Failed {
                    pack_id,
                    stage,
                    message,
                } => failed.push((pack_id, stage, message)),
                blurcue_engine::runtime::DeliveryEventUi::Cancelled { pack_id } => {
                    self.toast(
                        format!(
                            "{} download cancelled",
                            crate::ui::models::pack_title(&pack_id)
                        ),
                        ToastKind::Warn,
                    );
                }
            }
        }

        for (pack_id, revision) in installed {
            // Capabilities recompute against the freshly activated pack —
            // no restart. Warm sessions were reset by the bridge activation.
            self.refresh();
            let short = &revision[..12.min(revision.len())];
            self.toast(
                format!(
                    "{} installed (revision {short})",
                    crate::ui::models::pack_title(&pack_id)
                ),
                ToastKind::Info,
            );
            // Resume the pending action only when its context still matches
            // AND every pack the action needs has installed (the three
            // Installed events arrive in sequence — resuming on the first
            // would re-defer and lose the intent).
            if let Some(intent) = self.jobs.delivery.pending.clone() {
                let caps = self.bridge.capabilities();
                let (need_det, need_trk, need_seg) = match &intent {
                    crate::ui::model_delivery::PendingIntent::Analysis => (true, true, false),
                    crate::ui::model_delivery::PendingIntent::TrackWalk { .. }
                    | crate::ui::model_delivery::PendingIntent::TrackBoth { .. } => {
                        (false, true, false)
                    }
                    crate::ui::model_delivery::PendingIntent::BoxSnap { .. }
                    | crate::ui::model_delivery::PendingIntent::MaskRefine { .. }
                    | crate::ui::model_delivery::PendingIntent::MaskBatch => (false, false, true),
                };
                let satisfied = (!need_det || caps.detector_available)
                    && (!need_trk || caps.tracking.available)
                    && (!need_seg || caps.segmentation.available);
                if !satisfied {
                    continue; // keep the intent pending for the next event
                }
                self.jobs.delivery.pending = None;
                if self.pending_intent_still_valid(&intent) {
                    log::info!("delivery: resuming deferred action: {}", intent.describe());
                    self.resume_pending_intent(intent);
                } else {
                    self.jobs.delivery.pending = None;
                    self.toast(
                        "The video or the selected box changed during the download. \
                         Run the action again"
                            .to_owned(),
                        ToastKind::Warn,
                    );
                }
            }
            // All requested packs done → close the request window.
            if let Some(req) = &self.jobs.delivery.request {
                if req
                    .outstanding_ids(&self.bridge.delivery_statuses())
                    .is_empty()
                {
                    self.jobs.delivery.request = None;
                }
            }
        }
        for (pack_id, stage, message) in failed {
            self.toast(
                format!(
                    "{} download failed ({stage}): {message}",
                    crate::ui::models::pack_title(&pack_id)
                ),
                ToastKind::Error,
            );
        }

        // The request dialog + its actions.
        if let Some(mut request) = self.jobs.delivery.request.take() {
            let statuses = self.bridge.delivery_statuses();
            match crate::ui::model_delivery::show_missing_pack_dialog(ctx, &mut request, &statuses)
            {
                Some(crate::ui::model_delivery::RequestAction::Download(ids)) => {
                    let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
                    match self.bridge.request_pack_download(&id_refs) {
                        Ok(()) => self.toast(
                            format!(
                                "Downloading {}…",
                                crate::ui::export::count(ids.len(), "model pack", "model packs")
                            ),
                            ToastKind::Info,
                        ),
                        Err(e) => self.toast(
                            format!("The download could not start: {e}"),
                            ToastKind::Error,
                        ),
                    }
                    // Keep the window open to show progress.
                    self.jobs.delivery.request = Some(request);
                }
                Some(crate::ui::model_delivery::RequestAction::Import(pack_id)) => {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title(format!(
                            "Choose the verified {} pack folder",
                            crate::ui::models::pack_title(&pack_id)
                        ))
                        .pick_folder()
                    {
                        match self.bridge.import_pack_dir(&dir, &pack_id) {
                            Ok(caps) => {
                                self.cached_caps = caps;
                                self.toast(
                                    format!(
                                        "{} verified and installed",
                                        crate::ui::models::pack_title(&pack_id)
                                    ),
                                    ToastKind::Info,
                                );
                            }
                            Err(e) => self.toast(
                                format!(
                                    "{} could not be imported: {e}",
                                    crate::ui::models::pack_title(&pack_id)
                                ),
                                ToastKind::Error,
                            ),
                        }
                    }
                    self.jobs.delivery.request = Some(request);
                }
                Some(crate::ui::model_delivery::RequestAction::Cancel) => {
                    for s in statuses {
                        self.bridge.cancel_pack_download(&s.pack_id);
                    }
                    self.jobs.delivery.pending = None;
                    self.jobs.delivery.request = None;
                    self.toast(
                        "Download cancelled. Run the action again when you are ready",
                        ToastKind::Warn,
                    );
                }
                Some(crate::ui::model_delivery::RequestAction::KeepWaiting) => {
                    // Close; the pending intent stays and Model Settings
                    // still offers Download/Retry. A pure UETrack-B request
                    // (fallback note present) declined here is not repeated
                    // this session.
                    if request
                        .packs
                        .iter()
                        .all(|p| p.id == "tracking-base" && p.fallback_note.is_some())
                    {
                        self.jobs.delivery.tracking_base_declined = true;
                    }
                    self.jobs.delivery.request = None;
                }
                Some(crate::ui::model_delivery::RequestAction::ProceedWithFallback) => {
                    // Run the action now with the installed fallback pack
                    // (e.g. UETrack-S while UETrack-B is not downloaded).
                    self.jobs.delivery.request = None;
                    if let Some(intent) = self.jobs.delivery.pending.take() {
                        if self.pending_intent_still_valid(&intent) {
                            log::info!(
                                "delivery: proceeding with installed fallback: {}",
                                intent.describe()
                            );
                            self.resume_pending_intent(intent);
                        } else {
                            self.toast(
                                "The video or the selected box changed. Run the action again"
                                    .to_owned(),
                                ToastKind::Warn,
                            );
                        }
                    }
                }
                None => self.jobs.delivery.request = Some(request),
            }
        }

        // Keep the UI ticking while anything downloads (progress repaints).
        if self
            .bridge
            .delivery_statuses()
            .iter()
            .any(|s| s.in_flight())
        {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    /// True when the deferred action's video, seed and revision still match
    /// (same project open; for seeded actions the track still has its box at
    /// the seed frame).
    pub(super) fn pending_intent_still_valid(
        &self,
        intent: &crate::ui::model_delivery::PendingIntent,
    ) -> bool {
        // The project must still be open (any document change re-binds
        // revisions; a different video invalidates every seed).
        if self.doc.project.is_none() {
            return false;
        }
        match intent {
            crate::ui::model_delivery::PendingIntent::Analysis => true,
            crate::ui::model_delivery::PendingIntent::TrackWalk { track, seed, .. }
            | crate::ui::model_delivery::PendingIntent::TrackBoth { track, seed, .. } => self
                .bridge
                .observations_at(blurcue_engine::runtime::frame_key_at(seed.0))
                .ok()
                .is_some_and(|rows| rows.iter().any(|o| o.track == *track)),
            crate::ui::model_delivery::PendingIntent::BoxSnap { .. } => true,
            crate::ui::model_delivery::PendingIntent::MaskRefine { .. } => true,
            crate::ui::model_delivery::PendingIntent::MaskBatch => true,
        }
    }

    /// Re-run the deferred action with its stored arguments (the seed
    /// confirm edit, if any, was already committed before the deferral).
    pub(super) fn resume_pending_intent(
        &mut self,
        intent: crate::ui::model_delivery::PendingIntent,
    ) {
        match intent {
            crate::ui::model_delivery::PendingIntent::Analysis => self.start_analysis(),
            crate::ui::model_delivery::PendingIntent::TrackWalk {
                track,
                seed,
                rect,
                request,
            } => {
                self.dispatch_track_walk(track, seed, rect, request);
            }
            crate::ui::model_delivery::PendingIntent::TrackBoth {
                track,
                seed,
                rect,
                until_loss,
                span,
            } => {
                // Resume the ORIGINAL bidirectional request (the seed box
                // must still exist — pending_intent_still_valid checked it).
                self.selection.selected = Some(track);
                self.start_track_both_at(track, seed, rect, until_loss, span);
            }
            crate::ui::model_delivery::PendingIntent::BoxSnap { track, frame, rect } => {
                self.start_box_snap(track, frame, rect);
            }
            crate::ui::model_delivery::PendingIntent::MaskRefine { track } => {
                self.start_mask_refine(track);
            }
            crate::ui::model_delivery::PendingIntent::MaskBatch => self.start_mask_batch(),
        }
    }

    /// Issue the track-walk job and register its UI job record (shared by
    /// the interactive action and the deferred resume).
    pub(super) fn dispatch_track_walk(
        &mut self,
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
        request: blurcue_engine::runtime::WalkRequestUi,
    ) {
        match self.bridge.start_track_walk(track, seed, rect, request) {
            Ok(job) => {
                self.jobs.known.insert(job);
                self.jobs.push_started(JobRecord::started(
                    job,
                    JobKindUi::Propagation,
                    format!("Track from frame {}", seed.0),
                    None,
                    self.doc.project_label(),
                ));
            }
            Err(e) => self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn),
        }
    }

    pub(super) fn open_video_dialog(&mut self) {
        // One picker, both kinds (the toolbar's Open…): a .blurcue file
        // opens as a project with its edits; a video creates the project
        // beside it. The classification is the same as drag-and-drop.
        let Some(picked) = rfd::FileDialog::new()
            .add_filter(
                "Videos and BlurCue projects",
                crate::ui::OPEN_MEDIA_AND_PROJECT_EXTENSIONS,
            )
            .add_filter("All files", &["*"])
            .pick_file()
        else {
            return;
        };
        let is_project = picked
            .extension()
            .map(|e| e.to_string_lossy().eq_ignore_ascii_case("blurcue"))
            .unwrap_or(false);
        if is_project {
            self.open_project_at(&picked);
            return;
        }
        let video = picked;
        let default_name = video
            .file_stem()
            .map(|s| format!("{}.blurcue", s.to_string_lossy()))
            .unwrap_or_else(|| "project.blurcue".into());
        let Some(project_path) = rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("BlurCue project", &["blurcue"])
            .save_file()
        else {
            return;
        };
        match self.bridge.create_project_for_video(&video, &project_path) {
            Ok(info) => {
                self.reset_view_state();
                let hdr = info.source.hdr_tone_mapped;
                self.doc.project = Some(info);
                self.refresh();
                if hdr {
                    self.toast(
                        format!(
                            "Project created for {}. {}",
                            video.display(),
                            crate::ui::export::HDR_NOTICE
                        ),
                        ToastKind::Warn,
                    );
                } else {
                    self.toast(
                        format!(
                            "Project created for {}. Draw boxes or run Auto-annotate",
                            video.display()
                        ),
                        ToastKind::Info,
                    );
                }
            }
            Err(e) => self.toast(
                format!("Could not create the project: {e}"),
                ToastKind::Error,
            ),
        }
    }

    pub(super) fn save_as_dialog(&mut self) {
        let Some(dest) = rfd::FileDialog::new()
            .set_file_name("copy.blurcue")
            .add_filter("BlurCue project", &["blurcue"])
            .save_file()
        else {
            return;
        };
        match self.bridge.save_as(&dest) {
            Ok(info) => {
                self.doc.project = Some(info);
                self.toast(format!("Copy saved to {}", dest.display()), ToastKind::Info);
            }
            Err(e) => self.toast(format!("Save as failed: {e}"), ToastKind::Error),
        }
    }

    pub(super) fn reset_view_state(&mut self) {
        self.playback.reset_for_document();
        // Editor defaults from Settings (overlays-on-open, draw-snap): the
        // saved values seed each new session; the rail toggles remain the
        // live overrides for the rest of it.
        let saved = self.bridge.settings();
        self.selection.reset_for_document(&saved);
        self.doc.forget_revision();
        // Per-document dialogs (propagate, relink, mask preview) and the
        // save line / export draft of the PREVIOUS document never bleed
        // into this one.
        self.dialogs.reset_for_document();
        // Keyframe-editor state is per-document: the result panel,
        // updating ranges, supersede markers and latency samples reset.
        self.jobs.reset_for_document();
        // Jobs are scoped to the project that started them. Document-pinned
        // jobs (they publish into the OPEN session) are cancelled — their
        // results are document-pinned and would be dropped anyway, and
        // cancelling frees the workers promptly; pure file-output jobs
        // (reviewed render, direct export) keep running and stay in the
        // labeled activity history under their own project.
        let job_ids: Vec<u64> = self
            .jobs
            .active
            .iter()
            .filter(|j| j.finished.is_none() && j.kind.is_document_pinned())
            .map(|j| j.id)
            .collect();
        for id in job_ids {
            self.bridge.cancel_job(id);
        }
    }
}
