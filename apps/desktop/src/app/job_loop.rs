use super::*;

impl BlurCueApp {
    // -----------------------------------------------------------------------
    // Async draining (images + jobs) — never blocks
    // -----------------------------------------------------------------------

    pub(super) fn desired_image(&self) -> Option<(blurcue_domain::FrameKey, ImageKind)> {
        self.project.as_ref()?;
        // Fresh video-backed projects have an empty frame index until the
        // first analysis; the canvas still shows the video (the preview
        // session serves any presentation index from the source).
        let kind = if self.preview_redaction {
            ImageKind::Preview
        } else {
            ImageKind::Raw
        };
        Some((frame_key_at(self.playhead), kind))
    }

    /// The frame edits bind to: the pixels actually displayed. Never the
    /// playhead — it can run ahead while a seek decodes.
    pub(super) fn edit_frame(&self) -> blurcue_domain::FrameKey {
        self.displayed_frame
            .unwrap_or_else(|| frame_key_at(self.playhead))
    }

    /// Apply a canvas edit; if the frame is still decoding, hold it until
    /// the requested pixels arrive (deferred-draw rule) instead of binding
    /// to a frame the user is no longer looking at. Returns the ack on
    /// immediate success (None when queued or failed).
    pub(super) fn commit_canvas_edit(
        &mut self,
        cmd: EditCommand,
        describe: &'static str,
    ) -> Option<EditAck> {
        if self.decoding && self.requested_image.is_some() {
            let target = frame_key_at(self.playhead);
            self.pending_canvas_edit = Some((target, cmd, describe));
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
            self.decoding = false;
            self.requested_image = None;
            return;
        }
        // Issue a request when the desired (frame, kind) changed.
        if let Some(desired) = self.desired_image() {
            if self.requested_image != Some(desired) {
                self.image_tag += 1;
                self.bridge
                    .request_image(desired.0, desired.1, self.image_tag);
                self.requested_image = Some(desired);
                self.decoding = true;
            }
        } else {
            self.requested_image = None;
        }
        // Drain replies; only a reply answering the LATEST tag, for the
        // CURRENT frame, from the CURRENT document, may paint. Composited
        // previews resolved at an older revision are stale after an edit and
        // dropped as well (raw frames are revision-independent).
        while let Some(reply) = self.bridge.poll_image() {
            // Thumbnail replies bypass the display stale-protection: they
            // are matched by slot + document identity, not display tag.
            if let blurcue_engine::runtime::ImageKind::Thumbnail { slot } = reply.kind {
                let doc_id = self.project.as_ref().map(|p| p.document_id.as_str());
                if doc_id != Some(reply.document_id.as_str()) {
                    continue;
                }
                if reply.error.is_none() && !reply.pixels.is_empty() {
                    self.timeline.thumbs.provide(
                        slot,
                        crate::ui::thumbnails::ThumbPixels {
                            rgb: reply.pixels,
                            width: reply.width,
                            height: reply.height,
                        },
                    );
                } else {
                    self.timeline.thumbs.mark_unavailable(slot);
                }
                continue;
            }
            let latest = self.desired_image();
            let head = self.bridge.head_revision().map(|r| r.0).unwrap_or(0);
            let doc_id = self.project.as_ref().map(|p| p.document_id.clone());
            let ok = latest
                .map(|(key, kind)| {
                    accept_image_reply(self.image_tag, key, &reply)
                        && doc_id.as_deref() == Some(reply.document_id.as_str())
                        && (kind == ImageKind::Raw || reply.document_revision >= head)
                })
                .unwrap_or(false);
            if ok {
                self.decoding = false;
                if let Some(err) = reply.error {
                    self.texture = None;
                    self.toast(
                        format!("Frame {}: {err}", reply.key.index.0),
                        ToastKind::Warn,
                    );
                } else {
                    // The pixels on screen are now authoritative for edits.
                    self.displayed_frame = Some(reply.key);
                    self.apply_texture(ctx, &reply);
                }
            }
        }
        // A gesture that completed mid-seek stays queued while the target
        // frame is still decoding; once displayed, commit it. Only drop if
        // the user actually navigated away to a different frame.
        if let Some((target, _, _)) = &self.pending_canvas_edit {
            let target = *target;
            if frame_key_at(self.playhead) != target {
                self.pending_canvas_edit = None;
                self.toast(
                    "The edit was discarded because you moved to another frame",
                    ToastKind::Warn,
                );
            } else if !self.decoding && self.displayed_frame == Some(target) {
                if let Some((_, cmd, describe)) = self.pending_canvas_edit.take() {
                    self.commit_edit(cmd, describe);
                }
            }
        }
        // Nothing pending anymore (e.g. project closed): clear decode state.
        if self.requested_image.is_none() {
            self.decoding = false;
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
        match &mut self.texture {
            Some(tex) => tex.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.texture =
                    Some(ctx.load_texture("source-frame", image, egui::TextureOptions::LINEAR));
            }
        }
        if let Some(info) = self.project.as_mut() {
            // Cache the actual decoded dimensions (display space).
            info.source.display_width = reply.width;
            info.source.display_height = reply.height;
        }
    }

    pub(super) fn pump_jobs(&mut self) {
        // Jobs the bridge itself started (frame-index pass) register once so
        // their events drain through the same bookkeeping.
        for (id, kind, label) in self.bridge.bridge_started_jobs() {
            if self.known_jobs.insert(id) {
                self.jobs.push(JobRecord {
                    id,
                    kind,
                    label,
                    completed: 0,
                    total: None,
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
            }
        }
        let ids: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| j.finished.is_none())
            .map(|j| j.id)
            .collect();
        for id in ids {
            while let Some(event) = self.bridge.poll_job_event(id) {
                self.handle_job_event(id, event);
            }
        }
        // Move finished jobs to the bounded history (diagnostics view) —
        // except the MOST RECENT one, which stays in the strip with its
        // outcome (Reveal file / Retry) until dismissed or replaced.
        let mut finished: Vec<JobRecord> = self
            .jobs
            .iter()
            .filter(|j| j.finished.is_some())
            .cloned()
            .collect();
        if !finished.is_empty() {
            finished.sort_by_key(|j| j.id);
            let keep = finished.pop();
            self.jobs.retain(|j| j.finished.is_none());
            if let Some(j) = keep {
                self.jobs.push(j);
            }
            self.job_history.extend(finished);
            if self.job_history.len() > 20 {
                let excess = self.job_history.len() - 20;
                self.job_history.drain(0..excess);
            }
        }
        // A new active job clears a stale finished row (one surface; the new
        // foreground job takes it).
        if self.jobs.iter().any(|j| j.finished.is_none())
            && self.jobs.iter().any(|j| j.finished.is_some())
        {
            self.jobs.retain(|j| j.finished.is_none());
        }
        // Completed background indexing RECEDES: after a short dwell its
        // strip row moves to history on its own (the operator never has to
        // dismiss routine bookkeeping; failures stay until replaced).
        let receded: Vec<JobRecord> = self
            .jobs
            .iter()
            .filter(|j| {
                matches!(j.kind, JobKindUi::Indexing)
                    && matches!(j.finished, Some(JobOutcomeUi::Completed(_)))
                    && j.finished_at
                        .is_some_and(|t| t.elapsed().as_secs_f64() >= 4.0)
            })
            .cloned()
            .collect();
        if !receded.is_empty() {
            let ids: Vec<u64> = receded.iter().map(|j| j.id).collect();
            self.jobs.retain(|j| !ids.contains(&j.id));
            self.job_history.extend(receded);
            if self.job_history.len() > 20 {
                let excess = self.job_history.len() - 20;
                self.job_history.drain(0..excess);
            }
        }
    }

    pub(super) fn handle_job_event(&mut self, id: u64, event: JobEventUi) {
        match event {
            JobEventUi::Progress {
                completed,
                total,
                stage,
                ..
            } => {
                if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                    job.completed = completed;
                    job.total = total;
                    job.stage = stage;
                }
                if self.export_dialog.running_job == Some(id) {
                    self.export_dialog.progress_completed = completed;
                    self.export_dialog.progress_total = total;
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
                if self.project.as_ref().map(|p| p.document_id.as_str())
                    != Some(document_id.as_str())
                {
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
                self.overlay_preview = Some(OverlayPreviewState {
                    chosen: vec![true; regions.len()],
                    regions,
                    document_id,
                });
            }
            // Background box snap for a drawn keyframe: apply the tight
            // bounds as ONE undoable edit to the SAME human keyframe when
            // the pin still matches; an empty/failed snap keeps the drawn
            // box. A late snap after another edit is dropped.
            JobEventUi::SnapReady {
                job: _,
                document_id,
                base_revision,
                track,
                frame,
                tight,
                inference_ms,
                total_ms,
            } => {
                self.latency.snap.push((inference_ms, total_ms));
                let pinned = self.result_pin_matches(&document_id, base_revision);
                match (tight, pinned) {
                    (Some(rect), true) => {
                        self.commit_edit(
                            EditCommand::SetObservationRect { track, frame, rect },
                            "Box snapped",
                        );
                        self.toast(
                            format!(
                                "Box snapped to the detected object ({} ms). Undo restores your box",
                                total_ms
                            ),
                            ToastKind::Info,
                        );
                    }
                    (Some(_), false) => {
                        log::info!("late snap dropped (document moved)");
                    }
                    (None, _) => { /* failure reported by the Terminal event */ }
                }
            }
            // A tracking walk finished: commit the boxes as ONE
            // revision-checked patch when the pin matches; otherwise the
            // stale result is dropped (never resurrects a deleted track or
            // overwrites a newer edit).
            JobEventUi::WalkReady {
                job: _,
                document_id,
                base_revision,
                track,
                seed,
                boxes,
                stop_text,
                automatic,
                span,
                inference_ms,
                total_ms,
            } => {
                self.latency.walk.push((inference_ms, total_ms));
                self.updating_spans.retain(|(_, j, _)| *j != id);
                log::info!(
                    "[walk] receipt: {} box(es), stop '{}', inference {} ms, total {} ms",
                    boxes.len(),
                    stop_text.first().map(String::as_str).unwrap_or("?"),
                    inference_ms,
                    total_ms
                );
                // "Track both directions": HOLD this leg's result. Both legs
                // started from the same base revision and nothing commits in
                // between, so the pin stays valid until the combined patch.
                let held_by_both = self
                    .pending_both
                    .as_ref()
                    .map(|p| p.involves(id) && p.track == track)
                    .unwrap_or(false);
                if held_by_both {
                    if !self.result_pin_matches(&document_id, base_revision) {
                        // A newer edit invalidates BOTH legs: discard.
                        self.pending_both = None;
                        self.toast(
                            "The tracking result was not applied: the document changed while it ran",
                            ToastKind::Warn,
                        );
                        return;
                    }
                    if let Some(pending) = self.pending_both.as_mut() {
                        let leg = if pending.fwd_job == id {
                            &mut pending.fwd
                        } else {
                            &mut pending.bwd
                        };
                        *leg = Some(boxes.clone());
                    }
                    self.finish_track_both();
                    return;
                }
                if !self.result_pin_matches(&document_id, base_revision) {
                    log::warn!("[walk] dropped: pin no longer matches");
                    if !automatic {
                        self.toast(
                            "The tracking result was not applied: the document changed while it ran",
                            ToastKind::Warn,
                        );
                    }
                    return;
                }
                if boxes.is_empty() {
                    // A walk that confirmed nothing must never read as a
                    // success: "No frames changed" plus the ACTUAL stop
                    // reason. The seed frame was already a committed box,
                    // so there is no revision move to report either.
                    if !automatic {
                        let reason = stop_text
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "no eligible frames".to_string());
                        self.toast(format!("No frames changed: {reason}"), ToastKind::Info);
                    } else {
                        log::info!("span retrack wrote zero frames — {}", stop_text.join(" / "));
                    }
                    return;
                }
                let applied = self.commit_edit(
                    EditCommand::ApplyTrackingPatch { track, seed, boxes },
                    if automatic { "Span retracked" } else { "track" },
                );
                if applied.is_some() {
                    // Edit-to-updated-span latency (edit commit → patch).
                    let now = Instant::now();
                    self.latency.pending_edits.retain(|(t, at)| {
                        if *t == track {
                            self.latency
                                .edit_to_span
                                .push((now - *at).as_millis() as u64);
                            false
                        } else {
                            true
                        }
                    });
                    if automatic {
                        log::info!(
                            "span retrack applied: {}, {} ms inference",
                            stop_text.join(" / "),
                            inference_ms
                        );
                    } else {
                        for text in &stop_text {
                            self.toast(format!("Tracked: {text}"), ToastKind::Info);
                        }
                    }
                }
                let _ = span;
            }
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
                if !self.result_pin_matches(&document_id, base_revision) {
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
                self.mask_preview = Some(MaskPreviewState {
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
                let kind = self.jobs.iter().find(|j| j.id == id).map(|j| j.kind);
                if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                    job.finished = Some(outcome.clone());
                    job.finished_at = Some(Instant::now());
                }
                // "Track both directions" is ONE operation for its whole
                // lifecycle. Natural completion of a leg (Completed outcome;
                // its WalkReady already buffered or empty by rule) lets the
                // other side finish. But a CANCELLED or FAILED leg discards
                // the WHOLE operation — including a leg that already
                // finished: uncommitted results never land alone.
                if self
                    .pending_both
                    .as_ref()
                    .map(|p| p.involves(id))
                    .unwrap_or(false)
                {
                    match outcome {
                        JobOutcomeUi::Completed(_) => {
                            if let Some(pending) = self.pending_both.as_mut() {
                                let leg = if pending.fwd_job == id {
                                    &mut pending.fwd
                                } else {
                                    &mut pending.bwd
                                };
                                if leg.is_none() {
                                    *leg = Some(Vec::new());
                                }
                            }
                            self.finish_track_both();
                        }
                        JobOutcomeUi::Cancelled | JobOutcomeUi::Failed(_) => {
                            // Cancel the sibling leg too and drop every held
                            // result — the operator asked to stop, and a
                            // half-applied bidirectional result would be
                            // exactly the ambiguity the operation exists to
                            // avoid.
                            let other = self.pending_both.as_ref().map(|p| {
                                if p.fwd_job == id {
                                    p.bwd_job
                                } else {
                                    p.fwd_job
                                }
                            });
                            if let Some(other) = other {
                                self.bridge.cancel_job(other);
                                if let Some(rec) = self
                                    .jobs
                                    .iter_mut()
                                    .find(|j| j.id == other && j.finished.is_none())
                                {
                                    rec.finished = Some(JobOutcomeUi::Cancelled);
                                    rec.finished_at = Some(Instant::now());
                                }
                            }
                            self.pending_both = None;
                            self.toast("Tracking cancelled. Nothing was applied", ToastKind::Warn);
                        }
                    }
                }
                let was_analysis = kind == Some(JobKindUi::Analyze);
                // A snap job that failed keeps the drawn box (the drawn box
                // is the committed geometry; snap is an optimization).
                if kind == Some(JobKindUi::MaskRefine) {
                    self.updating_spans.retain(|(_, j, _)| *j != id);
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
                    let range =
                        self.updating_spans.iter().find(|(_, j, _)| *j == id).map(
                            |(t, _, (lo, hi))| format!("Object #{}, frames {}–{}", t.0, lo, hi),
                        );
                    self.updating_spans.retain(|(_, j, _)| *j != id);
                    if let JobOutcomeUi::Cancelled = outcome {
                        if let Some(range) = range {
                            self.toast(
                                format!("Retrack cancelled. {range} stays flagged"),
                                ToastKind::Warn,
                            );
                        }
                    }
                }
                if self.export_dialog.running_job == Some(id) {
                    self.export_dialog.running_job = None;
                    self.export_dialog.started_at = None;
                    match &outcome {
                        JobOutcomeUi::Completed(receipt) => {
                            // The Activity strip's Reveal file uses the real
                            // output path from the receipt.
                            if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                                job.output = receipt.outputs.first().map(|p| p.to_path_buf());
                            }
                            self.export_dialog.receipt = Some(receipt.clone());
                        }
                        JobOutcomeUi::Cancelled => {
                            self.export_dialog.error =
                                Some("cancelled — partial output discarded".into());
                        }
                        JobOutcomeUi::Failed(msg) => {
                            self.export_dialog.error = Some(msg.clone());
                        }
                    }
                } else if kind == Some(JobKindUi::Indexing) {
                    // The frame-index pass reports through the same jobs
                    // system; a clean completion RECEDES into the Activity
                    // strip (no toast — the plan calls this out). Failures
                    // and repairs still speak, via poll_index below.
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
                    self.analysis_result = Some(match &outcome {
                        JobOutcomeUi::Completed(_) => crate::ui::dock::ResultOutcome::Succeeded,
                        JobOutcomeUi::Cancelled => crate::ui::dock::ResultOutcome::Cancelled,
                        JobOutcomeUi::Failed(msg) => {
                            crate::ui::dock::ResultOutcome::Failed(msg.clone())
                        }
                    });
                    if matches!(outcome, JobOutcomeUi::Completed(_)) {
                        // Show the rendered result (the operator can toggle
                        // back to the raw frame at any time).
                        self.preview_redaction = true;
                        self.requested_image = None;
                    }
                    self.result_mode = true;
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
            .project
            .as_ref()
            .map(|p| p.head_revision.0)
            .unwrap_or(0);
        if self.export_dialog.revision_moved.is_none()
            && self.export_dialog.preflight_revision != current_head
        {
            self.export_dialog.revision_moved = Some(current_head);
            self.export_dialog.preflight_revision = current_head;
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
                if !self.updating_spans.is_empty() {
                    let ranges = self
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
                if !self.stale.is_empty() {
                    self.toast(
                        format!(
                            "Export blocked: stale coverage on {}",
                            blurcue_engine::pipeline::render::format_stale_ranges(&self.stale)
                        ),
                        ToastKind::Warn,
                    );
                    return;
                }
                let opts = ReviewedExportUi {
                    project_path: self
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
        self.export_dialog.running_job = self.jobs.last().map(|j| j.id);
        self.export_dialog.started_at = Some(std::time::Instant::now());
        self.export_dialog.receipt = None;
        self.export_dialog.error = None;
        self.export_dialog.progress_completed = 0;
        self.export_dialog.progress_total = Some(self.frame_count());
        self.export_dialog.receipt_label = Some(format!(
            "{} at saved rev {}",
            self.project_label().unwrap_or_else(|| "project".into()),
            current_head
        ));
    }

    pub(super) fn register_job(&mut self, id: u64, kind: JobKindUi, request: ExportRequest) {
        self.known_jobs.insert(id);
        self.jobs.push(JobRecord {
            id,
            kind,
            label: request.output_video.display().to_string(),
            completed: 0,
            total: Some(self.frame_count()),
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
    }

    /// One-click batch refinement of every unmasked box observation into an
    /// accepted mask (pack-gated on segmentation; progress in the job strip).
    /// Scan the open video for burned-in on-screen text (dashcam date,
    /// speed, GPS). Model-free: no packs needed.
    pub(super) fn start_overlay_scan(&mut self) {
        match self.bridge.start_overlay_scan() {
            Ok(id) => {
                self.known_jobs.insert(id);
                self.jobs.push(JobRecord {
                    id,
                    kind: JobKindUi::OverlayScan,
                    label: "Find burned-in text".into(),
                    completed: 0,
                    total: None,
                    stage: None,
                    started: Instant::now(),
                    finished: None,
                    finished_at: None,
                    project: self.project_label(),
                    output: None,
                });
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
                self.delivery.tracking_base_declined,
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
                self.known_jobs.insert(id);
                self.jobs.push(JobRecord {
                    id,
                    kind: JobKindUi::MaskBatch,
                    label: "Refine all boxes to masks".into(),
                    completed: 0,
                    total: None,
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
        let det_variant = self.bridge.settings().detector.variant;
        let missing = Self::missing_packs_for_session_with_detector(
            &caps,
            true,
            true,
            false,
            self.delivery.tracking_base_declined,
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
                self.analysis_result = None;
                self.known_jobs.insert(id);
                self.jobs.push(JobRecord {
                    id,
                    kind: JobKindUi::Analyze,
                    label: "Auto-annotate".into(),
                    completed: 0,
                    total: Some(self.frame_count()),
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
                self.project = Some(info);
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
        let Some(info) = self.project.as_ref() else {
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
                self.relink = Some(d);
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
                self.relink = Some(d);
            }
        }
    }

    /// Relink decision handling (H-RELINK). A verified relink restores the
    /// source; an unverified relink requires the dialog's explicit mismatch
    /// confirmation and updates the recorded fingerprint.
    pub(super) fn handle_relink(&mut self, ctx: &egui::Context) {
        let Some(dialog) = self.relink.as_mut() else {
            return;
        };
        let Some(action) = crate::ui::relink::show_relink_dialog(ctx, dialog) else {
            return;
        };
        match action {
            crate::ui::relink::RelinkAction::ProbeCandidate(path) => {
                let fp = self.bridge.probe_fingerprint(&path);
                if let Some(d) = self.relink.as_mut() {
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
                let stored = self.relink.as_ref().map(|d| d.stored.fingerprint.clone());
                match self.bridge.relink_source(&path, stored.as_deref(), false) {
                    Ok(_) => {
                        self.relink = None;
                        self.refresh();
                        self.toast("Source relinked. The file is the same", ToastKind::Info);
                    }
                    Err(e) => self.toast(format!("Relink failed: {e}"), ToastKind::Error),
                }
            }
            crate::ui::relink::RelinkAction::RelinkUnverified(path) => {
                let cand = self.relink.as_ref().and_then(|d| d.candidate.clone());
                let Some(cand) = cand else {
                    return;
                };
                match self
                    .bridge
                    .relink_source(&path, cand.fingerprint.as_deref(), true)
                {
                    Ok(_) => {
                        self.relink = None;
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
                self.relink = None;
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
        self.delivery.pending = Some(intent);
        self.delivery.request = Some(crate::ui::model_delivery::MissingPackRequest {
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
            if let Some(intent) = self.delivery.pending.clone() {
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
                self.delivery.pending = None;
                if self.pending_intent_still_valid(&intent) {
                    log::info!("delivery: resuming deferred action: {}", intent.describe());
                    self.resume_pending_intent(intent);
                } else {
                    self.delivery.pending = None;
                    self.toast(
                        "The video or the selected box changed during the download. \
                         Run the action again"
                            .to_owned(),
                        ToastKind::Warn,
                    );
                }
            }
            // All requested packs done → close the request window.
            if let Some(req) = &self.delivery.request {
                if req
                    .outstanding_ids(&self.bridge.delivery_statuses())
                    .is_empty()
                {
                    self.delivery.request = None;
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
        if let Some(mut request) = self.delivery.request.take() {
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
                    self.delivery.request = Some(request);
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
                    self.delivery.request = Some(request);
                }
                Some(crate::ui::model_delivery::RequestAction::Cancel) => {
                    for s in statuses {
                        self.bridge.cancel_pack_download(&s.pack_id);
                    }
                    self.delivery.pending = None;
                    self.delivery.request = None;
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
                        self.delivery.tracking_base_declined = true;
                    }
                    self.delivery.request = None;
                }
                Some(crate::ui::model_delivery::RequestAction::ProceedWithFallback) => {
                    // Run the action now with the installed fallback pack
                    // (e.g. UETrack-S while UETrack-B is not downloaded).
                    self.delivery.request = None;
                    if let Some(intent) = self.delivery.pending.take() {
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
                None => self.delivery.request = Some(request),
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
        if self.project.is_none() {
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
                self.selected = Some(track);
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
        match self
            .bridge
            .start_track_walk(track, seed, rect, request, false)
        {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::Propagation,
                    label: format!("Track from frame {}", seed.0),
                    completed: 0,
                    total: None,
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
                self.project = Some(info);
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
                self.project = Some(info);
                self.toast(format!("Copy saved to {}", dest.display()), ToastKind::Info);
            }
            Err(e) => self.toast(format!("Save as failed: {e}"), ToastKind::Error),
        }
    }

    pub(super) fn reset_view_state(&mut self) {
        self.selected = None;
        self.hidden.clear();
        self.playhead = 0;
        self.playing = false;
        self.play_anchor = None;
        self.texture = None;
        self.requested_image = None;
        self.displayed_frame = None;
        self.pending_canvas_edit = None;
        self.canvas.reset_view();
        self.timeline.view = None;
        self.timeline.thumbs.clear();
        self.cached_revision = None;
        self.cached_mask_inspect = None;
        // Per-document overlays and flows do not survive a document switch.
        self.propagate.open = false;
        self.propagate_anchor = None;
        self.pending_both = None;
        self.dock = DockState {
            until_loss: true,
            ..DockState::default()
        };
        self.relink = None;
        // The post-analysis first screen belongs to the previous document.
        self.result_mode = false;
        self.analysis_result = None;
        // Editor defaults from Settings (overlays-on-open, draw-snap): the
        // saved values seed each new session; the rail toggles remain the
        // live overrides for the rest of it.
        let saved = self.bridge.settings();
        self.show_overlays = saved.editor.show_review_overlays;
        self.auto_snap = saved.editor.snap_new_boxes;
        // Keyframe-editor state is per-document: previews, updating ranges,
        // supersede markers and latency samples reset; in-flight jobs are
        // cancelled (their results are document-pinned and would be dropped
        // anyway — cancelling frees the workers promptly).
        self.mask_preview = None;
        self.updating_spans.clear();
        self.latency.clear();
        self.explained_missing_tracker = false;
        // Project identity is authoritative: the save line, the export
        // draft and its receipt belonged to the PREVIOUS document and must
        // never bleed into this one.
        self.autosave = None;
        self.export_dialog = ExportDialogState::default();
        // Jobs are scoped to the project that started them. Document-pinned
        // jobs (they publish into the OPEN session) are cancelled; pure
        // file-output jobs (reviewed render, direct export) keep running and
        // stay in the labeled activity history under their own project.
        let job_ids: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| j.finished.is_none() && j.kind.is_document_pinned())
            .map(|j| j.id)
            .collect();
        for id in job_ids {
            self.bridge.cancel_job(id);
        }
    }
}
