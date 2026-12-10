use super::*;

impl BlurCueApp {
    // -----------------------------------------------------------------------
    // Keyframe editor flows: background box snap, refine-to-mask, tracking
    // -----------------------------------------------------------------------

    /// After a committed canvas edit: start the automatic background BOX snap
    /// Start the background box snap (one at a time; opt-out respected).
    pub(super) fn start_box_snap(
        &mut self,
        track: TrackId,
        frame: blurcue_domain::FrameKey,
        rect: NormalizedRect,
    ) {
        // Burned-in text keeps the box it was drawn with.
        if !self.bridge.track_takes_masks(track).unwrap_or(true) {
            return;
        }
        let caps = self.bridge.capabilities();
        if !caps.segmentation.available {
            // Manual drawing is independent of snapping: nothing here blocks
            // the edit. The pack request opens once per session.
            let missing = Self::missing_packs_for(&caps, false, false, true);
            if !missing.is_empty() && !self.delivery.snap_prompted {
                self.delivery.snap_prompted = true;
                self.defer_for_packs(
                    "Box snapping",
                    missing,
                    crate::ui::model_delivery::PendingIntent::BoxSnap { track, frame, rect },
                );
            }
            return;
        }
        match self.bridge.start_box_snap(track, frame, rect) {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::MaskRefine,
                    label: "Snap box".into(),
                    completed: 0,
                    total: Some(1),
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
            Err(e) => {
                log::info!("box snap unavailable: {e}");
            }
        }
    }

    /// Explicit refine-to-mask probe on the selected box (preview/accept).
    pub(super) fn start_mask_refine(&mut self, track: TrackId) {
        if !self.bridge.track_takes_masks(track).unwrap_or(true) {
            self.toast(
                "Burned-in text keeps its box: masks don't apply to it",
                ToastKind::Info,
            );
            return;
        }
        let Some(frame) = self.displayed_frame else {
            self.toast("Wait for the frame to display", ToastKind::Warn);
            return;
        };
        let Some(obs) = self
            .bridge
            .observations_at(frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == track))
        else {
            self.toast("There is no box on this frame to refine", ToastKind::Warn);
            return;
        };
        // Mask refinement needs the segmentation pack.
        let caps = self.bridge.capabilities();
        if !caps.segmentation.available {
            let missing = Self::missing_packs_for(&caps, false, false, true);
            if !missing.is_empty() {
                self.defer_for_packs(
                    "Mask refinement",
                    missing,
                    crate::ui::model_delivery::PendingIntent::MaskRefine { track },
                );
                return;
            }
        }
        match self.bridge.start_mask_refine(track, frame, obs.rect) {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::MaskRefine,
                    label: "Refine to mask".into(),
                    completed: 0,
                    total: Some(1),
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
                self.toast("Refining to a mask…", ToastKind::Info);
            }
            Err(e) => {
                self.toast(
                    format!("Mask refinement is unavailable: {e}"),
                    ToastKind::Warn,
                );
            }
        }
    }

    /// Track forwards/backwards from the displayed frame's box. A derived
    /// box is confirmed as the seed first (explicit track-start); the walk
    /// keeps the stable track ID and lands as one undoable patch. With
    /// `until_loss` the walk requests the remaining media (capped by the
    /// single-walk extent) and stops at object loss: end of video, the box
    /// leaving the view, a plausibility rejection, or a merge into another
    /// track — the precise stop frame and reason surface on completion.
    pub(super) fn start_track_action(&mut self, forward: bool, until_loss: bool, span: u32) {
        let Some(track) = self.selected else {
            self.toast("Select an object to track from", ToastKind::Warn);
            return;
        };
        let Some(frame) = self.displayed_frame else {
            self.toast("Wait for the frame to display", ToastKind::Warn);
            return;
        };
        let Some(obs) = self
            .bridge
            .observations_at(frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == track))
        else {
            self.toast(
                "There is no box on this frame. Draw one, or move to a frame that has one",
                ToastKind::Warn,
            );
            return;
        };
        // Explicit track-start on a derived box confirms it as the seed (a
        // human decision, undoable). Manual boxes are already protected.
        if !obs.origin.is_manual()
            && self
                .commit_edit(
                    EditCommand::ConfirmTrackSeed { track, frame },
                    "Box confirmed",
                )
                .is_none()
        {
            return;
        }
        let max_frames = if until_loss {
            let remaining = if forward {
                self.frame_count()
                    .saturating_sub(u64::from(frame.index.0) + 1)
            } else {
                u64::from(frame.index.0)
            };
            // One walk covers at most the single-walk extent; pressing the
            // action again continues from the new displayed box.
            u32::try_from(remaining.max(1)).unwrap_or(u32::MAX)
        } else {
            span.max(1)
        };
        let request = if forward {
            blurcue_engine::runtime::WalkRequestUi::Forward {
                max_frames,
                until_loss,
            }
        } else {
            blurcue_engine::runtime::WalkRequestUi::Backward {
                max_frames,
                until_loss,
            }
        };
        // Forward/backward tracking needs the tracking pack; absent packs
        // open the combined request and defer the action.
        let caps = self.bridge.capabilities();
        if !caps.tracking.available {
            let missing = Self::missing_packs_for_session(
                &caps,
                false,
                true,
                false,
                self.delivery.tracking_base_declined,
            );
            if !missing.is_empty() {
                self.defer_for_packs(
                    "Tracking",
                    missing,
                    crate::ui::model_delivery::PendingIntent::TrackWalk {
                        track,
                        seed: frame.index,
                        rect: obs.rect,
                        request,
                    },
                );
                return;
            }
        }
        match self
            .bridge
            .start_track_walk(track, frame.index, obs.rect, request)
        {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::Propagation,
                    label: format!(
                        "Track {} from frame {} ({})",
                        if forward { "forward" } else { "backward" },
                        frame.index.0,
                        if until_loss {
                            "until lost".to_owned()
                        } else {
                            crate::ui::export::count(max_frames, "frame", "frames")
                        }
                    ),
                    completed: 0,
                    total: if until_loss {
                        None
                    } else {
                        Some(u64::from(max_frames))
                    },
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
            Err(e) => {
                self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn);
            }
        }
    }

    /// "Track both directions" (the approved interaction): ONE seed
    /// confirmation, both walks started from the SAME box and frame; the
    /// engine holds the results until both settle and applies them as ONE
    /// undoable patch. Each side stops at its own anchor, loss or video
    /// boundary; a cancelled or failed leg discards the whole run.
    pub(super) fn start_track_both(&mut self, until_loss: bool, span: u32) {
        if self.bridge.pending_both_directions().is_some() {
            self.toast(
                "A two-direction tracking run is already in progress. Wait for it or cancel it",
                ToastKind::Warn,
            );
            return;
        }
        let Some(track) = self.selected else {
            self.toast("Select an object to track from", ToastKind::Warn);
            return;
        };
        let Some(frame) = self.displayed_frame else {
            self.toast("Wait for the frame to display", ToastKind::Warn);
            return;
        };
        let Some(obs) = self
            .bridge
            .observations_at(frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == track))
        else {
            self.toast(
                "There is no box on this frame. Draw one, or move to a frame that has one",
                ToastKind::Warn,
            );
            return;
        };
        // ONE seed confirmation for both directions (manual boxes are
        // already protected).
        if !obs.origin.is_manual()
            && self
                .commit_edit(
                    EditCommand::ConfirmTrackSeed { track, frame },
                    "Box confirmed",
                )
                .is_none()
        {
            return;
        }
        self.start_track_both_at(track, frame.index, obs.rect, until_loss, span);
    }

    /// The seeded bidirectional core (interactive entry AND the deferred
    /// resume share it): both walks start from the SAME box and frame.
    pub(super) fn start_track_both_at(
        &mut self,
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
        until_loss: bool,
        span: u32,
    ) {
        if self.bridge.pending_both_directions().is_some() {
            self.toast(
                "A two-direction tracking run is already in progress. Wait for it or cancel it",
                ToastKind::Warn,
            );
            return;
        }
        // Both directions need the tracking pack; absent packs open the
        // combined request and defer the action.
        let caps = self.bridge.capabilities();
        if !caps.tracking.available {
            let missing = Self::missing_packs_for_session(
                &caps,
                false,
                true,
                false,
                self.delivery.tracking_base_declined,
            );
            if !missing.is_empty() {
                // ONE deferred operation: the whole bidirectional request
                // resumes from the same box and frame after installation.
                self.defer_for_packs(
                    "Tracking (both directions)",
                    missing,
                    crate::ui::model_delivery::PendingIntent::TrackBoth {
                        track,
                        seed,
                        rect,
                        until_loss,
                        span,
                    },
                );
                return;
            }
        }
        let (max_fwd, max_bwd) = if until_loss {
            (
                u32::try_from(self.frame_count().saturating_sub(u64::from(seed.0) + 1))
                    .unwrap_or(u32::MAX)
                    .max(1),
                u32::try_from(u64::from(seed.0)).unwrap_or(u32::MAX).max(1),
            )
        } else {
            (span.max(1), span.max(1))
        };
        match self
            .bridge
            .start_track_both(track, seed, rect, max_fwd, max_bwd)
        {
            Ok(legs) => {
                self.known_jobs.insert(legs.forward);
                self.known_jobs.insert(legs.backward);
                for (job, label, total) in [
                    (
                        legs.forward,
                        "track both directions · forward".to_string(),
                        Some(u64::from(max_fwd)),
                    ),
                    (
                        legs.backward,
                        "track both directions · backward".to_string(),
                        Some(u64::from(max_bwd)),
                    ),
                ] {
                    self.jobs.push(JobRecord {
                        id: job,
                        kind: JobKindUi::Propagation,
                        label,
                        completed: 0,
                        total,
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
                self.toast(
                    "Tracking both directions. The result arrives as one edit you can undo",
                    ToastKind::Info,
                );
            }
            Err(e) => {
                self.toast(format!("Tracking is unavailable: {e}"), ToastKind::Warn);
            }
        }
    }

    /// Present a snap / walk / retrack / both-direction outcome the engine
    /// already settled (pin check and commit happened there): toasts, logs,
    /// latency samples, and a cache refresh after an applied revision.
    pub(super) fn present_editor_result(
        &mut self,
        id: u64,
        result: blurcue_engine::session::EditorResult,
    ) {
        use blurcue_engine::session::{EditorJobKind, NoChangeReason, ResultOutcome};
        const NOT_APPLIED: &str =
            "The tracking result was not applied: the document changed while it ran";
        let blurcue_engine::session::EditorResult {
            track,
            kind,
            outcome,
            timings,
            cancelled_jobs,
        } = result;
        let is_snap = matches!(kind, EditorJobKind::BoxSnap { .. });
        for t in &timings {
            let sample = (t.inference_ms, t.total_ms);
            if is_snap {
                self.latency.snap.push(sample);
            } else {
                self.latency.walk.push(sample);
            }
        }
        // Legs the engine cancelled as a consequence end here (their own
        // terminal events are no longer drained).
        for job in cancelled_jobs {
            if let Some(rec) = self
                .jobs
                .iter_mut()
                .find(|j| j.id == job && j.finished.is_none())
            {
                rec.finished = Some(JobOutcomeUi::Cancelled);
                rec.finished_at = Some(Instant::now());
            }
        }
        if !is_snap {
            self.updating_spans.retain(|(_, j, _)| *j != id);
        }
        log::info!(
            "[editor result] job {id}, track {}: {kind:?} -> {outcome:?}",
            track.0
        );
        match (kind, outcome) {
            (
                _,
                ResultOutcome::NoChange {
                    reason: NoChangeReason::CommitFailed(msg),
                },
            ) => {
                log::warn!("editor result refused: {msg}");
                self.toast(format!("Could not apply: {msg}"), ToastKind::Error);
            }
            (EditorJobKind::BoxSnap { frame }, ResultOutcome::Applied(applied)) => {
                self.after_engine_commit("Box snapped");
                let total_ms = timings.first().map(|t| t.total_ms).unwrap_or(0);
                self.toast(
                    format!(
                        "Box snapped to the detected object ({total_ms} ms). Undo restores your box"
                    ),
                    ToastKind::Info,
                );
                // The snapped keyframe invalidates its dependent span (the
                // same follow-up a committed SetObservationRect gets).
                if let Some(rect) = applied.snapped {
                    self.maybe_start_span_retrack(track, frame.index, rect);
                }
            }
            (EditorJobKind::BoxSnap { .. }, ResultOutcome::DroppedStale { .. }) => {
                log::info!("late snap dropped (document moved)");
            }
            // Failure reported by the Terminal event; the drawn box stays.
            (EditorJobKind::BoxSnap { .. }, ResultOutcome::NoChange { .. }) => {}
            (EditorJobKind::Walk { automatic, .. }, ResultOutcome::Applied(applied)) => {
                self.after_engine_commit(if automatic { "Span retracked" } else { "track" });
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
                        applied.stop_reasons.join(" / "),
                        timings.first().map(|t| t.inference_ms).unwrap_or(0)
                    );
                } else {
                    for text in &applied.stop_reasons {
                        self.toast(format!("Tracked: {text}"), ToastKind::Info);
                    }
                }
            }
            (EditorJobKind::Walk { automatic, .. }, ResultOutcome::DroppedStale { .. }) => {
                log::warn!("[walk] dropped: pin no longer matches");
                if !automatic {
                    self.toast(NOT_APPLIED, ToastKind::Warn);
                }
            }
            (
                EditorJobKind::Walk { automatic, .. },
                ResultOutcome::NoChange {
                    reason: NoChangeReason::NothingAccepted { stop_reasons },
                },
            ) => {
                // A walk that confirmed nothing must never read as a
                // success: "No frames changed" plus the ACTUAL stop reason.
                if !automatic {
                    let reason = stop_reasons
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "no eligible frames".to_string());
                    self.toast(format!("No frames changed: {reason}"), ToastKind::Info);
                } else {
                    log::info!(
                        "span retrack wrote zero frames — {}",
                        stop_reasons.join(" / ")
                    );
                }
            }
            (EditorJobKind::Walk { .. }, ResultOutcome::NoChange { .. }) => {}
            (EditorJobKind::BothDirections { .. }, ResultOutcome::Applied(applied)) => {
                self.after_engine_commit("track both directions");
                self.toast(
                    format!(
                        "Tracked both directions: {} as one edit you can undo",
                        crate::ui::export::count(applied.frames, "box", "boxes")
                    ),
                    ToastKind::Info,
                );
            }
            (EditorJobKind::BothDirections { .. }, ResultOutcome::DroppedStale { .. }) => {
                self.toast(NOT_APPLIED, ToastKind::Warn);
            }
            (
                EditorJobKind::BothDirections { .. },
                ResultOutcome::NoChange {
                    reason: NoChangeReason::NothingAccepted { stop_reasons },
                },
            ) => {
                let reason = stop_reasons
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "no eligible frames".to_string());
                self.toast(format!("No frames changed: {reason}"), ToastKind::Info);
            }
            (EditorJobKind::BothDirections { .. }, ResultOutcome::NoChange { .. }) => {
                self.toast("Tracking cancelled. Nothing was applied", ToastKind::Warn);
            }
        }
    }

    /// After a committed keyframe change: recompute the dependent span up to
    /// the neighboring protected keyframes on the warm tracking worker. A
    /// newer edit supersedes the previous retrack for the same track.
    pub(super) fn maybe_start_span_retrack(
        &mut self,
        track: TrackId,
        seed: FrameIndex,
        rect: NormalizedRect,
    ) {
        // The eligible window from the cached document state: derived frames
        // between the neighboring protected keyframes.
        let Some((lo, hi)) = self.retrack_window(track, seed) else {
            return;
        };
        if lo > hi {
            return; // zero intervening frames (seed abuts another keyframe)
        }
        // Supersede any in-flight retrack for this track: cancel it; its
        // result is revision-pinned and would be dropped anyway.
        let superseded: Vec<u64> = self
            .updating_spans
            .iter()
            .filter(|(t, _, _)| *t == track)
            .map(|(_, job, _)| *job)
            .collect();
        for job in superseded {
            self.bridge.cancel_job(job);
            self.updating_spans.retain(|(_, j, _)| *j != job);
            if let Some(rec) = self
                .jobs
                .iter_mut()
                .find(|j| j.id == job && j.finished.is_none())
            {
                rec.finished = Some(JobOutcomeUi::Cancelled);
                rec.finished_at = Some(Instant::now());
            }
        }
        match self.bridge.start_track_walk(
            track,
            seed,
            rect,
            blurcue_engine::runtime::WalkRequestUi::SpanRetrack,
        ) {
            Ok(job) => {
                self.known_jobs.insert(job);
                self.jobs.push(JobRecord {
                    id: job,
                    kind: JobKindUi::Propagation,
                    label: format!("Retrack Object #{}", track.0),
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
                self.updating_spans.push((track, job, (lo, hi)));
                self.latency.pending_edits.push((track, Instant::now()));
            }
            Err(e) => {
                // A missing tracking pack leaves manual edits usable; the
                // unavailable action is explained once per session.
                if !self.explained_missing_tracker {
                    self.toast(
                        format!(
                            "Neighboring frames were not retracked: {e}. Drawing, moving and undoing still work; install the tracking model pack to retrack spans"
                        ),
                        ToastKind::Warn,
                    );
                    self.explained_missing_tracker = true;
                } else {
                    log::info!("span retrack unavailable: {e}");
                }
            }
        }
    }

    /// The derived-frame window a seed edit invalidates: (lo, hi) inclusive
    /// between the nearest protected keyframes AND capped by the tracked
    /// extent — only EXISTING dependent rows recompute, never unseen video
    /// (None = track not cached or no dependent rows on either side).
    pub(super) fn retrack_window(&self, track: TrackId, seed: FrameIndex) -> Option<(u32, u32)> {
        let marks = self
            .keyframes
            .iter()
            .find(|(t, _)| *t == track)
            .map(|(_, m)| m)?;
        let mut protected: Vec<u32> = marks.iter().map(|m| m.frame).collect();
        protected.sort_unstable();
        let lo = protected
            .iter()
            .rev()
            .find(|f| **f < seed.0)
            .map(|f| f + 1)
            .unwrap_or(0);
        let hi = protected
            .iter()
            .find(|f| **f > seed.0)
            .map(|f| f.saturating_sub(1))
            .unwrap_or(u32::MAX);
        // The window is capped by the media the timeline knows about.
        let hi = hi.min(self.frame_count().saturating_sub(1) as u32);
        // Cap each side by the tracked extent (the farthest existing row
        // within the protected span) — the automatic retrack never extends
        // the track.
        let rows = self.bridge.observations_for_track(track).ok()?;
        let below = rows
            .iter()
            .filter(|o| o.frame.index.0 >= lo && o.frame.index.0 < seed.0)
            .map(|o| o.frame.index.0)
            .min();
        let above = rows
            .iter()
            .filter(|o| o.frame.index.0 > seed.0 && o.frame.index.0 <= hi)
            .map(|o| o.frame.index.0)
            .max();
        match (below, above) {
            (None, None) => None,
            (below, above) => Some((below.unwrap_or(seed.0), above.unwrap_or(seed.0))),
        }
    }

    /// The candidate silhouette as an RGBA texture for the canvas overlay
    /// (green where masked, transparent elsewhere).
    pub(super) fn candidate_texture(
        ctx: &egui::Context,
        c: &blurcue_engine::pipeline::mask::MaskCandidate,
    ) -> Option<egui::TextureHandle> {
        if c.width == 0 || c.height == 0 {
            return None;
        }
        let mut pixels = Vec::with_capacity((c.width as usize) * (c.height as usize) * 4);
        for &on in c.data.iter().take((c.width as usize) * (c.height as usize)) {
            let rgba: [u8; 4] = if on {
                [80, 230, 120, 115]
            } else {
                [0, 0, 0, 0]
            };
            pixels.extend_from_slice(&rgba);
        }
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [c.width as usize, c.height as usize],
            &pixels,
        );
        Some(ctx.load_texture("mask-candidate", image, egui::TextureOptions::NEAREST))
    }

    /// Accept the refine-to-mask preview: ONE undoable AcceptMask with the
    /// exact tight-packed bitmap. Acceptance re-verifies the revision pin:
    /// the SAME document must be open at the SAME head revision the probe
    /// started from, the track must still exist, and the box must still sit
    /// where it was when the candidate was computed (a move while the
    /// preview is open invalidates the candidate — its bitmap lives in the
    /// old pixel coordinates).
    pub(super) fn accept_mask_preview(&mut self) {
        let Some(preview) = self.mask_preview.take() else {
            return;
        };
        if !self.result_pin_matches(&preview.document_id, preview.base_revision) {
            self.toast(
                "The mask preview is out of date: the document changed. Run Refine to mask again",
                ToastKind::Warn,
            );
            return;
        }
        let current = self
            .bridge
            .observations_at(preview.frame)
            .ok()
            .and_then(|rows| rows.into_iter().find(|o| o.track == preview.track));
        let Some(obs) = current else {
            self.toast(
                "The mask preview is out of date: the box no longer exists. Run Refine to mask again",
                ToastKind::Warn,
            );
            return;
        };
        if obs.rect != preview.box_rect {
            self.toast(
                "The mask preview is out of date: the box moved. Run Refine to mask again",
                ToastKind::Warn,
            );
            return;
        }
        let Some(mask) = preview.candidate.to_roi_mask() else {
            self.toast("The mask was empty, so the box was kept", ToastKind::Warn);
            return;
        };
        self.commit_edit(
            EditCommand::AcceptMask {
                track: preview.track,
                frame: preview.frame,
                mask,
            },
            "accept mask",
        );
        self.toast(
            format!(
                "Mask accepted (IoU {:.2}, {:.0}% of the box)",
                preview.candidate.iou,
                preview.candidate.coverage * 100.0
            ),
            ToastKind::Info,
        );
    }

    /// Discard the refine-to-mask preview: keep the box redaction.
    pub(super) fn discard_mask_preview(&mut self) {
        if self.mask_preview.take().is_some() {
            self.toast("Mask discarded. The box was kept", ToastKind::Info);
        }
    }

    // -----------------------------------------------------------------------
    // Propagate dialog
    // -----------------------------------------------------------------------

    pub(super) fn open_propagate_dialog(&mut self) {
        let Some(track) = self.selected else {
            self.toast(
                "Select an object first, then hold its box or interpolate",
                ToastKind::Info,
            );
            return;
        };
        let Some(anchor) = self.nearest_anchor_frame(track) else {
            self.toast(
                "There is no box here to hold or interpolate from",
                ToastKind::Warn,
            );
            return;
        };
        self.propagate_anchor = Some(anchor);
        self.propagate = PropagateDialogState {
            error: None,
            open: true,
            direction: Default::default(),
            extent_end: self.track_last_frame(track),
            use_next_anchor: false,
            mode: Default::default(),
        };
        self.push_dialog(OwnedDialog::Propagate, self.ctx_focus());
    }

    pub(super) fn apply_dock_action(&mut self, action: DockAction) {
        match action {
            DockAction::Select(id) => {
                self.selected = Some(id);
                self.dock.sync_defaults(self.playhead);
                self.reveal_selected_lane();
                // A selection is an editing act: leave the result first
                // screen and (at compact width) put the inspector forward.
                self.result_mode = false;
                self.dock.details_focus = true;
            }
            DockAction::EditAnnotations => {
                // The result first screen's way into editing.
                self.result_mode = false;
                self.dock.details_focus = false;
            }
            DockAction::ResultExport => {
                self.open_export_dialog(None);
            }
            DockAction::RetryAnalysis => {
                self.start_analysis();
            }
            DockAction::ToggleVisible(id, now_visible) => {
                if now_visible {
                    self.hidden.retain(|h| *h != id);
                } else {
                    self.hidden.push(id);
                }
            }
            DockAction::JumpToTrack(track) => {
                // Reveal: jump to the track's first appearance and select it.
                if let Some((lo, _)) = self
                    .spans
                    .iter()
                    .find(|(t, _)| *t == track)
                    .and_then(|(_, s)| *s)
                {
                    self.selected = Some(track);
                    self.dock.sync_defaults(lo);
                    self.set_playhead(lo);
                    self.reveal_selected_lane();
                }
            }
            DockAction::Track {
                forward,
                until_loss,
                span,
            } => {
                self.selected = match self.selected {
                    Some(t) => Some(t),
                    None => return,
                };
                self.start_track_action(forward, until_loss, span);
            }
            DockAction::TrackBoth { until_loss, span } => {
                self.start_track_both(until_loss, span);
            }
            DockAction::OpenPropagate => {
                self.open_propagate_dialog();
            }
            DockAction::RequestMask => {
                let Some(track) = self.selected else { return };
                // Explicit refine-to-mask: probe on the warm mask worker,
                // preview, accept/discard (the button is only enabled when
                // the segmentation pack is present).
                self.start_mask_refine(track);
            }
            DockAction::RevertMask => {
                let Some(track) = self.selected else { return };
                self.commit_edit(
                    EditCommand::RevertMaskToBox {
                        track,
                        frame: self.edit_frame(),
                    },
                    "revert to box",
                );
            }
            DockAction::SuppressSpan { from, to } => {
                let Some(track) = self.selected else { return };
                let span = FrameSpan::new(FrameIndex(from), FrameIndex(to));
                self.commit_edit(EditCommand::SuppressSpan { track, span }, "Span excluded");
            }
            DockAction::ExcludeWholeTrack(track) => {
                let last = self.frame_count().saturating_sub(1).min(u32::MAX as u64) as u32;
                let span = FrameSpan::new(FrameIndex(0), FrameIndex(last));
                self.commit_edit(
                    EditCommand::SuppressSpan { track, span },
                    "Object kept unblurred",
                );
            }
            DockAction::SplitAt(at) => {
                let Some(track) = self.selected else { return };
                self.commit_edit(
                    EditCommand::SplitTrack {
                        track,
                        at: FrameIndex(at),
                    },
                    "split track",
                );
            }
            DockAction::MergeFrom(source) => {
                let Some(target) = self.selected else { return };
                self.commit_edit(
                    EditCommand::MergeTracks { target, source },
                    "Objects merged",
                );
            }
            DockAction::EndHere(at) => {
                let Some(track) = self.selected else { return };
                // "End here": keep through `at`, remove the boxes after it.
                self.commit_edit(
                    EditCommand::TrimTrack {
                        track,
                        from: None,
                        to: Some(FrameIndex(at)),
                    },
                    "end track here",
                );
            }
            DockAction::DeleteTrackConfirmed => {
                let Some(track) = self.selected else { return };
                self.commit_edit(EditCommand::DeleteTrack { track }, "Object deleted");
                self.selected = None;
            }
            DockAction::RemoveSuppression(id) => {
                self.commit_edit(
                    EditCommand::RemoveSuppression { suppression: id },
                    "Exclusion removed",
                );
            }
            DockAction::SetClass(class) => {
                let Some(track) = self.selected else { return };
                self.commit_edit(EditCommand::SetTrackClass { track, class }, "Class changed");
            }
            DockAction::Rename(label) => {
                let Some(track) = self.selected else { return };
                self.commit_edit(EditCommand::SetTrackLabel { track, label }, "Label set");
            }
        }
    }
}
