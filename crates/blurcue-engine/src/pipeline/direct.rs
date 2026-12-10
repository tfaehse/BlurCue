//! Direct-export job: one forward decode; detection, tracking, recovery and
//! rendering overlap; video-only output is the default and an editable
//! project is opt-in from the same pass.
//!
//! Workers per the video execution contract:
//!   decode (media SourceReader) → analysis (batch-one detector views merged
//!   per frame, one ByteTrack tick, optional bounded SAM recovery, project
//!   ingest) → render/encode (compositor + muxer). Audio packets from the
//!   same demuxer flow through the pipeline alongside.
//!
//! The generic worker topology lives in [`crate::pipeline`]; this module
//! binds the concrete adapters (media/project/inference) to it.

use std::path::PathBuf;
use std::sync::Arc;

use blurcue_domain::{ClassId, FrameIndex, FrameKey, ObservationOrigin, SourceId};
use blurcue_inference::{DeviceChoice, PixelView, detector::FrameDetector};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::pipeline::recovery_driver::{RecoveryOutcome, TrackRecoveryDriver};
use crate::pipeline::{
    AnalysisOut, AnalyzedFrame, AudioPacket, CancelFlag, FrameAnalyzer, FrameSink, FrameSource,
    PipelineTrace, QueueCaps, SinkStats, SourceFrame,
};
use crate::settings::Settings;
use crate::tracking::{ByteTracker, EndReason, MatchSource, TrackedDetection, TrackerConfig};

/// Options frozen at job start (the spec: direct exports pin settings).
#[derive(Clone, Debug)]
pub struct DirectExportOptions {
    pub source: PathBuf,
    pub output_video: PathBuf,
    /// Opt-in: also write one reopenable project from the same pass.
    pub project_output: Option<PathBuf>,
    pub settings: Settings,
    pub detector_device: DeviceChoice,
    /// Queue capacities (exposed for the bounded-queue backpressure tests).
    pub caps: QueueCaps,
    /// Offline reverse pass policy (the same settings Auto-annotate honors;
    /// frozen at job start).
    pub backfill: crate::pipeline::backfill::BackfillOptions,
    /// Where the detector and tracking packs are resolved (the runtime's
    /// own root; `UserDirs::from_os()` for the CLI).
    pub user_dirs: crate::resources::UserDirs,
}

impl Default for DirectExportOptions {
    fn default() -> Self {
        Self {
            source: PathBuf::new(),
            output_video: PathBuf::new(),
            project_output: None,
            settings: Settings::default(),
            detector_device: DeviceChoice::Auto,
            caps: QueueCaps::default(),
            backfill: crate::pipeline::backfill::BackfillOptions::default(),
            user_dirs: crate::resources::UserDirs::from_os(),
        }
    }
}

/// Per-frame analyzer for the direct path. Owns tracker state; every
/// scheduled view is a separate batch-one detector call and the tracker
/// ticks exactly once per frame — after all tile results are merged.
pub struct DirectAnalyzer {
    pub detector: Box<dyn FrameDetector>,
    pub tracker: ByteTracker,
    pub settings: Settings,
    pub class_ids: Vec<ClassId>,
    /// Optional UETrack-S recovery driver (absent in box-only mode — a
    /// supported state; binding happens when a verified pack is installed).
    pub recovery: Option<TrackRecoveryDriver>,
    /// Lightweight frame-to-frame camera motion estimator (CMC).
    pub cmc: crate::tracking::CameraMotionEstimator,
    /// Project writer when project output is selected (None = video only).
    pub project: Option<blurcue_project::ProjectDocument>,
}

impl DirectAnalyzer {
    fn build_detector_config(
        &self,
        roi_hints: Vec<blurcue_domain::NormalizedRect>,
    ) -> blurcue_inference::DetectorConfig {
        let class_map = blurcue_domain::ClassMap::application();
        let class_low_thresholds: Vec<(ClassId, f32)> = self
            .class_ids
            .iter()
            .filter_map(|&cid| {
                let name = class_map.name(cid)?;
                Some((cid, self.settings.detector.low_threshold_for(name)))
            })
            .collect();
        blurcue_inference::DetectorConfig {
            high_score_threshold: self.settings.detector.high_score_threshold,
            low_score_threshold: self.settings.detector.low_score_threshold,
            class_low_thresholds,
            selected_classes: self.class_ids.clone(),
            merge_iou: self.settings.detector.merge_iou,
            margin: 0.0, // raw geometry; margin applied only for rendering
            view_schedule: self.settings.detector.view_schedule().into(),
            roi_zoom_refine: self.settings.detector.roi_zoom_refine,
            roi_hints,
            max_batch_size: self.settings.detector.max_batch_size.max(1) as usize,
        }
    }

    fn finish_frame_after_detect(
        &mut self,
        frame: &SourceFrame,
        view: &PixelView<'_>,
        camera_shift: (f32, f32),
        dets: &[blurcue_inference::detector::Detection],
        view_calls: u64,
    ) -> Result<AnalysisOut, EngineError> {
        // 2. One ByteTrack tick for this frame (even when every view was
        //    empty) — compensated for global camera motion, after cross-view merge.
        let tracked: Vec<TrackedDetection> = dets
            .iter()
            .map(|d| TrackedDetection {
                rect: d.rect,
                class: d.class,
                score: d.score,
            })
            .collect();
        let mut tick =
            self.tracker
                .tick_with_camera_shift(FrameIndex(frame.index), &tracked, camera_shift);

        // 3. Bounded UETrack recovery for eligible established tracks that
        //    both association passes missed. Ordinary matched frames incur
        //    zero visual-tracker calls; recovery needs a reliable anchor and
        //    a bounded gap, and rejected steps never erase a valid box.
        //    Acceptances are COLLECTED first and reacquired only after the
        //    joint same-class claim resolution below: a recovery proposal
        //    colliding with a detection-backed owner this frame must not
        //    move the tracker state before ownership is decided.
        let mut accepted_recovery: Vec<(u64, blurcue_domain::NormalizedRect, f32, ClassId, bool)> =
            Vec::new();
        if let Some(driver) = self.recovery.as_mut() {
            // Keep visual states seeded from accepted anchors. Only newer
            // detector/human evidence refreshes the rolling state (recovery
            // acceptances also reset time_since_update but never touch the
            // anchor).
            for state in self.tracker.states() {
                if state.time_since_update == 0 {
                    if let Some(anchor) = state.anchor.clone() {
                        driver.seed(state.id, anchor.frame, anchor.rect, anchor.score, view);
                    }
                }
            }
            for state in self.tracker.states() {
                if state.time_since_update == 0 {
                    continue;
                }
                let Some(anchor) = state.anchor.clone() else {
                    continue;
                };
                let ctx = crate::tracking::RecoveryContext {
                    session_track: state.id,
                    anchor_frame: anchor.frame,
                    anchor_rect: anchor.rect,
                    anchor_score: anchor.score,
                    // The ACTUAL motion prediction for this frame (the
                    // tracker's predict pass already ran), not the stale
                    // last-known rect.
                    predicted_rect: state.predicted,
                    current_frame: FrameIndex(frame.index),
                    consecutive_failed_attempts: 0, // per-track counter lives in the driver
                };
                match driver.recover(state.id, &ctx, view, state.class) {
                    RecoveryOutcome::Accepted { rect, confidence } => {
                        accepted_recovery.push((
                            state.id,
                            rect,
                            confidence.clamp(0.0, 1.0),
                            state.class,
                            state.confirmed,
                        ));
                    }
                    RecoveryOutcome::Rejected { reason } => {
                        log::debug!("recovery rejected track {}: {reason}", state.id);
                    }
                    RecoveryOutcome::WindowExpired => {
                        if let Some(end) = self.tracker.end_track(
                            state.id,
                            FrameIndex(frame.index),
                            EndReason::WindowExpired,
                        ) {
                            tick.ends.push(end);
                        }
                        driver.forget(state.id);
                    }
                    RecoveryOutcome::TooManyFailures => {
                        if let Some(end) = self.tracker.end_track(
                            state.id,
                            FrameIndex(frame.index),
                            EndReason::RecoveryFailed,
                        ) {
                            tick.ends.push(end);
                        }
                        driver.forget(state.id);
                    }
                    RecoveryOutcome::Ineligible { reason } => {
                        log::trace!("recovery ineligible track {}: {reason}", state.id);
                    }
                }
            }
        }

        // 3b. Joint same-class claim resolution BEFORE storage/rendering:
        //     one owner per physical object per class. Recovery proposals
        //     that collide with detection-backed claims are dropped (each
        //     counts a failed attempt → bounded retirement); spawns that
        //     duplicate established claims are cancelled.
        let resolution = crate::tracking::resolve_same_class_claims(
            accepted_recovery
                .iter()
                .map(
                    |(id, rect, score, class, confirmed)| crate::tracking::TrackUpdate {
                        session_track: *id,
                        rect: *rect,
                        class: *class,
                        score: *score,
                        source: MatchSource::HighScore,
                        confirmed: *confirmed,
                    },
                )
                .collect(),
            std::mem::take(&mut tick.updates),
            std::mem::take(&mut tick.spawns),
        );
        tick.updates = resolution.updates;
        tick.spawns = resolution.spawns;
        for (id, _) in &resolution.dropped_recovery {
            // No reacquire for the dropped claim: the tracker state must not
            // advance onto geometry the resolution refused. The failed-
            // attempts bound then retires a persistent duplicate within a
            // couple of frames.
            if let Some(driver) = self.recovery.as_mut() {
                driver.bump_failure(*id);
                if driver.failed_attempts(*id) >= driver.policy().max_failed_attempts {
                    if let Some(end) = self.tracker.end_track(
                        *id,
                        FrameIndex(frame.index),
                        EndReason::RecoveryFailed,
                    ) {
                        tick.ends.push(end);
                    }
                    driver.forget(*id);
                }
            }
        }
        for (id, _) in &resolution.dropped_updates {
            if let Some(end) =
                self.tracker
                    .end_track(*id, FrameIndex(frame.index), EndReason::RecoveryFailed)
            {
                tick.ends.push(end);
            }
            if let Some(driver) = self.recovery.as_mut() {
                driver.forget(*id);
            }
        }
        for (id, _) in &resolution.suppressed_spawns {
            self.tracker.cancel_spawn(*id);
        }
        // Kept recovery claims: commit visual state and reacquire under the
        // existing ID (using resolved geometry, which may have reclaimed a
        // colliding fresh detection); the missed frame itself must be redacted.
        for kept in resolution.recovered {
            if let Some(driver) = self.recovery.as_mut() {
                driver.commit_recovery(kept.session_track);
            }
            self.tracker
                .reacquire(kept.session_track, FrameIndex(frame.index), kept.rect);
            tick.recovered.push(kept);
        }
        // Forget all aged-out/retired tracks from the recovery driver so
        // per-track visual state never leaks over long clips.
        if let Some(driver) = self.recovery.as_mut() {
            for e in &tick.ends {
                driver.forget(e.session_track);
            }
        }

        // 4. Finalize: ingest into the project (when selected). Rendering runs
        //    from the committed project snapshot in pass 2.
        if let Some(project) = self.project.as_mut() {
            project
                .ingest_frame(build_ingest_with_detector(
                    &tick,
                    frame,
                    &self.settings.detector,
                ))
                .map_err(EngineError::from)?;
        }

        Ok(AnalysisOut {
            view_calls,
            tracker_ticks: 1,
            detection_count: dets.len(),
            shapes: Vec::new(),
        })
    }
}

impl FrameAnalyzer for DirectAnalyzer {
    fn finish(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    fn preferred_batch_size(&self) -> usize {
        let max_batch = self.settings.detector.max_batch_size.max(1) as usize;
        if !self.settings.detector.roi_zoom_refine && self.detector.can_batch_frames(max_batch) {
            max_batch
        } else {
            1
        }
    }

    fn analyze(&mut self, frame: &SourceFrame) -> Result<AnalysisOut, EngineError> {
        let key = FrameKey::new(SourceId(1), FrameIndex(frame.index));
        let view = PixelView::new(&frame.pixels, frame.width, frame.height, frame.width * 3);

        // 0. Estimate global camera translation (CMC) before prediction & ROI hints.
        let camera_shift =
            self.cmc
                .estimate(&frame.pixels, frame.width, frame.height, frame.width * 3);

        // Build ROI hints from small active tracks (compensated for camera shift).
        let roi_hints: Vec<blurcue_domain::NormalizedRect> =
            if self.settings.detector.roi_zoom_refine {
                self.tracker
                    .states()
                    .into_iter()
                    .filter(|s| s.predicted.w.max(s.predicted.h) <= 0.06)
                    .filter_map(|s| {
                        blurcue_domain::NormalizedRect::new(
                            (s.predicted.x + camera_shift.0).clamp(0.0, 1.0 - s.predicted.w),
                            (s.predicted.y + camera_shift.1).clamp(0.0, 1.0 - s.predicted.h),
                            s.predicted.w,
                            s.predicted.h,
                        )
                        .ok()
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let mut dets: Vec<blurcue_inference::detector::Detection> = Vec::new();
        let cfg = self.build_detector_config(roi_hints);
        let trace = self
            .detector
            .detect_frame(&view, key, &cfg, &mut dets)
            .map_err(EngineError::from)?;

        self.finish_frame_after_detect(frame, &view, camera_shift, &dets, trace.view_calls)
    }

    fn analyze_batch(&mut self, frames: &[SourceFrame]) -> Result<Vec<AnalysisOut>, EngineError> {
        if frames.len() <= 1 || self.preferred_batch_size() <= 1 {
            return frames.iter().map(|f| self.analyze(f)).collect();
        }
        let views: Vec<PixelView<'_>> = frames
            .iter()
            .map(|f| PixelView::new(&f.pixels, f.width, f.height, f.width * 3))
            .collect();
        let inputs: Vec<(&PixelView<'_>, FrameKey)> = frames
            .iter()
            .zip(&views)
            .map(|(f, v)| (v, FrameKey::new(SourceId(1), FrameIndex(f.index))))
            .collect();
        let cfg = self.build_detector_config(Vec::new());
        let batch_dets = self
            .detector
            .detect_frames_batch(&inputs, &cfg)
            .map_err(EngineError::from)?;

        let mut outs = Vec::with_capacity(frames.len());
        for ((frame, view), (dets, trace)) in frames.iter().zip(&views).zip(batch_dets) {
            let camera_shift =
                self.cmc
                    .estimate(&frame.pixels, frame.width, frame.height, frame.width * 3);
            outs.push(self.finish_frame_after_detect(
                frame,
                view,
                camera_shift,
                &dets,
                trace.view_calls,
            )?);
        }
        Ok(outs)
    }
}

/// Map one tick's output into project ingest records (session → project
/// mapping is allocated inside the project document on first sight).
/// Public for the qualification example (`examples/many_tracks`), which
/// drives the production ingest deterministically.
///
/// A genuine class-matched Detection at or above the recorded high threshold
/// is a detector keyframe (protected boundary). Recovery rows are the visual
/// tracker's work — their confidence is never detector evidence, so they
/// stay derived regardless of score.
pub fn build_ingest(
    tick: &crate::tracking::TrackerTick,
    frame: &SourceFrame,
    high_score_threshold: f32,
) -> blurcue_project::document::IngestFrame {
    let detector = crate::settings::DetectorSettings {
        high_score_threshold,
        ..crate::settings::Settings::default().detector
    };
    build_ingest_with_detector(tick, frame, &detector)
}

/// Build an [`IngestFrame`] honoring per-class `high_threshold_for()` overrides
/// so classes with lower per-class high thresholds still receive detector anchors.
pub fn build_ingest_with_detector(
    tick: &crate::tracking::TrackerTick,
    frame: &SourceFrame,
    detector: &crate::settings::DetectorSettings,
) -> blurcue_project::document::IngestFrame {
    let class_map = blurcue_domain::ClassMap::application();
    let mut detections = Vec::new();
    // Recovery observations first: the missed frame itself gets an
    // observation with origin Recovery (review distinguishes it).
    for r in &tick.recovered {
        detections.push(blurcue_project::document::IngestDetection {
            session_track: r.session_track,
            class: r.class,
            rect: r.rect,
            origin: ObservationOrigin::Recovery,
            score: Some(r.score),
            anchor: None,
        });
    }
    let detector_anchor =
        |class: ClassId, score: f32| -> Option<(blurcue_domain::ObservationAnchor, String)> {
            let threshold = class_map
                .name(class)
                .map(|name| detector.high_threshold_for(name))
                .unwrap_or(detector.high_score_threshold);
            (score >= threshold).then(|| {
                (
                    blurcue_domain::ObservationAnchor::Detector,
                    format!("score>={threshold:.2}"),
                )
            })
        };
    for u in &tick.updates {
        detections.push(blurcue_project::document::IngestDetection {
            session_track: u.session_track,
            class: u.class,
            rect: u.rect,
            origin: ObservationOrigin::Detection,
            score: Some(u.score),
            anchor: detector_anchor(u.class, u.score),
        });
    }
    for s in &tick.spawns {
        detections.push(blurcue_project::document::IngestDetection {
            session_track: s.session_track,
            class: s.class,
            rect: s.rect,
            origin: ObservationOrigin::Detection,
            score: Some(s.score),
            anchor: detector_anchor(s.class, s.score),
        });
    }
    let mut track_events = Vec::new();
    for s in &tick.spawns {
        track_events.push(blurcue_project::document::TrackEvent::SessionFirstSeen {
            session_track: s.session_track,
            class: s.class,
            origin: blurcue_domain::TrackOrigin::Detection,
        });
    }
    for e in &tick.ends {
        track_events.push(blurcue_project::document::TrackEvent::SessionEnded {
            session_track: e.session_track,
            last_frame: e.last_frame,
            reason: match e.reason {
                EndReason::WindowExpired => blurcue_domain::TrackEndReason::RetiredWindowExpired,
                EndReason::RecoveryFailed => blurcue_domain::TrackEndReason::RetiredRecoveryFailed,
                EndReason::User => blurcue_domain::TrackEndReason::EndedByUser,
            },
        });
    }
    blurcue_project::document::IngestFrame {
        key: FrameKey::new(SourceId(1), FrameIndex(frame.index)),
        time: blurcue_domain::MediaTime::new(
            frame.pts,
            blurcue_domain::Rational::new(frame.time_base.0, frame.time_base.1),
        ),
        detections,
        track_events,
    }
}

/// Assemble and run one direct-export job end to end: full automatic pass
/// (forward analysis + offline refinement) into a transient project, then
/// render the committed generation. The transient analysis project becomes
/// the opt-in project output; otherwise it is removed after video publication.
pub fn run_direct_export(
    opts: DirectExportOptions,
    cancel: CancelFlag,
    trace: Arc<PipelineTrace>,
) -> Result<(crate::jobs::JobReceipt, Arc<PipelineTrace>), EngineError> {
    run_direct_export_complete(opts, cancel, trace)
}

/// The receipt's detector-schedule evidence: the frozen schedule, the
/// source dimensions it was planned against (first analyzed frame),
/// planned views for those dimensions, and the OBSERVED session runs from
/// the real detector boundary (pipeline trace sum — never a form
/// assertion).
fn schedule_receipt(
    schedule: &crate::settings::ViewSchedule,
    trace: &std::sync::Arc<crate::pipeline::PipelineTrace>,
    presented_frames: u64,
) -> Option<crate::jobs::DetectorScheduleReceipt> {
    let (w, h) = trace.first_frame_dims();
    let views = blurcue_inference::detector::tiles::plan_views(w, h, &(*schedule).into());
    let mode = match schedule {
        crate::settings::ViewSchedule::FullFrameOnly => "full",
        crate::settings::ViewSchedule::Auto { .. } => "auto",
    };
    Some(crate::jobs::DetectorScheduleReceipt {
        mode,
        source_width: w,
        source_height: h,
        planned_views_per_frame: views.len() as u32,
        observed_view_calls: trace.detector_view_calls(),
        // The job's own frame count: analysis_completions would also count
        // the backward pass's separate decode in Complete mode.
        presented_frames,
    })
}

/// Direct automatic export under the default coverage policy: finish the
/// full automatic pass (forward analysis + backward backfill) BEFORE any
/// encoding, then render the committed generation with an indexed second
/// decode. The transient analysis project becomes the opt-in project
/// output; otherwise it is removed after the video publishes. A failure or
/// cancellation leaves no output video and removes the transient project.
fn run_direct_export_complete(
    opts: DirectExportOptions,
    cancel: CancelFlag,
    trace: Arc<PipelineTrace>,
) -> Result<(crate::jobs::JobReceipt, Arc<PipelineTrace>), EngineError> {
    if opts.output_video.exists() {
        return Err(EngineError::Job(format!(
            "output exists: {} (refusing to overwrite)",
            opts.output_video.display()
        )));
    }
    // Transient analysis project beside the output (same volume → atomic
    // rename/move works). Never a user-visible project unless opted in.
    let stem = opts
        .output_video
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".into());
    let parent = opts
        .output_video
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let temp_project = parent.join(format!(".{stem}.auto-{}.blurcue", std::process::id()));
    crate::editor::EditorSession::discard_staged(&temp_project);
    let _ = std::fs::remove_file(&temp_project);

    let result = (|| {
        // --- pass 1: full automatic analysis into the transient project ---
        let reader = SourceReader::open(&opts.source)?;
        let probe = reader.probe().clone();
        let video = probe.video.clone().ok_or_else(|| {
            EngineError::Media(blurcue_media::MediaError::UnsupportedInput(
                "no video stream".into(),
            ))
        })?;
        drop(reader);
        let project = blurcue_project::ProjectDocument::create(
            &temp_project,
            blurcue_project::document::SourceBinding {
                path: opts.source.clone(),
                stream_index: video.stream_index,
                fingerprint: probe.fingerprint.content.clone(),
                bytes: probe.fingerprint.bytes,
                duration_seconds: probe.fingerprint.duration_seconds,
                coded_width: video.coded_width,
                coded_height: video.coded_height,
                orientation: video.orientation,
                time_base: video.time_base,
                start_pts: video.start_pts,
            },
            &blurcue_domain::ClassMap::application(),
        )?;
        drop(project);

        let settings = opts.settings.clone();
        let device = opts.detector_device;
        let dirs = opts.user_dirs.clone();
        let (generation, _) = crate::pipeline::analyze::run_project_analysis(
            &opts.user_dirs,
            &temp_project,
            &settings,
            &opts.backfill,
            device,
            opts.caps,
            "direct-auto",
            &cancel,
            trace.clone(),
            Box::new(move |path, resolved| {
                let project = blurcue_project::ProjectDocument::open(path)?;
                let analyzer =
                    build_detector_analyzer(&dirs, Some(project), resolved.clone(), device)?;
                Ok(Box::new(analyzer) as Box<dyn FrameAnalyzer>)
            }),
        )?;
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        // --- pass 2: render the committed generation (zero inference) -----
        let render_receipt = crate::pipeline::render::run_reviewed_export(
            crate::pipeline::render::RenderOptions {
                project_path: temp_project.clone(),
                output_video: opts.output_video.clone(),
                settings: settings.clone(),
                caps: opts.caps,
            },
            cancel.clone(),
            trace.clone(),
        )?;

        // The transient project becomes the opt-in project output, or is
        // removed. Sidecars travel with it.
        match &opts.project_output {
            Some(dest) => {
                if dest.exists() {
                    return Err(EngineError::Job(format!(
                        "project destination exists: {} (refusing to overwrite)",
                        dest.display()
                    )));
                }
                for suffix in ["", "-wal", "-shm"] {
                    let _ = std::fs::rename(
                        format!("{}{suffix}", temp_project.display()),
                        format!("{}{suffix}", dest.display()),
                    );
                }
            }
            None => {
                crate::editor::EditorSession::discard_staged(&temp_project);
            }
        }

        Ok((
            crate::jobs::JobReceipt {
                kind: crate::jobs::JobKind::DirectExport,
                outputs: vec![opts.output_video.clone()],
                output_sha256: if render_receipt.output_sha256.is_empty() {
                    vec![sha256_of(&opts.output_video)?]
                } else {
                    render_receipt.output_sha256
                },
                frames_written: render_receipt.frames_written,
                audio_packets_written: render_receipt.audio_packets_written,
                revision: None,
                detector_schedule: schedule_receipt(
                    &opts.settings.detector.view_schedule(),
                    &trace,
                    render_receipt.frames_written,
                ),
                job_tag: format!(
                    "direct-auto-complete-gen{generation}-{}",
                    opts.source
                        .file_name()
                        .unwrap_or_else(|| std::ffi::OsStr::new("video"))
                        .to_string_lossy()
                ),
            },
            trace,
        ))
    })();

    match result {
        Ok(ok) => Ok(ok),
        Err(e) => {
            // No partial output may survive: remove the transient project
            // (the video writer never published on failure).
            crate::editor::EditorSession::discard_staged(&temp_project);
            let _ = std::fs::remove_file(&temp_project);
            Err(e)
        }
    }
}

/// Assemble the batch-one detector analyzer (detector + ByteTrack + optional
/// recovery) writing into `project` when one is given. Shared by the
/// direct-export and staged auto-annotate entry points.
pub(crate) fn build_detector_analyzer(
    dirs: &crate::resources::UserDirs,
    project: Option<blurcue_project::ProjectDocument>,
    settings: Settings,
    detector_device: DeviceChoice,
) -> Result<DirectAnalyzer, EngineError> {
    let (model_path, manifest_path) = dirs
        .resolve_detector_for_choice(settings.detector.variant)
        .ok_or_else(|| {
            EngineError::Config(format!(
                "detector model ({}) missing from resources",
                settings.detector.variant.as_str()
            ))
        })?;
    let detector = blurcue_inference::load_detector(&model_path, &manifest_path, detector_device)?;
    log::info!(
        "detector active: provider {} ({})",
        detector.device_report().actual_provider,
        detector.device_report().detail
    );
    let class_map = blurcue_domain::ClassMap::application();
    let class_ids: Vec<ClassId> = settings
        .detector
        .selected_classes
        .iter()
        .filter_map(|n| class_map.id_of(n))
        .collect();
    let class_thresholds: Vec<(ClassId, f32, f32)> = settings
        .detector
        .classes
        .iter()
        .filter_map(|(name, _)| {
            let cid = class_map.id_of(name)?;
            Some((
                cid,
                settings.detector.high_threshold_for(name),
                settings.detector.low_threshold_for(name),
            ))
        })
        .collect();
    Ok(DirectAnalyzer {
        detector: Box::new(detector),
        tracker: ByteTracker::new(TrackerConfig {
            high_score_threshold: settings.detector.high_score_threshold,
            low_score_threshold: settings.detector.low_score_threshold,
            class_thresholds,
            high_gate_distance: settings.tracking.high_gate_distance,
            low_gate_distance: settings.tracking.low_gate_distance,
            max_age_frames: settings.tracking.max_age_frames,
            min_hits: settings.tracking.min_hits,
            ..TrackerConfig::default()
        }),
        cmc: crate::tracking::CameraMotionEstimator::new(),
        class_ids,
        recovery: bind_recovery(dirs, &settings, detector_device),
        project,
        settings,
    })
}

/// Bind the UETrack recovery driver when a verified tracking pack is
/// installed and the settings enable recovery. UETrack-B is preferred; a
/// cached UETrack-S install is the explicit low-resource fallback. Absent
/// pack → None with a logged reason (box-only mode is a supported state,
/// never a fallback).
pub fn bind_recovery(
    dirs: &crate::resources::UserDirs,
    settings: &Settings,
    device: DeviceChoice,
) -> Option<TrackRecoveryDriver> {
    if !settings.recovery.enabled {
        log::info!("visual recovery disabled by settings; box-only mode");
        return None;
    }
    // Honor an explicit per-job variant choice; Auto resolves to the
    // installed-best pack (Base preferred, Small the explicit fallback).
    let explicit_kind = match settings.recovery.variant {
        crate::settings::TrackerVariantChoice::Base => {
            Some(crate::resources::PackKind::TrackingBase)
        }
        crate::settings::TrackerVariantChoice::Small => Some(crate::resources::PackKind::Tracking),
        crate::settings::TrackerVariantChoice::Auto => None,
    };
    let resolved = match explicit_kind {
        Some(kind) => dirs.installed_model_pack(kind).map(|dir| (kind, dir)),
        None => dirs.preferred_tracking_pack(),
    };
    let Some((pack_kind, pack_dir)) = resolved else {
        log::info!(
            "no tracking pack installed for variant {:?}; automatic annotation \
             runs without visual recovery",
            settings.recovery.variant.as_str()
        );
        return None;
    };
    match blurcue_inference::tracking::UeTrackGraph::open_verified(&pack_dir, device) {
        Ok(graph) => {
            log::info!(
                "visual recovery active: variant {} revision {} graph {} provider {}",
                graph.variant().as_str(),
                graph.revision(),
                &graph.model_sha256()[..16],
                graph.device_report().actual_provider
            );
            if let Some(variant) = pack_kind.tracker_variant() {
                debug_assert_eq!(variant, graph.variant());
            }
            Some(TrackRecoveryDriver::open(
                graph,
                crate::tracking::RecoveryPolicy::from_settings(&settings.recovery),
            ))
        }
        Err(e) => {
            log::warn!("tracking pack failed to activate ({e}); box-only mode");
            None
        }
    }
}

/// Sink that discards rendered frames (analyze path has no render worker).
pub(crate) struct NullSink;

impl FrameSink for NullSink {
    fn write_frame(&mut self, _frame: AnalyzedFrame) -> Result<(), EngineError> {
        Ok(())
    }

    fn write_audio(&mut self, _packet: &AudioPacket) -> Result<(), EngineError> {
        Ok(())
    }

    fn finalize(self: Box<Self>) -> Result<SinkStats, EngineError> {
        Ok(SinkStats {
            frames_written: 0,
            audio_packets_written: 0,
        })
    }

    fn discard(self: Box<Self>) {}
}

/// SHA-256 of a file, streamed (receipt/hash evidence).
pub(crate) fn sha256_of(path: &std::path::Path) -> Result<String, EngineError> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(crate::EngineError::Io)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(crate::EngineError::Io)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Frame-source adapter over the media reader for the pipeline topology.
pub struct MediaFrameSource {
    pub reader: SourceReader,
}

impl FrameSource for MediaFrameSource {
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, EngineError> {
        match self.reader.next_video()? {
            Some(f) => Ok(Some(SourceFrame {
                index: f.index.0,
                pts: f.time.pts,
                time_base: (f.time.time_base.num, f.time.time_base.den),
                width: f.pixels.width(),
                height: f.pixels.height(),
                pixels: f.pixels.into_vec(),
            })),
            None => Ok(None),
        }
    }

    fn take_audio(&mut self) -> Vec<AudioPacket> {
        self.reader
            .take_audio_packets()
            .into_iter()
            .map(|p| AudioPacket {
                pts_out: p.pts, // plan time base == source tb; muxer rescales
                media: p,
            })
            .collect()
    }
}
