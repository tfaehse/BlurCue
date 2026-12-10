//! Background job orchestration for [`super::EngineRuntime`].
//!
//! Owns the internal [`RuntimeJobEvent`] envelope (keeping engine-internal
//! handoffs like `StagedReady` and `EditorRaw` out of the public
//! [`JobEventUi`] enum), staged-analysis publication, job starters, and
//! event polling / editor-result settlement.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blurcue_domain::{
    EditFootprint, FrameIndex, FrameKey, NormalizedRect, RevisionId, SourceId, TrackId,
};

use crate::EngineError;
use crate::editor::EditorSession;
use crate::jobs::executor::{JobEnd, JobEvent, JobId, ProgressSample, ProgressSource, WaitError};
use crate::pipeline::PipelineTrace;
use crate::pipeline::analyze as staged_pipeline;
use crate::pipeline::direct::{DirectExportOptions, run_direct_export};
use crate::pipeline::render::{RenderOptions, run_reviewed_export};

use super::types::{
    BatchProbeUi, BridgeError, BridgeResult, DetectorVariantUi, DeviceChoiceUi, DirectExportUi,
    DocumentChanges, EditAck, JobEventUi, JobKindUi, JobOutcomeUi, JobReceiptUi, ProjectInfo,
    ReviewedExportUi, SINGLE_SOURCE, WalkRequestUi,
};
use super::{EngineRuntime, map_engine_err, sweep_dir_of};

/// Bookkeeping for an analysis job started by this runtime: the base revision
/// the result is pinned to and, once the staged pass succeeds, the staging
/// file awaiting publication into the open document.
#[derive(Clone)]
pub(super) struct AnalysisJobState {
    pub(super) base: RevisionId,
    pub(super) staged: Option<PathBuf>,
}

/// Internal event stream of [`super::EngineRuntime`]'s `JobRegistry`.
///
/// Wraps public [`JobEventUi`] events alongside engine-internal handoffs
/// (`StagedReady`, `EditorRaw`) that [`EngineRuntime::poll_job_event`]
/// consumes on the owning thread and never surfaces to front ends.
pub(super) enum RuntimeJobEvent {
    Public(JobEventUi),
    /// A staged auto-annotate finished and awaits atomic publication into the
    /// open document when its `Terminal` is drained.
    StagedReady {
        job: u64,
        staging_path: PathBuf,
        base_revision: u64,
        generation: u32,
    },
    /// A box-snap or walk worker delivered its raw result for pin-checked
    /// settlement into `JobEventUi::EditorResult`.
    EditorRaw(crate::session::RawJobResult),
}

impl JobEvent for RuntimeJobEvent {
    type Outcome = JobOutcomeUi;

    fn terminal(job: JobId, outcome: JobOutcomeUi) -> Self {
        RuntimeJobEvent::Public(JobEventUi::Terminal { job, outcome })
    }

    fn progress(job: JobId, sample: ProgressSample) -> Self {
        RuntimeJobEvent::Public(JobEventUi::Progress {
            job,
            completed: sample.completed,
            total: sample.total,
            stage: sample.stage,
        })
    }

    fn failed(message: String) -> JobOutcomeUi {
        JobOutcomeUi::Failed(message)
    }
}

/// The terminal outcome of an engine call that either produced a receipt
/// or failed (cancellation is its own outcome).
pub(super) fn outcome_of<T>(
    result: Result<T, EngineError>,
    receipt: impl FnOnce(T) -> JobReceiptUi,
) -> JobOutcomeUi {
    match result {
        Ok(value) => JobOutcomeUi::Completed(receipt(value)),
        Err(e) => match map_engine_err(e) {
            BridgeError::Cancelled => JobOutcomeUi::Cancelled,
            other => JobOutcomeUi::Failed(other.to_string()),
        },
    }
}

/// An empty receipt of `kind` tagged `job_tag` (fields set by the caller).
pub(super) fn receipt(kind: JobKindUi, job_tag: String) -> JobReceiptUi {
    JobReceiptUi {
        kind,
        outputs: Vec::new(),
        output_sha256: Vec::new(),
        frames_written: 0,
        audio_packets_written: 0,
        revision: None,
        detector_schedule: None,
        project_label: None,
        job_tag,
    }
}

/// One mask-probe request for the open document's source (the embedding key
/// covers source identity, frame, display transform and the pack revision —
/// never the prompt box, so different boxes on one frame share an encoder
/// run).
fn snap_request(
    info: &ProjectInfo,
    frame: FrameKey,
    rect: NormalizedRect,
    centre_point: bool,
) -> crate::pipeline::mask::MaskRefineRequest {
    crate::pipeline::mask::MaskRefineRequest {
        source: info.source.path.clone(),
        fingerprint: info.source.fingerprint.clone(),
        frame: FrameIndex(frame.index.0),
        rect,
        orientation: info.source.orientation,
        source_width: info.source.display_width,
        source_height: info.source.display_height,
        device: crate::DeviceChoice::Auto,
        project: Some(info.path.clone()),
        centre_point,
    }
}

/// The frame count the OPEN document reports right now (0 when unknown or
/// no project). Live queries beat the stale `ProjectInfo` snapshot: the
/// presentation index persists shortly after a video is opened, and job
/// totals frozen from the pre-index snapshot render as "123 / ?" forever.
fn live_frame_count(bridge: &EngineRuntime, source_path: &Path) -> u64 {
    let matches = bridge
        .info
        .as_ref()
        .is_some_and(|i| i.source.path == *source_path);
    if !matches {
        return 0;
    }
    bridge
        .session()
        .ok()
        .and_then(|s| s.frame_count(SINGLE_SOURCE).ok())
        .filter(|c| *c > 0)
        .unwrap_or(0)
}

fn receipt_to_ui(receipt: crate::jobs::JobReceipt) -> JobReceiptUi {
    JobReceiptUi {
        kind: match receipt.kind {
            crate::jobs::JobKind::DirectExport => JobKindUi::DirectExport,
            crate::jobs::JobKind::Analyze => JobKindUi::Analyze,
            crate::jobs::JobKind::Render => JobKindUi::Render,
            crate::jobs::JobKind::Propagation => JobKindUi::Propagation,
            crate::jobs::JobKind::LiveMask => JobKindUi::MaskRefine,
            crate::jobs::JobKind::MaskBatch => JobKindUi::MaskBatch,
        },
        outputs: receipt.outputs,
        output_sha256: receipt.output_sha256,
        frames_written: receipt.frames_written,
        audio_packets_written: receipt.audio_packets_written,
        revision: receipt.revision,
        job_tag: receipt.job_tag,
        detector_schedule: receipt.detector_schedule,
        project_label: None,
    }
}

/// Total frame count for a project path (read through the engine session so
/// no project types are named here). Errors surface as `None` (spinner).
fn engine_total_frames(project_path: &Path) -> Option<u64> {
    let session = EditorSession::open(project_path).ok()?;
    session.frame_count(SourceId(1)).ok()
}

impl EngineRuntime {
    /// Publish (or discard) the staged generation of an analysis job. The
    /// publish re-checks the base revision on the open document: an
    /// intervening edit makes the result stale — the staged copy is
    /// discarded, the prior generation kept, and the outcome reports it.
    fn publish_analysis_if_ready(&mut self, job: u64, outcome: JobOutcomeUi) -> JobOutcomeUi {
        let Some(state) = self.analysis_jobs.get(&job).cloned() else {
            return outcome;
        };
        let Some(staged) = state.staged else {
            // Failed/cancelled run: the engine already removed the staging
            // file; nothing to publish, prior generation untouched.
            return outcome;
        };
        // Stop and join preview/thumbnail workers BEFORE renaming over the
        // live `.blurcue` file so no transient read handle can block the swap
        // on Windows (`ERROR_SHARING_VIOLATION`).
        if let Some(worker) = self.img_worker.take() {
            worker.stop_and_join();
        }
        let publish_result = {
            let Some(session) = self.session.as_mut() else {
                return outcome;
            };
            session
                .publish_staged(&staged, state.base)
                .map_err(map_engine_err)
        };
        match publish_result {
            Ok(()) => {
                // Same path, same id, same revision — but different content.
                // The UI refreshes caches via `take_document_reloaded`; the
                // image worker needs a fresh session for the new generation.
                self.document_reloaded = true;
                self.doc_changes = DocumentChanges::Everything;
                self.restart_image_worker();
                outcome
            }
            Err(BridgeError::StaleEdit { expected, head }) => {
                EditorSession::discard_staged(&staged);
                self.restart_image_worker();
                JobOutcomeUi::Failed(format!(
                    "analysis superseded by your edits (rev {expected} -> {head}) — prior generation kept; run Auto-annotate again to refresh detections"
                ))
            }
            Err(e) => {
                EditorSession::discard_staged(&staged);
                self.restart_image_worker();
                JobOutcomeUi::Failed(format!("publish analysis: {e} — prior generation kept"))
            }
        }
    }

    pub fn start_direct_export(&mut self, opts: DirectExportUi) -> BridgeResult<u64> {
        sweep_dir_of(&opts.output_video);
        let engine_opts = DirectExportOptions {
            source: opts.source_video.clone(),
            output_video: opts.output_video.clone(),
            project_output: if opts.also_save_project {
                opts.project_output.clone()
            } else {
                None
            },
            settings: opts.settings.clone(),
            // The engine re-exports DeviceChoice, so the UI device picker
            // maps straight through (auto picks the best available
            // accelerator; cpu forces CPU box mode).
            detector_device: opts.device.device_choice(),
            caps: Default::default(),
            // The Complete mode's backward pass honors the SAME saved
            // reverse-pass policy Auto-annotate does (frozen at job start).
            backfill: opts.settings.backfill.options(),
            user_dirs: self.user_dirs.clone(),
        };

        let total = self
            .info
            .as_ref()
            .filter(|i| i.source.path == opts.source_video)
            .map(|i| live_frame_count(self, &i.source.path))
            .unwrap_or(0);
        let trace = Arc::new(PipelineTrace::default());
        let progress = ProgressSource::DecodeTrace {
            trace: Arc::clone(&trace),
            total: (total > 0).then_some(total),
        };
        Ok(self
            .jobs
            .spawn("direct-export", Some(progress), move |ctx| {
                let result = run_direct_export(engine_opts, ctx.cancel_flag().clone(), trace);
                JobEnd::Outcome(outcome_of(result, |(receipt, _trace)| {
                    receipt_to_ui(receipt)
                }))
            }))
    }

    pub fn start_reviewed_export(&mut self, opts: ReviewedExportUi) -> BridgeResult<u64> {
        sweep_dir_of(&opts.output_video);
        let engine_opts = RenderOptions {
            project_path: opts.project_path.clone(),
            output_video: opts.output_video.clone(),
            settings: opts.settings.clone(),
            caps: Default::default(),
        };
        let trace = Arc::new(PipelineTrace::default());
        let progress = ProgressSource::DecodeTrace {
            trace: Arc::clone(&trace),
            total: engine_total_frames(&engine_opts.project_path),
        };
        Ok(self
            .jobs
            .spawn("reviewed-export", Some(progress), move |ctx| {
                let result = run_reviewed_export(engine_opts, ctx.cancel_flag().clone(), trace);
                JobEnd::Outcome(outcome_of(result, receipt_to_ui))
            }))
    }

    pub fn start_mask_batch(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let project_path = info.path.clone();
        let dirs = self.user_dirs.clone();
        let frames_done = Arc::new(AtomicU64::new(0));
        let frames_total = Arc::new(AtomicU64::new(0));
        let progress = ProgressSource::AtomicPair {
            done: Arc::clone(&frames_done),
            total: Arc::clone(&frames_total),
            stage: "Refining masks",
        };
        Ok(self.jobs.spawn("mask-batch", Some(progress), move |ctx| {
            let report = move |p: crate::pipeline::mask_batch::BatchMaskProgress| {
                frames_total.store(p.frames_total, Ordering::SeqCst);
                frames_done.store(p.frames_done, Ordering::SeqCst);
            };
            let result = crate::pipeline::mask_batch::run_batch_mask_refinement(
                &dirs,
                &project_path,
                crate::DeviceChoice::Auto,
                ctx.cancel_flag().clone(),
                Some(&report),
            );
            JobEnd::Outcome(outcome_of(result, |r| JobReceiptUi {
                outputs: vec![project_path.clone()],
                frames_written: r.boxes_masked,
                ..receipt(
                    JobKindUi::MaskBatch,
                    format!(
                        "mask-batch-{}of{}-{}frames",
                        r.boxes_masked, r.boxes_total, r.frames_processed
                    ),
                )
            }))
        }))
    }

    /// Scan the open video for burned-in on-screen text (dashcam date,
    /// speed, GPS): delivers `OverlaysFound` with the regions to confirm.
    /// Nothing is changed until [`Self::redact_overlays`].
    pub fn start_overlay_scan(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        Ok(self.jobs.spawn("overlay-scan", None, move |ctx| {
            let result = crate::overlay::detect_overlays(
                &info.source.path,
                Some(&info.path),
                ctx.cancel_flag(),
            );
            JobEnd::Outcome(outcome_of(result, |found| {
                let regions: Vec<NormalizedRect> = found.iter().map(|r| r.rect).collect();
                let n = regions.len() as u64;
                ctx.emit(RuntimeJobEvent::Public(JobEventUi::OverlaysFound {
                    job: ctx.id(),
                    document_id: info.document_id.clone(),
                    regions,
                }));
                JobReceiptUi {
                    frames_written: n,
                    ..receipt(JobKindUi::OverlayScan, format!("overlay-scan-{n}"))
                }
            }))
        }))
    }

    /// Redact confirmed burned-in text regions for the whole clip as one
    /// undoable edit (one "text" track per region, held over every frame).
    pub fn redact_overlays(
        &mut self,
        regions: &[NormalizedRect],
        expected_base: RevisionId,
    ) -> BridgeResult<EditAck> {
        let created = crate::overlay::redact_overlays(self.session_mut()?, regions, expected_base)?;
        let revision = self.session()?.head_revision().map_err(map_engine_err)?;
        // The redaction only creates (and holds) new tracks.
        let footprint = EditFootprint {
            tracks: created.clone(),
            track_rows: true,
            suppressions: false,
            stale: true,
        };
        self.record_edit(expected_base, revision, &footprint);
        Ok(EditAck {
            revision,
            created_tracks: created,
            created_suppressions: Vec::new(),
            footprint,
        })
    }

    pub fn start_analysis(&mut self) -> BridgeResult<u64> {
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        // Freeze the base revision NOW: the staged result is pinned to it and
        // an edit after submission makes the result stale.
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let opts = staged_pipeline::StagedAnalysisOptions {
            project_path: info.path.clone(),
            base_revision: base,
            settings: self.settings.engine.clone(),
            detector_device: self.settings.preferences.device.device_choice(),
            caps: Default::default(),
            backfill: self.settings.engine.backfill.options(),
            user_dirs: self.user_dirs.clone(),
        };
        let trace = Arc::new(PipelineTrace::default());
        let total = live_frame_count(self, &info.source.path);
        let progress = ProgressSource::AnalysisTrace {
            trace: Arc::clone(&trace),
            total,
        };
        let id = self.jobs.spawn("analysis", Some(progress), move |ctx| {
            let result =
                staged_pipeline::run_auto_annotate_staged(opts, ctx.cancel_flag().clone(), trace);
            JobEnd::Outcome(outcome_of(result, |staged| {
                // Held for publication when the Terminal is drained.
                ctx.emit(RuntimeJobEvent::StagedReady {
                    job: ctx.id(),
                    staging_path: staged.staging_path.clone(),
                    base_revision: staged.base_revision.0,
                    generation: staged.generation,
                });
                JobReceiptUi {
                    outputs: vec![info.path.clone()],
                    frames_written: staged.frames_analyzed,
                    revision: Some(staged.base_revision.0),
                    ..receipt(
                        JobKindUi::Analyze,
                        format!("analyze-gen{}", staged.generation),
                    )
                }
            }))
        });
        self.analysis_jobs
            .insert(id, AnalysisJobState { base, staged: None });
        Ok(id)
    }

    /// Tracker-driven walk on the warm track worker (UETrack-S pack
    /// required), pinned to (document, head revision) at submission. When
    /// the result arrives, `poll_job_event` drops it if the pin no longer
    /// matches, otherwise commits the boxes as ONE undoable
    /// `ApplyTrackingPatch`, and surfaces [`JobEventUi::EditorResult`].
    /// A `SpanRetrack` request (the automatic post-edit retrack) runs both
    /// directions on the worker and merges the boxes into a single patch.
    pub fn start_track_walk(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        request: WalkRequestUi,
    ) -> BridgeResult<u64> {
        let automatic = matches!(request, WalkRequestUi::SpanRetrack);
        let (job, pin) = self.spawn_track_walk(track, seed_frame, seed_rect, request)?;
        self.editor_results.register_walk(
            job,
            pin,
            track,
            FrameKey::new(SINGLE_SOURCE, seed_frame),
            automatic,
        );
        Ok(job)
    }

    /// "Track both directions": ONE call starting both walks from the same
    /// box, frame and base revision. The engine holds the legs until both
    /// settled and commits them as ONE undoable patch (surfaced as one
    /// [`JobEventUi::EditorResult`] on the leg that settles last). A
    /// cancelled or failed leg discards the whole run; cancelling either leg
    /// through [`Self::cancel_job`] cancels both. Fails while another
    /// both-direction run is pending (see [`Self::pending_both_directions`]).
    pub fn start_track_both(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        max_forward: u32,
        max_backward: u32,
    ) -> BridgeResult<crate::session::BothDirectionsJobs> {
        self.editor_results
            .ensure_both_idle()
            .map_err(|e| BridgeError::Job(e.to_string()))?;
        let forward = self.spawn_track_walk(
            track,
            seed_frame,
            seed_rect,
            WalkRequestUi::Forward {
                max_frames: max_forward,
                until_loss: false,
            },
        )?;
        let backward = match self.spawn_track_walk(
            track,
            seed_frame,
            seed_rect,
            WalkRequestUi::Backward {
                max_frames: max_backward,
                until_loss: false,
            },
        ) {
            Ok(leg) => leg,
            Err(e) => {
                // No half-run ever commits alone.
                self.cancel_job(forward.0);
                return Err(e);
            }
        };
        let jobs = crate::session::BothDirectionsJobs {
            forward: forward.0,
            backward: backward.0,
        };
        self.editor_results
            .register_both(
                jobs,
                forward.1,
                track,
                FrameKey::new(SINGLE_SOURCE, seed_frame),
            )
            .map_err(|e| BridgeError::Job(e.to_string()))?;
        Ok(jobs)
    }

    /// The pending "Track both directions" run, if any (its two leg jobs).
    pub fn pending_both_directions(&self) -> Option<crate::session::BothDirectionsJobs> {
        self.editor_results.pending_both()
    }

    /// Spawn one walk job (unregistered); returns the job and its pin.
    fn spawn_track_walk(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        request: WalkRequestUi,
    ) -> BridgeResult<(u64, crate::session::ResultPin)> {
        use crate::pipeline::retrack as walk;
        let automatic = matches!(request, WalkRequestUi::SpanRetrack);
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let pin = crate::session::ResultPin::of(self.session()?).map_err(map_engine_err)?;
        let base = pin.base;
        let session = self.session()?;
        let all_tracks = session.tracks().map_err(map_engine_err)?;
        let target = all_tracks
            .iter()
            .find(|t| t.id == track)
            .ok_or(BridgeError::UnknownTrack(track))?;
        let target_obs = session
            .observations_for_track(track)
            .map_err(map_engine_err)?
            .into_iter()
            .map(|o| {
                (
                    o.frame.index.0,
                    walk::ObservationInfo {
                        rect: o.rect,
                        origin: o.origin,
                        anchor: o.anchor,
                        masked: o.mask.is_some(),
                    },
                )
            })
            .collect();
        let target_suppressions = session
            .suppressions()
            .map_err(map_engine_err)?
            .iter()
            .filter(|s| s.track == track)
            .map(|s| (s.from.0, s.to.0))
            .collect();
        let mut snapshot = walk::TrackSnapshot {
            track,
            source: SINGLE_SOURCE,
            class: target.class,
            observations: target_obs,
            suppressions: target_suppressions,
            end_frame: target.end_frame().map(|f| f.0),
            others: std::collections::BTreeMap::new(),
        };
        let retrack_frames = walk::span_retrack_frames(&snapshot, seed_frame);
        let max_span = crate::tracking::recovery::PROPAGATION_MAX_SPAN;
        let (reach_back, reach_fwd) = match request {
            WalkRequestUi::Forward { max_frames, .. } => (0, max_frames),
            WalkRequestUi::Backward { max_frames, .. } => (max_frames, 0),
            WalkRequestUi::SpanRetrack => (
                retrack_frames.1.min(max_span),
                retrack_frames.0.min(max_span),
            ),
        };
        let class_by_track: std::collections::HashMap<TrackId, blurcue_domain::ClassId> =
            all_tracks.iter().map(|t| (t.id, t.class)).collect();
        for o in session
            .observations_in_frames_except_track(
                track,
                SINGLE_SOURCE,
                FrameIndex(seed_frame.0.saturating_sub(reach_back)),
                FrameIndex(seed_frame.0.saturating_add(reach_fwd)),
            )
            .map_err(map_engine_err)?
        {
            if let Some(&class) = class_by_track.get(&o.track) {
                snapshot
                    .others
                    .entry(o.frame.index.0)
                    .or_default()
                    .push(walk::OtherTrackBox {
                        track: o.track,
                        class,
                        rect: o.rect,
                        anchored: o.anchor.is_some(),
                    });
            }
        }
        if snapshot.rect_at(seed_frame.0).is_none() {
            return Err(BridgeError::Job(format!(
                "no observation for track {0} at frame {1} — select the box to track from",
                track.0, seed_frame.0
            )));
        }
        let policy = crate::tracking::RecoveryPolicy::from_settings(&self.settings.engine.recovery);
        let presentation_times = self
            .session()?
            .presentation_times(SINGLE_SOURCE)
            .unwrap_or_default();
        let plan_of = move |forward: bool, max_frames: u32| walk::WalkPlan {
            source: info.source.path.clone(),
            track,
            source_id: SINGLE_SOURCE,
            seed_frame,
            seed_rect,
            direction: if forward {
                walk::WalkDirection::Forward { max_frames }
            } else {
                walk::WalkDirection::Backward { max_frames }
            },
            snapshot: snapshot.clone(),
            policy: policy.clone(),
            device: crate::DeviceChoice::Auto,
            min_accept_side_px: None,
            presentation_times: presentation_times.clone(),
        };

        let workers = self.workers.clone();
        let fwd_steps = Arc::new(AtomicU64::new(0));
        let bwd_steps = Arc::new(AtomicU64::new(0));
        let progress_total: Option<u64> = match request {
            WalkRequestUi::Forward { max_frames, .. }
            | WalkRequestUi::Backward { max_frames, .. } => Some(u64::from(max_frames)),
            WalkRequestUi::SpanRetrack => Some(u64::from(
                retrack_frames.0.min(max_span) + retrack_frames.1.min(max_span),
            )),
        };
        let progress = ProgressSource::WalkSteps {
            fwd: Arc::clone(&fwd_steps),
            bwd: Arc::clone(&bwd_steps),
            total: progress_total,
        };
        let id = self.jobs.spawn("walk", Some(progress), move |ctx| {
            let started = std::time::Instant::now();
            let run_one = |forward: bool,
                           max_frames: u32|
             -> Result<
                (Vec<blurcue_domain::TrackingPatchBox>, Vec<String>, u64),
                BridgeError,
            > {
                let rx = workers
                    .submit_walk(
                        plan_of(forward, max_frames),
                        ctx.cancel_flag().clone(),
                        Some(if forward {
                            fwd_steps.clone()
                        } else {
                            bwd_steps.clone()
                        }),
                    )
                    .map_err(map_engine_err)?;
                match ctx.await_reply(&rx) {
                    Ok(result) => {
                        let receipt = result.map_err(map_engine_err)?;
                        let text = receipt.stop_reason_text();
                        Ok((receipt.accepted, vec![text], receipt.inference_ms))
                    }
                    Err(WaitError::Cancelled) => Err(BridgeError::Cancelled),
                    Err(WaitError::WorkerGone) => {
                        Err(BridgeError::Job("tracking worker stopped".into()))
                    }
                }
            };
            let outcome = (|| {
                let (mut boxes, stop_text, inference_ms) = match request {
                    WalkRequestUi::Forward { max_frames, .. } => run_one(true, max_frames)?,
                    WalkRequestUi::Backward { max_frames, .. } => run_one(false, max_frames)?,
                    WalkRequestUi::SpanRetrack => {
                        let fwd = retrack_frames.0.min(max_span);
                        let bwd = retrack_frames.1.min(max_span);
                        let mut boxes = Vec::new();
                        let mut texts = Vec::new();
                        let mut inf = 0u64;
                        if fwd > 0 {
                            let (b, t, i) = run_one(true, fwd)?;
                            boxes = b;
                            texts = t;
                            inf = i;
                        }
                        if bwd > 0 {
                            let (b2, t2, i2) = run_one(false, bwd)?;
                            boxes.extend(b2);
                            texts.extend(t2);
                            inf += i2;
                        }
                        (boxes, texts, inf)
                    }
                };
                boxes.sort_by_key(|b| b.frame);
                Ok((boxes, stop_text, inference_ms))
            })();
            JobEnd::Outcome(match outcome {
                Ok((boxes, stop_text, inference_ms)) => {
                    ctx.emit(RuntimeJobEvent::EditorRaw(
                        crate::session::RawJobResult::walk(
                            boxes,
                            stop_text,
                            crate::session::ResultTiming {
                                inference_ms,
                                total_ms: started.elapsed().as_millis() as u64,
                            },
                        ),
                    ));
                    JobOutcomeUi::Completed(JobReceiptUi {
                        kind: JobKindUi::Propagation,
                        outputs: vec![],
                        output_sha256: Vec::new(),
                        frames_written: 0,
                        audio_packets_written: 0,
                        revision: Some(base.0),
                        detector_schedule: None,
                        project_label: None,
                        job_tag: format!(
                            "track{}-{}",
                            track.0,
                            if automatic { "retrack" } else { "walk" }
                        ),
                    })
                }
                Err(BridgeError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(e.to_string()),
            })
        });
        Ok((id, pin))
    }

    /// Background box snap on the warm mask worker (EfficientViT-SAM-L0
    /// pack required), pinned at submission. A current result is committed
    /// by the engine as ONE undoable `SetObservationRect` (the mask's tight
    /// bounds as a BOX on the same keyframe) and surfaced as
    /// [`JobEventUi::EditorResult`]; a late result is dropped. An
    /// empty/failed snap keeps the drawn box and the Terminal event explains
    /// why.
    pub fn start_box_snap(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        self.require_mask_track(track)?;
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let pin = crate::session::ResultPin::of(self.session()?).map_err(map_engine_err)?;
        let request = snap_request(&info, frame, rect, self.track_takes_centre_point(track)?);
        let workers = self.workers.clone();
        let id = self.jobs.spawn("snap", None, move |ctx| {
            let rx = match workers.submit_snap(request, ctx.cancel_flag().clone()) {
                Ok(rx) => rx,
                Err(e) => {
                    return JobEnd::Outcome(JobOutcomeUi::Failed(map_engine_err(e).to_string()));
                }
            };
            let result = match ctx.await_reply(&rx) {
                Ok(result) => result,
                Err(WaitError::Cancelled) => return JobEnd::Outcome(JobOutcomeUi::Cancelled),
                Err(WaitError::WorkerGone) => {
                    return JobEnd::Outcome(JobOutcomeUi::Failed("mask worker stopped".into()));
                }
            };
            if matches!(result, Err(EngineError::Cancelled)) {
                return JobEnd::Outcome(JobOutcomeUi::Cancelled);
            }
            ctx.emit(RuntimeJobEvent::EditorRaw(
                crate::session::RawJobResult::snap(
                    result.as_ref().ok().map(|snap| snap.rect),
                    crate::session::ResultTiming {
                        inference_ms: result.as_ref().map(|s| s.inference_ms).unwrap_or(0),
                        total_ms: result.as_ref().map(|s| s.total_ms).unwrap_or(0),
                    },
                ),
            ));
            JobEnd::Outcome(outcome_of(result, |_| JobReceiptUi {
                frames_written: 1,
                ..receipt(JobKindUi::MaskRefine, format!("snap-f{}", frame.index.0))
            }))
        });
        self.editor_results.register_snap(id, pin, track, frame);
        Ok(id)
    }

    /// Explicit refine-to-mask probe on the warm mask worker: delivers
    /// `MaskReady` with the exact candidate (tight-packed by the engine);
    /// nothing is applied until the user accepts in the preview dialog.
    pub fn start_mask_refine(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        self.require_mask_track(track)?;
        let info = self.info.clone().ok_or(BridgeError::NoProject)?;
        let base = self.session()?.head_revision().map_err(map_engine_err)?;
        let request = snap_request(&info, frame, rect, self.track_takes_centre_point(track)?);
        let workers = self.workers.clone();
        let document_id = info.document_id.clone();
        Ok(self.jobs.spawn("mask-refine", None, move |ctx| {
            let rx = match workers.submit_refine(request, ctx.cancel_flag().clone()) {
                Ok(rx) => rx,
                Err(e) => {
                    return JobEnd::Outcome(JobOutcomeUi::Failed(map_engine_err(e).to_string()));
                }
            };
            JobEnd::Outcome(match ctx.await_reply(&rx) {
                Ok(result) => outcome_of(result, |candidate| {
                    ctx.emit(RuntimeJobEvent::Public(JobEventUi::MaskReady {
                        job: ctx.id(),
                        document_id,
                        base_revision: base.0,
                        track,
                        frame,
                        candidate,
                    }));
                    JobReceiptUi {
                        frames_written: 1,
                        ..receipt(JobKindUi::MaskRefine, format!("mask-f{}", frame.index.0))
                    }
                }),
                Err(WaitError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(WaitError::WorkerGone) => JobOutcomeUi::Failed("mask worker stopped".into()),
            })
        }))
    }

    pub fn poll_job_event(&mut self, job: u64) -> Option<JobEventUi> {
        if let Some(pos) = self.editor_outbox.iter().position(|(j, _)| *j == job) {
            let (_, event) = self.editor_outbox.remove(pos)?;
            if matches!(event, JobEventUi::Terminal { .. }) {
                self.jobs.mark_finished(job);
            }
            return Some(event);
        }
        match self.jobs.poll(job)? {
            // Internal: the staged pass finished; hold the staging file for
            // publication when the Terminal event is drained. Never surfaced.
            RuntimeJobEvent::StagedReady {
                job,
                staging_path,
                base_revision,
                generation,
            } => {
                if let Some(state) = self.analysis_jobs.get_mut(&job) {
                    state.staged = Some(staging_path);
                    state.base = RevisionId(base_revision);
                    let _ = generation; // carried on the receipt's job_tag
                } else {
                    // Unknown job (document switched mid-analysis): discard.
                    EditorSession::discard_staged(&staging_path);
                }
                None
            }
            // Snap / walk result: pin check, both-direction combine and
            // commit happen here, on the thread owning the session.
            RuntimeJobEvent::EditorRaw(raw) => {
                let settle = self
                    .editor_results
                    .on_result(job, raw, self.session.as_mut());
                self.apply_editor_settle(job, settle)
            }
            RuntimeJobEvent::Public(JobEventUi::Terminal { job, outcome }) => {
                let outcome = self.publish_analysis_if_ready(job, outcome);
                self.analysis_jobs.remove(&job);
                let settle = self.editor_results.on_terminal(
                    job,
                    matches!(outcome, JobOutcomeUi::Completed(_)),
                    self.session.as_mut(),
                );
                let terminal = JobEventUi::Terminal { job, outcome };
                if let Some(event) = self.apply_editor_settle(job, settle) {
                    // The outcome goes first; the Terminal follows on the
                    // next poll (the job counts as finished from then on).
                    self.editor_outbox.push_back((job, terminal));
                    return Some(event);
                }
                self.jobs.mark_finished(job);
                Some(terminal)
            }
            RuntimeJobEvent::Public(other) => Some(other),
        }
    }

    /// Carry out what settling an editor result asks for (cancel jobs,
    /// track the new head) and wrap its outcome event for the UI.
    fn apply_editor_settle(
        &mut self,
        job: u64,
        settle: crate::session::Settle,
    ) -> Option<JobEventUi> {
        for other in settle.cancel {
            self.cancel_job(other);
            self.jobs.mark_finished(other);
        }
        let result = settle.event?;
        if let crate::session::ResultOutcome::Applied(applied) = &result.outcome {
            let base = RevisionId(applied.revision.0.saturating_sub(1));
            self.record_edit(base, applied.revision, &applied.footprint);
        }
        Some(JobEventUi::EditorResult { job, result })
    }

    /// Jobs still running that the user started (the background frame-index
    /// pass is not counted: it is safe to stop at any time).
    pub fn running_user_jobs(&self) -> usize {
        self.jobs.running_count(self.times_job)
    }

    /// Cancel every running job and wait (up to `timeout`) for their threads
    /// to unwind, so staged outputs and staging projects are cleaned up by
    /// the jobs themselves. Returns true when every job finished in time.
    pub fn shutdown(&mut self, timeout: std::time::Duration) -> bool {
        self.jobs.shutdown(timeout)
    }

    /// Cancel a job. Cancelling either leg of a pending "Track both
    /// directions" run cancels both (nothing of it lands).
    pub fn cancel_job(&mut self, job: u64) {
        let sibling = self
            .editor_results
            .pending_both()
            .and_then(|both| both.sibling(job));
        for id in std::iter::once(job).chain(sibling) {
            self.jobs.cancel(id);
        }
    }

    pub fn bridge_started_jobs(&self) -> Vec<(u64, JobKindUi, String)> {
        match self.times_job {
            Some(id) if self.jobs.is_live(id) => {
                vec![(id, JobKindUi::Indexing, "frame index".into())]
            }
            _ => Vec::new(),
        }
    }

    pub fn start_batch_size_probe(
        &self,
        variant: DetectorVariantUi,
        device: DeviceChoiceUi,
    ) -> std::sync::mpsc::Receiver<Result<BatchProbeUi, String>> {
        let (tx, rx) = std::sync::mpsc::channel();
        let eng_device = match device {
            DeviceChoiceUi::Auto => crate::DeviceChoice::Auto,
            DeviceChoiceUi::Cpu => crate::DeviceChoice::Cpu,
        };
        let dirs = self.user_dirs.clone();
        std::thread::Builder::new()
            .name("blurcue-batch-probe".into())
            .spawn(move || {
                let res = crate::diagnostics::probe_detector_batch_size(&dirs, variant, eng_device)
                    .map_err(|e| e.to_string());
                let _ = tx.send(res);
            })
            .expect("spawn batch-size probe");
        rx
    }
}
