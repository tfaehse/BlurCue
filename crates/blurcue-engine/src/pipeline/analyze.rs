//! Staged auto-annotate into the OPEN document: the analysis runs against a
//! verified staging copy of the project, then the caller publishes the copy
//! over the open file atomically — one project, no sibling database, and the
//! prior generation survives failure, cancellation and intervening edits.
//!
//! Contract (one-project analysis):
//! - submission pins `base_revision` = the open document's head; the job
//!   starts only if the head still matches, and [`crate::editor::
//!   EditorSession::publish_staged`] re-checks at publish time. Any edit in
//!   between makes the result stale: the staged copy is discarded and the
//!   prior generation kept.
//! - the staged copy carries everything the user already authored (manual
//!   anchors, accepted masks, suppressions, track ends, undo history);
//!   re-ingest under the reanalysis rules never touches manual rows and
//!   suppressions remain visibility spans, so a rerun cannot resurrect a
//!   suppressed interval.
//! - stable project track ids are reconciled across generations by class
//!   and geometry, never by session id (ids restart per run and a rerun may
//!   renumber objects): a session's first detection continues an earlier
//!   analysis track of the same class that it overlaps (IoU) near that
//!   frame and no other session of the run has claimed; otherwise it starts
//!   a new track. Suppressions therefore stay on the object they were made
//!   on.
//! - on failure or cancellation the staging file is removed; the open
//!   document was never touched.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blurcue_domain::RevisionId;
use blurcue_media::SourceReader;
use blurcue_project::ProjectDocument;

use crate::EngineError;
use crate::pipeline::direct::{MediaFrameSource, build_detector_analyzer};
use crate::pipeline::{CancelFlag, FrameAnalyzer, PipelineTrace, QueueCaps, run_direct_pipeline};

/// Options frozen at submission (the open project + its head revision).
#[derive(Clone, Debug)]
pub struct StagedAnalysisOptions {
    /// Path of the OPEN project document. Never written directly: the job
    /// stages a verified copy and the caller publishes it.
    pub project_path: PathBuf,
    /// The document's head revision at submission. Re-checked before the
    /// first write and at publish time; a different head makes the result
    /// stale.
    pub base_revision: RevisionId,
    pub settings: crate::settings::Settings,
    pub detector_device: blurcue_inference::DeviceChoice,
    pub caps: QueueCaps,
    /// Automatic backward backfill after the forward pass (the default
    /// coverage policy: one Auto-annotate action fills missed beginnings
    /// before review).
    pub backfill: crate::pipeline::backfill::BackfillOptions,
    /// Where the detector and tracking packs are resolved (the runtime's
    /// own root).
    pub user_dirs: crate::resources::UserDirs,
}

impl StagedAnalysisOptions {
    /// The forward-only variant: no backward refinement (an explicit
    /// per-job opt-out).
    pub fn forward_only(mut self) -> Self {
        self.backfill.enabled = false;
        self
    }
}

/// A completed staged analysis awaiting publish or discard.
#[derive(Clone, Debug)]
pub struct StagedAnalysis {
    /// Verified staging copy holding the new generation. Publish it with
    /// [`crate::editor::EditorSession::publish_staged`] (atomic replace +
    /// reopen) or drop it with
    /// [`crate::editor::EditorSession::discard_staged`].
    pub staging_path: PathBuf,
    /// The revision the analysis was pinned to (the publish-time check).
    pub base_revision: RevisionId,
    /// Analysis generation allocated inside the staged copy.
    pub generation: u32,
    /// Frames the pass analyzed (decode deliveries).
    pub frames_analyzed: u64,
}

/// Analyzer factory seam: receives the staging copy's path (already created
/// with the new generation begun) and the frozen settings, and returns the
/// per-frame analyzer that will ingest into it. The production factory
/// builds the real detector; tests inject deterministic fakes.
pub type AnalyzerFactory = Box<
    dyn FnOnce(&Path, &crate::settings::Settings) -> Result<Box<dyn FrameAnalyzer>, EngineError>
        + Send,
>;

/// Sibling staging path for one project + pid. The `.blurcue-staging-`
/// suffix keeps it out of project pickers; the file never outlives the job.
pub(crate) fn staging_path_for(project_path: &Path) -> PathBuf {
    project_path.with_extension(format!(
        "blurcue-staging-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ))
}

/// Run auto-annotate into a staged copy of the open document (production
/// factory: resolved detector, batch-one views merged per frame, one ByteTrack
/// tick, no rendering).
pub fn run_auto_annotate_staged(
    opts: StagedAnalysisOptions,
    cancel: CancelFlag,
    trace: Arc<PipelineTrace>,
) -> Result<StagedAnalysis, EngineError> {
    let device = opts.detector_device;
    let dirs = opts.user_dirs.clone();
    run_analyze_staged(
        opts,
        cancel,
        trace,
        Box::new(move |staging_path, settings| {
            let project = ProjectDocument::open(staging_path)?;
            let analyzer = build_detector_analyzer(&dirs, Some(project), settings.clone(), device)?;
            Ok(Box::new(analyzer) as Box<dyn FrameAnalyzer>)
        }),
    )
}

/// Core staged pass. `make_analyzer` builds the per-frame analyzer against
/// the staging copy, which this function creates and prepares with the new
/// generation BEFORE calling the factory.
pub fn run_analyze_staged(
    opts: StagedAnalysisOptions,
    cancel: CancelFlag,
    trace: Arc<PipelineTrace>,
    make_analyzer: AnalyzerFactory,
) -> Result<StagedAnalysis, EngineError> {
    // --- submission: pin the staging copy only if the head still matches ----
    let staging = staging_path_for(&opts.project_path);
    {
        let doc = ProjectDocument::open(&opts.project_path)?;
        let head = doc.head_revision()?;
        if head != opts.base_revision {
            return Err(EngineError::StaleEdit {
                expected: opts.base_revision.0,
                head: head.0,
            });
        }
        if staging.exists() {
            return Err(EngineError::Job(format!(
                "staging file already exists: {} (a previous run did not clean up)",
                staging.display()
            )));
        }
        doc.save_as(&staging)?;
        // doc dropped: the live file handle count is back to the editor's.
    }

    let result = run_project_analysis(
        &opts.user_dirs,
        &staging,
        &opts.settings,
        &opts.backfill,
        opts.detector_device,
        opts.caps,
        "auto-annotate",
        &cancel,
        trace,
        make_analyzer,
    );
    match result {
        Ok((generation, frames)) => {
            if let Ok(mut staged) = ProjectDocument::open(&staging) {
                let _ = staged.close();
            }
            Ok(StagedAnalysis {
                staging_path: staging,
                base_revision: opts.base_revision,
                generation,
                frames_analyzed: frames,
            })
        }
        Err(e) => {
            // Failure or cancellation keeps the prior generation intact: the
            // staging copy (with its partial generation) is removed.
            crate::editor::EditorSession::discard_staged(&staging);
            Err(e)
        }
    }
}

/// Shared automatic analysis runner (forward pass + `finish_generation` +
/// optional backward backfill + offline refinement) over an initialized project
/// document. Used by both staged auto-annotate and pass 1 of direct export.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_project_analysis(
    dirs: &crate::resources::UserDirs,
    project_path: &Path,
    settings: &crate::settings::Settings,
    backfill: &crate::pipeline::backfill::BackfillOptions,
    detector_device: blurcue_inference::DeviceChoice,
    caps: QueueCaps,
    note: &str,
    cancel: &CancelFlag,
    trace: Arc<PipelineTrace>,
    make_analyzer: AnalyzerFactory,
) -> Result<(u32, u64), EngineError> {
    let mut staged = ProjectDocument::open(project_path)?;
    // Record the exact detector and tracker variants this job will use in the generation hash.
    let mut recorded = settings.clone();
    if let Some((_, manifest_path)) = dirs.resolve_detector_for_choice(settings.detector.variant) {
        if let Ok(m) = blurcue_inference::DetectorManifest::load(&manifest_path) {
            if let Some(&size) = m.io.input_shape.get(2) {
                recorded.detector.variant = match size {
                    1280 => crate::settings::DetectorVariantChoice::Large1280,
                    704 => crate::settings::DetectorVariantChoice::Large,
                    576 => crate::settings::DetectorVariantChoice::Medium,
                    384 => crate::settings::DetectorVariantChoice::Nano,
                    _ => settings.detector.variant,
                };
            }
        }
    }
    if settings.recovery.enabled {
        if let Some(v) = dirs.resolve_tracker_variant(settings.recovery.variant) {
            recorded.recovery.variant = match v {
                blurcue_inference::tracking::TrackerVariant::Base => {
                    crate::settings::TrackerVariantChoice::Base
                }
                blurcue_inference::tracking::TrackerVariant::Small => {
                    crate::settings::TrackerVariantChoice::Small
                }
            };
        }
    }
    let settings_hash = format!(
        "detector={:?};tracking={:?};recovery={:?}",
        &recorded.detector, &recorded.tracking, &recorded.recovery
    );
    let generation = staged.begin_generation(&settings_hash, note)?;
    let source = staged.source()?.path;
    let analyzer = make_analyzer(project_path, &recorded)?;
    drop(staged);

    let reader = SourceReader::open(&source)?;
    let stats = run_direct_pipeline(
        Box::new(MediaFrameSource { reader }),
        analyzer,
        Box::new(crate::pipeline::direct::NullSink),
        caps,
        cancel.clone(),
        trace.clone(),
    )?;

    let mut staged = ProjectDocument::open(project_path)?;
    staged.finish_generation()?;
    drop(staged);

    // Link fragmented interior tracklets BEFORE backward backfill so backfill
    // only walks genuine unlinked beginnings and never blocks merges.
    if !cancel.is_cancelled() {
        crate::pipeline::offline_refine::run_tracklet_linking(project_path, cancel.clone())?;
    }

    if backfill.enabled && !cancel.is_cancelled() {
        let report = crate::pipeline::backfill::run_backward_backfill(
            dirs,
            project_path,
            &recorded,
            backfill,
            detector_device,
            cancel.clone(),
            None,
            Some(&trace),
        )?;
        let flagged: Vec<String> = report
            .tracks
            .iter()
            .filter_map(|t| {
                t.flagged_range
                    .map(|(from, to)| format!("track {} {from}–{to}", t.track.0))
            })
            .collect();
        if !flagged.is_empty() {
            log::info!(
                "backfill trimmed unverified prefix ranges: {}",
                flagged.join(", ")
            );
        }
    }

    if !cancel.is_cancelled() {
        crate::pipeline::offline_refine::run_bridge_and_smooth(project_path, cancel.clone())?;
    }

    Ok((generation, stats.frames_written))
}
