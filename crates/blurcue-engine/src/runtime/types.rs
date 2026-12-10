//! Bridge between the desktop UI and the engine.
//!
//! The UI talks ONLY to this surface (plus [`blurcue_domain`] types), never to
//! the lower-level engine crates directly. Implemented by
//! [`super::EngineRuntime`].
//!
//! Async contract: image requests and jobs are fire-and-forget; the
//! UI polls every frame and NEVER blocks. Image results carry the request tag
//! they answer; the UI drops any reply whose tag is no longer the latest, so
//! a stale async result can never paint.

use std::path::PathBuf;

use blurcue_domain::{EditFootprint, FrameKey, NormalizedRect, RevisionId, SourceId, TrackId};

// ---------------------------------------------------------------------------
// UI-side value types (mirrors of the engine/project surfaces the UI needs)
// ---------------------------------------------------------------------------

/// Summary of the currently open project (one source, one timeline).
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectInfo {
    pub path: PathBuf,
    pub document_id: String,
    pub head_revision: RevisionId,
    pub source: SourceInfo,
    pub frame_count: u64,
}

/// The single source video bound to the open project.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceInfo {
    pub path: PathBuf,
    pub display_width: u32,
    pub display_height: u32,
    pub orientation: blurcue_domain::Orientation,
    pub time_base: blurcue_domain::Rational,
    pub start_pts: i64,
    pub fingerprint: String,
    pub duration_seconds: f64,
    /// The source is HDR (PQ/HLG): preview, analysis and export see it tone
    /// mapped to SDR BT.709.
    pub hdr_tone_mapped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageKind {
    /// Decoded source frame (display-oriented RGB), no redaction applied.
    Raw,
    /// Composited preview from the pinned snapshot (redaction applied,
    /// review overlays off) — the same resolved-shape path as export.
    Preview,
    /// Timeline thumbnail slot: downsampled RGB of the slot's first frame.
    /// Replies are matched by slot, not by the display tag.
    Thumbnail { slot: u32 },
}

/// One delivered image. `tag` is the request tag it answers; `key` is the
/// frame it belongs to; `document_id`/`document_revision` pin the document
/// state the pixels were resolved against. Stale replies (older tag / other
/// frame / other document / superseded revision for composited previews)
/// are dropped by the UI and must never paint. `error` carries a decode
/// failure for the requested frame (pixels are empty then).
#[derive(Clone, Debug, PartialEq)]
pub struct ImageReply {
    pub tag: u64,
    pub key: FrameKey,
    pub kind: ImageKind,
    /// RGB pixels, `width * height * 3` bytes, display-oriented.
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub error: Option<String>,
    /// Document identity + head revision the pixels were resolved against
    /// (stale-reply discard uses all four identities).
    pub document_id: String,
    pub document_revision: u64,
}

/// Result of a committed edit, undo or redo (mirrors the project
/// document's EditOutcome).
#[derive(Clone, Debug, PartialEq)]
pub struct EditAck {
    /// New head revision after the edit (autosave status shows this).
    pub revision: RevisionId,
    pub created_tracks: Vec<TrackId>,
    pub created_suppressions: Vec<u64>,
    /// What the edit touched.
    pub footprint: EditFootprint,
}

/// What changed in the open document since the read model last asked
/// (`EngineRuntime::take_document_changes`).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum DocumentChanges {
    /// Nothing was committed through the runtime.
    #[default]
    Nothing,
    /// An unbroken chain of edits took the head from `base` to `head`;
    /// `footprint` is the union of what they touched.
    Edits {
        base: RevisionId,
        head: RevisionId,
        footprint: EditFootprint,
    },
    /// Re-read everything (document opened, saved elsewhere, reloaded by an
    /// analysis publish, frame index rebuilt, or the edit chain broke).
    Everything,
}

impl DocumentChanges {
    /// Record one committed edit `base -> head`. An edit that does not
    /// continue the recorded chain degrades to [`Self::Everything`].
    pub fn record_edit(&mut self, base: RevisionId, head: RevisionId, footprint: &EditFootprint) {
        *self = match std::mem::take(self) {
            DocumentChanges::Nothing => DocumentChanges::Edits {
                base,
                head,
                footprint: footprint.clone(),
            },
            DocumentChanges::Edits {
                base: first,
                head: last,
                footprint: mut seen,
            } if last == base => {
                seen.merge(footprint);
                DocumentChanges::Edits {
                    base: first,
                    head,
                    footprint: seen,
                }
            }
            _ => DocumentChanges::Everything,
        };
    }
}

/// Mirror of the engine's job kinds; `Propagation`/`MaskRefine` are
/// constructed by the real bridge once those engine entry points land.
/// `Indexing` is desktop-only: the frame-index/counting pass the bridge
/// starts itself after opening a video, so indexing is observable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum JobKindUi {
    DirectExport,
    Analyze,
    Render,
    Propagation,
    MaskRefine,
    MaskBatch,
    Indexing,
    OverlayScan,
}

impl JobKindUi {
    pub const fn as_str(self) -> &'static str {
        match self {
            JobKindUi::DirectExport => "Direct export",
            JobKindUi::Analyze => "Auto-annotate",
            JobKindUi::Render => "Reviewed export",
            JobKindUi::Propagation => "Tracking",
            JobKindUi::MaskRefine => "Mask refinement",
            JobKindUi::MaskBatch => "Batch mask refinement",
            JobKindUi::Indexing => "Indexing",
            JobKindUi::OverlayScan => "Burned-in text scan",
        }
    }

    /// True when the job publishes into the OPEN document session and must
    /// be cancelled on a document switch. Pure file-output jobs (reviewed
    /// render, direct export) keep running under their own project's label.
    pub const fn is_document_pinned(self) -> bool {
        match self {
            JobKindUi::Render | JobKindUi::DirectExport => false,
            JobKindUi::Analyze
            | JobKindUi::Propagation
            | JobKindUi::MaskRefine
            | JobKindUi::MaskBatch
            | JobKindUi::Indexing
            | JobKindUi::OverlayScan => true,
        }
    }

    /// Stage label for the active-jobs strip: the stage the job is in, e.g.
    /// "indexing", "analyzing", "exporting".
    pub const fn stage_label(self) -> &'static str {
        match self {
            JobKindUi::DirectExport | JobKindUi::Render => "Export",
            JobKindUi::Analyze => "Auto-annotate",
            JobKindUi::Propagation => "Track",
            JobKindUi::MaskRefine => "Refine mask",
            JobKindUi::MaskBatch => "Refine masks",
            JobKindUi::Indexing => "Index frames",
            JobKindUi::OverlayScan => "Find burned-in text",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct JobReceiptUi {
    pub kind: JobKindUi,
    /// Published output paths (video, and optionally the project).
    pub outputs: Vec<PathBuf>,
    /// SHA-256 of each published output, aligned with `outputs`.
    pub output_sha256: Vec<String>,
    pub frames_written: u64,
    pub audio_packets_written: u64,
    /// Revision the job consumed or produced (project jobs only).
    pub revision: Option<u64>,
    /// Job identifier shared by both files of a video+project pair.
    pub job_tag: String,
    /// Detector schedule evidence for inference jobs (what actually ran).
    pub detector_schedule: Option<DetectorScheduleReceiptUi>,
    /// The project the job belongs to (document path when it was started
    /// from an open document; exports of another document stay labeled).
    pub project_label: Option<String>,
}

/// Frozen-at-start detector schedule with observed call counts (re-exported
/// directly from the engine — no duplicate UI mirror).
pub use crate::jobs::DetectorScheduleReceipt as DetectorScheduleReceiptUi;

/// What one tracking job should walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum WalkRequestUi {
    /// Explicit Track forwards: N frames beyond the seed (symmetric count).
    Forward { max_frames: u32, until_loss: bool },
    /// Explicit Track backwards: N frames before the seed (frame zero
    /// included).
    Backward { max_frames: u32, until_loss: bool },
    /// Automatic post-edit span retrack: both directions from the seed up
    /// to the nearest protected keyframes, committed as one patch.
    SpanRetrack,
}

/// Mirror of the engine's job outcomes (Failed is produced by the real
/// bridge worker threads).
#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)]
pub enum JobOutcomeUi {
    Completed(JobReceiptUi),
    Cancelled,
    Failed(String),
}

/// Mirror of the engine's job events. Editor-job results are PINNED to the
/// open document and the head revision they started from: snaps and walks
/// are settled by the engine (`EditorResult`; a late result after another
/// edit, delete, undo or project switch never changes current geometry);
/// `MaskReady` carries its pin for the UI's preview/accept flow.
#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)]
pub enum JobEventUi {
    /// Burned-in text scan finished: static on-screen text regions
    /// (normalized display space) for the user to confirm. Empty: none
    /// found (or a still scene, where overlays cannot be told apart).
    OverlaysFound {
        job: u64,
        document_id: String,
        regions: Vec<NormalizedRect>,
    },
    Progress {
        job: u64,
        completed: u64,
        total: Option<u64>,
        /// Named sub-stage for long multi-phase jobs (e.g. "backfilling
        /// tracks" after the forward pass); None = the default stage.
        stage: Option<String>,
    },
    /// Engine-internal: a box-snap or walk worker delivered its raw
    /// result. Consumed by [`super::EngineRuntime::poll_job_event`], which
    /// settles it (pin check, both-direction combine, commit) and surfaces
    /// [`JobEventUi::EditorResult`] instead. Never reaches the UI.
    #[doc(hidden)]
    EditorRaw(crate::session::RawJobResult),
    /// A box snap, tracking walk, span retrack or "Track both directions"
    /// run settled: the engine already pin-checked the result and, when it
    /// was still current, committed it as ONE undoable edit. The UI only
    /// presents the outcome (and refreshes its caches on `Applied`).
    EditorResult {
        job: u64,
        result: crate::session::EditorResult,
    },
    /// Refine-to-mask probe finished (explicit preview/accept flow). The
    /// candidate carries the exact tight-packed bitmap; Accept applies one
    /// undoable AcceptMask.
    MaskReady {
        job: u64,
        document_id: String,
        base_revision: u64,
        track: TrackId,
        frame: FrameKey,
        candidate: crate::pipeline::mask::MaskCandidate,
    },
    /// Bridge-internal: a staged auto-annotate finished and awaits atomic
    /// publication into the OPEN document. Consumed by the real bridge's
    /// poll loop (never surfaced by the UI; the Terminal event follows).
    #[allow(dead_code)]
    StagedReady {
        job: u64,
        staging_path: PathBuf,
        base_revision: u64,
        generation: u32,
    },
    Terminal {
        job: u64,
        outcome: JobOutcomeUi,
    },
}

/// Options for a direct automatic export, frozen at start.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectExportUi {
    pub source_video: PathBuf,
    pub output_video: PathBuf,
    /// Opt-in ("Also save editable project"): also write one reopenable
    /// project from the same pass. Default is video-only.
    pub also_save_project: bool,
    pub project_output: Option<PathBuf>,
    /// Engine settings frozen for the job (backfill policy included).
    pub settings: Settings,
    pub device: DeviceChoiceUi,
}

/// Options for a reviewed export from a saved project, frozen at start.
/// Pins the project's head revision at submission; zero inference.
#[derive(Clone, Debug, PartialEq)]
pub struct ReviewedExportUi {
    pub project_path: PathBuf,
    pub output_video: PathBuf,
    pub settings: Settings,
}

// Settings: the desktop edits the engine's own settings model directly
// (`crate::settings::UserSettings` = engine `Settings` + `Preferences`);
// these are plain re-exports, not mirrors.
pub use crate::settings::{
    DetectorVariantChoice as DetectorVariantUi, DevicePreference as DeviceChoiceUi,
    EffectChoice as EffectUi, Preferences, ScheduleMode as ScheduleModeUi, Settings,
    ShapeChoice as ShapeUi, TrackerVariantChoice as TrackerVariantUi, UserSettings,
    ViewSchedule as ViewScheduleUi,
};

/// Result of probing the safe GPU batch size for a detector model (re-exported
/// directly from the engine — no duplicate UI mirror).
pub use crate::diagnostics::BatchProbeReport as BatchProbeUi;

/// What the running process can actually do (diagnostics + status line).
#[derive(Clone, Debug, PartialEq)]
pub struct CapabilitiesUi {
    pub requested_provider: String,
    pub actual_provider: String,
    pub accelerated: bool,
    pub model_sha256: String,
    /// A verified detector is loaded (user-installed download/import, a
    /// legacy bundled copy, or the development checkout). The lean install
    /// starts WITHOUT one; absence is a supported, explicitly surfaced state.
    pub detector_available: bool,
    /// UETrack-S visual recovery/propagation pack.
    pub tracking: PackCapabilityUi,
    /// EfficientViT-SAM-L0 mask pack.
    pub segmentation: PackCapabilityUi,
    pub platform_os: String,
    pub platform_arch: String,
}

impl CapabilitiesUi {
    /// Placeholder when the engine has not reported capabilities yet
    /// (constructed by the real bridge).
    #[allow(dead_code)]
    pub fn unknown() -> Self {
        Self {
            requested_provider: "auto".into(),
            actual_provider: "unknown".into(),
            accelerated: false,
            model_sha256: "unknown".into(),
            detector_available: false,
            tracking: PackCapabilityUi {
                available: false,
                unavailable_reason: Some("capability report pending".into()),
                pack_sha256: None,
                pack_revision: None,
                qualified_revision: "uetrack-b-rgb-onnx-v1".into(),
            },
            segmentation: PackCapabilityUi {
                available: false,
                unavailable_reason: Some("capability report pending".into()),
                pack_sha256: None,
                pack_revision: None,
                qualified_revision: "efficientvit-sam-l0-onnx-v1".into(),
            },
            platform_os: std::env::consts::OS.into(),
            platform_arch: std::env::consts::ARCH.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Model delivery (re-exported directly from engine download service)
// ---------------------------------------------------------------------------

pub use crate::download::{
    DeliveryPhase as DeliveryPhaseUi, PackDeliveryStatus as PackDeliveryStatusUi,
};

/// One delivery event, drained from the engine's service by the UI loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryEventUi {
    Started {
        pack_id: String,
    },
    Verifying {
        pack_id: String,
    },
    Installed {
        pack_id: String,
        revision: String,
        bytes: u64,
    },
    Failed {
        pack_id: String,
        stage: String,
        message: String,
    },
    Cancelled {
        pack_id: String,
    },
}

/// Optional model pack capability (re-exported directly from the engine).
pub use crate::capabilities::PackCapability as PackCapabilityUi;

/// Why a bridge call failed. `StaleEdit` is surfaced distinctly: the UI must
/// refresh state and show the conflict.
/// Error surface of the bridge; several variants are produced only by the
/// real engine bridge (media/job/i/o paths).
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
#[allow(dead_code)]
pub enum BridgeError {
    #[error("stale edit: expected base revision {expected}, head is {head}")]
    StaleEdit { expected: u64, head: u64 },
    #[error("no project open")]
    NoProject,
    /// The project is open but has no track with this id (deleted/merged).
    #[error("unknown track {}", .0.0)]
    UnknownTrack(TrackId),
    #[error("project error: {0}")]
    Project(String),
    #[error("media error: {0}")]
    Media(String),
    #[error("job failed: {0}")]
    Job(String),
    #[error("cancelled")]
    Cancelled,
    #[error("i/o error: {0}")]
    Io(String),
}

pub type BridgeResult<T> = Result<T, BridgeError>;

/// Background presentation-index progress, drained every UI frame.
/// `Grew`/`Completed` mean the timeline (times + frame count) changed and
/// the UI should refresh; `Failed` MUST be surfaced — indexing never fails
/// silently (an unindexed project stays unplayable).
#[derive(Clone, Debug, PartialEq)]
pub enum IndexPoll {
    Idle,
    Grew,
    Completed,
    /// The stored frame index disagreed with the demuxed source and was
    /// rebuilt in place (frame-indexed edits untouched). The message is
    /// the operator-facing explanation; it must be surfaced, not logged.
    Repaired(String),
    Failed(String),
}

/// One source id per project document (schema v1: exactly one source).
pub const SINGLE_SOURCE: SourceId = SourceId(1);

/// Frame key for the single source at a presentation index.
pub fn frame_key_at(index: u32) -> FrameKey {
    FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(index))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touching(track: u64) -> EditFootprint {
        EditFootprint {
            tracks: vec![TrackId(track)],
            ..EditFootprint::default()
        }
    }

    #[test]
    fn document_changes_merge_a_chain_and_degrade_on_a_gap() {
        let mut changes = DocumentChanges::default();
        changes.record_edit(RevisionId(3), RevisionId(4), &touching(2));
        changes.record_edit(RevisionId(4), RevisionId(5), &touching(1));
        assert_eq!(
            changes,
            DocumentChanges::Edits {
                base: RevisionId(3),
                head: RevisionId(5),
                footprint: EditFootprint {
                    tracks: vec![TrackId(1), TrackId(2)],
                    ..EditFootprint::default()
                },
            }
        );
        // An edit that does not continue the chain: someone else wrote.
        changes.record_edit(RevisionId(7), RevisionId(8), &touching(1));
        assert_eq!(changes, DocumentChanges::Everything);
        changes.record_edit(RevisionId(8), RevisionId(9), &touching(1));
        assert_eq!(changes, DocumentChanges::Everything);
        assert_eq!(std::mem::take(&mut changes), DocumentChanges::Everything);
        assert_eq!(changes, DocumentChanges::Nothing);
    }
}
