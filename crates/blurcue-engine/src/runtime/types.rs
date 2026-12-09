//! Bridge between the desktop UI and the engine.
//!
//! The UI talks ONLY to this surface (plus [`blurcue_domain`] types), never to
//! the lower-level engine crates directly. Implemented by
//! [`super::EngineRuntime`].
//!
//! Async contract (G6/G7): image requests and jobs are fire-and-forget; the
//! UI polls every frame and NEVER blocks. Image results carry the request tag
//! they answer; the UI drops any reply whose tag is no longer the latest, so
//! a stale async result can never paint.

use std::path::PathBuf;

use blurcue_domain::{FrameKey, NormalizedRect, RevisionId, SourceId, TrackId};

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

/// Result of a committed edit (mirrors the project document's EditOutcome).
#[derive(Clone, Debug, PartialEq)]
pub struct EditAck {
    /// New head revision after the edit (autosave status shows this).
    pub revision: RevisionId,
    pub created_tracks: Vec<TrackId>,
    pub created_suppressions: Vec<u64>,
}

/// Mirror of the engine's job kinds; `Propagation`/`MaskRefine` are
/// constructed by the real bridge once those engine entry points land.
/// `Indexing` is desktop-only: the frame-index/counting pass the bridge
/// starts itself after opening a video (plan 5: indexing is observable).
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

    /// Stage label for the active-jobs strip (plan 5: the stage the job is
    /// in, e.g. "indexing", "analyzing", "exporting").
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

/// Mirror of the engine's job events (FrameReady is produced by the real
/// bridge once analysis jobs land). `SnapReady`/`WalkReady`/`MaskReady` are
/// desktop-only editor-job completions; every one is PINNED to the open
/// document and the head revision it started from — the UI drops a result
/// when that pin no longer matches (a late snap, walk or retrack after
/// another edit, delete, undo or a project switch can never change current
/// geometry).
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
    /// Box snap: the mask's tight bounds as a BOX (redaction stays a box;
    /// the UI applies it as one undoable SetObservationRect to the same
    /// human keyframe or discards it).
    SnapReady {
        job: u64,
        document_id: String,
        base_revision: u64,
        track: TrackId,
        frame: FrameKey,
        /// None: the snap failed or was empty — keep the drawn box.
        tight: Option<NormalizedRect>,
        /// Stopwatch split for the editor diagnostics (inference / total).
        inference_ms: u64,
        total_ms: u64,
    },
    /// A tracking walk (Track forwards/backwards, or an automatic span
    /// retrack) finished. The UI commits the boxes as ONE revision-checked
    /// patch when the pin still matches.
    WalkReady {
        job: u64,
        document_id: String,
        base_revision: u64,
        track: TrackId,
        seed: FrameKey,
        boxes: Vec<blurcue_domain::TrackingPatchBox>,
        /// Each direction's walk narration, forward first.
        stop_text: Vec<String>,
        /// True when the job came from an automatic post-edit retrack
        /// (silent success; failures surface as review gaps).
        automatic: bool,
        /// Updating range the UI marked at submission (cleared on settle).
        span: (u32, u32),
        inference_ms: u64,
        total_ms: u64,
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
    pub settings: SettingsUi,
    pub device: DeviceChoiceUi,
}

/// Options for a reviewed export from a saved project, frozen at start.
/// Pins the project's head revision at submission; zero inference.
#[derive(Clone, Debug, PartialEq)]
pub struct ReviewedExportUi {
    pub project_path: PathBuf,
    pub output_video: PathBuf,
    pub settings: SettingsUi,
}

/// Detector device choice (mirrors the inference layer's DeviceChoice).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DeviceChoiceUi {
    #[default]
    Auto,
    Cpu,
}

/// UI-editable mirror of the engine settings schema (`config/desktop.toml`).
/// Serialized to the per-user settings file (bridge_real persistence);
/// defaults MUST match the shipped `config/desktop.toml` so a fresh install
/// behaves exactly like the documented default configuration.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SettingsUi {
    pub detector: DetectorSettingsUi,
    /// ByteTrack association (engine `TrackingSettings`).
    pub tracking: TrackingSettingsUi,
    /// UETrack-S visual recovery (engine `RecoverySettings`).
    pub recovery: RecoverySettingsUi,
    /// Offline reverse pass (engine `BackfillOptions`, analysis stage).
    pub backfill: BackfillSettingsUi,
    /// EfficientViT-SAM-L0 mask refinement toggle (engine `MaskSettings`).
    pub masks_enabled: bool,
    /// Editor defaults (app-owned; applied when a project opens).
    pub editor: EditorDefaultsUi,
    /// Requested compute device for jobs (export dialog defaults to it).
    pub device: DeviceChoiceUi,
    pub render: RenderSettingsUi,
    pub export: ExportSettingsUi,
}

// Engine settings types re-exported directly (no 1:1 UI mirror structs).
pub use crate::settings::{
    DetectorVariantChoice as DetectorVariantUi, EffectChoice as EffectUi,
    ExportSettings as ExportSettingsUi, RecoverySettings as RecoverySettingsUi,
    ShapeChoice as ShapeUi, TrackerVariantChoice as TrackerVariantUi,
    TrackingSettings as TrackingSettingsUi, ViewSchedule as ViewScheduleUi,
};

/// Offline reverse pass (analysis backfill stage; engine `BackfillOptions`).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BackfillSettingsUi {
    /// Track backward from reliable boxes to recover missed beginnings
    /// (on by default — the shipped coverage policy).
    pub enabled: bool,
    /// Upper bound on walked frames per track (0 = walk to the clip start).
    pub max_frames_per_track: u32,
    /// Minimum seed box side in source pixels for a reverse walk.
    pub min_seed_side_px: u32,
}

/// Editor defaults applied when a project opens (live toggles stay on the
/// tool rail; these are the starting states, app-owned, not engine fields).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EditorDefaultsUi {
    /// Snap newly drawn boxes to the object (background SAM snap on draw).
    pub snap_new_boxes: bool,
    /// Show annotation overlays when the editor opens.
    pub show_review_overlays: bool,
}

fn default_tile_size_px() -> u32 {
    SettingsUi::default().detector.tile_size_px
}
fn default_max_batch_size() -> u32 {
    SettingsUi::default().detector.max_batch_size
}
fn default_tile_overlap() -> f32 {
    SettingsUi::default().detector.tile_overlap
}
fn default_min_full_frame_dim() -> u32 {
    SettingsUi::default().detector.min_full_frame_dim
}

/// Result of probing the safe GPU batch size for a detector model (re-exported
/// directly from the engine — no duplicate UI mirror).
pub use crate::diagnostics::BatchProbeReport as BatchProbeUi;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DetectorSettingsUi {
    pub high_score_threshold: f32,
    pub low_score_threshold: f32,
    /// Class names selected for redaction ("face", "plate" default).
    pub selected_classes: Vec<String>,
    /// Which RF-DETR model to run: Automatic prefers Large 704 and falls
    /// back to an installed Medium 576 or Nano 384 pack.
    #[serde(default)]
    pub variant: DetectorVariantUi,
    /// Automatic tiling vs Full frame only — stored INDEPENDENTLY of the
    /// tile parameters so switching modes never erases tuning (the saved
    /// values stay dormant while Full frame only is active).
    #[serde(default)]
    pub schedule_mode: ScheduleModeUi,
    #[serde(default = "default_tile_size_px")]
    pub tile_size_px: u32,
    #[serde(default = "default_tile_overlap")]
    pub tile_overlap: f32,
    /// The longer source edge must strictly exceed this for tiling.
    #[serde(default = "default_min_full_frame_dim")]
    pub min_full_frame_dim: u32,
    pub merge_iou: f32,
    pub box_margin: f32,
    /// Optional dynamic ROI-zoom refinement around low-confidence detections
    /// and small active tracks (off by default).
    #[serde(default)]
    pub roi_zoom_refine: bool,
    /// Maximum number of views per batched GPU inference call (`>= 1`).
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ScheduleModeUi {
    #[default]
    Auto,
    FullFrameOnly,
}

impl DetectorSettingsUi {
    /// The engine view schedule for a JOB: built from the mode plus the
    /// stored (possibly dormant) tile values at job start — never earlier.
    pub fn view_schedule(&self) -> ViewScheduleUi {
        match self.schedule_mode {
            ScheduleModeUi::FullFrameOnly => ViewScheduleUi::FullFrameOnly,
            ScheduleModeUi::Auto => ViewScheduleUi::Auto {
                tile_size_px: self.tile_size_px,
                tile_overlap: self.tile_overlap,
                min_full_frame_dim: self.min_full_frame_dim,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RenderSettingsUi {
    pub effect: EffectUi,
    /// Missing in settings saved by older versions: defaults to Auto.
    #[serde(default)]
    pub shape: ShapeUi,
    pub blur_radius_px: u32,
    pub pixelate_block_px: u32,
}

impl Default for SettingsUi {
    /// Derived directly from `crate::settings::Settings::default()`
    /// so there is one canonical source of truth for shipped defaults.
    fn default() -> Self {
        let eng = crate::settings::Settings::default();
        let (schedule_mode, tile_size_px, tile_overlap, min_full_frame_dim) =
            match eng.detector.view_schedule {
                ViewScheduleUi::FullFrameOnly => (ScheduleModeUi::FullFrameOnly, 1080, 0.15, 1280),
                ViewScheduleUi::Auto {
                    tile_size_px,
                    tile_overlap,
                    min_full_frame_dim,
                } => (
                    ScheduleModeUi::Auto,
                    tile_size_px,
                    tile_overlap,
                    min_full_frame_dim,
                ),
            };
        let backfill = crate::pipeline::backfill::BackfillOptions::default();
        Self {
            detector: DetectorSettingsUi {
                high_score_threshold: eng.detector.high_score_threshold,
                low_score_threshold: eng.detector.low_score_threshold,
                selected_classes: eng.detector.selected_classes,
                variant: eng.detector.variant,
                schedule_mode,
                tile_size_px,
                tile_overlap,
                min_full_frame_dim,
                merge_iou: eng.detector.merge_iou,
                box_margin: eng.detector.box_margin,
                roi_zoom_refine: eng.detector.roi_zoom_refine,
                max_batch_size: eng.detector.max_batch_size,
            },
            tracking: eng.tracking,
            recovery: eng.recovery,
            backfill: BackfillSettingsUi {
                enabled: backfill.enabled,
                max_frames_per_track: backfill.max_frames_per_track,
                min_seed_side_px: backfill.min_seed_side_px as u32,
            },
            masks_enabled: eng.masks.enabled,
            editor: EditorDefaultsUi {
                snap_new_boxes: true,
                show_review_overlays: eng.render.review_overlays_default,
            },
            device: DeviceChoiceUi::Auto,
            render: RenderSettingsUi {
                effect: eng.render.effect,
                shape: eng.render.shape,
                blur_radius_px: eng.render.blur_radius_px,
                pixelate_block_px: eng.render.pixelate_block_px,
            },
            export: eng.export,
        }
    }
}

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
/// refresh state and show the conflict (G6).
/// Error surface of the bridge; several variants are produced only by the
/// real engine bridge (media/job/i/o paths).
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
#[allow(dead_code)]
pub enum BridgeError {
    #[error("stale edit: expected base revision {expected}, head is {head}")]
    StaleEdit { expected: u64, head: u64 },
    #[error("no project open")]
    NoProject,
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
