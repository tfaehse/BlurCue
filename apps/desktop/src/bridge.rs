//! Bridge between the desktop UI and the engine.
//!
//! The UI talks ONLY to this surface (plus [`blurcue_domain`] types), never to
//! the lower-level engine crates directly. Implemented by
//! [`crate::bridge_real::RealBridge`].
//!
//! Async contract (G6/G7): image requests and jobs are fire-and-forget; the
//! UI polls every frame and NEVER blocks. Image results carry the request tag
//! they answer; the UI drops any reply whose tag is no longer the latest, so
//! a stale async result can never paint.

use std::path::{Path, PathBuf};

use blurcue_domain::{
    ClassMap, EditCommand, FrameIndex, FrameKey, MediaTime, NormalizedRect, Observation,
    RevisionId, SourceId, Suppression, Track, TrackId,
};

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
            | JobKindUi::Indexing => true,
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

/// Frozen-at-start detector schedule with observed call counts.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectorScheduleReceiptUi {
    pub mode: &'static str,
    pub source_width: u32,
    pub source_height: u32,
    pub planned_views_per_frame: u32,
    pub observed_view_calls: u64,
    pub presented_frames: u64,
}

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
        candidate: blurcue_engine::pipeline::mask::MaskCandidate,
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

/// ByteTrack association knobs (1:1 with the engine's `TrackingSettings`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrackingSettingsUi {
    pub high_gate_distance: f32,
    pub low_gate_distance: f32,
    pub max_age_frames: u32,
    pub min_hits: u32,
}

/// UETrack-S recovery knobs (1:1 with the engine's `RecoverySettings`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RecoverySettingsUi {
    pub enabled: bool,
    /// Which pack the recovery worker binds: Automatic prefers Base and
    /// falls back to an installed Small pack (resolved at job start and
    /// written back so the generation hash captures it).
    pub variant: TrackerVariantUi,
    pub max_recovery_gap_frames: u32,
    pub min_confidence: f32,
    pub max_failed_attempts: u32,
    pub min_visible_fraction: f32,
    pub max_cross_iou: f32,
}

/// Recovery pack choice (mirrors the engine's `TrackerVariantChoice`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TrackerVariantUi {
    #[default]
    Auto,
    Base,
    Small,
}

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

/// Detector pack choice (mirrors the engine's `DetectorVariantChoice`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DetectorVariantUi {
    #[default]
    Auto,
    Large,
    Medium,
    Nano,
}

impl DetectorVariantUi {
    pub const fn catalog_pack_id(self) -> &'static str {
        match self {
            DetectorVariantUi::Auto | DetectorVariantUi::Large => "detection",
            DetectorVariantUi::Medium => "detection-medium",
            DetectorVariantUi::Nano => "detection-nano",
        }
    }
}

/// Result of probing the safe GPU batch size for a detector model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchProbeUi {
    pub recommended: u32,
    pub max_ok: u32,
    pub provider: String,
    pub detail: String,
}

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

/// Engine-side schedule mirror (job boundary; the UI never stores this).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ViewScheduleUi {
    FullFrameOnly,
    Auto {
        tile_size_px: u32,
        tile_overlap: f32,
        min_full_frame_dim: u32,
    },
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RenderSettingsUi {
    pub effect: EffectUi,
    pub blur_radius_px: u32,
    pub pixelate_block_px: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EffectUi {
    #[default]
    Blur,
    Pixelate,
    Blackout,
}

impl EffectUi {
    pub const fn as_str(self) -> &'static str {
        match self {
            EffectUi::Blur => "Blur",
            EffectUi::Pixelate => "Pixelate",
            EffectUi::Blackout => "Blackout",
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExportSettingsUi {
    /// Export-default project output (engine `ExportSettings`).
    pub also_save_project: bool,
    pub video_crf: u32,
    pub video_preset: String,
}

impl Default for SettingsUi {
    /// 1:1 with `config/desktop.toml` (the shipped defaults; the engine's
    /// `Settings::default()` mirrors the same file).
    fn default() -> Self {
        Self {
            detector: DetectorSettingsUi {
                high_score_threshold: 0.5,
                low_score_threshold: 0.3,
                selected_classes: vec!["face".into(), "plate".into()],
                variant: DetectorVariantUi::Auto,
                schedule_mode: Default::default(),
                tile_size_px: 1080,
                tile_overlap: 0.15,
                min_full_frame_dim: 1280,
                merge_iou: 0.5,
                box_margin: 0.0,
                roi_zoom_refine: false,
                max_batch_size: 8,
            },
            tracking: TrackingSettingsUi {
                // ByteTrack association-cost gates (1 - IoU), per upstream.
                high_gate_distance: 0.8,
                low_gate_distance: 0.5,
                max_age_frames: 30,
                min_hits: 3,
            },
            recovery: RecoverySettingsUi {
                enabled: true,
                variant: TrackerVariantUi::Auto,
                max_recovery_gap_frames: 45,
                min_confidence: 0.10,
                max_failed_attempts: 2,
                min_visible_fraction: 0.35,
                max_cross_iou: 0.7,
            },
            backfill: BackfillSettingsUi {
                enabled: true,
                max_frames_per_track: 0,
                min_seed_side_px: 8,
            },
            masks_enabled: true,
            editor: EditorDefaultsUi {
                snap_new_boxes: true,
                show_review_overlays: true,
            },
            device: DeviceChoiceUi::Auto,
            render: RenderSettingsUi {
                effect: EffectUi::Blur,
                blur_radius_px: 24,
                pixelate_block_px: 24,
            },
            export: ExportSettingsUi {
                also_save_project: false,
                video_crf: 20,
                video_preset: "veryfast".into(),
            },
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
// Model delivery mirrors (engine download service events/status)
// ---------------------------------------------------------------------------

/// Delivery phase for one catalog pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryPhaseUi {
    Idle,
    Downloading,
    Verifying,
    Activating,
    Installed,
    Failed,
    Cancelled,
}

/// One pack's delivery status (Model Settings table + progress rows).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackDeliveryStatusUi {
    pub pack_id: String,
    pub phase: DeliveryPhaseUi,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub current_file: Option<String>,
    pub revision: Option<String>,
    pub error: Option<String>,
}

impl PackDeliveryStatusUi {
    pub fn in_flight(&self) -> bool {
        matches!(
            self.phase,
            DeliveryPhaseUi::Downloading | DeliveryPhaseUi::Verifying | DeliveryPhaseUi::Activating
        )
    }

    /// Progress fraction 0.0..=1.0 for in-flight phases.
    pub fn progress(&self) -> Option<f32> {
        if self.total_bytes == 0 || !self.in_flight() {
            return None;
        }
        Some((self.done_bytes as f32 / self.total_bytes as f32).clamp(0.0, 1.0))
    }
}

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

/// An optional model pack capability. Absence is a supported state, not an
/// error; the reason names what to install (Models panel).
#[derive(Clone, Debug, PartialEq)]
pub struct PackCapabilityUi {
    pub available: bool,
    pub unavailable_reason: Option<String>,
    pub pack_sha256: Option<String>,
    pub pack_revision: Option<String>,
    /// Revision this build was qualified against.
    pub qualified_revision: String,
}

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
    #[error("not implemented yet: {0}")]
    NotImplemented(String),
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

// ---------------------------------------------------------------------------
// Bridge trait
// ---------------------------------------------------------------------------

pub trait Bridge {
    // ---- document lifecycle -------------------------------------------------

    /// Open an existing `.blurcue` project.
    fn open_project(&mut self, path: &Path) -> BridgeResult<ProjectInfo>;

    /// Probe `video` and create a new project document at `project_path`
    /// bound to it (the manual-box slice: editing works with no analysis).
    fn create_project_for_video(
        &mut self,
        video: &Path,
        project_path: &Path,
    ) -> BridgeResult<ProjectInfo>;

    /// Save As from a consistent snapshot; the current document stays open.
    fn save_as(&mut self, dest: &Path) -> BridgeResult<ProjectInfo>;

    /// Currently open project summary (cached; cheap).
    fn project(&self) -> Option<&ProjectInfo>;

    // ---- queries (current head revision) ------------------------------------

    fn head_revision(&self) -> BridgeResult<RevisionId>;
    fn tracks(&self) -> BridgeResult<Vec<Track>>;
    fn observations_at(&self, key: FrameKey) -> BridgeResult<Vec<Observation>>;
    fn observations_for_track(&self, track: TrackId) -> BridgeResult<Vec<Observation>>;
    /// Contiguous stale-coverage ranges: derived frames whose committed
    /// geometry predates the seed edit they depend on. A reviewed export
    /// refuses these; the timeline keeps them hatched until a retrack or
    /// undo resolves them.
    fn stale_spans(&self) -> BridgeResult<Vec<blurcue_domain::StaleSpan>>;
    fn suppressions(&self) -> BridgeResult<Vec<Suppression>>;
    /// Real presentation times (integer PTS + time base) for all presented
    /// frames, presentation order. Nominal fps is never involved.
    fn presentation_times(&self) -> BridgeResult<Vec<MediaTime>>;
    fn frame_count(&self) -> BridgeResult<u64>;
    fn class_map(&self) -> BridgeResult<ClassMap>;
    /// Fetch an accepted mask by id for the desktop mask inspector.
    fn mask(
        &self,
        id: blurcue_domain::track::MaskId,
    ) -> BridgeResult<Option<blurcue_domain::RoiMask>>;
    /// Content fingerprint of a candidate media file (media probe), without
    /// opening it as the project source. Err = readable reason when unreadable.
    fn probe_fingerprint(&self, path: &Path) -> BridgeResult<String>;
    /// Relink the source. `relink_unverified = true` also updates the
    /// recorded fingerprint — the UI emits that decision only after explicit
    /// user confirmation of a mismatch.
    fn relink_source(
        &mut self,
        path: &Path,
        fingerprint: Option<&str>,
        relink_unverified: bool,
    ) -> BridgeResult<SourceInfo>;
    // ---- model delivery (download / offline import / cancel / retry) ----------
    //
    // (The legacy `activate_pack` entry point folded into `import_pack_dir`:
    // offline imports now verify against the SIGNED catalog before
    // activation, so a repacked self-consistent manifest cannot smuggle
    // itself in through the old verify-only path.)

    /// Request catalog downloads for the named pack ids ("detection",
    /// "tracking", "segmentation"). Deduplicates in-flight requests; bytes
    /// are streamed, digest-verified during receipt and activated
    /// atomically. Progress arrives via [`Self::poll_delivery_events`].
    fn request_pack_download(&mut self, pack_ids: &[&str]) -> BridgeResult<()> {
        let _ = pack_ids;
        Err(BridgeError::NotImplemented(
            "model downloads are unavailable in this build".into(),
        ))
    }

    /// Cancel an in-flight download. The existing installation is preserved.
    fn cancel_pack_download(&mut self, pack_id: &str) {
        let _ = pack_id;
    }

    /// Drain delivery events (progress / installed / failed / cancelled).
    fn poll_delivery_events(&mut self) -> Vec<DeliveryEventUi> {
        Vec::new()
    }

    /// Current status of every catalog pack (Model Settings table).
    fn delivery_statuses(&mut self) -> Vec<PackDeliveryStatusUi> {
        Vec::new()
    }

    /// Offline import of a pack directory (optional-pack OR detector
    /// format; published `pack/` layout or installed layout) through the
    /// SAME verification and activation path as a download: signed-catalog
    /// digests first, then the shared verify→stage→re-verify→atomic-publish.
    fn import_pack_dir(&mut self, dir: &Path, pack_id: &str) -> BridgeResult<CapabilitiesUi> {
        let _ = (dir, pack_id);
        Err(BridgeError::NotImplemented(
            "pack import through the catalog is unavailable in this build".into(),
        ))
    }

    // ---- edits ---------------------------------------------------------------

    /// Apply one atomic edit. `expected_base` MUST be the head revision read
    /// immediately before issuing (the UI reads [`Bridge::head_revision`]);
    /// on mismatch the bridge returns [`BridgeError::StaleEdit`].
    fn apply_edit(&mut self, cmd: EditCommand, expected_base: RevisionId) -> BridgeResult<EditAck>;

    fn undo(&mut self, expected_base: RevisionId) -> BridgeResult<RevisionId>;
    fn redo(&mut self, expected_base: RevisionId) -> BridgeResult<RevisionId>;

    // ---- async images (coalesced; UI polls, never blocks) ---------------------

    /// True when the bridge replaced the open document's content in place
    /// (staged-analysis publish): the UI must re-query everything and drop
    /// cached pixels even though path and revision are unchanged.
    fn take_document_reloaded(&mut self) -> bool {
        false
    }

    /// Whether this bridge can deliver frame images at all. The UI shows an
    /// explicit "frame display unavailable" state instead of requesting
    /// frames when this is false (real bridge until the engine preview
    /// facade lands).
    fn images_available(&self) -> bool {
        true
    }

    /// Request an image for `key`. Only the LATEST request is serviced;
    /// replacing a pending request coalesces scrub bursts.
    fn request_image(&mut self, key: FrameKey, kind: ImageKind, tag: u64);

    /// Poll for a finished image, if any.
    fn poll_image(&mut self) -> Option<ImageReply>;

    // ---- jobs (fire-and-forget; UI drains events every frame) ------------------

    fn start_direct_export(&mut self, opts: DirectExportUi) -> BridgeResult<u64>;
    fn start_reviewed_export(&mut self, opts: ReviewedExportUi) -> BridgeResult<u64>;
    fn start_analysis(&mut self) -> BridgeResult<u64>;

    /// One-click batch refinement: convert every box observation without a
    /// mask into an accepted SAM mask (one revision-checked edit per row;
    /// empty/failed candidates keep their box). Progress flows through the
    /// job strip with the stage "refining masks".
    fn start_mask_batch(&mut self) -> BridgeResult<u64> {
        Err(BridgeError::NotImplemented("mask batch refinement".into()))
    }
    /// Background box snap for a freshly drawn/edited human keyframe: run
    /// EfficientViT-SAM-L0 in the background and deliver the mask's tight
    /// bounds as a BOX (`SnapReady`). The redaction stays a box; the result
    /// is pinned to (document, track, frame, base revision). Requires the
    /// segmentation pack; unavailable packs surface as a typed error.
    fn start_box_snap(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        let _ = (track, frame, rect);
        Err(BridgeError::NotImplemented(
            "box snapping requires the segmentation model pack".into(),
        ))
    }
    /// Explicit refine-to-mask probe on any selected box (`MaskReady`):
    /// decode the frame, probe the mask, and deliver the exact candidate for
    /// preview. Nothing is applied until the user accepts.
    fn start_mask_refine(
        &mut self,
        track: TrackId,
        frame: FrameKey,
        rect: NormalizedRect,
    ) -> BridgeResult<u64> {
        let _ = (track, frame, rect);
        Err(BridgeError::NotImplemented(
            "mask refinement requires the segmentation model pack".into(),
        ))
    }
    /// Start a tracker-driven walk (the Track forwards/backwards actions and
    /// automatic post-edit span retracks). The walk starts at `seed_frame`
    /// with `seed_rect`, keeps the track's stable ID, counts the requested
    /// frames symmetrically (frame zero included backward), and stops at
    /// protected keyframes, suppressions, user-defined ends, media
    /// boundaries, the request extent or the first implausible step. Results
    /// land as ONE revision-checked patch (`WalkReady`).
    fn start_track_walk(
        &mut self,
        track: TrackId,
        seed_frame: FrameIndex,
        seed_rect: NormalizedRect,
        request: WalkRequestUi,
        automatic: bool,
    ) -> BridgeResult<u64> {
        let _ = (track, seed_frame, seed_rect, request, automatic);
        Err(BridgeError::NotImplemented(
            "tracking requires the tracking model pack".into(),
        ))
    }
    /// Non-blocking event drain for one job.
    fn poll_job_event(&mut self, job: u64) -> Option<JobEventUi>;
    /// Request cooperative cancellation (CancelFlag; in-flight native calls
    /// finish, workers stop at the next poll boundary).
    fn cancel_job(&mut self, job: u64);
    /// Jobs the bridge itself started (e.g. the frame-index pass after
    /// opening a video) that the UI has not registered yet: (id, kind,
    /// label). Default: none (the mock starts no own jobs).
    fn bridge_started_jobs(&self) -> Vec<(u64, JobKindUi, String)> {
        Vec::new()
    }

    // ---- capabilities + settings ----------------------------------------------

    fn capabilities(&self) -> CapabilitiesUi;

    /// Poll the background presentation-index worker. `Grew`/`Completed`
    /// mean the timeline grew or landed (persisted into the project) and the
    /// UI should refresh; `Failed` carries the indexing error and must be
    /// shown. `Idle` for bridges without a pending worker (mock).
    fn poll_index(&mut self) -> IndexPoll {
        IndexPoll::Idle
    }
    fn settings(&self) -> SettingsUi;
    /// Validates nothing here; persists atomically. On failure the previous
    /// saved settings stay authoritative and the caller keeps the draft
    /// open (the UI shows the error).
    fn set_settings(&mut self, settings: SettingsUi) -> BridgeResult<()>;
    /// Probe the maximum safe GPU batch size for `variant` on `device` in the
    /// background. Returns a one-shot receiver delivering the probe result.
    fn start_batch_size_probe(
        &self,
        _variant: DetectorVariantUi,
        _device: DeviceChoiceUi,
    ) -> std::sync::mpsc::Receiver<Result<BatchProbeUi, String>> {
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = tx.send(Ok(BatchProbeUi {
            recommended: 1,
            max_ok: 1,
            provider: "CPUExecutionProvider".into(),
            detail: "CPUExecutionProvider uses batch size 1".into(),
        }));
        rx
    }
    /// Published analysis generations (0 = Auto-annotate has never run on
    /// this document). The UI uses it to tell "analysis hasn't run" apart
    /// from "analysis finished with no flagged spans", and to pick the
    /// export route default.
    fn analysis_generation(&self) -> BridgeResult<u64>;
}

/// One source id per project document (schema v1: exactly one source).
pub const SINGLE_SOURCE: SourceId = SourceId(1);

/// Frame key for the single source at a presentation index.
pub fn frame_key_at(index: u32) -> FrameKey {
    FrameKey::new(SINGLE_SOURCE, blurcue_domain::FrameIndex(index))
}
