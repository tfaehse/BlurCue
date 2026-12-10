//! Job metadata, receipts and the job executor.
//!
//! [`executor`] is the one way the runtime runs a background job: a named
//! thread with a cancel flag, an event channel, a sampled progress source
//! and a uniform terminal outcome (see [`executor::JobRegistry`]).

pub mod executor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    DirectExport,
    Analyze,
    Render,
    Propagation,
    LiveMask,
    MaskBatch,
}

impl JobKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            JobKind::DirectExport => "direct-export",
            JobKind::Analyze => "analyze",
            JobKind::Render => "render",
            JobKind::Propagation => "propagation",
            JobKind::LiveMask => "live-mask",
            JobKind::MaskBatch => "mask-batch",
        }
    }
}

/// What a completed job produced.
#[derive(Clone, Debug)]
pub struct JobReceipt {
    pub kind: JobKind,
    /// Published output paths (video, and optionally the project).
    pub outputs: Vec<std::path::PathBuf>,
    /// SHA-256 of each published output, aligned with `outputs`.
    pub output_sha256: Vec<String>,
    pub frames_written: u64,
    pub audio_packets_written: u64,
    /// Revision the job consumed or produced (project jobs only).
    pub revision: Option<u64>,
    /// Job identifier shared by both files of a video+project pair.
    pub job_tag: String,
    /// Detector schedule evidence for inference jobs: the frozen schedule,
    /// source dimensions, planned views for those dimensions, and the
    /// OBSERVED detector session runs (from the pipeline trace). `None`
    /// for non-inference jobs (renders, masks).
    pub detector_schedule: Option<DetectorScheduleReceipt>,
}

/// Frozen-at-start detector schedule with observed call counts (the
/// receipt's "what actually ran" evidence).
#[derive(Clone, Debug, PartialEq)]
pub struct DetectorScheduleReceipt {
    /// "auto" | "full" (the frozen mode).
    pub mode: &'static str,
    /// Source dimensions the schedule was planned against.
    pub source_width: u32,
    pub source_height: u32,
    /// Planned views for a frame of those dimensions (full frame + tiles).
    pub planned_views_per_frame: u32,
    /// OBSERVED detector session runs across the whole pass (one
    /// batch-one run per scheduled view).
    pub observed_view_calls: u64,
    /// Presented frames analyzed.
    pub presented_frames: u64,
}

impl JobReceipt {
    pub fn base(kind: JobKind, job_tag: String) -> Self {
        Self {
            kind,
            outputs: Vec::new(),
            output_sha256: Vec::new(),
            frames_written: 0,
            audio_packets_written: 0,
            revision: None,
            job_tag,
            detector_schedule: None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum JobOutcome {
    Completed(JobReceipt),
    Cancelled,
    Failed(String),
}
