//! Application engine for BlurCue Desktop: entry points, job scheduling and
//! cancellation, ordered ByteTrack updates, recovery acceptance, edit
//! propagation and the shared CPU reference compositor.

pub mod capabilities;
pub mod catalog;
pub mod compositor;
pub mod delivery;
pub mod diagnostics;
pub mod download;
pub mod editor;
pub mod frame_share;
pub mod jobs;
pub mod media_index;
pub mod overlay;
pub mod pipeline;
pub mod power;
pub mod preview;
pub mod resources;
pub mod runtime;
pub mod session;
pub mod settings;
pub mod tracking;
pub mod workers;

/// Any engine error.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("media error: {0}")]
    Media(#[from] blurcue_media::MediaError),
    #[error("project error: {0}")]
    Project(#[from] blurcue_project::ProjectError),
    #[error("inference error: {0}")]
    Inference(#[from] blurcue_inference::InferenceError),
    #[error("domain error: {0}")]
    Domain(#[from] blurcue_domain::DomainError),
    #[error("stale edit: expected base revision {expected}, head is {head}")]
    StaleEdit { expected: u64, head: u64 },
    /// A reviewed export was refused because committed coverage is older
    /// than the seed edits it depends on. Names the exact track/frame
    /// ranges requiring retrack or review; the export wrote nothing.
    #[error("stale coverage: {0} — retrack these spans or undo the edits before exporting")]
    StaleCoverage(String),
    #[error("job failed: {0}")]
    Job(String),
    /// Local resource / model-pack resolution, verification or install.
    #[error("{0}")]
    Resource(resources::ResourceError),
    /// Signed model catalog contract (compatibility, unsafe paths).
    #[error("{0}")]
    Catalog(#[from] catalog::CatalogError),
    /// Model download / offline import.
    #[error("{0}")]
    Delivery(#[from] download::DeliveryError),
    #[error("{0}")]
    PackImport(#[from] download::PackImportError),
    /// A worker thread the job depends on is gone (stopped, disconnected or
    /// panicked); names the worker.
    #[error("job failed: {0}")]
    WorkerGone(&'static str),
    #[error("cancelled")]
    Cancelled,
    #[error("configuration error: {0}")]
    Config(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type EngineResult<T> = Result<T, EngineError>;

// Convenience re-exports for adapters (desktop/cli) that select devices
// without a direct inference dependency (workspace graph: engine only).
pub use blurcue_inference::DeviceChoice;
