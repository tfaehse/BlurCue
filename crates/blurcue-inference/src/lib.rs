//! Inference layer for BlurCue Desktop.
//!
//! One Rust/ONNX path for every model: box-only RF-DETR detection, the
//! UETrack-S visual tracker (recovery + user-directed propagation), and the
//! optional EfficientViT-SAM-L0 mask pair. Backend tensors and handles stay
//! private; callers pass borrowed pixel views.

pub mod detector;
pub mod device;
pub mod model_pack;
pub mod segmentation;
pub mod tracking;

// Root re-exports: the engine lane consumes the detector/device API from the
// crate root. The module paths remain the source of truth.
pub use detector::{
    DetectTrace, Detection, DetectorConfig, FrameDetector, RfDetrOnnx, ViewRect, ViewSchedule,
    load_detector,
};
pub use device::{
    DeviceChoice, DeviceReport, cuda_provider_library_loaded, finalize_accelerated_report,
    probe_devices,
};
pub use model_pack::{DetectorManifest, OnnxPackManifest, verify_file};
pub use segmentation::EfficientSam;
pub use tracking::{TrackState, TrackerStep, UeTrackGraph};

/// Borrowed RGB pixel view with declared dimensions and stride. Stride is in
/// bytes between consecutive rows (row 0 starts at `data`).
#[derive(Clone, Copy)]
pub struct PixelView<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

impl<'a> PixelView<'a> {
    pub fn new(data: &'a [u8], width: u32, height: u32, stride: u32) -> Self {
        Self {
            data,
            width,
            height,
            stride,
        }
    }

    /// Get the RGB triple at (x, y).
    pub fn rgb(&self, x: u32, y: u32) -> [u8; 3] {
        let off = (y as usize * self.stride as usize) + (x as usize * 3);
        [self.data[off], self.data[off + 1], self.data[off + 2]]
    }
}

/// Any inference-layer error.
#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    #[error("model pack invalid: {0}")]
    InvalidPack(String),
    #[error("detector error: {0}")]
    Detector(String),
    #[error("tracking error: {0}")]
    Tracking(String),
    #[error("segmentation error: {0}")]
    Segmentation(String),
    #[error("device unavailable: {0}")]
    DeviceUnavailable(String),
    #[error("onnx runtime error: {0}")]
    Ort(#[from] ort::Error),
}

pub type InferenceResult<T> = Result<T, InferenceError>;
