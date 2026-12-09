//! Media layer for BlurCue Desktop.
//!
//! FFmpeg demux/decode/encode/mux live behind this API; no libav pointer,
//! frame, packet or codec type escapes this crate. Public types use
//! [`blurcue_domain`] primitives only.
//!
//! # Threading contract
//!
//! [`decode::SourceReader`] and [`mux::OutputWriter`] each own a private set
//! of libav contexts (demuxer, decoder, encoder, scaler, muxer). libav
//! contexts are not safe for concurrent use from multiple threads, so both
//! types are deliberately **`!Sync`**: a single instance must be driven by
//! one thread at a time. They are `Send` (implemented explicitly, with the
//! ownership rationale documented on the impls): the engine may construct a
//! reader/writer on one thread and hand exclusive ownership to a decode or
//! render worker thread, provided no other thread touches it afterwards.
//! FFmpeg's own codec-internal worker threads are managed by libav and are
//! invisible to this contract.
//!
//! # Timestamp contract
//!
//! Every frame and audio packet carries the real PTS reported by the source
//! demuxer, in the source stream's time base. Presentation indices count
//! decoded frames from 0 at the first frame of the stream; nominal fps is
//! reported for informational purposes only and is never used to derive
//! positions. Encoders receive PTS in the configured `EncoderConfig`
//! time base; the muxer rescales to the effective output stream time base.

pub mod color;
pub mod decode;
pub mod encode;
pub mod mux;
pub mod pixels;
pub mod probe;
pub mod seek;

pub(crate) mod demux;
pub(crate) mod ffi;

pub use color::{HdrTransfer, OutputColor, SourceColor};
pub use decode::{
    DecodedVideoFrame, EncodedAudioPacket, HardwareDecode, SourceReader, VideoPacketScan,
    VideoScanEntry, scan_video_packets,
};
pub use encode::{AudioCopyPlan, AudioMuxPlan, EncoderConfig};
pub use mux::{FinalizedOutput, OutputValidation, OutputWriter, validate_output};
pub use pixels::FramePixels;
pub use probe::{AudioStreamInfo, MediaFingerprint, MediaProbe, VideoStreamInfo};
pub use seek::PresentationIndex;

/// Identity used for source-frame keys: version 1 documents contain exactly
/// one source video per project.
pub const SOURCE_ID: blurcue_domain::SourceId = blurcue_domain::SourceId(1);

/// Any media-layer error.
#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("ffmpeg error: {0}")]
    Ffmpeg(String),
    #[error("unsupported input: {0}")]
    UnsupportedInput(String),
    #[error("unsupported output: {0}")]
    UnsupportedOutput(String),
    #[error("cannot open source: {0}")]
    Open(String),
    #[error("decode error: {0}")]
    Decode(String),
    #[error("encode error: {0}")]
    Encode(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type MediaResult<T> = Result<T, MediaError>;
