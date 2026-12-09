//! Hand-rolled libav FFI (internal).
//!
//! Everything raw lives here: opaque handles, the few structs we must access
//! by field, constants and the `extern "C"` declarations. Struct layouts are
//! declared as *prefixes* (we only touch fields up to a known offset and never
//! allocate or free the structs ourselves — libav allocates via
//! `av_frame_alloc`/`avcodec_alloc_context3`/`avformat_alloc_*` and frees
//! with the matching `_free` calls, so our Rust shadow struct only needs to
//! cover the fields we read or write).
//!
//! Field layouts are verified against the actual headers of the two supported
//! baselines:
//!
//! - FFmpeg 6.0/6.1 (libavutil 58, libavcodec 60, libavformat 60) — Ubuntu
//!   24.04 CI
//! - FFmpeg 8.x (libavutil 60, libavcodec 62, libavformat 62) — current
//!   homebrew; FFmpeg 7.x (libavcodec/format 61) also covered
//!
//! Layout drift between those versions is gated with the `ff_*` cfgs emitted
//! by `build.rs`:
//!
//! | struct              | drift                                                |
//! |---------------------|------------------------------------------------------|
//! | `AVFrame`           | `key_frame` member present before libavutil 60        |
//! | `AVCodecContext`    | three variants: libavcodec 60 / 61 / >= 62            |
//! | `AVCodecParameters` | `channel_layout`+`channels` removed, `coded_side_data` moved up (libavcodec >= 61) |
//! | `AVFormatContext`   | stream groups + chapters inserted (libavformat >= 61) |
//!
//! `AVPacket` and `AVStream` (through the fields we use) are layout-stable
//! across all of those versions.
//!
//! Ownership invariants enforced by callers (see the wrapping modules):
//! every raw pointer obtained from an `*_alloc` function is owned by exactly
//! one Rust struct and released by the matching `_free` in its `Drop`; libav
//! contexts are driven from a single thread (`!Sync`).

#![allow(
    non_camel_case_types,
    non_snake_case,
    dead_code,
    clippy::missing_safety_doc,
    clippy::too_many_arguments
)]

use std::os::raw::{c_char, c_double, c_int, c_uint, c_void};

// ---------------------------------------------------------------------------
// Constants (values are ABI-frozen across libavcodec/format/util majors)
// ---------------------------------------------------------------------------

pub const AVERROR_EOF: c_int = -0x20464F45; // FFERRTAG('E','O','F',' ')

// AVERROR(EAGAIN) = -EAGAIN, and errno values are OS ABI. Darwin and the
// BSDs use 35, Linux and the Windows CRT use 11.
#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd"
))]
pub const OS_EAGAIN: c_int = 35;
#[cfg(not(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd"
)))]
pub const OS_EAGAIN: c_int = 11;
pub const AVERROR_EAGAIN: c_int = -OS_EAGAIN;
pub const AV_NOPTS_VALUE: i64 = i64::MAX;
pub const AV_TIME_BASE: i64 = 1_000_000;

pub const AVSEEK_FLAG_BACKWARD: c_int = 1;

pub const AVIO_FLAG_WRITE: c_int = 2;

pub const AVMEDIA_TYPE_VIDEO: c_int = 0;
pub const AVMEDIA_TYPE_AUDIO: c_int = 1;

/// `AV_CODEC_ID_H264` — verified equal (27) in libavcodec 60 and 62.
pub const AV_CODEC_ID_H264: c_int = 27;
pub const AV_CODEC_ID_HEVC: c_int = 173;

pub const AV_PIX_FMT_YUV420P: c_int = 0;
pub const AV_PIX_FMT_RGB24: c_int = 2;

pub const AV_PKT_FLAG_KEY: c_int = 1;
pub const AV_PKT_FLAG_CORRUPT: c_int = 2;
/// `AV_PKT_DATA_DISPLAYMATRIX` — verified equal (5) in libavcodec 60 and 62.
pub const AV_PKT_DATA_DISPLAYMATRIX: c_int = 5;

pub const AVFMT_GLOBALHEADER: c_int = 0x0040;
pub const AV_CODEC_FLAG_GLOBAL_HEADER: c_int = 1 << 22;

/// `AV_DISPOSITION_ATTACHED_PIC` — cover-art streams are not presentation
/// video. Verified equal in libavformat 60 and 62.
pub const AV_DISPOSITION_ATTACHED_PIC: c_int = 1 << 10;

pub const AV_LOG_ERROR: c_int = 16;

/// swscale flags: fast bilinear is optimal when source and destination have
/// identical dimensions (pixel format / chroma conversion without resampling);
/// keep `SWS_BICUBIC` declared in case scaled resampling is added later.
pub const SWS_FAST_BILINEAR: c_int = 1;
pub const SWS_BICUBIC: c_int = 4;
/// Full horizontal chroma interpolation when converting to RGB.
pub const SWS_FULL_CHR_H_INT: c_int = 0x2000;
/// Full horizontal chroma resolution read when converting from RGB.
pub const SWS_FULL_CHR_H_INP: c_int = 0x4000;

// ---------------------------------------------------------------------------
// Small shared types
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVRational {
    pub num: c_int,
    pub den: c_int,
}

impl AVRational {
    pub const fn new(num: c_int, den: c_int) -> Self {
        Self { num, den }
    }
}

/// Read-only prefix of `AVChannelLayout` (24 bytes total: order, nb_channels,
/// 8-byte union, opaque pointer). We only ever read `nb_channels` or fill it
/// via `av_channel_layout_default`. The C struct contains a pointer, so its
/// alignment is 8 — this matters when the layout sits inside
/// `AVCodecParameters` (it must be placed at the same offset and push
/// `sample_rate` to the same position as the C header does).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct AVChannelLayout {
    pub order: c_int,
    pub nb_channels: c_int,
    pub _rest: [u8; 16],
}

/// `AVPacketSideData` — layout-stable (verified libavcodec 60 and 62).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AVPacketSideData {
    pub data: *mut u8,
    pub size: usize,
    pub type_: c_int,
}

// Opaque handles; only ever used as pointers.
#[repr(C)]
pub struct AVClass {
    _private: [u8; 0],
}
#[repr(C)]
pub struct AVIOContext {
    _private: [u8; 0],
}
#[repr(C)]
pub struct AVDictionary {
    _private: [u8; 0],
}
#[repr(C)]
pub struct SwsContext {
    _private: [u8; 0],
}

/// Read-only prefix of `AVCodec` (`name`/`long_name`/`type`/`id` are the
/// first four fields in libavcodec 60, 61 and 62).
#[repr(C)]
pub struct AVCodec {
    pub name: *const c_char,
    pub long_name: *const c_char,
    pub codec_type: c_int,
    pub id: c_int,
}

// ---------------------------------------------------------------------------
// AVFrame
// ---------------------------------------------------------------------------
//
// Field order in libavutil/frame.h is identical across versions up to
// `pkt_dts`, except that libavutil < 60 still carries the deprecated
// `int key_frame;` between `format` and `pict_type` (shifts `pts` by 4).

#[cfg(not(ff_avutil_ge_60))]
#[repr(C)]
pub struct AVFrame {
    pub data: [*mut u8; 8],
    pub linesize: [c_int; 8],
    pub extended_data: *mut *mut u8,
    pub width: c_int,
    pub height: c_int,
    pub nb_samples: c_int,
    pub format: c_int,
    pub key_frame: c_int,
    pub pict_type: c_int,
    pub sample_aspect_ratio: AVRational,
    pub pts: i64,
    pub pkt_dts: i64,
}

#[cfg(ff_avutil_ge_60)]
#[repr(C)]
pub struct AVFrame {
    pub data: [*mut u8; 8],
    pub linesize: [c_int; 8],
    pub extended_data: *mut *mut u8,
    pub width: c_int,
    pub height: c_int,
    pub nb_samples: c_int,
    pub format: c_int,
    pub pict_type: c_int,
    pub sample_aspect_ratio: AVRational,
    pub pts: i64,
    pub pkt_dts: i64,
}

// ---------------------------------------------------------------------------
// AVCodecContext — three layout variants
// ---------------------------------------------------------------------------

/// libavcodec 60 (FFmpeg 6.0/6.1): deprecated `bit_rate_tolerance`,
/// `global_quality`, `compression_level` before `flags`; no `pkt_timebase`
/// or `framerate`; deprecated `ticks_per_frame`; `gop_size` precedes
/// `pix_fmt`.
#[cfg(all(not(ff_avcodec_61), not(ff_avcodec_ge_62)))]
#[repr(C)]
pub struct AVCodecContext {
    pub av_class: *const AVClass,
    pub log_level_offset: c_int,
    pub codec_type: c_int,
    pub codec: *const AVCodec,
    pub codec_id: c_int,
    pub codec_tag: c_uint,
    pub priv_data: *mut c_void,
    pub internal: *mut c_void,
    pub opaque: *mut c_void,
    pub bit_rate: i64,
    pub bit_rate_tolerance: c_int,
    pub global_quality: c_int,
    pub compression_level: c_int,
    pub flags: c_int,
    pub flags2: c_int,
    pub extradata: *mut u8,
    pub extradata_size: c_int,
    pub time_base: AVRational,
    pub ticks_per_frame: c_int,
    pub delay: c_int,
    pub width: c_int,
    pub height: c_int,
    pub coded_width: c_int,
    pub coded_height: c_int,
    pub gop_size: c_int,
    pub pix_fmt: c_int,
}

/// libavcodec 61 (FFmpeg 7.x): `pkt_timebase`/`framerate` present, deprecated
/// `ticks_per_frame` still present, `sample_aspect_ratio` before `pix_fmt`.
#[cfg(ff_avcodec_61)]
#[repr(C)]
pub struct AVCodecContext {
    pub av_class: *const AVClass,
    pub log_level_offset: c_int,
    pub codec_type: c_int,
    pub codec: *const AVCodec,
    pub codec_id: c_int,
    pub codec_tag: c_uint,
    pub priv_data: *mut c_void,
    pub internal: *mut c_void,
    pub opaque: *mut c_void,
    pub bit_rate: i64,
    pub flags: c_int,
    pub flags2: c_int,
    pub extradata: *mut u8,
    pub extradata_size: c_int,
    pub time_base: AVRational,
    pub pkt_timebase: AVRational,
    pub framerate: AVRational,
    pub ticks_per_frame: c_int,
    pub delay: c_int,
    pub width: c_int,
    pub height: c_int,
    pub coded_width: c_int,
    pub coded_height: c_int,
    pub sample_aspect_ratio: AVRational,
    pub pix_fmt: c_int,
}

/// libavcodec >= 62 (FFmpeg >= 8): `ticks_per_frame` removed.
#[cfg(ff_avcodec_ge_62)]
#[repr(C)]
pub struct AVCodecContext {
    pub av_class: *const AVClass,
    pub log_level_offset: c_int,
    pub codec_type: c_int,
    pub codec: *const AVCodec,
    pub codec_id: c_int,
    pub codec_tag: c_uint,
    pub priv_data: *mut c_void,
    pub internal: *mut c_void,
    pub opaque: *mut c_void,
    pub bit_rate: i64,
    pub flags: c_int,
    pub flags2: c_int,
    pub extradata: *mut u8,
    pub extradata_size: c_int,
    pub time_base: AVRational,
    pub pkt_timebase: AVRational,
    pub framerate: AVRational,
    pub delay: c_int,
    pub width: c_int,
    pub height: c_int,
    pub coded_width: c_int,
    pub coded_height: c_int,
    pub sample_aspect_ratio: AVRational,
    pub pix_fmt: c_int,
}

// ---------------------------------------------------------------------------
// AVCodecParameters — two layout variants (prefix)
// ---------------------------------------------------------------------------

/// libavcodec < 61 (FFmpeg <= 6.1): deprecated `channel_layout`/`channels`
/// precede `sample_rate`; `ch_layout` sits after `seek_preroll`.
#[cfg(not(ff_avcodec_ge_61))]
#[repr(C)]
pub struct AVCodecParameters {
    pub codec_type: c_int,
    pub codec_id: c_int,
    pub codec_tag: c_uint,
    pub extradata: *mut u8,
    pub extradata_size: c_int,
    pub format: c_int,
    pub bit_rate: i64,
    pub bits_per_coded_sample: c_int,
    pub bits_per_raw_sample: c_int,
    pub profile: c_int,
    pub level: c_int,
    pub width: c_int,
    pub height: c_int,
    pub sample_aspect_ratio: AVRational,
    pub field_order: c_int,
    pub color_range: c_int,
    pub color_primaries: c_int,
    pub color_trc: c_int,
    pub color_space: c_int,
    pub chroma_location: c_int,
    pub video_delay: c_int,
    pub channel_layout: u64,
    pub channels: c_int,
    pub sample_rate: c_int,
    pub block_align: c_int,
    pub frame_size: c_int,
    pub initial_padding: c_int,
    pub trailing_padding: c_int,
    pub seek_preroll: c_int,
    pub ch_layout: AVChannelLayout,
}

/// libavcodec >= 61 (FFmpeg >= 7): deprecated `channel_layout`/`channels`
/// removed, `coded_side_data` moved up after `extradata_size`, `ch_layout`
/// before `sample_rate`. Identical field order in 61 and 62 through the
/// fields declared here (62 appends `alpha_mode` at the very end, past this
/// read-only prefix).
#[cfg(ff_avcodec_ge_61)]
#[repr(C)]
pub struct AVCodecParameters {
    pub codec_type: c_int,
    pub codec_id: c_int,
    pub codec_tag: c_uint,
    pub extradata: *mut u8,
    pub extradata_size: c_int,
    pub coded_side_data: *mut c_void,
    pub nb_coded_side_data: c_int,
    pub format: c_int,
    pub bit_rate: i64,
    pub bits_per_coded_sample: c_int,
    pub bits_per_raw_sample: c_int,
    pub profile: c_int,
    pub level: c_int,
    pub width: c_int,
    pub height: c_int,
    pub sample_aspect_ratio: AVRational,
    pub framerate: AVRational,
    pub field_order: c_int,
    pub color_range: c_int,
    pub color_primaries: c_int,
    pub color_trc: c_int,
    pub color_space: c_int,
    pub chroma_location: c_int,
    pub video_delay: c_int,
    pub ch_layout: AVChannelLayout,
    pub sample_rate: c_int,
    pub block_align: c_int,
    pub frame_size: c_int,
    pub initial_padding: c_int,
    pub trailing_padding: c_int,
    pub seek_preroll: c_int,
}

// ---------------------------------------------------------------------------
// AVStream — layout-stable prefix (verified 6.1 / 7.1 / 8.1)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct AVStream {
    pub av_class: *const AVClass,
    pub index: c_int,
    pub id: c_int,
    pub codecpar: *mut AVCodecParameters,
    pub priv_data: *mut c_void,
    pub time_base: AVRational,
    pub start_time: i64,
    pub duration: i64,
    pub nb_frames: i64,
    pub disposition: c_int,
    pub discard: c_int,
    pub sample_aspect_ratio: AVRational,
    pub metadata: *mut c_void,
    pub avg_frame_rate: AVRational,
}

// ---------------------------------------------------------------------------
// AVFormatContext — two layout variants (prefix)
// ---------------------------------------------------------------------------

/// libavformat < 61 (FFmpeg <= 6.1).
#[cfg(not(ff_avformat_ge_61))]
#[repr(C)]
pub struct AVFormatContext {
    pub av_class: *const AVClass,
    pub iformat: *const AVInputFormat,
    pub oformat: *const AVOutputFormat,
    pub priv_data: *mut c_void,
    pub pb: *mut AVIOContext,
    pub ctx_flags: c_int,
    pub nb_streams: c_uint,
    pub streams: *mut *mut AVStream,
    pub url: *mut c_char,
    pub start_time: i64,
    pub duration: i64,
}

/// libavformat >= 61 (FFmpeg >= 7): stream groups and chapters are inserted
/// between `streams` and `url`.
#[cfg(ff_avformat_ge_61)]
#[repr(C)]
pub struct AVFormatContext {
    pub av_class: *const AVClass,
    pub iformat: *const AVInputFormat,
    pub oformat: *const AVOutputFormat,
    pub priv_data: *mut c_void,
    pub pb: *mut AVIOContext,
    pub ctx_flags: c_int,
    pub nb_streams: c_uint,
    pub streams: *mut *mut AVStream,
    pub nb_stream_groups: c_uint,
    pub stream_groups: *mut c_void,
    pub nb_chapters: c_uint,
    pub chapters: *mut c_void,
    pub url: *mut c_char,
    pub start_time: i64,
    pub duration: i64,
}

// ---------------------------------------------------------------------------
// AVInputFormat / AVOutputFormat — stable prefixes
// ---------------------------------------------------------------------------

/// Read-only prefix of `AVInputFormat` (`name` is the first field in
/// libavformat 60, 61 and 62).
#[repr(C)]
pub struct AVInputFormat {
    pub name: *const c_char,
}

#[repr(C)]
pub struct AVOutputFormat {
    pub name: *const c_char,
    pub long_name: *const c_char,
    pub mime_type: *const c_char,
    pub extensions: *const c_char,
    pub audio_codec: c_int,
    pub video_codec: c_int,
    pub subtitle_codec: c_int,
    pub flags: c_int,
}

// ---------------------------------------------------------------------------
// AVPacket — layout-stable (verified 6.1 / 8.1)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct AVPacket {
    pub buf: *mut c_void, // AVBufferRef*, opaque
    pub pts: i64,
    pub dts: i64,
    pub data: *mut u8,
    pub size: c_int,
    pub stream_index: c_int,
    pub flags: c_int,
    pub side_data: *mut c_void,
    pub side_data_elems: c_int,
    pub duration: i64,
    pub pos: i64,
    pub opaque: *mut c_void,
    pub opaque_ref: *mut c_void,
    pub time_base: AVRational,
}

// Compile-time verification of every shadowed FFmpeg struct field offset and
// ABI constant against the actual system libav headers (generated by build.rs).
include!(concat!(env!("OUT_DIR"), "/ff_abi_check.rs"));

// ---------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------

/// `av_strerror`-based message, the Rust equivalent of `av_err2str`.
pub(crate) fn err_str(code: c_int) -> String {
    // SAFETY: `buf` is a local 64-byte buffer (AV_ERROR_MAX_STRING_SIZE) that
    // av_strerror fills and NUL-terminates or fails; no pointer escapes.
    let mut buf = [0u8; 64];
    let rc = unsafe { av_strerror(code, buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
    if rc != 0 {
        return format!("av error code {code}");
    }
    let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Map a negative libav return code to [`MediaError::Ffmpeg`] with the
/// decoded message and raw code.
pub(crate) fn ff_err(code: c_int) -> crate::MediaError {
    crate::MediaError::Ffmpeg(format!("{} ({code})", err_str(code)))
}

// ---------------------------------------------------------------------------
// Extern declarations
// ---------------------------------------------------------------------------

// Hardware-decode shim (src/hwdec.c, compiled by build.rs against the real
// FFmpeg headers: it touches struct fields this module does not mirror).
unsafe extern "C" {
    /// Attach a hardware device of type `type_name` to an unopened decoder.
    /// 0 on success, a negative AVERROR when unsupported or unavailable.
    pub fn blurcue_hwdec_attach(
        ctx: *mut AVCodecContext,
        codec: *const AVCodec,
        type_name: *const c_char,
    ) -> c_int;
    /// Download a GPU frame into system memory in place via `scratch`.
    /// 1 = downloaded, 0 = already in system memory, < 0 = AVERROR.
    pub fn blurcue_hwdec_download(frame: *mut AVFrame, scratch: *mut AVFrame) -> c_int;
}

unsafe extern "C" {
    // libavutil
    pub fn av_log_set_level(level: c_int);
    pub fn av_strerror(errnum: c_int, errbuf: *mut c_char, errbuf_size: usize) -> c_int;
    pub fn av_malloc(size: usize) -> *mut c_void;
    pub fn av_frame_alloc() -> *mut AVFrame;
    pub fn av_frame_free(frame: *mut *mut AVFrame);
    pub fn av_frame_unref(frame: *mut AVFrame);
    pub fn av_frame_get_buffer(frame: *mut AVFrame, align: c_int) -> c_int;
    pub fn av_frame_make_writable(frame: *mut AVFrame) -> c_int;
    pub fn av_display_rotation_get(matrix: *const c_int) -> c_double;
    pub fn av_channel_layout_default(ch_layout: *mut AVChannelLayout, nb_channels: c_int);
    pub fn av_rescale_q(a: i64, bq: AVRational, cq: AVRational) -> i64;

    // libavcodec
    pub fn avcodec_find_decoder(id: c_int) -> *const AVCodec;
    pub fn avcodec_find_encoder(id: c_int) -> *const AVCodec;
    pub fn avcodec_find_decoder_by_name(name: *const c_char) -> *const AVCodec;
    pub fn avcodec_find_encoder_by_name(name: *const c_char) -> *const AVCodec;
    pub fn avcodec_alloc_context3(codec: *const AVCodec) -> *mut AVCodecContext;
    pub fn avcodec_free_context(avctx: *mut *mut AVCodecContext);
    pub fn avcodec_open2(
        avctx: *mut AVCodecContext,
        codec: *const AVCodec,
        options: *mut *mut AVDictionary,
    ) -> c_int;
    pub fn avcodec_flush_buffers(avctx: *mut AVCodecContext);
    pub fn avcodec_send_packet(avctx: *mut AVCodecContext, avpkt: *const AVPacket) -> c_int;
    pub fn avcodec_receive_frame(avctx: *mut AVCodecContext, frame: *mut AVFrame) -> c_int;
    pub fn avcodec_send_frame(avctx: *mut AVCodecContext, frame: *const AVFrame) -> c_int;
    pub fn avcodec_receive_packet(avctx: *mut AVCodecContext, avpkt: *mut AVPacket) -> c_int;
    pub fn avcodec_parameters_to_context(
        avctx: *mut AVCodecContext,
        par: *const AVCodecParameters,
    ) -> c_int;
    pub fn avcodec_parameters_from_context(
        par: *mut AVCodecParameters,
        avctx: *const AVCodecContext,
    ) -> c_int;
    pub fn avcodec_get_name(id: c_int) -> *const c_char;
    pub fn av_dict_set(
        dict: *mut *mut AVDictionary,
        key: *const c_char,
        value: *const c_char,
        flags: c_int,
    ) -> c_int;
    pub fn av_dict_free(dict: *mut *mut AVDictionary);
    pub fn av_packet_alloc() -> *mut AVPacket;
    pub fn av_packet_free(pkt: *mut *mut AVPacket);
    pub fn av_packet_unref(pkt: *mut AVPacket);
    pub fn av_new_packet(pkt: *mut AVPacket, size: c_int) -> c_int;
    pub fn av_packet_rescale_ts(pkt: *mut AVPacket, tb_src: AVRational, tb_dst: AVRational);

    // libavformat
    pub fn avformat_open_input(
        ps: *mut *mut AVFormatContext,
        url: *const c_char,
        fmt: *const AVInputFormat,
        options: *mut *mut AVDictionary,
    ) -> c_int;
    pub fn avformat_close_input(ps: *mut *mut AVFormatContext);
    pub fn avformat_find_stream_info(
        ic: *mut AVFormatContext,
        options: *mut *mut AVDictionary,
    ) -> c_int;
    pub fn av_find_best_stream(
        ic: *mut AVFormatContext,
        media_type: c_int,
        wanted: c_int,
        related: c_int,
        decoder_ret: *mut *const AVCodec,
        flags: c_int,
    ) -> c_int;
    pub fn av_read_frame(s: *mut AVFormatContext, pkt: *mut AVPacket) -> c_int;
    pub fn av_seek_frame(
        s: *mut AVFormatContext,
        stream_index: c_int,
        timestamp: i64,
        flags: c_int,
    ) -> c_int;
    pub fn av_guess_format(
        short_name: *const c_char,
        filename: *const c_char,
        mime_type: *const c_char,
    ) -> *const AVOutputFormat;
    pub fn avformat_alloc_output_context2(
        ctx: *mut *mut AVFormatContext,
        oformat: *const AVOutputFormat,
        format_name: *const c_char,
        filename: *const c_char,
    ) -> c_int;
    pub fn avformat_new_stream(s: *mut AVFormatContext, c: *const AVCodec) -> *mut AVStream;
    pub fn avformat_write_header(s: *mut AVFormatContext, options: *mut *mut AVDictionary)
    -> c_int;
    pub fn av_interleaved_write_frame(s: *mut AVFormatContext, pkt: *mut AVPacket) -> c_int;
    pub fn av_write_trailer(s: *mut AVFormatContext) -> c_int;
    pub fn avformat_free_context(s: *mut AVFormatContext);
    pub fn avio_open(s: *mut *mut AVIOContext, url: *const c_char, flags: c_int) -> c_int;
    pub fn avio_closep(s: *mut *mut AVIOContext) -> c_int;
    pub fn av_packet_side_data_get(
        sd: *const AVPacketSideData,
        nb_sd: c_int,
        type_: c_int,
    ) -> *const AVPacketSideData;

    // libavformat < 61 only: FFmpeg 7.1 deprecated stream side data in favor
    // of `AVCodecParameters.coded_side_data`, and FFmpeg 8 removed the
    // accessor. The symbol is referenced only on legacy targets, hence the
    // cfg gate (an unconditionally declared extern would fail to link on
    // FFmpeg >= 8).
    #[cfg(not(ff_avformat_ge_61))]
    pub fn av_stream_get_side_data(
        stream: *const AVStream,
        type_: c_int,
        size: *mut usize,
    ) -> *mut u8;

    // libswscale
    pub fn sws_getContext(
        src_w: c_int,
        src_h: c_int,
        src_format: c_int,
        dst_w: c_int,
        dst_h: c_int,
        dst_format: c_int,
        flags: c_int,
        src_filter: *mut c_void,
        dst_filter: *mut c_void,
        param: *const c_double,
    ) -> *mut SwsContext;
    pub fn sws_scale(
        context: *mut SwsContext,
        src_slice: *const *const u8,
        src_stride: *const c_int,
        src_slice_y: c_int,
        src_slice_h: c_int,
        dst: *const *mut u8,
        dst_stride: *const c_int,
    ) -> c_int;
    pub fn sws_freeContext(context: *mut SwsContext);
    pub fn sws_getCoefficients(colorspace: c_int) -> *const c_int;
    pub fn sws_setColorspaceDetails(
        context: *mut SwsContext,
        inv_table: *const c_int,
        src_range: c_int,
        table: *const c_int,
        dst_range: c_int,
        brightness: c_int,
        contrast: c_int,
        saturation: c_int,
    ) -> c_int;

    // libavutil (pixel format lookup by name)
    pub fn av_get_pix_fmt(name: *const c_char) -> c_int;
}

/// Configure a swscale context's YUV matrix and ranges. `yuv_space` is an
/// `AVColorSpace` value; RGB sides are always full range.
///
/// # Safety
/// `ctx` must be a live context from `sws_getContext`.
pub unsafe fn sws_set_colorspace(
    ctx: *mut SwsContext,
    yuv_space: c_int,
    src_full_range: bool,
    dst_full_range: bool,
) {
    // SAFETY: sws_getCoefficients returns a pointer into a static table.
    unsafe {
        let coeffs = sws_getCoefficients(yuv_space);
        sws_setColorspaceDetails(
            ctx,
            coeffs,
            src_full_range as c_int,
            coeffs,
            dst_full_range as c_int,
            0,
            1 << 16,
            1 << 16,
        );
    }
}

// ---------------------------------------------------------------------------
// Small safe wrappers
// ---------------------------------------------------------------------------

/// Read a NUL-terminated C string into `String` (lossy).
///
/// # Safety
/// `ptr` must be a valid NUL-terminated C string borrowed for the duration of
/// the call, or null (returns `None`).
pub(crate) unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller guarantees a valid NUL-terminated string; the bytes are
    // copied into a Rust allocation before use.
    let bytes = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_bytes().to_vec();
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// Silence libav logging below error level to keep test/engine output clean.
pub(crate) fn quiet_libav_logs() {
    // SAFETY: plain global setter, safe to call from any thread before or
    // after contexts exist.
    unsafe { av_log_set_level(AV_LOG_ERROR) };
}
