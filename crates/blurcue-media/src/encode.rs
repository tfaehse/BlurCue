//! Video encoder (libx264 via libavcodec) and encoder configuration.
//!
//! The muxer ([`crate::mux`]) owns the encoder; this module holds the
//! configuration types and the thin encoder wrapper. PTS handed to the
//! encoder is expressed in `EncoderConfig::time_base`; the muxer rescales
//! packets to the effective output stream time base after the header is
//! written.

use std::os::raw::c_int;

use crate::ffi;
use crate::pixels::FramePixels;
use crate::{MediaError, MediaResult};
use blurcue_domain::Rational;

/// Encoder and mux plan for one output file.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    pub width: u32,
    pub height: u32,
    /// Encoder time base; output PTS passed to
    /// [`crate::OutputWriter::write_video`] are expressed in this time base.
    pub time_base: Rational,
    /// Optional nominal frame rate (fps) used only to scale hardware-encoder
    /// target bitrate so 60/120 fps clips are not bitrate-starved. Never used
    /// for timestamps.
    pub nominal_fps: Option<f32>,
    pub crf: u32,
    pub preset: String,
    pub audio: AudioMuxPlan,
    /// Colour of the RGB frames handed to the writer; selects the RGB->YUV
    /// matrix and is tagged on the output stream (limited range).
    pub color: crate::color::OutputColor,
}

/// Which audio streams the output carries.
#[derive(Clone, Debug)]
pub enum AudioMuxPlan {
    /// Video-only output.
    None,
    /// Bit-exact copy of the listed source audio streams.
    Copy(Vec<AudioCopyPlan>),
}

/// One audio stream to copy from the source into the output.
///
/// `pts_out` values handed to [`crate::OutputWriter::write_audio_packet`] are
/// expressed in `time_base` (the time base assigned to the created output
/// stream; the muxer may adjust it at header time, in which case the writer
/// rescales internally).
#[derive(Clone, Debug)]
pub struct AudioCopyPlan {
    /// Stream index in the *source* file; audio packets carry this index.
    pub source_stream_index: usize,
    /// Codec short name, e.g. `aac` (from the probe).
    pub codec: String,
    pub time_base: Rational,
    /// Source stream start PTS; callers use it to compute output PTS (the
    /// writer itself never shifts timestamps).
    pub start_pts: i64,
    /// Codec initialization data (e.g. AAC AudioSpecificConfig); required to
    /// mux a valid stream without access to the source container.
    pub extradata: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u32,
}

/// One encoded video packet handed from the encoder to the muxer.
pub(crate) struct EncodedVideoPacket {
    pub pts: i64,
    pub dts: i64,
    pub duration: i64,
    pub keyframe: bool,
    pub data: Vec<u8>,
}

/// libx264 encoder wrapper: RGB24 input frames, YUV420P bitstream out.
pub(crate) struct VideoEncoder {
    ctx: *mut ffi::AVCodecContext,
    frame: *mut ffi::AVFrame,
    /// Scratch packet for receiving encoded packets.
    packet: *mut ffi::AVPacket,
    sws: *mut ffi::SwsContext,
    width: u32,
    height: u32,
    time_base: Rational,
    /// Observed inter-frame PTS step in encoder time-base units (real stream
    /// timing, never a nominal fps). Stamped onto outgoing packets: without
    /// a packet duration the MP4 track ends one frame short and players
    /// drop the final frame at playback.
    last_pts: Option<i64>,
    frame_step: Option<i64>,
}

// SAFETY: the encoder owns its AVCodecContext, AVFrame, AVPacket and
// SwsContext exclusively; libav contexts are driven from the owning thread,
// and moving the owner (inside the OutputWriter) to another thread is safe
// because nothing else can reference the internals.
unsafe impl Send for VideoEncoder {}

/// Allocate, configure, and open one H.264 `AVCodecContext`.
fn open_h264_context(
    codec: *const ffi::AVCodec,
    config: &EncoderConfig,
    global_header: bool,
    is_hw: bool,
) -> MediaResult<*mut ffi::AVCodecContext> {
    // SAFETY: allocation succeeds or returns null; freed on error paths below.
    let mut ctx = unsafe { ffi::avcodec_alloc_context3(codec) };
    if ctx.is_null() {
        return Err(MediaError::Encode("failed to allocate encoder".into()));
    }
    // SAFETY: ctx fields are written before avcodec_open2; every value is valid.
    unsafe {
        let c = &mut *ctx;
        c.codec_type = ffi::AVMEDIA_TYPE_VIDEO;
        c.codec_id = ffi::AV_CODEC_ID_H264;
        c.width = config.width as c_int;
        c.height = config.height as c_int;
        c.pix_fmt = ffi::AV_PIX_FMT_YUV420P;
        c.time_base = ffi::AVRational::new(config.time_base.num, config.time_base.den);
        // Target bitrate for bitrate-driven encoders (VideoToolbox, NVENC,
        // QSV, VAAPI, libopenh264). At CRF 20 on 1080p30 (~2.07M px), ~8 Mbps
        // gives crisp visual quality; scale with pixel area, 2^((20 - crf)/6),
        // and effective frame rate relative to 30 fps so 60/120 fps clips are
        // not starved.
        let pixels = (config.width as f64) * (config.height as f64);
        let crf_factor = 2.0_f64.powf((20.0 - (config.crf.min(51) as f64)) / 6.0);
        let fps_factor = config
            .nominal_fps
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|f| (f as f64 / 30.0).clamp(0.5, 4.0))
            .unwrap_or(1.0);
        let target_bps =
            (pixels * 4.0 * crf_factor * fps_factor).clamp(500_000.0, 120_000_000.0) as i64;
        c.bit_rate = target_bps;
        if global_header {
            c.flags |= ffi::AV_CODEC_FLAG_GLOBAL_HEADER;
        }
    }

    let mut opts: *mut ffi::AVDictionary = std::ptr::null_mut();
    // SAFETY: opts starts null; av_dict_set allocates; av_dict_free releases.
    unsafe {
        if is_hw {
            // Disable B-frame reordering on hardware encoders (VideoToolbox /
            // NVENC) so PTS == DTS and lookahead does not leak across edits.
            ffi::av_dict_set(
                &mut opts,
                c"allow_frame_reordering".as_ptr(),
                c"0".as_ptr(),
                0,
            );
            ffi::av_dict_set(&mut opts, c"bf".as_ptr(), c"0".as_ptr(), 0);
        } else {
            ffi::av_dict_set(&mut opts, c"threads".as_ptr(), c"auto".as_ptr(), 0);
            ffi::av_dict_set(&mut opts, c"slice_mode".as_ptr(), c"auto".as_ptr(), 0);
            ffi::av_dict_set(
                &mut opts,
                c"crf".as_ptr(),
                format!("{}\0", config.crf).as_ptr().cast(),
                0,
            );
            ffi::av_dict_set(
                &mut opts,
                c"preset".as_ptr(),
                format!("{}\0", config.preset).as_ptr().cast(),
                0,
            );
        }
        // Colour tags (AVCodecContext options; copied into the stream's
        // codec parameters by the muxer).
        for (key, value) in [
            (c"colorspace", config.color.space),
            (c"color_primaries", config.color.primaries),
            (c"color_trc", config.color.trc),
        ] {
            ffi::av_dict_set(
                &mut opts,
                key.as_ptr(),
                format!("{value}\0").as_ptr().cast(),
                0,
            );
        }
        ffi::av_dict_set(&mut opts, c"color_range".as_ptr(), c"tv".as_ptr(), 0);
        let rc = ffi::avcodec_open2(ctx, codec, &mut opts);
        ffi::av_dict_free(&mut opts);
        if rc < 0 {
            ffi::avcodec_free_context(&mut ctx);
            return Err(ffi::ff_err(rc));
        }
    }
    Ok(ctx)
}

impl VideoEncoder {
    /// Create and open the encoder. `global_header` must mirror
    /// `AVFMT_GLOBALHEADER` of the chosen output format so x264 puts the
    /// SPS/PPS into the codec parameters (required by mp4).
    pub(crate) fn new(config: &EncoderConfig, global_header: bool) -> MediaResult<Self> {
        if config.width == 0 || config.height == 0 {
            return Err(MediaError::UnsupportedOutput(format!(
                "invalid output dimensions {}x{}",
                config.width, config.height
            )));
        }
        // yuv420p requires even dimensions (chroma subsampling).
        if !config.width.is_multiple_of(2) || !config.height.is_multiple_of(2) {
            return Err(MediaError::UnsupportedOutput(format!(
                "output dimensions {}x{} are not supported by yuv420p (even values required)",
                config.width, config.height
            )));
        }
        if config.time_base.num <= 0 || config.time_base.den <= 0 {
            return Err(MediaError::UnsupportedOutput(format!(
                "invalid encoder time base {}/{}",
                config.time_base.num, config.time_base.den
            )));
        }

        // Prefer LGPL-compatible hardware H.264 encoders that accept YUV420P
        // frames directly (VideoToolbox on macOS, NVENC / QSV on Windows &
        // Linux), falling back automatically to the default H.264 encoder
        // (libopenh264 on LGPL builds) if unavailable or if open fails (e.g.
        // headless VM or GPU-less machine). Set `BLURCUE_SW_ENCODE=1` to force
        // software encoding.
        let force_sw = std::env::var("BLURCUE_SW_ENCODE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let hw_candidates: &[&std::ffi::CStr] = if force_sw {
            &[]
        } else if cfg!(target_os = "macos") {
            &[c"h264_videotoolbox"]
        } else if cfg!(target_os = "windows") {
            &[c"h264_nvenc", c"h264_amf", c"h264_qsv", c"h264_mf"]
        } else {
            &[c"h264_nvenc", c"h264_qsv", c"h264_vaapi"]
        };

        let mut ctx: *mut ffi::AVCodecContext = std::ptr::null_mut();
        for &hw_name in hw_candidates {
            // SAFETY: avcodec_find_encoder_by_name returns a libav-owned
            // singleton or null.
            let hw_codec = unsafe { ffi::avcodec_find_encoder_by_name(hw_name.as_ptr()) };
            if hw_codec.is_null() {
                continue;
            }
            match open_h264_context(hw_codec, config, global_header, true) {
                Ok(opened) => {
                    log::info!(
                        "using hardware H.264 encoder {:?}",
                        hw_name.to_string_lossy()
                    );
                    ctx = opened;
                    break;
                }
                Err(err) => {
                    log::debug!(
                        "hardware H.264 encoder {:?} unavailable ({err}); trying fallback",
                        hw_name.to_string_lossy()
                    );
                }
            }
        }

        if ctx.is_null() {
            // SAFETY: avcodec_find_encoder returns a libav-owned singleton or
            // null; on LGPL builds this selects libopenh264.
            let codec = unsafe { ffi::avcodec_find_encoder(ffi::AV_CODEC_ID_H264) };
            if codec.is_null() {
                return Err(MediaError::UnsupportedOutput(
                    "no h264 encoder available in the linked FFmpeg".into(),
                ));
            }
            ctx = open_h264_context(codec, config, global_header, false)?;
            log::info!("using software H.264 encoder (threads=auto)");
        }

        // SAFETY: allocation + buffer setup for the encoder input frame;
        // av_frame_get_buffer allocates the planes.
        let mut frame = unsafe {
            let mut f = ffi::av_frame_alloc();
            if f.is_null() {
                ffi::avcodec_free_context(&mut ctx);
                return Err(MediaError::Encode(
                    "failed to allocate encoder frame".into(),
                ));
            }
            let fr = &mut *f;
            fr.format = ffi::AV_PIX_FMT_YUV420P;
            fr.width = config.width as c_int;
            fr.height = config.height as c_int;
            let rc = ffi::av_frame_get_buffer(f, 0);
            if rc < 0 {
                ffi::av_frame_free(&mut f);
                ffi::avcodec_free_context(&mut ctx);
                return Err(ffi::ff_err(rc));
            }
            f
        };

        // SAFETY: scratch packet freed in Drop.
        let mut packet = unsafe { ffi::av_packet_alloc() };
        if packet.is_null() {
            // SAFETY: objects we own; full release on the error path.
            unsafe {
                ffi::av_frame_free(&mut frame);
                ffi::avcodec_free_context(&mut ctx);
            }
            return Err(MediaError::Encode("failed to allocate packet".into()));
        }

        // SAFETY: context created for the fixed input geometry; freed in Drop.
        let sws = unsafe {
            ffi::sws_getContext(
                config.width as c_int,
                config.height as c_int,
                ffi::AV_PIX_FMT_RGB24,
                config.width as c_int,
                config.height as c_int,
                ffi::AV_PIX_FMT_YUV420P,
                ffi::SWS_BICUBIC | ffi::SWS_ACCURATE_RND | ffi::SWS_FULL_CHR_H_INP,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
            )
        };
        if !sws.is_null() {
            // SAFETY: live context created above.
            unsafe { ffi::sws_set_colorspace(sws, config.color.space, true, false) };
        }
        if sws.is_null() {
            // SAFETY: objects we own; full release on the error path.
            unsafe {
                ffi::av_packet_free(&mut packet);
                ffi::av_frame_free(&mut frame);
                ffi::avcodec_free_context(&mut ctx);
            }
            return Err(MediaError::Encode(
                "failed to create RGB-to-YUV converter".into(),
            ));
        }

        Ok(Self {
            ctx,
            frame,
            packet,
            sws,
            width: config.width,
            height: config.height,
            time_base: config.time_base,
            last_pts: None,
            frame_step: None,
        })
    }

    pub(crate) fn time_base(&self) -> Rational {
        self.time_base
    }

    /// Context pointer for `avcodec_parameters_from_context` (crate-internal).
    pub(crate) fn ctx(&self) -> *mut ffi::AVCodecContext {
        self.ctx
    }

    /// Convert an RGB24 display frame to YUV420P and submit it with `pts`.
    /// Returns the packets libav made available after the submission.
    pub(crate) fn encode(
        &mut self,
        frame: &FramePixels,
        pts: i64,
    ) -> MediaResult<Vec<EncodedVideoPacket>> {
        if frame.width() != self.width || frame.height() != self.height {
            return Err(MediaError::Encode(format!(
                "frame {}x{} does not match encoder {}x{}",
                frame.width(),
                frame.height(),
                self.width,
                self.height
            )));
        }
        if frame.stride() != frame.width() * 3 {
            return Err(MediaError::Encode(format!(
                "frame stride {} is not packed RGB24 (expected {})",
                frame.stride(),
                frame.width() * 3
            )));
        }

        // Track the real inter-frame step from the submitted presentation
        // times (CFR: constant; VFR: the latest observed interval). The
        // encoder packet duration is stamped from it below.
        if let Some(last) = self.last_pts {
            let d = pts - last;
            if d > 0 {
                self.frame_step = Some(d);
            }
        }
        self.last_pts = Some(pts);

        // SAFETY: convert the packed RGB buffer into the frame planes. The
        // planes were allocated by av_frame_get_buffer; sws_scale writes
        // exactly height rows and does not retain pointers. The frame is made
        // writable first because libav may still hold references to the
        // previous plane buffers.
        unsafe {
            let rc = ffi::av_frame_make_writable(self.frame);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
            let fr = &mut *self.frame;
            let src_slice: [*const u8; 1] = [frame.as_slice().as_ptr()];
            let src_stride: [c_int; 1] = [frame.stride() as c_int];
            let dst_planes: [*mut u8; 4] =
                [fr.data[0], fr.data[1], fr.data[2], std::ptr::null_mut()];
            let dst_stride: [c_int; 4] = [fr.linesize[0], fr.linesize[1], fr.linesize[2], 0];
            let rc = ffi::sws_scale(
                self.sws,
                src_slice.as_ptr(),
                src_stride.as_ptr(),
                0,
                self.height as c_int,
                dst_planes.as_ptr().cast(),
                dst_stride.as_ptr(),
            );
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }

            fr.pts = pts;
        }
        // Submit the converted frame, then drain what the encoder offers.
        // SAFETY: valid frame + context owned by us; libav references the
        // frame only for the duration of the call.
        unsafe {
            let mut rc = ffi::avcodec_send_frame(self.ctx, self.frame);
            if rc == ffi::AVERROR_EAGAIN {
                // Only possible when the internal packet queue is full; drain
                // and retry once.
                let drained = self.receive_packets()?;
                let mut all = drained;
                rc = ffi::avcodec_send_frame(self.ctx, self.frame);
                if rc < 0 && rc != ffi::AVERROR_EOF {
                    return Err(ffi::ff_err(rc));
                }
                all.extend(self.receive_packets()?);
                return Ok(all);
            }
            if rc < 0 && rc != ffi::AVERROR_EOF {
                return Err(ffi::ff_err(rc));
            }
        }
        self.receive_packets()
    }

    /// Drain the encoder after the last frame (`send NULL` then receive all).
    pub(crate) fn flush(&mut self) -> MediaResult<Vec<EncodedVideoPacket>> {
        // SAFETY: null frame starts draining; repeated flushes return EOF.
        let rc = unsafe { ffi::avcodec_send_frame(self.ctx, std::ptr::null()) };
        if rc < 0 && rc != ffi::AVERROR_EOF {
            return Err(ffi::ff_err(rc));
        }
        self.receive_packets()
    }

    /// Collect all packets libav currently has available.
    fn receive_packets(&mut self) -> MediaResult<Vec<EncodedVideoPacket>> {
        let mut out = Vec::new();
        loop {
            // SAFETY: valid encoder context + scratch packet we own. Packet
            // data is copied out before av_packet_unref releases it.
            unsafe {
                let rc = ffi::avcodec_receive_packet(self.ctx, self.packet);
                if rc == ffi::AVERROR_EAGAIN || rc == ffi::AVERROR_EOF {
                    return Ok(out);
                }
                if rc < 0 {
                    return Err(ffi::ff_err(rc));
                }
                let pkt = &*self.packet;
                let data = if pkt.size > 0 && !pkt.data.is_null() {
                    std::slice::from_raw_parts(pkt.data, pkt.size as usize).to_vec()
                } else {
                    Vec::new()
                };
                let duration = if pkt.duration > 0 {
                    pkt.duration
                } else {
                    // Observed inter-frame interval in encoder time-base
                    // units; the muxer needs it to size the track (players
                    // otherwise drop the final frame beyond the track end).
                    self.frame_step.unwrap_or(0)
                };
                out.push(EncodedVideoPacket {
                    pts: pkt.pts,
                    dts: pkt.dts,
                    duration,
                    keyframe: pkt.flags & ffi::AV_PKT_FLAG_KEY != 0,
                    data,
                });
                ffi::av_packet_unref(self.packet);
            }
        }
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        // SAFETY: objects allocated in new(); freed exactly once.
        unsafe {
            if !self.sws.is_null() {
                ffi::sws_freeContext(self.sws);
            }
            if !self.frame.is_null() {
                ffi::av_frame_free(&mut self.frame);
            }
            if !self.packet.is_null() {
                ffi::av_packet_free(&mut self.packet);
            }
            if !self.ctx.is_null() {
                ffi::avcodec_free_context(&mut self.ctx);
            }
        }
    }
}
