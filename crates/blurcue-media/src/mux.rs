//! Output muxer: temp-file staging, video encoding, audio stream copy,
//! trailer + validation + atomic publish.
//!
//! The writer owns the output `AVFormatContext` and the video encoder. All
//! output is staged in a sibling temporary file `path.tmp-<pid>`; nothing
//! touches `path` until encoder flush, trailer, close and validation all
//! succeeded, and the publish is a single rename. Dropping a writer that was
//! never finalized discards the staged file.

use std::os::raw::c_int;
use std::path::{Path, PathBuf};

use crate::decode::EncodedAudioPacket;
use crate::encode::{AudioCopyPlan, AudioMuxPlan, EncodedVideoPacket, VideoEncoder};
use crate::ffi::{self, AVRational};
use crate::pixels::FramePixels;
use crate::probe;
use crate::{EncoderConfig, MediaError, MediaResult};
use blurcue_domain::{DisplayTransform, Rational};

/// Summary of a finished, validated output file.
#[derive(Clone, Debug)]
pub struct FinalizedOutput {
    pub path: PathBuf,
    pub video_frames_written: u64,
    pub audio_packets_written: u64,
    pub duration_seconds: f64,
}

/// Independent validation read of an output file (fresh open, packet count).
#[derive(Clone, Debug)]
pub struct OutputValidation {
    /// Video packets in the file (one per frame for frame-aligned muxes).
    pub frames: u64,
    pub audio_streams: usize,
    pub duration_seconds: f64,
    /// Display dimensions (display matrix applied when present).
    pub display_size: (u32, u32),
}

/// One audio output stream created from an [`AudioCopyPlan`].
struct AudioOutStream {
    /// Source stream index the plan matches (packets carry this index).
    source_stream_index: usize,
    /// Time base the caller's `pts_out` values are expressed in.
    plan_time_base: Rational,
    /// Effective output stream time base (captured after the header).
    out_time_base: Rational,
    /// Output stream index inside the muxer.
    out_stream_index: usize,
    packets_written: u64,
}

/// Output writer: encodes h264 video and copies planned audio streams into a
/// temporary container, then publishes atomically on `finalize`.
///
/// `!Sync` by construction (raw libav pointers): one instance is driven by
/// one thread at a time. `Send` is implemented explicitly — see the impl
/// below.
pub struct OutputWriter {
    fmt: *mut ffi::AVFormatContext,
    /// Scratch packet reused for every muxed packet.
    scratch: *mut ffi::AVPacket,
    video_stream_index: usize,
    video_encoder: VideoEncoder,
    /// Effective video stream time base (captured after the header).
    video_out_time_base: Rational,
    audio_streams: Vec<AudioOutStream>,
    path: PathBuf,
    temp_path: PathBuf,
    video_frames_written: u64,
    audio_packets_written: u64,
    avio_opened: bool,
    header_written: bool,
    finalized: bool,
}

// SAFETY: OutputWriter owns every libav object it points to exclusively
// (format context, scratch packet, encoder with its contexts). libav objects
// are not safe for concurrent use, hence !Sync; moving the sole owner (e.g.
// handing the writer to the render worker thread) is safe because nothing
// else can reference the internals.
unsafe impl Send for OutputWriter {}

impl OutputWriter {
    /// Create a temporary sibling file `path.tmp-<pid>` and prepare the
    /// muxer; nothing is written to `path` until [`OutputWriter::finalize`]
    /// succeeds.
    pub fn create(path: &Path, config: EncoderConfig) -> MediaResult<Self> {
        ffi::quiet_libav_logs();
        let path = path.to_path_buf();
        if path.as_os_str().is_empty() {
            return Err(MediaError::UnsupportedOutput("empty output path".into()));
        }
        let temp_path = path.with_file_name(format!(
            "{}.tmp-{}",
            path.file_name()
                .ok_or_else(|| MediaError::UnsupportedOutput(
                    "output path has no file name".into()
                ))?
                .to_string_lossy(),
            std::process::id()
        ));

        // Guess the muxer from the user-visible path's extension.
        let path_c = path_to_cstring(&path)?;
        // SAFETY: path_c is NUL-terminated and outlives the call; the
        // returned oformat is a libav-owned static singleton.
        let oformat = unsafe {
            ffi::av_guess_format(std::ptr::null(), path_c.as_ptr().cast(), std::ptr::null())
        };
        if oformat.is_null() {
            return Err(MediaError::UnsupportedOutput(format!(
                "cannot infer an output container for {}",
                path.display()
            )));
        }
        // SAFETY: read-only access to the libav-owned output format.
        let global_header = unsafe { (*oformat).flags & ffi::AVFMT_GLOBALHEADER } != 0;

        let temp_c = path_to_cstring(&temp_path)?;
        // SAFETY: oformat + filename are valid for the call; the allocated
        // context is owned by us and freed on every exit path.
        let mut fmt: *mut ffi::AVFormatContext = std::ptr::null_mut();
        let rc = unsafe {
            ffi::avformat_alloc_output_context2(
                &mut fmt,
                oformat,
                std::ptr::null(),
                temp_c.as_ptr().cast(),
            )
        };
        if rc != 0 || fmt.is_null() {
            return Err(MediaError::UnsupportedOutput(format!(
                "cannot allocate muxer for {} ({})",
                temp_path.display(),
                if rc != 0 {
                    ffi::err_str(rc)
                } else {
                    "no context".to_string()
                }
            )));
        }

        let setup = video_encoder_out(config, &path, temp_path.clone(), global_header)?;
        let writer = match Self::prepare_streams(fmt, temp_c, setup) {
            Ok(w) => w,
            Err(err) => {
                // SAFETY: we own fmt; full release on the error path.
                unsafe { ffi::avformat_free_context(fmt) };
                return Err(err);
            }
        };
        Ok(writer)
    }

    /// Shared setup: streams, avio, header, effective time bases.
    fn prepare_streams(
        fmt: *mut ffi::AVFormatContext,
        temp_c: Vec<u8>,
        mut setup: MuxSetup,
    ) -> MediaResult<Self> {
        // Video stream.
        // SAFETY: fmt is a valid, empty output context owned by us.
        let video_st = unsafe { ffi::avformat_new_stream(fmt, std::ptr::null()) };
        if video_st.is_null() {
            return Err(MediaError::Encode(
                "failed to create output video stream".into(),
            ));
        }
        // Take the encoder out of the holder now: its context is needed for
        // parameter setup and then moves into the writer.
        let encoder = setup.encoder.take();
        // SAFETY: fill the stream fields; codecpar is owned by the stream.
        unsafe {
            let st = &mut *video_st;
            st.time_base = AVRational::new(setup.config.time_base.num, setup.config.time_base.den);
            let rc = ffi::avcodec_parameters_from_context(st.codecpar, encoder.ctx());
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
        }

        // Audio copy streams.
        let mut audio_streams = Vec::new();
        for plan in setup.audio_plans {
            let st = unsafe { ffi::avformat_new_stream(fmt, std::ptr::null()) };
            if st.is_null() {
                return Err(MediaError::Encode(
                    "failed to create output audio stream".into(),
                ));
            }
            Self::configure_audio_stream(st, &plan)?;
            audio_streams.push(AudioOutStream {
                source_stream_index: plan.source_stream_index,
                plan_time_base: plan.time_base,
                out_time_base: plan.time_base,
                out_stream_index: unsafe { (*st).index.max(0) as usize },
                packets_written: 0,
            });
        }

        // Open the temp file for writing, then write the header.
        // SAFETY: fmt is ours; pb is an out-parameter owned by the context.
        unsafe {
            let rc = ffi::avio_open(&mut (*fmt).pb, temp_c.as_ptr().cast(), ffi::AVIO_FLAG_WRITE);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
        }
        let mut writer = Self {
            fmt,
            scratch: std::ptr::null_mut(),
            video_stream_index: unsafe { (*video_st).index.max(0) as usize },
            video_encoder: encoder,
            video_out_time_base: setup.config.time_base,
            audio_streams,
            path: setup.path.clone(),
            temp_path: setup.temp_path.clone(),
            video_frames_written: 0,
            audio_packets_written: 0,
            avio_opened: true,
            header_written: false,
            finalized: false,
        };

        // Enable +faststart for ISO BMFF / QuickTime containers so the moov
        // atom is relocated to the start of the file for instant web/mobile
        // playback and streaming.
        let wants_faststart = setup
            .path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "mp4" | "m4v" | "mov" | "3gp" | "3g2" | "mj2"
                )
            });
        // SAFETY: fmt + pb valid; opts is null or a valid AVDictionary freed
        // immediately after avformat_write_header.
        unsafe {
            let mut opts: *mut ffi::AVDictionary = std::ptr::null_mut();
            if wants_faststart {
                ffi::av_dict_set(&mut opts, c"movflags".as_ptr(), c"+faststart".as_ptr(), 0);
            }
            let rc = ffi::avformat_write_header(fmt, &mut opts);
            ffi::av_dict_free(&mut opts);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
        }
        writer.header_written = true;

        // The muxer may adjust stream time bases at header time; capture the
        // effective ones for all later timestamp rescaling.
        // SAFETY: read-only access to libav-maintained stream fields.
        unsafe {
            let ctx = &*fmt;
            let video_tb = (*(*ctx.streams.add(writer.video_stream_index))).time_base;
            if video_tb.num > 0 && video_tb.den > 0 {
                writer.video_out_time_base = Rational::new(video_tb.num, video_tb.den);
            }
            for audio in &mut writer.audio_streams {
                let tb = (*(*ctx.streams.add(audio.out_stream_index))).time_base;
                if tb.num > 0 && tb.den > 0 {
                    audio.out_time_base = Rational::new(tb.num, tb.den);
                }
            }
        }

        // SAFETY: scratch packet owned by us; freed in Drop.
        writer.scratch = unsafe { ffi::av_packet_alloc() };
        if writer.scratch.is_null() {
            return Err(MediaError::Encode("failed to allocate muxer packet".into()));
        }

        Ok(writer)
    }

    /// Configure one audio output stream from its copy plan.
    fn configure_audio_stream(st: *mut ffi::AVStream, plan: &AudioCopyPlan) -> MediaResult<()> {
        // Resolve the codec id from the short name (probes report decoder
        // names such as `aac`, `mp3`, `opus`, `pcm_s16le`).
        let codec_name = format!("{}\0", plan.codec);
        // SAFETY: codec_name is NUL-terminated for the call; the returned
        // codec is a libav-owned singleton (or null).
        let codec_id = unsafe {
            let decoder = ffi::avcodec_find_decoder_by_name(codec_name.as_ptr().cast());
            let encoder = ffi::avcodec_find_encoder_by_name(codec_name.as_ptr().cast());
            let codec = if !decoder.is_null() { decoder } else { encoder };
            if codec.is_null() {
                return Err(MediaError::UnsupportedOutput(format!(
                    "unknown audio codec '{}' for stream copy",
                    plan.codec
                )));
            }
            (*codec).id
        };

        // SAFETY: fill stream + codecpar fields; the stream and its codecpar
        // are owned by the output context. The extradata buffer is allocated
        // with av_malloc so libav's avcodec_parameters_free can release it.
        unsafe {
            let s = &mut *st;
            s.time_base = AVRational::new(plan.time_base.num, plan.time_base.den);
            let par = &mut *s.codecpar;
            par.codec_type = ffi::AVMEDIA_TYPE_AUDIO;
            par.codec_id = codec_id;
            par.sample_rate = plan.sample_rate as c_int;
            let mut layout = ffi::AVChannelLayout {
                order: 0,
                nb_channels: 0,
                _rest: [0u8; 16],
            };
            ffi::av_channel_layout_default(&mut layout, plan.channels as c_int);
            par.ch_layout = layout;
            if !plan.extradata.is_empty() {
                let size = plan.extradata.len();
                let buf = ffi::av_malloc(size + 16); // padding like av_packet
                if buf.is_null() {
                    return Err(MediaError::Encode(
                        "failed to allocate audio extradata".into(),
                    ));
                }
                std::ptr::copy_nonoverlapping(plan.extradata.as_ptr(), buf.cast(), size);
                par.extradata = buf.cast();
                par.extradata_size = size as c_int;
            }
        }
        Ok(())
    }

    /// Encode and mux one video frame. `pts` is expressed in the configured
    /// encoder time base.
    pub fn write_video(&mut self, frame: &FramePixels, pts: i64) -> MediaResult<()> {
        if !self.header_written {
            return Err(MediaError::Encode("output header not written yet".into()));
        }
        let packets = self.video_encoder.encode(frame, pts)?;
        self.write_video_packets(packets)
    }

    /// Copy one encoded audio packet. `pts_out` is expressed in the plan's
    /// time base (see [`AudioCopyPlan`]); timestamps are rescaled to the
    /// effective output stream time base.
    pub fn write_audio_packet(
        &mut self,
        pkt: &EncodedAudioPacket,
        pts_out: i64,
    ) -> MediaResult<()> {
        if !self.header_written {
            return Err(MediaError::Encode("output header not written yet".into()));
        }
        let plan_idx = self
            .audio_streams
            .iter()
            .position(|a| a.source_stream_index == pkt.stream_index)
            .ok_or_else(|| {
                MediaError::Encode(format!(
                    "audio packet for stream {} has no matching output stream",
                    pkt.stream_index
                ))
            })?;
        // Copy the payload into a fresh libav packet.
        // SAFETY: scratch packet is owned by us and unref'd after writing;
        // av_new_packet allocates the payload buffer.
        unsafe {
            let scratch = &mut *self.scratch;
            ffi::av_packet_unref(self.scratch);
            let rc = ffi::av_new_packet(self.scratch, pkt.data.len() as c_int);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
            if !pkt.data.is_empty() {
                std::ptr::copy_nonoverlapping(pkt.data.as_ptr(), scratch.data, pkt.data.len());
            }
            scratch.stream_index = self.audio_streams[plan_idx].out_stream_index as c_int;
            scratch.pts = pts_out;
            // Audio copy streams carry dts == pts (all audio frames are
            // sync samples in the supported profiles).
            scratch.dts = pts_out;
            scratch.duration = pkt.duration_pts;
            scratch.flags = if pkt.keyframe {
                ffi::AV_PKT_FLAG_KEY
            } else {
                0
            };
            let plan = &self.audio_streams[plan_idx];
            ffi::av_packet_rescale_ts(
                self.scratch,
                AVRational::new(plan.plan_time_base.num, plan.plan_time_base.den),
                AVRational::new(plan.out_time_base.num, plan.out_time_base.den),
            );
            let rc = ffi::av_interleaved_write_frame(self.fmt, self.scratch);
            ffi::av_packet_unref(self.scratch);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
            self.audio_streams[plan_idx].packets_written += 1;
            self.audio_packets_written += 1;
        }
        Ok(())
    }

    /// Flush the encoder, write the trailer, close the temp file, validate
    /// it by reopening it, then publish it with an atomic rename to `path`.
    pub fn finalize(mut self) -> MediaResult<FinalizedOutput> {
        // Drain the encoder.
        let tail = self.video_encoder.flush()?;
        self.write_video_packets(tail)?;

        if !self.header_written {
            return Err(MediaError::Encode("output header not written yet".into()));
        }
        // SAFETY: fmt is valid with an open pb; trailer finalizes all tracks.
        unsafe {
            let rc = ffi::av_write_trailer(self.fmt);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
            if self.avio_opened {
                let rc = ffi::avio_closep(&mut (*self.fmt).pb);
                self.avio_opened = false;
                if rc < 0 {
                    return Err(ffi::ff_err(rc));
                }
            }
        }

        // Validate the staged file independently before publishing.
        let validation = validate_output(&self.temp_path)?;
        if validation.frames != self.video_frames_written {
            return Err(MediaError::Encode(format!(
                "staged output has {} video packets but {} frames were submitted",
                validation.frames, self.video_frames_written
            )));
        }

        // Publish: rename temp -> path (same directory, same filesystem).
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::rename(&self.temp_path, &self.path)?;

        let out = FinalizedOutput {
            path: self.path.clone(),
            video_frames_written: self.video_frames_written,
            audio_packets_written: self.audio_packets_written,
            duration_seconds: validation.duration_seconds,
        };
        // Prevent Drop from touching the (already closed and renamed) state.
        self.finalized = true;
        self.fmt = std::ptr::null_mut();
        if !self.scratch.is_null() {
            // SAFETY: scratch packet allocated in prepare_streams.
            unsafe { ffi::av_packet_free(&mut self.scratch) };
        }
        Ok(out)
    }

    /// Mux encoder output packets (with B-frame rescaling to the effective
    /// stream time base).
    fn write_video_packets(&mut self, packets: Vec<EncodedVideoPacket>) -> MediaResult<()> {
        for p in packets {
            // SAFETY: scratch packet owned by us; payload allocated by
            // av_new_packet and released by av_packet_unref after writing.
            unsafe {
                let scratch = &mut *self.scratch;
                ffi::av_packet_unref(self.scratch);
                let rc = ffi::av_new_packet(self.scratch, p.data.len() as c_int);
                if rc < 0 {
                    return Err(ffi::ff_err(rc));
                }
                if !p.data.is_empty() {
                    std::ptr::copy_nonoverlapping(p.data.as_ptr(), scratch.data, p.data.len());
                }
                scratch.stream_index = self.video_stream_index as c_int;
                scratch.pts = p.pts;
                scratch.dts = p.dts;
                scratch.duration = p.duration;
                scratch.flags = if p.keyframe { ffi::AV_PKT_FLAG_KEY } else { 0 };
                ffi::av_packet_rescale_ts(
                    self.scratch,
                    AVRational::new(
                        self.video_encoder.time_base().num,
                        self.video_encoder.time_base().den,
                    ),
                    AVRational::new(self.video_out_time_base.num, self.video_out_time_base.den),
                );
                let rc = ffi::av_interleaved_write_frame(self.fmt, self.scratch);
                ffi::av_packet_unref(self.scratch);
                if rc < 0 {
                    return Err(ffi::ff_err(rc));
                }
            }
            self.video_frames_written += 1;
        }
        Ok(())
    }
}

/// Internal setup bundle passed from `create` to `prepare_streams` so the
/// encoder can be moved into the writer exactly once.
struct MuxSetup {
    config: EncoderConfig,
    encoder: VideoEncoderHolder,
    audio_plans: Vec<AudioCopyPlan>,
    path: PathBuf,
    temp_path: PathBuf,
}

/// The encoder must be created before the output format flags are known, but
/// moved into the writer only once streams are prepared.
struct VideoEncoderHolder(Option<VideoEncoder>);

impl VideoEncoderHolder {
    fn take(&mut self) -> VideoEncoder {
        self.0
            .take()
            .expect("encoder holder must be filled by MuxSetup::new")
    }
}

/// Create the encoder now (flags known) and bundle everything for stream
/// preparation.
fn video_encoder_out(
    config: EncoderConfig,
    path: &Path,
    temp_path: PathBuf,
    global_header: bool,
) -> MediaResult<MuxSetup> {
    let audio_plans = match &config.audio {
        AudioMuxPlan::None => Vec::new(),
        AudioMuxPlan::Copy(plans) => plans.clone(),
    };
    let encoder = VideoEncoder::new(&config, global_header)?;
    Ok(MuxSetup {
        config,
        encoder: VideoEncoderHolder(Some(encoder)),
        audio_plans,
        path: path.to_path_buf(),
        temp_path,
    })
}

impl Drop for OutputWriter {
    fn drop(&mut self) {
        if self.finalized {
            return;
        }
        // Discard the staged temp file; never publish on drop.
        // SAFETY: fmt/pb/scratch are owned by us; free in dependency order.
        unsafe {
            if !self.fmt.is_null() {
                if self.avio_opened {
                    ffi::avio_closep(&mut (*self.fmt).pb);
                    self.avio_opened = false;
                }
                ffi::avformat_free_context(self.fmt);
                self.fmt = std::ptr::null_mut();
            }
            if !self.scratch.is_null() {
                ffi::av_packet_free(&mut self.scratch);
                self.scratch = std::ptr::null_mut();
            }
        }
        if self.temp_path.exists() {
            let _ = std::fs::remove_file(&self.temp_path);
        }
    }
}

/// Convert a path to a NUL-terminated byte buffer for libav string params.
fn path_to_cstring(path: &Path) -> MediaResult<Vec<u8>> {
    let s = path
        .as_os_str()
        .to_str()
        .ok_or_else(|| MediaError::Open(format!("non-UTF-8 path: {}", path.display())))?;
    if s.bytes().any(|b| b == 0) {
        return Err(MediaError::Open(format!(
            "path contains NUL byte: {}",
            path.display()
        )));
    }
    let mut out = Vec::with_capacity(s.len() + 1);
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    Ok(out)
}

/// Validate an output file by reopening it with a fresh demuxer: counts
/// video packets, audio streams, duration and display size.
pub fn validate_output(path: &Path) -> MediaResult<OutputValidation> {
    let path_c = path_to_cstring(path)?;
    let mut ctx: *mut ffi::AVFormatContext = std::ptr::null_mut();
    // SAFETY: path_c is NUL-terminated; ctx is an out-parameter we close on
    // every exit path.
    let rc = unsafe {
        ffi::avformat_open_input(
            &mut ctx,
            path_c.as_ptr().cast(),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    if rc != 0 || ctx.is_null() {
        return Err(MediaError::Open(format!(
            "validation failed for {}: {}",
            path.display(),
            ffi::err_str(rc)
        )));
    }

    let result = (|| {
        // SAFETY: ctx is valid and owned by this closure's caller.
        let fmt = unsafe { &*ctx };
        let nb = fmt.nb_streams as usize;
        let mut video_index: Option<usize> = None;
        let mut audio_streams = 0usize;
        for i in 0..nb {
            // SAFETY: stream pointers owned by the context, read-only.
            let st = unsafe { &*(*fmt.streams.add(i)) };
            let par = unsafe { &*st.codecpar };
            match par.codec_type {
                t if t == ffi::AVMEDIA_TYPE_VIDEO => {
                    if video_index.is_none()
                        && st.disposition & ffi::AV_DISPOSITION_ATTACHED_PIC == 0
                    {
                        video_index = Some(i);
                    }
                }
                t if t == ffi::AVMEDIA_TYPE_AUDIO => audio_streams += 1,
                _ => {}
            }
        }
        let video_index = video_index.ok_or_else(|| {
            MediaError::Open(format!("{}: no video stream in output", path.display()))
        })?;

        // Count video packets with a plain packet read (no decode).
        let mut scratch = unsafe { ffi::av_packet_alloc() };
        if scratch.is_null() {
            return Err(MediaError::Open("validation: packet alloc failed".into()));
        }
        let mut frames = 0u64;
        loop {
            // SAFETY: ctx + scratch owned by us; av_read_frame fills scratch,
            // which we unref each iteration.
            let rc = unsafe { ffi::av_read_frame(ctx, scratch) };
            if rc == ffi::AVERROR_EOF {
                break;
            }
            if rc < 0 {
                unsafe { ffi::av_packet_free(&mut scratch) };
                return Err(ffi::ff_err(rc));
            }
            // SAFETY: scratch valid after a successful read.
            let pkt = unsafe { &*scratch };
            let is_video = pkt.stream_index == video_index as c_int;
            unsafe { ffi::av_packet_unref(scratch) };
            if is_video {
                frames += 1;
            }
        }
        unsafe { ffi::av_packet_free(&mut scratch) };

        // Container duration, falling back to the video stream duration
        // (some headers do not expose a format duration until a full
        // find_stream_info pass).
        let mut duration_seconds = if fmt.duration != ffi::AV_NOPTS_VALUE && fmt.duration >= 0 {
            fmt.duration as f64 / ffi::AV_TIME_BASE as f64
        } else {
            0.0
        };
        if duration_seconds <= 0.0 {
            // SAFETY: stream owned by the context, read-only.
            let st = unsafe { &*(*fmt.streams.add(video_index)) };
            if st.duration != ffi::AV_NOPTS_VALUE && st.duration >= 0 && st.time_base.den > 0 {
                duration_seconds =
                    st.duration as f64 * st.time_base.num as f64 / st.time_base.den as f64;
            }
        }

        // SAFETY: stream + codecpar owned by the context, read-only.
        let (st_codecpar, par) = unsafe {
            let st = &*(*fmt.streams.add(video_index));
            (st.codecpar, &*st.codecpar)
        };
        let video_st = unsafe { *fmt.streams.add(video_index) };
        let orientation = probe::stream_orientation(video_st, st_codecpar);
        let transform = DisplayTransform::new(
            orientation,
            par.width.max(0) as u32,
            par.height.max(0) as u32,
        );
        let display_size = transform.display_size();

        Ok(OutputValidation {
            frames,
            audio_streams,
            duration_seconds,
            display_size,
        })
    })();

    // SAFETY: we own ctx; full release regardless of the closure result.
    unsafe { ffi::avformat_close_input(&mut ctx) };
    result
}
