//! Source reader: demuxer + video decoder + display-orientation pixel
//! conversion + presentation indexing and seeking.
//!
//! The reader drives one libav demuxer and one video decoder from a single
//! thread. `next_video` yields frames strictly in presentation order with
//! their real stream PTS; audio packets are demuxed alongside and buffered
//! until [`SourceReader::take_audio_packets`].
//!
//! Presentation indices are assigned by a decode cursor: frames decoded in
//! the known region are matched against the recorded [`PresentationIndex`]
//! (anchored at the cursor, so streams with duplicate timestamps stay
//! correct), frames beyond the decode frontier are appended. Seeks clamp to
//! the recorded frontier, which guarantees that no frame is ever skipped
//! silently and every returned index is exact.

use std::os::raw::c_int;
use std::path::Path;

use crate::demux::{DemuxedPacket, Demuxer};
use crate::ffi;
use crate::pixels::{FramePixels, rotate_rgb};
use crate::probe::{self, MediaProbe, VideoStreamInfo, to_rational};
use crate::seek::PresentationIndex;
use crate::{AudioCopyPlan, MediaError, MediaResult, SOURCE_ID};
use blurcue_domain::{DisplayTransform, FrameIndex, FrameKey, MediaTime, Rational};

/// One presented source video frame: real PTS, presentation index and
/// display-oriented RGB24 pixels.
#[derive(Clone, Debug)]
pub struct DecodedVideoFrame {
    /// Source frame key (`SourceId(1)`, presentation index).
    pub key: FrameKey,
    /// Presentation index counting from 0 at the first decoded frame.
    pub index: FrameIndex,
    /// Real stream PTS with the stream time base; never frame-number-derived.
    pub time: MediaTime,
    /// RGB24 pixels in display orientation; stride is `width * 3`.
    pub pixels: FramePixels,
}

/// One encoded audio packet demuxed from the source, untouched.
#[derive(Clone, Debug)]
pub struct EncodedAudioPacket {
    /// Source stream index this packet belongs to.
    pub stream_index: usize,
    /// Encoded (compressed) payload, copied out of libav.
    pub data: Vec<u8>,
    /// Real stream PTS (`AV_NOPTS_VALUE`-style `i64::MAX` when absent).
    pub pts: i64,
    /// Time base of the source stream the PTS is expressed in.
    pub time_base: Rational,
    /// Packet duration in time-base ticks (0 when the container omits it).
    pub duration_pts: i64,
    pub keyframe: bool,
}

/// Position of the decode cursor: which presentation index the next decoded
/// frame belongs to, and how far an active seek scan still has to go.
#[derive(Clone, Copy, Debug)]
enum DecodeCursor {
    /// Plain forward decode; the next decoded frame carries index `next`.
    Normal { next: u64 },
    /// Seek scan: assign indices starting at `next` (the seek anchor) and
    /// return the first frame that reaches `target`.
    Seeking { target: u64, next: u64 },
}

/// FFmpeg demuxer + decoder; owns everything raw.
///
/// `!Sync` by construction (raw libav pointers): one instance is driven by
/// one thread at a time. `Send` is implemented explicitly — see the impl
/// below for the ownership rationale.
pub struct SourceReader {
    demuxer: Demuxer,
    probe: MediaProbe,
    video: Option<VideoStreamInfo>,
    video_stream_index: usize,
    /// Video decoder context; null when the file has no video stream.
    decoder: *mut ffi::AVCodecContext,
    frame: *mut ffi::AVFrame,
    /// Transfer target for GPU-decoded frames; null when the decoder runs
    /// in software.
    hw_scratch: *mut ffi::AVFrame,
    /// Hardware device type decoding runs on (`None` = software).
    hw_device: Option<&'static str>,
    packet: *mut ffi::AVPacket,
    /// Cached RGB conversion context, keyed by (width, height, src format).
    sws: *mut ffi::SwsContext,
    sws_key: (c_int, c_int, c_int),
    /// HDR sources: tone mapper and the 16-bit intermediate buffer.
    tone_mapper: Option<crate::color::ToneMapper>,
    hdr_scratch: Vec<u16>,

    audio_packets: Vec<EncodedAudioPacket>,
    /// Presentation index of every frame decoded during this open.
    index: PresentationIndex,
    cursor: DecodeCursor,
    /// Video packet held because the decoder demanded a receive first.
    pending_packet: Option<DemuxedPacket>,
    pump: PumpState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PumpState {
    /// Feeding packets to the decoder.
    Reading,
    /// Decoder flushing after demux EOF; receiving remaining frames.
    Draining,
    /// Fully drained; `next_video` returns `None`.
    Done,
}

// SAFETY: SourceReader owns every libav object it points to exclusively
// (demuxer, decoder, frame, packet, scaler). libav objects are not safe for
// concurrent use, which is why the type is !Sync; moving the sole owner to a
// different thread is safe because nothing else can reference the internals
// and libav manages its own codec worker threads per context.
unsafe impl Send for SourceReader {}

impl SourceReader {
    /// Open `path`, probe it and start the video decoder at the first frame.
    /// The decode location follows [`HardwareDecode::from_env`] (automatic
    /// unless `BLURCUE_HW_DECODE` says otherwise).
    pub fn open(path: &Path) -> MediaResult<Self> {
        Self::open_with_hardware(path, HardwareDecode::from_env())
    }

    /// [`Self::open`] with an explicit hardware-decode policy. Hardware and
    /// software decode yield the same presentation indices, timestamps and
    /// (bit-exact codecs) pixels; hardware only changes where decoding runs.
    pub fn open_with_hardware(path: &Path, hardware: HardwareDecode) -> MediaResult<Self> {
        let demuxer = Demuxer::open(path)?;

        // SAFETY: demuxer owns a valid, info-resolved AVFormatContext that
        // outlives the probe construction below.
        let mut probe = unsafe { probe::probe_from_context(demuxer.ctx())? };
        let mut fingerprint = probe::fingerprint(path)?;
        fingerprint.duration_seconds = probe.duration_seconds;
        probe.fingerprint = fingerprint;

        let video = probe.video.clone();
        let video_stream_index = video.as_ref().map(|v| v.stream_index).ok_or_else(|| {
            MediaError::UnsupportedInput(format!("{}: no video stream", path.display()))
        })?;

        // Decode parameters come straight from the stream so the decoder
        // matches the container exactly.
        // SAFETY: stream pointers are owned by the context; codecpar lives as
        // long as the context.
        let codec_id = unsafe {
            let st = &**(*demuxer.ctx()).streams.add(video_stream_index);
            (*st.codecpar).codec_id
        };
        // SAFETY: avcodec_find_decoder returns a libav-owned singleton or
        // null; it is only read through avcodec_open2.
        let codec = unsafe { ffi::avcodec_find_decoder(codec_id) };
        if codec.is_null() {
            return Err(MediaError::UnsupportedInput(format!(
                "no decoder for codec id {codec_id}"
            )));
        }
        // SAFETY: allocation succeeds or returns null; freed in Drop and on
        // every error path below.
        let mut decoder = unsafe { ffi::avcodec_alloc_context3(std::ptr::null()) };
        if decoder.is_null() {
            return Err(MediaError::Open("failed to allocate decoder".into()));
        }
        // SAFETY: valid decoder + codecpar owned by the demuxer context.
        let rc = unsafe {
            let st = &**(*demuxer.ctx()).streams.add(video_stream_index);
            ffi::avcodec_parameters_to_context(decoder, st.codecpar)
        };
        if rc < 0 {
            // SAFETY: we own the freshly allocated decoder.
            unsafe { ffi::avcodec_free_context(&mut decoder) };
            return Err(ffi::ff_err(rc));
        }
        // SAFETY: decoder fields are written before avcodec_open2;
        // pkt_timebase exists in libavcodec >= 61 and lets the decoder map
        // dts-only packets onto the stream time base.
        unsafe {
            (*decoder).codec_type = ffi::AVMEDIA_TYPE_VIDEO;
            #[cfg(ff_avcodec_ge_61)]
            {
                (*decoder).pkt_timebase = demuxer.stream_time_base(video_stream_index);
            }
        }

        let use_hardware = match hardware {
            HardwareDecode::Never => false,
            HardwareDecode::Always => true,
            HardwareDecode::Auto => video
                .as_ref()
                .is_some_and(|v| hardware_pays_off(codec_id, v.coded_width, v.coded_height)),
        };
        let hw_device = if use_hardware {
            attach_hw_decoder(decoder, codec)
        } else {
            None
        };

        // Threading is configured through the generic option dictionary so no
        // layout-dependent field writes are needed.
        let mut opts: *mut ffi::AVDictionary = std::ptr::null_mut();
        // SAFETY: opts starts null (av_dict_set allocates) and is consumed by
        // avcodec_open2, which frees consumed entries; we free the remainder.
        unsafe {
            ffi::av_dict_set(&mut opts, c"threads".as_ptr(), c"auto".as_ptr(), 0);
            let rc = ffi::avcodec_open2(decoder, codec, &mut opts);
            ffi::av_dict_free(&mut opts);
            if rc < 0 {
                ffi::avcodec_free_context(&mut decoder);
                return Err(ffi::ff_err(rc));
            }
        }

        // SAFETY: allocations succeed or return null; freed in Drop and on
        // the error path below.
        let (mut frame, mut packet) = unsafe { (ffi::av_frame_alloc(), ffi::av_packet_alloc()) };
        if frame.is_null() || packet.is_null() {
            // SAFETY: objects we own; freeing partially initialized state.
            unsafe {
                if !frame.is_null() {
                    ffi::av_frame_free(&mut frame);
                }
                if !packet.is_null() {
                    ffi::av_packet_free(&mut packet);
                }
                ffi::avcodec_free_context(&mut decoder);
            }
            return Err(MediaError::Open(
                "failed to allocate decoder buffers".into(),
            ));
        }

        let hw_scratch = if hw_device.is_some() {
            // SAFETY: allocation succeeds or returns null; freed in Drop.
            let f = unsafe { ffi::av_frame_alloc() };
            assert!(!f.is_null(), "failed to allocate hardware transfer frame");
            f
        } else {
            std::ptr::null_mut()
        };

        let tone_mapper = video
            .as_ref()
            .and_then(|v| v.color.hdr())
            .map(crate::color::ToneMapper::new);
        Ok(Self {
            demuxer,
            probe,
            video,
            video_stream_index,
            decoder,
            frame,
            hw_scratch,
            hw_device,
            packet,
            sws: std::ptr::null_mut(),
            sws_key: (0, 0, 0),
            tone_mapper,
            hdr_scratch: Vec::new(),
            audio_packets: Vec::new(),
            index: PresentationIndex::new(),
            cursor: DecodeCursor::Normal { next: 0 },
            pending_packet: None,
            pump: PumpState::Reading,
        })
    }

    /// Hardware device type the video decodes on (`"videotoolbox"`,
    /// `"d3d11va"`, …), or `None` for software decode.
    pub fn hardware_decoder(&self) -> Option<&'static str> {
        self.hw_device
    }

    /// Probe information for this open, including the content fingerprint.
    pub fn probe(&self) -> &MediaProbe {
        &self.probe
    }

    /// The single coded-to-display mapping every consumer must use.
    pub fn display_transform(&self) -> DisplayTransform {
        match &self.video {
            Some(v) => DisplayTransform::new(v.orientation, v.coded_width, v.coded_height),
            None => DisplayTransform::new(blurcue_domain::Orientation::Deg0, 0, 0),
        }
    }

    /// Number of frames decoded so far during this open (returned frames plus
    /// frames consumed by seek scans).
    pub fn presentation_count(&self) -> u64 {
        self.index.len()
    }

    /// Timestamps of all decoded presentation frames, in order.
    pub fn presentation_index(&self) -> &PresentationIndex {
        &self.index
    }

    /// Next presented video frame in presentation order, or `None` at EOF.
    pub fn next_video(&mut self) -> MediaResult<Option<DecodedVideoFrame>> {
        loop {
            if !self.pump()? {
                if let DecodeCursor::Seeking { target, .. } = self.cursor {
                    self.cursor = DecodeCursor::Normal {
                        next: self.index.len(),
                    };
                    return Err(MediaError::Decode(format!(
                        "presentation index {target} beyond end of stream ({} frames decoded)",
                        self.index.len()
                    )));
                }
                return Ok(None);
            }

            let Some(video) = &self.video else {
                return Ok(None);
            };
            let (orientation, time_base) = (video.orientation, video.time_base);

            // SAFETY: pump() just filled self.frame via avcodec_receive_frame
            // (which unrefs previous contents), so the frame is valid until we
            // unref it below.
            let frame = unsafe { &*self.frame };
            let pts = if frame.pts != ffi::AV_NOPTS_VALUE {
                frame.pts
            } else if frame.pkt_dts != ffi::AV_NOPTS_VALUE {
                frame.pkt_dts
            } else {
                // SAFETY: release the frame back to the decoder pool.
                unsafe { ffi::av_frame_unref(self.frame) };
                return Err(MediaError::Decode(
                    "decoded video frame without any timestamp".into(),
                ));
            };

            // Determine the presentation index of this frame; `None` means
            // the frame is dropped by the index logic (pre-start or scan).
            let idx = match self.assign_frame_index(pts, time_base) {
                Ok(Some(idx)) => idx,
                Ok(None) => {
                    // SAFETY: release the frame back to the decoder pool.
                    unsafe { ffi::av_frame_unref(self.frame) };
                    continue;
                }
                Err(err) => {
                    // SAFETY: release the frame back to the decoder pool.
                    unsafe { ffi::av_frame_unref(self.frame) };
                    return Err(err);
                }
            };

            // A GPU-decoded frame comes to system memory only now, once it
            // is known to be returned (seek and index scans skip frames
            // without the transfer).
            if !self.hw_scratch.is_null() {
                // SAFETY: both frames are exclusively owned; the shim swaps
                // self.frame's contents for the downloaded system-memory copy.
                let rc = unsafe { ffi::blurcue_hwdec_download(self.frame, self.hw_scratch) };
                if rc < 0 {
                    // SAFETY: release the frame back to the decoder pool.
                    unsafe { ffi::av_frame_unref(self.frame) };
                    return Err(ffi::ff_err(rc));
                }
            }
            // SAFETY: self.frame holds a valid system-memory frame.
            let (src_w, src_h, src_fmt) = unsafe {
                let frame = &*self.frame;
                (frame.width, frame.height, frame.format)
            };

            // Convert to RGB24 (coded orientation), then rotate to display
            // orientation.
            let rgb = self.convert_to_rgb(src_w, src_h, src_fmt)?;
            // SAFETY: pixel data copied out of the frame; release it.
            unsafe { ffi::av_frame_unref(self.frame) };

            let w = src_w.max(0) as u32;
            let h = src_h.max(0) as u32;
            let (data, w, h, stride) = if orientation == blurcue_domain::Orientation::Deg0 {
                (rgb, w, h, w * 3)
            } else {
                rotate_rgb(&rgb, w, h, w * 3, orientation)
            };

            return Ok(Some(DecodedVideoFrame {
                key: FrameKey::new(SOURCE_ID, FrameIndex(idx as u32)),
                index: FrameIndex(idx as u32),
                time: MediaTime::new(pts, time_base),
                pixels: FramePixels::new(data, w, h, stride)?,
            }));
        }
    }

    /// Next presented frame's timestamp in presentation order, or `None` at
    /// EOF. The decode and index bookkeeping are IDENTICAL to
    /// [`Self::next_video`] — the only difference is that no pixel
    /// conversion, rotation or copy happens: the frame is decoded, its
    /// timestamp recorded, and the pixel data discarded. This is the
    /// presentation-indexer's path: it needs every frame's PTS but never the
    /// pixels, and skipping the conversion makes indexing several times
    /// faster on large (especially 10-bit HDR) sources.
    pub fn next_frame_time(&mut self) -> MediaResult<Option<MediaTime>> {
        loop {
            if !self.pump()? {
                if let DecodeCursor::Seeking { target, .. } = self.cursor {
                    self.cursor = DecodeCursor::Normal {
                        next: self.index.len(),
                    };
                    return Err(MediaError::Decode(format!(
                        "presentation index {target} beyond end of stream ({} frames decoded)",
                        self.index.len()
                    )));
                }
                return Ok(None);
            }

            let Some(video) = &self.video else {
                return Ok(None);
            };
            let time_base = video.time_base;

            // SAFETY: pump() just filled self.frame via avcodec_receive_frame
            // (which unrefs previous contents), so the frame is valid until we
            // unref it below.
            let frame = unsafe { &*self.frame };
            let pts = if frame.pts != ffi::AV_NOPTS_VALUE {
                frame.pts
            } else if frame.pkt_dts != ffi::AV_NOPTS_VALUE {
                frame.pkt_dts
            } else {
                // SAFETY: release the frame back to the decoder pool.
                unsafe { ffi::av_frame_unref(self.frame) };
                return Err(MediaError::Decode(
                    "decoded video frame without any timestamp".into(),
                ));
            };

            let idx = match self.assign_frame_index(pts, time_base) {
                Ok(Some(idx)) => idx,
                Ok(None) => {
                    // SAFETY: release the frame back to the decoder pool.
                    unsafe { ffi::av_frame_unref(self.frame) };
                    continue;
                }
                Err(err) => {
                    // SAFETY: release the frame back to the decoder pool.
                    unsafe { ffi::av_frame_unref(self.frame) };
                    return Err(err);
                }
            };
            let _ = idx;

            // SAFETY: frame contents are not used; release the frame.
            unsafe { ffi::av_frame_unref(self.frame) };
            return Ok(Some(MediaTime::new(pts, time_base)));
        }
    }

    /// Preload the in-memory presentation index from an EXTERNAL source (the
    /// container-scan verification path). After this, `seek_presentation`
    /// can land on any recorded timestamp exactly, and decoded frames are
    /// matched against the preloaded entries — which is what lets the
    /// verification decode validate a container-built index.
    pub fn preload_presentation_index(&mut self, times: &[MediaTime]) -> MediaResult<()> {
        let mut index = PresentationIndex::new();
        for (i, t) in times.iter().enumerate() {
            index
                .record(FrameIndex(i as u32), *t)
                .ok_or_else(|| MediaError::Decode("non-contiguous preload".into()))?;
        }
        self.index = index;
        self.cursor = DecodeCursor::Normal { next: 0 };
        self.pump = PumpState::Reading;
        self.pending_packet = None;
        self.audio_packets.clear();
        Ok(())
    }

    /// Audio packets (encoded, untouched) demuxed since the last call.
    pub fn take_audio_packets(&mut self) -> Vec<EncodedAudioPacket> {
        std::mem::take(&mut self.audio_packets)
    }

    /// Seek so that the *next* [`SourceReader::next_video`] call returns
    /// presentation frame `index`.
    ///
    /// Fast path: when the next frame to be returned already is `index`, this
    /// is a no-op. When `index` was already decoded this open, the demuxer
    /// seeks to its exact recorded timestamp. Otherwise the seek timestamp is
    /// clamped to the decode frontier and the decoder runs forward from the
    /// preceding keyframe, counting every frame, so the presentation index
    /// stays exact (intermediate frames are decoded, recorded into the index
    /// and dropped).
    ///
    /// Undelivered audio packets buffered before the seek are dropped: they
    /// belong to the abandoned decode position.
    pub fn seek_presentation(&mut self, index: FrameIndex) -> MediaResult<()> {
        let video_stream_index = self
            .video
            .as_ref()
            .map(|v| v.stream_index as c_int)
            .ok_or_else(|| {
                MediaError::UnsupportedInput("cannot seek a source without a video stream".into())
            })?;
        let target = index.0 as u64;

        // Fast path: the next frame we would return already is the target,
        // or the target is a short forward step within the same GOP (avoid
        // flushing the decoder and re-decoding from the preceding keyframe).
        if let DecodeCursor::Normal { next } = self.cursor {
            if next == target {
                return Ok(());
            }
            if target > next && target - next <= 16 {
                self.cursor = DecodeCursor::Seeking { target, next };
                return Ok(());
            }
        }

        let timestamp = match self.index.time_of(index) {
            // Known region: seek to the exact recorded PTS.
            Some(known) => known.pts,
            // Unknown region: clamp to the decode frontier so no frame
            // between the frontier and the keyframe is silently skipped
            // (indices must stay exact). With nothing decoded yet, the
            // stream start is already before the target: skip the container
            // seek and count frames forward from the beginning — exact by
            // construction.
            None => match self.index.last_time() {
                Some(last) => last.pts,
                None => {
                    self.pending_packet = None;
                    self.pump = PumpState::Reading;
                    self.cursor = DecodeCursor::Seeking { target, next: 0 };
                    self.audio_packets.clear();
                    return Ok(());
                }
            },
        };

        self.demuxer.seek(video_stream_index, timestamp)?;
        // SAFETY: valid decoder context owned by us; flush discards internal
        // buffers and references without freeing the context.
        unsafe { ffi::avcodec_flush_buffers(self.decoder) };
        self.pump = PumpState::Reading;
        self.pending_packet = None;
        self.cursor = DecodeCursor::Seeking { target, next: 0 };
        self.audio_packets.clear();
        Ok(())
    }

    /// Build a copy plan for audio stream `stream_index` (extradata and
    /// channel layout included) for use with [`crate::OutputWriter`].
    pub fn audio_copy_plan(&self, stream_index: usize) -> MediaResult<AudioCopyPlan> {
        let info = self
            .probe
            .audio_streams
            .iter()
            .find(|a| a.stream_index == stream_index)
            .ok_or_else(|| MediaError::UnsupportedInput(format!("no audio stream {stream_index}")))?
            .clone();
        // SAFETY: stream pointer owned by the demuxer context; codecpar lives
        // as long as the context and is only read here.
        let (extradata, sample_rate, channels) = unsafe {
            let st = &**(*self.demuxer.ctx()).streams.add(stream_index);
            let par = &*st.codecpar;
            let extra = if !par.extradata.is_null() && par.extradata_size > 0 {
                // SAFETY: libav owns the buffer; we copy the declared length.
                std::slice::from_raw_parts(par.extradata, par.extradata_size as usize).to_vec()
            } else {
                Vec::new()
            };
            (
                extra,
                par.sample_rate.max(0) as u32,
                par.ch_layout.nb_channels.max(0) as u32,
            )
        };
        Ok(AudioCopyPlan {
            source_stream_index: info.stream_index,
            codec: info.codec,
            time_base: info.time_base,
            start_pts: info.start_pts,
            extradata,
            sample_rate,
            channels,
        })
    }

    /// Assign the presentation index for a decoded frame with stream `pts`.
    /// `Ok(None)` means the frame is dropped by the index logic.
    fn assign_frame_index(&mut self, pts: i64, time_base: Rational) -> MediaResult<Option<u64>> {
        let len = self.index.len();

        // A pts before the first recorded frame cannot be presented (only
        // possible for pre-stream decoder output right after a seek).
        if let Some(first) = self.index.time_of(FrameIndex(0)) {
            if pts < first.pts {
                log::warn!("dropping frame with pts {pts} before recorded stream start");
                return Ok(None);
            }
        }

        let candidate = match self.cursor {
            DecodeCursor::Normal { next } => next,
            DecodeCursor::Seeking { next, .. } => next,
        };

        // Candidate inside the recorded region: anchor or continue the map.
        let idx = if candidate < len {
            match self.index.index_of_pts_from(pts, candidate) {
                Some(i) => i.0 as u64,
                None => {
                    let last_pts = self.index.last_time().map(|t| t.pts).unwrap_or(i64::MIN);
                    if pts > last_pts {
                        // Beyond the decode frontier: append.
                        len
                    } else {
                        // Behind the candidate without matching: out of order
                        // output; drop rather than corrupt the index.
                        log::warn!("dropping out-of-order decoded frame pts={pts}");
                        return Ok(None);
                    }
                }
            }
        } else {
            len
        };

        if idx == len {
            self.index
                .record(FrameIndex(len as u32), MediaTime::new(pts, time_base))
                .ok_or_else(|| MediaError::Decode("non-contiguous presentation index".into()))?;
        }

        match self.cursor {
            DecodeCursor::Seeking { target, .. } => {
                if idx < target {
                    self.cursor = DecodeCursor::Seeking {
                        target,
                        next: idx + 1,
                    };
                    return Ok(None);
                }
                if idx == target {
                    self.cursor = DecodeCursor::Normal { next: idx + 1 };
                    return Ok(Some(idx));
                }
                Err(MediaError::Decode(format!(
                    "seek scan overshot target index {target} at index {idx}"
                )))
            }
            DecodeCursor::Normal { .. } => {
                self.cursor = DecodeCursor::Normal { next: idx + 1 };
                Ok(Some(idx))
            }
        }
    }

    /// Pump the decoder until a frame is available in `self.frame` (returns
    /// `true`), the stream is fully drained (returns `false`), or an error
    /// occurs.
    fn pump(&mut self) -> MediaResult<bool> {
        loop {
            // SAFETY: valid decoder + frame, exclusively owned; a successful
            // receive unrefs previous frame contents internally.
            let rc = unsafe { ffi::avcodec_receive_frame(self.decoder, self.frame) };
            if rc == 0 {
                return Ok(true);
            }
            if rc == ffi::AVERROR_EOF {
                self.pump = PumpState::Done;
                return Ok(false);
            }
            if rc != ffi::AVERROR_EAGAIN {
                return Err(ffi::ff_err(rc));
            }

            // The decoder wants input. Send the pending packet if one is
            // held (a previous send hit EAGAIN), otherwise read the next
            // demux packet directly into self.packet (zero-copy for video).
            if let Some(pkt) = self.pending_packet.take() {
                self.send_packet(&pkt)?;
                continue;
            }
            // SAFETY: demuxer ctx and self.packet are exclusively owned by us;
            // self.packet is always unreffed before leaving this scope.
            let read_rc = unsafe { ffi::av_read_frame(self.demuxer.ctx(), self.packet) };
            if read_rc == ffi::AVERROR_EOF {
                // Demux EOF: flush the decoder and drain what it still holds.
                let rc = unsafe { ffi::avcodec_send_packet(self.decoder, std::ptr::null()) };
                if rc < 0 && rc != ffi::AVERROR_EOF {
                    return Err(ffi::ff_err(rc));
                }
                self.pump = PumpState::Draining;
                continue;
            }
            if read_rc < 0 {
                return Err(ffi::ff_err(read_rc));
            }
            let stream_index = unsafe { (*self.packet).stream_index.max(0) as usize };
            if stream_index == self.video_stream_index {
                let send_rc = unsafe { ffi::avcodec_send_packet(self.decoder, self.packet) };
                if send_rc == ffi::AVERROR_EAGAIN {
                    // Rare: copy out into pending_packet before unreffing.
                    let pkt = unsafe { &*self.packet };
                    let data = if pkt.size > 0 && !pkt.data.is_null() {
                        unsafe { std::slice::from_raw_parts(pkt.data, pkt.size as usize) }.to_vec()
                    } else {
                        Vec::new()
                    };
                    self.pending_packet = Some(DemuxedPacket {
                        stream_index,
                        pts: pkt.pts,
                        dts: pkt.dts,
                        duration: pkt.duration,
                        flags: pkt.flags,
                        data,
                    });
                    unsafe { ffi::av_packet_unref(self.packet) };
                    log::warn!("decoder demanded receive before send; holding packet");
                } else {
                    unsafe { ffi::av_packet_unref(self.packet) };
                    if send_rc < 0 {
                        return Err(ffi::ff_err(send_rc));
                    }
                }
            } else {
                // Audio (or ignored stream): copy once if tracked audio, then unref.
                let is_audio = self
                    .probe
                    .audio_streams
                    .iter()
                    .any(|a| a.stream_index == stream_index);
                if is_audio {
                    let pkt = unsafe { &*self.packet };
                    let data = if pkt.size > 0 && !pkt.data.is_null() {
                        unsafe { std::slice::from_raw_parts(pkt.data, pkt.size as usize) }.to_vec()
                    } else {
                        Vec::new()
                    };
                    let tb = self.demuxer.stream_time_base(stream_index);
                    self.audio_packets.push(EncodedAudioPacket {
                        stream_index,
                        data,
                        pts: pkt.pts,
                        time_base: Rational::new(tb.num, tb.den),
                        duration_pts: pkt.duration,
                        keyframe: (pkt.flags & ffi::AV_PKT_FLAG_KEY) != 0,
                    });
                }
                unsafe { ffi::av_packet_unref(self.packet) };
            }
            // Loop back to receive_frame, per the libav invariant that send
            // after receive-EAGAIN is accepted.
        }
    }

    /// Send a demuxed video packet into the decoder (pending-packet fallback).
    fn send_packet(&mut self, pkt: &DemuxedPacket) -> MediaResult<()> {
        // SAFETY: fill the scratch packet (owned by us), send it, then unref
        // so libav releases its buffer reference. The decoder copies or
        // references the packet data during send_packet only.
        unsafe {
            let scratch = &mut *self.packet;
            // av_new_packet resets the packet (pts/dts/flags included), so the
            // timestamps must be assigned after it, never before.
            let rc = ffi::av_new_packet(self.packet, pkt.data.len() as c_int);
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
            scratch.stream_index = pkt.stream_index as c_int;
            scratch.pts = pkt.pts;
            scratch.dts = pkt.dts;
            scratch.duration = pkt.duration;
            scratch.flags = pkt.flags;
            if !pkt.data.is_empty() && !scratch.data.is_null() {
                std::ptr::copy_nonoverlapping(pkt.data.as_ptr(), scratch.data, pkt.data.len());
            }
            let rc = ffi::avcodec_send_packet(self.decoder, self.packet);
            ffi::av_packet_unref(self.packet);
            if rc == ffi::AVERROR_EAGAIN {
                // Cannot happen right after a receive-EAGAIN, but never lose
                // a packet: hold it and retry on the next pump iteration.
                log::warn!("decoder demanded receive before send; holding packet");
                self.pending_packet = Some(pkt.clone());
            } else if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
        }
        Ok(())
    }

    /// Cached swscale context converting the coded frame to display RGB24.
    ///
    /// SDR sources convert with their signalled matrix and range (bicubic,
    /// full chroma interpolation; accurate rounding is skipped because it
    /// halves throughput for no visible gain). HDR sources convert to
    /// 16-bit RGB with the BT.2020 matrix and are tone mapped to BT.709 SDR.
    fn convert_to_rgb(&mut self, w: c_int, h: c_int, format: c_int) -> MediaResult<Vec<u8>> {
        if w <= 0 || h <= 0 {
            return Err(MediaError::Decode(format!(
                "decoded frame with invalid dimensions {w}x{h}"
            )));
        }
        let color = self.video.as_ref().map(|v| v.color).unwrap_or_default();
        let hdr = self.tone_mapper.is_some();
        // SAFETY: static NUL-terminated name.
        let rgb48 = unsafe { ffi::av_get_pix_fmt(c"rgb48".as_ptr()) };
        let dst_format = if hdr { rgb48 } else { ffi::AV_PIX_FMT_RGB24 };
        let key = (w, h, format);
        if self.sws.is_null() || self.sws_key != key {
            if !self.sws.is_null() {
                // SAFETY: previous context was created by sws_getContext and
                // is freed exactly once here.
                unsafe { ffi::sws_freeContext(self.sws) };
            }
            // SAFETY: out-parameter owns the new context; freed in Drop or on
            // the key-change path above.
            self.sws = unsafe {
                ffi::sws_getContext(
                    w,
                    h,
                    format,
                    w,
                    h,
                    dst_format,
                    ffi::SWS_BICUBIC | ffi::SWS_FULL_CHR_H_INT,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                )
            };
            if self.sws.is_null() {
                self.sws_key = (0, 0, 0);
                return Err(MediaError::Decode(format!(
                    "sws_getContext failed for {w}x{h} format {format}"
                )));
            }
            // SAFETY: live context created above.
            unsafe {
                ffi::sws_set_colorspace(
                    self.sws,
                    color.matrix(h.min(w) as u32),
                    color.is_full_range(format),
                    true,
                )
            };
            self.sws_key = key;
        }

        let (wu, hu) = (w as usize, h as usize);
        let mut dst = vec![0u8; wu * hu * 3];
        let (dst_ptr, dst_stride): (*mut u8, c_int) = if hdr {
            self.hdr_scratch.resize(wu * hu * 3, 0);
            (self.hdr_scratch.as_mut_ptr().cast(), w * 6)
        } else {
            (dst.as_mut_ptr(), w * 3)
        };
        // SAFETY: frame is valid (pump just received it); src pointers point
        // at frame planes with frame linesizes; dst points at a buffer of
        // h rows of `dst_stride` bytes. sws_scale reads/writes exactly h rows
        // and does not retain the pointers.
        unsafe {
            let frame = &*self.frame;
            let src: [*const u8; 4] = [
                frame.data[0],
                frame.data[1],
                frame.data[2],
                std::ptr::null(),
            ];
            let src_stride: [c_int; 4] =
                [frame.linesize[0], frame.linesize[1], frame.linesize[2], 0];
            let dst_planes: [*mut u8; 4] = [
                dst_ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ];
            let dst_strides: [c_int; 4] = [dst_stride, 0, 0, 0];
            let rc = ffi::sws_scale(
                self.sws,
                src.as_ptr(),
                src_stride.as_ptr(),
                0,
                h,
                dst_planes.as_ptr(),
                dst_strides.as_ptr(),
            );
            if rc < 0 {
                return Err(ffi::ff_err(rc));
            }
        }
        if let Some(tm) = &self.tone_mapper {
            tm.map(&self.hdr_scratch, &mut dst, wu, hu);
        }
        Ok(dst)
    }
}

impl Drop for SourceReader {
    fn drop(&mut self) {
        // SAFETY: each object was allocated by libav in open() and is owned
        // exclusively by this struct; freed exactly once, in dependency order
        // (scaler first, then frame/packet, then codec context).
        unsafe {
            if !self.sws.is_null() {
                ffi::sws_freeContext(self.sws);
                self.sws = std::ptr::null_mut();
            }
            if !self.frame.is_null() {
                ffi::av_frame_free(&mut self.frame);
            }
            if !self.hw_scratch.is_null() {
                ffi::av_frame_free(&mut self.hw_scratch);
            }
            if !self.packet.is_null() {
                ffi::av_packet_free(&mut self.packet);
            }
            if !self.decoder.is_null() {
                ffi::avcodec_free_context(&mut self.decoder);
            }
        }
    }
}

/// Hardware decoders to try, best first. Each falls back to the next, and
/// all of them to software decode.
const HW_DECODERS: &[&std::ffi::CStr] = if cfg!(target_os = "macos") {
    &[c"videotoolbox"]
} else if cfg!(target_os = "windows") {
    &[c"d3d11va", c"cuda"]
} else {
    &[c"cuda", c"vaapi"]
};

/// Where video decoding runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HardwareDecode {
    /// GPU decode only for streams where it pays off (see
    /// [`hardware_pays_off`]); software everywhere else.
    #[default]
    Auto,
    /// GPU decode whenever a hardware decoder accepts the stream.
    Always,
    /// Software decode only.
    Never,
}

impl HardwareDecode {
    /// `BLURCUE_HW_DECODE=1|true` → [`Always`](Self::Always),
    /// `0|false` → [`Never`](Self::Never), unset → [`Auto`](Self::Auto).
    pub fn from_env() -> Self {
        match std::env::var("BLURCUE_HW_DECODE").as_deref() {
            Ok("1") => Self::Always,
            Ok("0") => Self::Never,
            Ok(v) if v.eq_ignore_ascii_case("true") => Self::Always,
            Ok(v) if v.eq_ignore_ascii_case("false") => Self::Never,
            _ => Self::Auto,
        }
    }
}

/// Whether GPU decode is worth it for this stream. libav hardware decoders
/// return one frame at a time, so they rarely beat multithreaded software
/// decode on throughput; their gain is CPU left free for compositing and
/// encoding. Measured on Apple silicon (VideoToolbox vs 10-thread software,
/// high-entropy 30 fps clips):
///
/// | stream            | software          | hardware          |
/// |-------------------|-------------------|-------------------|
/// | 1080p H.264       | 344 fps, 3.9 s CPU | 126 fps, 0.4 s CPU |
/// | 1080p HEVC        | 287 fps, 5.1 s CPU | 145 fps, 0.4 s CPU |
/// | 2160p H.264       | 102 fps, 11 s CPU  | 61 fps, 1.3 s CPU  |
/// | 2160p HEVC        | 80 fps, 16 s CPU   | 86 fps, 0.9 s CPU  |
/// | 2160p HEVC 10-bit | 19 fps, 39 s CPU   | 16 fps, 17 s CPU   |
///
/// Only HEVC above 1080p decodes as fast on the GPU while freeing nearly
/// all of the CPU; everything else stays in software, which is faster.
fn hardware_pays_off(codec_id: c_int, width: u32, height: u32) -> bool {
    codec_id == ffi::AV_CODEC_ID_HEVC && u64::from(width) * u64::from(height) > 1920 * 1088
}

/// Attach the first available hardware decoder to the unopened `decoder`;
/// returns its device type name, or `None` to decode in software.
fn attach_hw_decoder(
    decoder: *mut ffi::AVCodecContext,
    codec: *const ffi::AVCodec,
) -> Option<&'static str> {
    for &name in HW_DECODERS {
        // SAFETY: decoder is allocated and not yet opened; codec is the
        // libav-owned decoder it will be opened with.
        let rc = unsafe { ffi::blurcue_hwdec_attach(decoder, codec, name.as_ptr()) };
        let name = name.to_str().expect("ASCII device name");
        if rc == 0 {
            log::info!("using hardware video decode ({name})");
            return Some(name);
        }
        log::debug!(
            "hardware decode {name} unavailable ({}); trying fallback",
            ffi::ff_err(rc)
        );
    }
    None
}

/// One video packet as the CONTAINER reports it (no decoding).
#[derive(Clone, Copy, Debug)]
pub struct VideoScanEntry {
    pub pts: i64,
    pub dts: i64,
    pub keyframe: bool,
    pub corrupt: bool,
}

/// Container-level scan of every video packet: raw timestamps in DECODE
/// (demux) order, plus the stream time base. No frames are decoded and no
/// pixel data is read — this is the fast path behind presentation indexing
/// for containers that carry complete, monotonic per-frame timestamps
/// (MP4/MOV: `stts` + `ctts` atoms; one HEVC/AVC sample per frame).
#[derive(Clone, Debug)]
pub struct VideoPacketScan {
    pub time_base: Rational,
    pub entries: Vec<VideoScanEntry>,
}

impl VideoPacketScan {
    /// The timestamp rule the DECODER uses (`frame.pts` else `pkt_dts`,
    /// decode.rs) applied to a container entry. `None` = both missing: the
    /// container cannot supply a presentation timestamp for this frame and
    /// the scan must not be trusted.
    pub fn presentation_pts(&self, e: &VideoScanEntry) -> Option<i64> {
        if e.pts != ffi::AV_NOPTS_VALUE {
            Some(e.pts)
        } else if e.dts != ffi::AV_NOPTS_VALUE {
            Some(e.dts)
        } else {
            None
        }
    }
}

/// Scan every video packet in `path` straight from the container. Frames are
/// NOT decoded: this costs one demux pass (orders of magnitude cheaper than
/// any decode path). The scan is only a candidate index — the caller must
/// verify it against the decoder before trusting it (see the engine's
/// presentation-index builder).
pub fn scan_video_packets(path: &Path) -> MediaResult<VideoPacketScan> {
    let demuxer = Demuxer::open(path)?;
    // SAFETY: demuxer owns a valid, info-resolved AVFormatContext that
    // outlives the probe construction below.
    let probe = unsafe { probe::probe_from_context(demuxer.ctx())? };
    let video = probe.video.as_ref().ok_or_else(|| {
        MediaError::UnsupportedInput(format!("{}: no video stream", path.display()))
    })?;
    let video_index = video.stream_index;
    let time_base = demuxer.stream_time_base(video_index);

    // SAFETY: allocation succeeds or returns null; freed before every return.
    let mut scratch = unsafe { ffi::av_packet_alloc() };
    if scratch.is_null() {
        return Err(MediaError::Open("failed to allocate scan packet".into()));
    }

    let mut entries = Vec::new();
    let result = loop {
        // SAFETY: ctx and scratch valid and exclusively owned; a successful
        // read fills scratch (which we unref below each iteration).
        let rc = unsafe { ffi::av_read_frame(demuxer.ctx(), scratch) };
        if rc == ffi::AVERROR_EOF {
            break Ok(());
        }
        if rc < 0 {
            break Err(ffi::ff_err(rc));
        }
        // SAFETY: scratch points at a valid packet after a successful read.
        let pkt = unsafe { &*scratch };
        if pkt.stream_index == video_index as c_int {
            entries.push(VideoScanEntry {
                pts: pkt.pts,
                dts: pkt.dts,
                keyframe: (pkt.flags & ffi::AV_PKT_FLAG_KEY) != 0,
                corrupt: (pkt.flags & ffi::AV_PKT_FLAG_CORRUPT) != 0,
            });
        }
        // SAFETY: release the packet reference regardless of stream.
        unsafe { ffi::av_packet_unref(scratch) };
    };
    // SAFETY: we own the scratch packet.
    unsafe { ffi::av_packet_free(&mut scratch) };
    result.map(|()| VideoPacketScan {
        time_base: to_rational(time_base),
        entries,
    })
}
