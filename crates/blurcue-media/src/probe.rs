//! Source probing: container, streams, display orientation and content
//! fingerprint.
//!
//! All information is read from the opened `AVFormatContext` after
//! `avformat_find_stream_info`, so the values match what the decoder will
//! actually deliver. Rotation comes from the stream display matrix side data;
//! nominal fps (`avg_frame_rate`) is reported for information only.

use std::fmt;
use std::io::{Read, Seek};
use std::path::Path;

use crate::ffi::{self, AVRational};
use crate::{MediaError, MediaResult};
use blurcue_domain::{DisplayTransform, Orientation, Rational};

/// Complete description of one opened source video.
#[derive(Clone, Debug)]
pub struct MediaProbe {
    /// Demuxer format name, e.g. `mov,mp4,m4a,3gp,3g2,mj2`.
    pub container: String,
    /// Container duration in seconds (`0.0` when the container does not
    /// declare one).
    pub duration_seconds: f64,
    pub video: Option<VideoStreamInfo>,
    pub audio_streams: Vec<AudioStreamInfo>,
    /// Content fingerprint for relink detection.
    pub fingerprint: MediaFingerprint,
}

/// Description of the primary video stream.
#[derive(Clone, Debug)]
pub struct VideoStreamInfo {
    pub stream_index: usize,
    /// Coded dimensions as stored in the bitstream (pre-rotation).
    pub coded_width: u32,
    pub coded_height: u32,
    /// Dimensions after the container display matrix is applied.
    pub display_width: u32,
    pub display_height: u32,
    pub orientation: Orientation,
    pub time_base: Rational,
    /// Stream start PTS (`0` when the container does not declare one).
    pub start_pts: i64,
    /// Reported average frame rate; never used to derive edit positions.
    pub nominal_fps: Option<Rational>,
    pub codec: String,
    /// Signalled colour description (matrix, range, primaries, transfer).
    pub color: crate::color::SourceColor,
}

impl VideoStreamInfo {
    /// The SDR colour decoded frames are rendered in and exports are tagged with.
    pub fn output_color(&self) -> crate::color::OutputColor {
        self.color.output(self.coded_height.min(self.coded_width))
    }

    /// True when the source is HDR and is tone mapped to SDR on decode.
    pub fn is_hdr(&self) -> bool {
        self.color.hdr().is_some()
    }
}

/// Description of one audio stream.
#[derive(Clone, Debug)]
pub struct AudioStreamInfo {
    pub stream_index: usize,
    pub codec: String,
    pub time_base: Rational,
    pub start_pts: i64,
    pub channels: u32,
    pub sample_rate: u32,
}

/// Content fingerprint: hex SHA-256 over
/// `file_size_be_bytes || first 4 MiB || last 4 MiB`.
#[derive(Clone, PartialEq)]
pub struct MediaFingerprint {
    pub content: String,
    pub bytes: u64,
    pub duration_seconds: f64,
}

impl fmt::Display for MediaFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let short = if self.content.len() > 16 {
            &self.content[..16]
        } else {
            &self.content
        };
        write!(
            f,
            "sha256:{short}… ({} bytes, {:.3} s)",
            self.bytes, self.duration_seconds
        )
    }
}

impl fmt::Debug for MediaFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

const WINDOW: u64 = 4 * 1024 * 1024;

/// Compute the content fingerprint of a file.
pub fn fingerprint(path: &Path) -> MediaResult<MediaFingerprint> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| MediaError::Open(format!("{}: {e}", path.display())))?;
    let bytes = file.metadata()?.len();

    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes.to_be_bytes());

    let mut head = vec![0u8; WINDOW.min(bytes) as usize];
    file.read_exact(&mut head)?;
    hasher.update(&head);

    if bytes > WINDOW {
        // The tail window does not overlap the head window.
        let tail_len = (bytes - WINDOW).min(WINDOW);
        let tail_start = bytes - tail_len;
        file.seek(std::io::SeekFrom::Start(tail_start))?;
        let mut tail = vec![0u8; tail_len as usize];
        file.read_exact(&mut tail)?;
        hasher.update(&tail);
    } else {
        // Literal reading of "first 4 MiB || last 4 MiB" for small files:
        // both windows are the whole file, so it is hashed twice.
        file.seek(std::io::SeekFrom::Start(0))?;
        let mut tail = vec![0u8; bytes as usize];
        file.read_exact(&mut tail)?;
        hasher.update(&tail);
    }

    Ok(MediaFingerprint {
        content: hex::encode(hasher.finalize()),
        bytes,
        duration_seconds: 0.0,
    })
}

pub(crate) fn to_rational(r: AVRational) -> Rational {
    Rational::new(r.num, r.den)
}

/// Rotation (degrees clockwise from coded to display) of a stream, or
/// `Orientation::Deg0` when the stream carries no display matrix.
///
/// The display matrix location moved across libav versions: libavformat < 61
/// attaches it to the `AVStream` side-data list (read through
/// `av_stream_get_side_data`, which FFmpeg 8 removed), libavformat >= 61
/// puts it into `codecpar.coded_side_data`.
pub(crate) fn stream_orientation(
    st: *mut ffi::AVStream,
    par: *const ffi::AVCodecParameters,
) -> Orientation {
    #[cfg(not(ff_avformat_ge_61))]
    let _ = par;
    #[cfg(ff_avformat_ge_61)]
    let _ = st;
    let matrix: *mut u8;
    let size: usize;
    #[cfg(ff_avformat_ge_61)]
    {
        // SAFETY: `par` is a valid AVCodecParameters owned by the stream; on
        // libavformat >= 61 demuxers populate `coded_side_data` (and this
        // build targets libavcodec >= 61, whose AVCodecParameters layout
        // carries the pair right after `extradata_size`).
        let sd = unsafe { (*par).coded_side_data.cast::<ffi::AVPacketSideData>() };
        let nb = unsafe { (*par).nb_coded_side_data };
        // SAFETY: sd points at `nb` AVPacketSideData entries owned by the
        // codecpar (or is null when nb is 0).
        let entry = unsafe { ffi::av_packet_side_data_get(sd, nb, ffi::AV_PKT_DATA_DISPLAYMATRIX) };
        if entry.is_null() {
            return Orientation::Deg0;
        }
        // SAFETY: entry points into the codecpar-owned side-data array and
        // stays valid while the format context lives.
        let e = unsafe { &*entry };
        (matrix, size) = (e.data, e.size);
    }
    #[cfg(not(ff_avformat_ge_61))]
    {
        // SAFETY: `st` is a valid AVStream owned by the caller's
        // AVFormatContext; the accessor only reads stream fields and returns
        // a pointer into stream-owned side data (or null).
        let mut sz: usize = 0;
        matrix =
            unsafe { ffi::av_stream_get_side_data(st, ffi::AV_PKT_DATA_DISPLAYMATRIX, &mut sz) };
        size = sz;
    }
    if matrix.is_null() || size < 9 * 4 {
        return Orientation::Deg0;
    }
    // SAFETY: matrix points at at least 9 int32 values as checked above.
    let ccw = unsafe { ffi::av_display_rotation_get(matrix.cast::<std::os::raw::c_int>()) };
    if ccw.is_nan() {
        return Orientation::Deg0;
    }
    // av_display_rotation_get returns the counter-clockwise angle the matrix
    // applies for display; the domain orientation is the clockwise angle.
    let cw = (-ccw).rem_euclid(360.0).round() as u16 % 360;
    Orientation::from_degrees(cw)
}

/// Build a probe from an already opened + info-resolved format context.
///
/// # Safety
/// `ctx` must be a valid, open `AVFormatContext` that outlives the call.
pub(crate) unsafe fn probe_from_context(ctx: *mut ffi::AVFormatContext) -> MediaResult<MediaProbe> {
    // SAFETY: caller guarantees a valid open context; all reads below stay
    // within fields libav maintains for the lifetime of the context.
    let fmt = unsafe { &*ctx };
    let container = unsafe { ffi::cstr_to_string((*fmt.iformat).name) }
        .ok_or_else(|| MediaError::Open("demuxer has no format name".into()))?;

    let duration_seconds = if fmt.duration != ffi::AV_NOPTS_VALUE && fmt.duration >= 0 {
        fmt.duration as f64 / ffi::AV_TIME_BASE as f64
    } else {
        0.0
    };

    let nb = fmt.nb_streams as usize;
    let streams = fmt.streams;

    let mut video: Option<VideoStreamInfo> = None;
    let mut audio_streams = Vec::new();

    // SAFETY: streams points at nb valid AVStream pointers owned by the
    // format context; each pointer is dereferenced read-only. A zero-stream
    // context may carry a null array, which must not be sliced at all.
    let stream_ptrs: Vec<*mut ffi::AVStream> = if nb == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(streams, nb) }.to_vec()
    };

    for st in stream_ptrs {
        // SAFETY: valid AVStream owned by the format context.
        let stream = unsafe { &*st };
        let par = stream.codecpar;
        if par.is_null() {
            continue;
        }
        // SAFETY: codecpar is a valid AVCodecParameters owned by the stream.
        let par = unsafe { &*par };

        match par.codec_type {
            ffi::AVMEDIA_TYPE_VIDEO => {
                if video.is_some() || stream.disposition & ffi::AV_DISPOSITION_ATTACHED_PIC != 0 {
                    continue; // first real video stream only (skip cover art)
                }
                let orientation = stream_orientation(st, par);
                let coded_width = par.width.max(0) as u32;
                let coded_height = par.height.max(0) as u32;
                let transform = DisplayTransform::new(orientation, coded_width, coded_height);
                let (display_width, display_height) = transform.display_size();
                let tb = to_rational(stream.time_base);
                let fps = stream.avg_frame_rate;
                let nominal_fps = if fps.num > 0 && fps.den > 0 {
                    Some(to_rational(fps))
                } else {
                    None
                };
                let codec = unsafe { ffi::cstr_to_string(ffi::avcodec_get_name(par.codec_id)) }
                    .unwrap_or_else(|| "unknown".into());
                video = Some(VideoStreamInfo {
                    stream_index: stream.index.max(0) as usize,
                    coded_width,
                    coded_height,
                    display_width,
                    display_height,
                    orientation,
                    time_base: tb,
                    start_pts: if stream.start_time == ffi::AV_NOPTS_VALUE {
                        0
                    } else {
                        stream.start_time
                    },
                    nominal_fps,
                    codec,
                    color: crate::color::SourceColor {
                        space: par.color_space,
                        range: par.color_range,
                        primaries: par.color_primaries,
                        trc: par.color_trc,
                    },
                });
            }
            ffi::AVMEDIA_TYPE_AUDIO => {
                let codec = unsafe { ffi::cstr_to_string(ffi::avcodec_get_name(par.codec_id)) }
                    .unwrap_or_else(|| "unknown".into());
                audio_streams.push(AudioStreamInfo {
                    stream_index: stream.index.max(0) as usize,
                    codec,
                    time_base: to_rational(stream.time_base),
                    start_pts: if stream.start_time == ffi::AV_NOPTS_VALUE {
                        0
                    } else {
                        stream.start_time
                    },
                    channels: par.ch_layout.nb_channels.max(0) as u32,
                    sample_rate: par.sample_rate.max(0) as u32,
                });
            }
            _ => {}
        }
    }

    Ok(MediaProbe {
        container,
        duration_seconds,
        video,
        audio_streams,
        // Filled in by the caller (it needs the file path).
        fingerprint: MediaFingerprint {
            content: String::new(),
            bytes: 0,
            duration_seconds,
        },
    })
}
