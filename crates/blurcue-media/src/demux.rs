//! Raw demuxer wrapper (internal): owns the input `AVFormatContext`.
//!
//! Reads container packets and performs seeks. All libav objects stay here;
//! packets cross to [`crate::decode`] as raw `(stream_index, pts, bytes)`
//! triples for audio, and straight into the decoder for video.

use std::path::Path;

use crate::ffi::{self, AVRational};
use crate::{MediaError, MediaResult};
use std::os::raw::c_int;

pub(crate) struct Demuxer {
    ctx: *mut ffi::AVFormatContext,
}

// SAFETY: the demuxer owns its AVFormatContext exclusively and all libav
// calls are driven from the owning thread; moving the owner to another
// thread is safe because the context is never shared.
unsafe impl Send for Demuxer {}

impl Demuxer {
    pub(crate) fn open(path: &Path) -> MediaResult<Self> {
        ffi::quiet_libav_logs();
        let cpath = path
            .as_os_str()
            .to_str()
            .ok_or_else(|| MediaError::Open(format!("non-UTF-8 path: {}", path.display())))?
            .to_owned();
        let mut ctx: *mut ffi::AVFormatContext = std::ptr::null_mut();
        // SAFETY: cpath is a NUL-terminable String living across the call;
        // ctx is an out-parameter we own and close via avformat_close_input
        // on every exit path. No dictionaries are passed.
        let rc = unsafe {
            ffi::avformat_open_input(
                &mut ctx,
                format!("{cpath}\0").as_ptr().cast(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(MediaError::Open(format!(
                "{}: {}",
                path.display(),
                ffi::err_str(rc)
            )));
        }
        if ctx.is_null() {
            return Err(MediaError::Open(format!(
                "{}: avformat_open_input returned no context",
                path.display()
            )));
        }
        // SAFETY: ctx is valid and owned by us; options dict is null.
        let rc = unsafe { ffi::avformat_find_stream_info(ctx, std::ptr::null_mut()) };
        if rc < 0 {
            // SAFETY: we own ctx; closing it fully releases all streams.
            unsafe { ffi::avformat_close_input(&mut ctx) };
            return Err(MediaError::Open(format!(
                "{}: stream info lookup failed: {}",
                path.display(),
                ffi::err_str(rc)
            )));
        }
        Ok(Self { ctx })
    }

    pub(crate) fn ctx(&self) -> *mut ffi::AVFormatContext {
        self.ctx
    }

    /// Time base of stream `index`.
    pub(crate) fn stream_time_base(&self, index: usize) -> AVRational {
        // SAFETY: stream pointer owned by the context, read-only.
        unsafe { (**(*self.ctx).streams.add(index)).time_base }
    }

    /// Seek to `timestamp` (in `stream`'s time base) at or before the target
    /// position.
    pub(crate) fn seek(&mut self, stream: c_int, timestamp: i64) -> MediaResult<()> {
        // SAFETY: ctx is valid and exclusively owned by us.
        let rc =
            unsafe { ffi::av_seek_frame(self.ctx, stream, timestamp, ffi::AVSEEK_FLAG_BACKWARD) };
        if rc < 0 {
            return Err(ffi::ff_err(rc));
        }
        Ok(())
    }
}

impl Drop for Demuxer {
    fn drop(&mut self) {
        // SAFETY: we own ctx exclusively; avformat_close_input frees the
        // context, all streams and any buffered packets exactly once.
        unsafe { ffi::avformat_close_input(&mut self.ctx) };
    }
}

/// A demuxed container packet copied out of libav.
#[derive(Clone, Debug)]
pub(crate) struct DemuxedPacket {
    pub stream_index: usize,
    pub pts: i64,
    pub dts: i64,
    pub duration: i64,
    pub flags: c_int,
    pub data: Vec<u8>,
}
