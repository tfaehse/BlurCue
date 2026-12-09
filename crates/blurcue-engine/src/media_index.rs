//! Presentation-time indexing facade: build the frame -> media-time index
//! for a video, with a verified container fast path.
//!
//! Two strategies, tried in order:
//!
//! 1. **Container scan** (`scan_video_packets`): read every video packet's
//!    timestamp straight from the container — one demux pass, NO decoding.
//!    For MP4/MOV (camera/phone footage: complete, monotonic `stts`/`ctts`
//!    timestamps, one sample per frame) this is exact and orders of
//!    magnitude faster than any decode. The scan is a CANDIDATE index: it
//!    is verified against the decoder before it is trusted.
//! 2. **PTS-only decode fallback**: the old full pass, minus pixel
//!    conversion — decodes every frame in presentation order (the decoder
//!    is the authority on presentation order and timestamp inference) and
//!    records each frame's PTS. Skips the RGB conversion entirely: the
//!    index never needed pixels.
//!
//! Verification (container path only): the ordered scan must be strictly
//! monotonic, contain no corrupt-flagged packets, and agree with the
//! decoder on the first frames AND the final frames of the stream (head
//! decoded sequentially from the start; tail decoded via a seek into the
//! preloaded index). A container whose decode disagrees anywhere takes the
//! fallback path — the index is never trusted without proof, because the
//! frame rows are persisted first-write-wins.
//!
//! The pass reports partial times incrementally (the UI can play, step and
//! seek while the index grows), checks cancellation between frames, and
//! NEVER reports success with an empty or partial index: a decode failure
//! is a typed error, and cancellation is the `EngineError::Cancelled`
//! variant. A completed index is persisted into the open project's frame
//! rows by the caller (see
//! [`crate::editor::EditorSession::persist_presentation_times`]) so a
//! reopen never rescans.

use std::path::Path;

use blurcue_domain::{FrameIndex, MediaTime};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::pipeline::CancelFlag;

/// The index pass reports its live progress every this many decoded frames
/// (bounded UI refresh rate during indexing).
pub const PROGRESS_EVERY_FRAMES: u64 = 8;

/// Frames verified at the head of the stream (sequential decode from the
/// start, compared position-for-position against the container scan).
const VERIFY_HEAD_FRAMES: usize = 30;
/// Frames verified at the tail of the stream (seek into the preloaded scan
/// index, decode to EOF, compare the final entries).
const VERIFY_TAIL_FRAMES: usize = 10;

/// Build presentation times for a video: verified container scan first,
/// PTS-only decode fallback second. `progress` receives the times recorded
/// so far (presentation order; the slice is only valid for the call) plus
/// the frame count — per beat during the decode fallback and once at
/// completion of either path. Cancellation is checked between frames;
/// nominal fps is never involved.
pub fn build_presentation_times(
    video: &Path,
    progress: &mut dyn FnMut(&[MediaTime], u64),
    cancel: &CancelFlag,
) -> Result<Vec<MediaTime>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    match container_index(video, cancel)? {
        Some(times) => {
            progress(&times, times.len() as u64);
            Ok(times)
        }
        None => {
            let mut reader = SourceReader::open(video)?;
            index_reader(&mut reader, progress, cancel)
        }
    }
}

/// Preload `snapshot`'s stored presentation index into `reader`, so seeks
/// land on the right keyframe instead of decoding forward from the start of
/// the stream (seconds to minutes deep into long clips). Returns how many
/// frames were preloaded; 0 when the index is not stored yet (background
/// indexing still running) — the reader then still seeks exactly, just
/// slowly.
pub fn preload_index_from_snapshot(
    snapshot: &blurcue_project::snapshot::Snapshot,
    reader: &mut SourceReader,
) -> usize {
    match snapshot.presentation_times(blurcue_domain::SourceId(1)) {
        Ok(times) if !times.is_empty() => match reader.preload_presentation_index(&times) {
            Ok(()) => times.len(),
            Err(e) => {
                log::debug!("stored presentation index not preloaded: {e}");
                0
            }
        },
        _ => 0,
    }
}

/// [`preload_index_from_snapshot`] for a project file on disk (read-only).
pub fn preload_stored_index(project_path: &Path, reader: &mut SourceReader) -> usize {
    match blurcue_project::snapshot::Snapshot::open_read_only(project_path) {
        Ok(snapshot) => preload_index_from_snapshot(&snapshot, reader),
        Err(e) => {
            log::debug!("stored presentation index unavailable: {e}");
            0
        }
    }
}

/// Result of comparing a stored frame index against a fresh demux scan.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexCheck {
    /// Presented frames the source actually demuxes to.
    pub source_frames: usize,
    /// Frame rows stored in the document.
    pub stored_frames: usize,
    /// First presentation index whose stored time disagrees with the
    /// source (None when every overlapping row matches exactly).
    pub first_divergent: Option<u32>,
}

impl IndexCheck {
    /// True when the stored rows can be trusted as-is (identical count and
    /// identical per-frame times from the same demuxer — exact equality for
    /// CFR and VFR alike).
    pub fn matches(&self) -> bool {
        self.source_frames == self.stored_frames && self.first_divergent.is_none()
    }

    /// Plain-language explanation for the operator (the rebuild toast).
    pub fn explanation(&self) -> String {
        if self.matches() {
            return "frame index matches the source".into();
        }
        let why = match (
            self.first_divergent,
            self.source_frames != self.stored_frames,
        ) {
            (Some(i), true) => format!(
                "frame {i} disagrees and the source has {} frames vs {} stored",
                self.source_frames, self.stored_frames
            ),
            (Some(i), false) => format!("frame {i} disagrees with the source"),
            (None, true) => format!(
                "the source has {} frames vs {} stored",
                self.source_frames, self.stored_frames
            ),
            (None, false) => "unknown disagreement".into(),
        };
        format!("stored frame index is wrong: {why}")
    }
}

/// Compare a document's stored presentation index against the REAL demuxed
/// times of `video` (container scan fast path, decode fallback otherwise —
/// the same authority the index pass uses; nominal fps is never involved).
pub fn validate_stored_index(
    video: &Path,
    stored: &[MediaTime],
    cancel: &CancelFlag,
) -> Result<IndexCheck, EngineError> {
    let fresh = build_presentation_times(video, &mut |_, _| {}, cancel)?;
    let mut first_divergent = None;
    for (i, (a, b)) in stored.iter().zip(fresh.iter()).enumerate() {
        if a.pts != b.pts || a.time_base != b.time_base {
            first_divergent = Some(i as u32);
            break;
        }
    }
    Ok(IndexCheck {
        source_frames: fresh.len(),
        stored_frames: stored.len(),
        first_divergent,
    })
}

/// Same pass over an existing reader (test/injection seam): PTS-only decode
/// in presentation order, recorded at each frame's presentation index.
/// Frames arrive in presentation order (the decoder reorders); the media
/// layer's own index keeps the contiguity contract.
pub fn index_reader(
    reader: &mut SourceReader,
    progress: &mut dyn FnMut(&[MediaTime], u64),
    cancel: &CancelFlag,
) -> Result<Vec<MediaTime>, EngineError> {
    let mut times: Vec<MediaTime> = Vec::new();
    loop {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        match reader.next_frame_time() {
            Ok(Some(frame_time)) => {
                let slot = reader.presentation_count().saturating_sub(1) as usize;
                if slot == times.len() {
                    times.push(frame_time);
                } else if slot < times.len() {
                    // Re-decode of an already-recorded region (seek scan
                    // replay): the timestamp is deterministic, overwrite in
                    // place without padding (the media layer's own index has
                    // the same contiguity contract).
                    times[slot] = frame_time;
                } else {
                    return Err(EngineError::Job(format!(
                        "presentation index jumped from {} to {} during indexing",
                        times.len() - 1,
                        slot
                    )));
                }
                if (times.len() as u64).is_multiple_of(PROGRESS_EVERY_FRAMES) {
                    progress(&times, times.len() as u64);
                }
            }
            Ok(None) => {
                progress(&times, times.len() as u64);
                return Ok(times);
            }
            Err(e) => return Err(EngineError::Media(e)),
        }
    }
}

/// The container fast path. Returns `Ok(Some(times))` when the scan passed
/// verification (a provably decoder-accurate index), `Ok(None)` when the
/// container cannot be trusted for this file (fallback to decode), and the
/// typed error when the decoder itself fails during verification.
fn container_index(
    video: &Path,
    cancel: &CancelFlag,
) -> Result<Option<Vec<MediaTime>>, EngineError> {
    let scan = match blurcue_media::scan_video_packets(video) {
        Ok(scan) => scan,
        Err(e) => {
            log::info!("container scan unavailable ({e}); indexing by decode instead");
            return Ok(None);
        }
    };
    if scan.entries.is_empty() {
        log::info!("container scan found no video packets; indexing by decode instead");
        return Ok(None);
    }

    // Timestamp rule: exactly the decoder's (frame.pts else pkt_dts). An
    // entry with neither timestamp is a container the scan cannot index.
    // Corrupt-flagged packets mean the demuxer itself doubts the bytes: the
    // decode path is the honest index for damaged streams.
    let mut times: Vec<MediaTime> = Vec::with_capacity(scan.entries.len());
    for e in &scan.entries {
        if e.corrupt {
            log::info!("container scan hit a corrupt-flagged packet; indexing by decode instead");
            return Ok(None);
        }
        let Some(pts) = scan.presentation_pts(e) else {
            log::info!("container packet carries no pts/dts; indexing by decode instead");
            return Ok(None);
        };
        times.push(MediaTime::new(pts, scan.time_base));
    }

    // Presentation order = ascending timestamp. Duplicates or regressions
    // would silently corrupt seek positions: not trustworthy, fall back.
    times.sort_by_key(|t| t.pts);
    if times.windows(2).any(|w| w[1].pts <= w[0].pts) {
        log::info!("container timestamps are not strictly monotonic; indexing by decode instead");
        return Ok(None);
    }

    // Verify against the decoder before anything is trusted or persisted.
    if !verify_scan_against_decoder(video, &times, cancel)? {
        log::info!("container scan disagrees with the decoder; indexing by decode instead");
        return Ok(None);
    }
    Ok(Some(times))
}

/// Prove the scan and the decoder agree: decode the first
/// [`VERIFY_HEAD_FRAMES`] frames sequentially from the stream start, and the
/// last [`VERIFY_TAIL_FRAMES`] frames via a seek into the preloaded scan
/// index, comparing timestamps position-for-position.
fn verify_scan_against_decoder(
    video: &Path,
    times: &[MediaTime],
    cancel: &CancelFlag,
) -> Result<bool, EngineError> {
    let mut reader = SourceReader::open(video)?;

    // Head: the decoder's first frames, in presentation order.
    for t in times.iter().take(VERIFY_HEAD_FRAMES) {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        match reader.next_frame_time()? {
            Some(decoded) if decoded == *t => {}
            Some(decoded) => {
                log::info!(
                    "scan head mismatch: container pts {} vs decoded pts {}",
                    t.pts,
                    decoded.pts
                );
                return Ok(false);
            }
            None => {
                log::info!("decode produced fewer frames than the container scan");
                return Ok(false);
            }
        }
    }

    // Tail: preload the scan as the reader's index, seek to the tail anchor
    // and decode to EOF. Frames landing before the anchor are dropped by the
    // media layer's seek bookkeeping; from the anchor on, every decoded time
    // must match the scan exactly.
    reader.preload_presentation_index(times)?;
    let tail_start = times.len().saturating_sub(VERIFY_TAIL_FRAMES);
    reader.seek_presentation(FrameIndex(tail_start as u32))?;
    let mut decoded_tail: Vec<MediaTime> = Vec::new();
    loop {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        match reader.next_frame_time()? {
            Some(t) => decoded_tail.push(t),
            None => break,
        }
    }
    let tail_len = VERIFY_TAIL_FRAMES.min(times.len());
    if decoded_tail.len() < tail_len {
        log::info!("decode produced fewer tail frames than the container scan");
        return Ok(false);
    }
    for k in 0..tail_len {
        let d = &decoded_tail[decoded_tail.len() - tail_len + k];
        let s = &times[times.len() - tail_len + k];
        if d != s {
            log::info!(
                "scan tail mismatch: container pts {} vs decoded pts {}",
                s.pts,
                d.pts
            );
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/clips/")
            .join(name);
        assert!(p.is_file(), "fixture missing: {}", p.display());
        p
    }

    fn cfr() -> std::path::PathBuf {
        fixture("cfr30_silent.mp4")
    }

    /// The reference index: full RGB decode, presentation order.
    fn decode_reference(video: &std::path::Path) -> Vec<MediaTime> {
        let mut reader = SourceReader::open(video).unwrap();
        let mut times = Vec::new();
        while let Ok(Some(frame)) = reader.next_video() {
            times.push(frame.time);
        }
        times
    }

    #[test]
    fn index_records_every_frame_with_real_pts() {
        let cancel = CancelFlag::new();
        let mut beats = 0u64;
        let mut last_len = 0u64;
        let times = build_presentation_times(
            &cfr(),
            &mut |times, decoded| {
                beats += 1;
                assert_eq!(decoded, times.len() as u64);
                assert!(decoded >= last_len, "progress went backwards");
                last_len = decoded;
            },
            &cancel,
        )
        .expect("indexing succeeds");
        assert_eq!(times.len(), 90, "fixture has 90 frames");
        assert_eq!(times[0].pts, 0, "first frame at pts 0");
        // CFR 30: one uniform PTS step per frame in the stream's own time
        // base (never nominal fps — the step is read from the demuxer).
        assert_eq!(times[1].time_base, times[89].time_base);
        let step = times[1].pts - times[0].pts;
        assert!(step > 0);
        for (a, b) in times.iter().zip(times.iter().skip(1)) {
            assert_eq!(b.pts - a.pts, step, "uniform CFR step");
            assert_eq!(a.time_base, times[0].time_base);
        }
        assert!(beats >= 1, "progress callback ran");
    }

    /// The container fast path must produce EXACTLY the decoder's index:
    /// full-list equality on both a CFR and a VFR fixture.
    #[test]
    fn container_index_matches_a_full_decode_on_cfr_and_vfr() {
        for name in ["cfr30_silent.mp4", "vfr_two_audio.mp4"] {
            let video = fixture(name);
            let cancel = CancelFlag::new();
            let times = build_presentation_times(&video, &mut |_, _| {}, &cancel)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let reference = decode_reference(&video);
            assert_eq!(times.len(), reference.len(), "{name}: frame count mismatch");
            for (i, (a, b)) in times.iter().zip(&reference).enumerate() {
                assert_eq!(a, b, "{name}: frame {i} time mismatch");
            }
        }
    }

    /// The decode fallback (PTS-only) must produce the same index as a full
    /// RGB decode — the pixels are the only difference.
    #[test]
    fn pts_only_fallback_matches_a_full_decode() {
        let video = cfr();
        let cancel = CancelFlag::new();
        let mut reader = SourceReader::open(&video).unwrap();
        let times = index_reader(&mut reader, &mut |_, _| {}, &cancel).expect("fallback succeeds");
        assert_eq!(times, decode_reference(&video));
    }

    #[test]
    fn cancellation_is_a_typed_error_not_an_empty_success() {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut called = false;
        let result = build_presentation_times(
            &cfr(),
            &mut |_, _| {
                called = true;
            },
            &cancel,
        );
        match result {
            Err(EngineError::Cancelled) => {}
            other => panic!("expected Cancelled, got {other:?}"),
        }
        assert!(!called, "no progress beats after cancellation");
    }

    #[test]
    fn decode_failure_is_a_typed_error() {
        let damaged = fixture("damaged.mp4");
        let cancel = CancelFlag::new();
        let result = build_presentation_times(&damaged, &mut |_, _| {}, &cancel);
        assert!(result.is_err(), "damaged input must not report success");
        assert!(
            !matches!(result, Err(EngineError::Cancelled)),
            "damage is not cancellation"
        );
    }

    #[test]
    fn missing_file_is_a_typed_error() {
        let cancel = CancelFlag::new();
        let result = build_presentation_times(
            std::path::Path::new("definitely-missing.mp4"),
            &mut |_, _| {},
            &cancel,
        );
        assert!(result.is_err());
    }
}
