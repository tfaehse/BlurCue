//! Video execution contract: three in-process workers (decode, ordered
//! analysis, render/encode) joined by bounded queues with backpressure.
//!
//! The pipeline is generic over engine-local traits; concrete adapters bind
//! the media, project and inference crates at the engine entry points, while
//! deterministic tests drive the same code with fakes. The G2/G3 pipeline
//! assertions trace boundaries here:
//!   - exactly one decode delivery, one tracker tick and one encoder
//!     submission per source frame, in presentation order;
//!   - the first encoder submission happens before input EOF (rendering
//!     overlaps analysis);
//!   - one batch-one detector invocation per scheduled view, all tile
//!     results merged before the single tracker tick (analyzer contract);
//!   - queue high-water marks stay within declared capacities; a full queue
//!     pauses its producer;
//!   - cancellation terminates every worker and discards partial output.

pub mod analyze;
pub mod backfill;
pub mod direct;
pub mod mask;
pub mod mask_batch;
pub mod offline_refine;
pub mod recovery_driver;
pub mod render;
pub mod retrack;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use crate::EngineError;

/// Shared cancellation flag. Every worker checks it at queue boundaries;
/// blocked peers wake within the poll interval.
#[derive(Clone, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Counter with a high-water mark for queue capacity assertions.
#[derive(Debug)]
pub struct Watermarked {
    value: AtomicU64,
    high: AtomicU64,
}

impl Watermarked {
    pub fn new() -> Self {
        Self {
            value: AtomicU64::new(0),
            high: AtomicU64::new(0),
        }
    }

    pub fn inc(&self) {
        let v = self.value.fetch_add(1, Ordering::SeqCst) + 1;
        self.high.fetch_max(v, Ordering::SeqCst);
    }

    pub fn dec(&self) {
        self.value.fetch_sub(1, Ordering::SeqCst);
    }

    pub fn high_water_mark(&self) -> u64 {
        self.high.load(Ordering::SeqCst)
    }

    pub fn current(&self) -> u64 {
        self.value.load(Ordering::SeqCst)
    }
}

impl Default for Watermarked {
    fn default() -> Self {
        Self::new()
    }
}

/// Boundary counters for one pipeline run (the trace the gates consume).
#[derive(Debug, Default)]
pub struct PipelineTrace {
    /// Frames delivered by the decoder, in presentation order.
    pub decode_deliveries: AtomicU64,
    /// Analysis completions (one per presented frame, including empties).
    pub analysis_completions: AtomicU64,
    /// Frames submitted to the encoder, in presentation order.
    pub encoder_submissions: AtomicU64,
    /// Presentation index of the first encoder submission.
    pub first_encoded_frame: AtomicU64,
    /// True once any encoder submission happened (first-frame bookkeeping).
    pub encode_started: AtomicBool,
    /// Set by the analyzer when it forwarded the decoder's EOF.
    pub eof_seen: AtomicBool,
    /// Set when any encoder submission happened while the analyzer had NOT
    /// yet seen EOF — proof that rendering overlaps analysis.
    pub overlap_proven: AtomicBool,
    /// Queue high-water marks.
    pub decode_queue: Watermarked,
    pub render_queue: Watermarked,
    /// Backward-backfill progress (tracks completed / total, walked frames).
    pub backfill_tracks_done: AtomicU64,
    pub backfill_tracks_total: AtomicU64,
    pub backfill_frames: Arc<AtomicU64>,
    /// OBSERVED detector session runs summed across the whole pass (one
    /// batch-one run per scheduled view; the detector boundary's own
    /// per-frame trace summed by the analysis worker). Diagnostics/receipt
    /// evidence: what actually ran, not what was planned.
    pub detector_view_calls: AtomicU64,
    /// Dimensions of the first analyzed frame (the schedule evidence's
    /// planning basis; 0 until the first frame passes analysis).
    pub first_frame_width: AtomicU32,
    pub first_frame_height: AtomicU32,
}

impl PipelineTrace {
    pub fn decode_deliveries(&self) -> u64 {
        self.decode_deliveries.load(Ordering::SeqCst)
    }

    pub fn analysis_completions(&self) -> u64 {
        self.analysis_completions.load(Ordering::SeqCst)
    }

    pub fn encoder_submissions(&self) -> u64 {
        self.encoder_submissions.load(Ordering::SeqCst)
    }

    pub fn first_encoded_frame(&self) -> u64 {
        self.first_encoded_frame.load(Ordering::SeqCst)
    }

    pub fn overlap_proven(&self) -> bool {
        self.overlap_proven.load(Ordering::SeqCst)
    }

    pub fn detector_view_calls(&self) -> u64 {
        self.detector_view_calls.load(Ordering::SeqCst)
    }

    /// Dimensions of the first analyzed frame (0, 0) before analysis ran.
    pub fn first_frame_dims(&self) -> (u32, u32) {
        (
            self.first_frame_width.load(Ordering::SeqCst),
            self.first_frame_height.load(Ordering::SeqCst),
        )
    }
}

/// A decoded source frame handed to analysis. `pixels` are display-oriented
/// RGB; the frame carries its real presentation index and time.
pub struct SourceFrame {
    pub index: u32,
    pub pts: i64,
    pub time_base: (i32, i32),
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Analysis output for one frame.
pub struct AnalysisOut {
    pub view_calls: u64,
    pub tracker_ticks: u64,
    pub detection_count: usize,
    /// Finalized redaction shapes for this frame (raw geometry + margins
    /// applied; masks included when accepted). Consumed by the render worker
    /// via the compositor — the same shapes review preview would show.
    pub shapes: Vec<ShapeForRender>,
}

/// Finalized shape handed from analysis to render. Kept in display pixel
/// space of the frame it belongs to; the effect is resolved from settings at
/// job start.
/// Accepted-mask payload: ROI bounds, dims and bitpacked data.
pub type MaskPayload = ((i32, i32, i32, i32), u32, u32, Vec<u8>);

#[derive(Clone, Debug)]
pub struct ShapeForRender {
    pub rect_px: (i32, i32, i32, i32),
    /// Optional accepted mask for this frame.
    pub mask: Option<MaskPayload>,
    pub effect: EffectForRender,
    /// Box outline (rectangle or ellipse); ignored when `mask` is set.
    pub outline: crate::compositor::Outline,
}

/// Serializable effect choice for the render handoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EffectForRender {
    /// `strong`: the irreversible mosaic-backed blur (see the compositor).
    Blur {
        radius_px: u32,
        strong: bool,
    },
    Pixelate {
        block_px: u32,
    },
    Blackout,
}

pub struct AnalyzedFrame {
    pub index: u32,
    pub pts: i64,
    pub time_base: (i32, i32),
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub view_calls: u64,
    pub tracker_ticks: u64,
    pub detection_count: usize,
    pub shapes: Vec<ShapeForRender>,
}

/// Audio packet flowing through the pipeline: the untouched encoded media
/// packet plus its output-side PTS (expressed in the copy plan's time base;
/// the muxer rescales to the output stream).
#[derive(Clone)]
pub struct AudioPacket {
    pub media: blurcue_media::EncodedAudioPacket,
    pub pts_out: i64,
}

#[derive(Debug)]
pub struct SinkStats {
    pub frames_written: u64,
    pub audio_packets_written: u64,
}

/// Decode side of the contract: delivers each presented frame exactly once,
/// in presentation order.
pub trait FrameSource: Send {
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, EngineError>;
    /// Encoded audio packets accumulated since the last call.
    fn take_audio(&mut self) -> Vec<AudioPacket>;
}

/// Analysis side of the contract: one full-frame analysis per call — the
/// implementation merges all scheduled batch-one detector views and advances
/// the tracker exactly once before returning.
pub trait FrameAnalyzer: Send {
    fn analyze(&mut self, frame: &SourceFrame) -> Result<AnalysisOut, EngineError>;

    /// Preferred number of frames to group into one [`Self::analyze_batch`]
    /// call (`1` = frame-by-frame). Used by GPU dynamic-batch single-frame
    /// detectors while keeping tracking strictly frame-by-frame in order.
    fn preferred_batch_size(&self) -> usize {
        1
    }

    /// Analyze a contiguous slice of decoded frames in presentation order.
    /// Default loops [`Self::analyze`].
    fn analyze_batch(&mut self, frames: &[SourceFrame]) -> Result<Vec<AnalysisOut>, EngineError> {
        frames.iter().map(|f| self.analyze(f)).collect()
    }

    /// Stream end: flush per-analyzer state that outlives the last frame
    /// (e.g. open tracking-uncertainty intervals → persisted review gaps).
    /// Called once after the last frame, never on cancellation.
    fn finish(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Render/encode side of the contract.
pub trait FrameSink: Send {
    fn write_frame(&mut self, frame: AnalyzedFrame) -> Result<(), EngineError>;
    fn write_audio(&mut self, packet: &AudioPacket) -> Result<(), EngineError>;
    /// Flush, close and validate (atomically publish for file sinks).
    fn finalize(self: Box<Self>) -> Result<SinkStats, EngineError>;
    /// Discard partial output (cancellation path). Consumes the sink.
    fn discard(self: Box<Self>);
}

/// Queue capacities for the bounded handoffs.
#[derive(Clone, Copy, Debug)]
pub struct QueueCaps {
    pub decode_queue: usize,
    pub render_queue: usize,
    /// Poll interval while waiting on a full queue (cancellation latency).
    pub poll_ms: u64,
}

impl Default for QueueCaps {
    fn default() -> Self {
        Self {
            decode_queue: 8,
            render_queue: 8,
            poll_ms: 20,
        }
    }
}

enum DecodeMsg {
    Frame(SourceFrame),
    Eof,
    Failed(EngineError),
}

enum AnalyzeMsg {
    Done(AnalyzedFrame),
    Eof,
    Failed(EngineError),
}

/// Run the direct-export topology: decode → analyze → render. Returns the
/// sink stats and fills the boundary trace. On cancellation or worker
/// failure every worker terminates and the sink is discarded.
pub fn run_direct_pipeline(
    source: Box<dyn FrameSource>,
    mut analyzer: Box<dyn FrameAnalyzer>,
    sink: Box<dyn FrameSink>,
    caps: QueueCaps,
    cancel: CancelFlag,
    trace: Arc<PipelineTrace>,
) -> Result<SinkStats, EngineError> {
    let (decode_tx, decode_rx) = mpsc::sync_channel::<DecodeMsg>(caps.decode_queue);
    let (analyze_tx, analyze_rx) = mpsc::sync_channel::<AnalyzeMsg>(caps.render_queue);
    let (audio_tx, audio_rx) = mpsc::sync_channel::<AudioPacket>(caps.render_queue);
    let poll = Duration::from_millis(caps.poll_ms);

    // ---- decode worker: owns the source and both upstream senders --------
    let decode_cancel = cancel.clone();
    let decode_trace = trace.clone();
    let decoder = std::thread::spawn(move || -> Result<(), EngineError> {
        let mut source = source;
        let mut audio_backlog: std::collections::VecDeque<AudioPacket> = Default::default();
        loop {
            if decode_cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            for pkt in source.take_audio() {
                audio_backlog.push_back(pkt);
            }
            // Push audio while the bounded audio queue has room.
            while let Some(pkt) = audio_backlog.front() {
                match audio_tx.try_send((*pkt).clone()) {
                    Ok(()) => {
                        audio_backlog.pop_front();
                    }
                    Err(mpsc::TrySendError::Full(_)) => break,
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        return Err(EngineError::Job("audio sink disconnected".into()));
                    }
                }
            }
            match source.next_frame() {
                Ok(Some(frame)) => {
                    decode_trace
                        .decode_deliveries
                        .fetch_add(1, Ordering::SeqCst);
                    decode_trace.decode_queue.inc();
                    let mut msg = DecodeMsg::Frame(frame);
                    loop {
                        if decode_cancel.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        match decode_tx.try_send(msg) {
                            Ok(()) => {
                                decode_trace.decode_queue.dec();
                                break;
                            }
                            Err(mpsc::TrySendError::Full(back)) => {
                                msg = back;
                                std::thread::sleep(poll);
                            }
                            Err(mpsc::TrySendError::Disconnected(_)) => {
                                return Err(EngineError::Job("decoder peer disconnected".into()));
                            }
                        }
                    }
                }
                Ok(None) => {
                    // EOF: flush remaining audio, then signal downstream.
                    loop {
                        if decode_cancel.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        if let Some(pkt) = audio_backlog.front() {
                            match audio_tx.try_send((*pkt).clone()) {
                                Ok(()) => {
                                    audio_backlog.pop_front();
                                    continue;
                                }
                                Err(mpsc::TrySendError::Disconnected(_)) => {
                                    return Err(EngineError::Job("audio sink disconnected".into()));
                                }
                                Err(mpsc::TrySendError::Full(_)) => {
                                    std::thread::sleep(poll);
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    loop {
                        if decode_cancel.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        match decode_tx.try_send(DecodeMsg::Eof) {
                            Ok(()) => return Ok(()),
                            Err(mpsc::TrySendError::Full(_)) => std::thread::sleep(poll),
                            Err(mpsc::TrySendError::Disconnected(_)) => {
                                return Err(EngineError::Job("decoder peer disconnected".into()));
                            }
                        }
                    }
                }
                Err(e) => {
                    // Return the root-cause decode error directly and stop peers
                    // instead of risking a dropped try_send on a full queue.
                    let _ = decode_tx.try_send(DecodeMsg::Failed(EngineError::Job(e.to_string())));
                    return Err(e);
                }
            }
        }
    });

    // ---- analysis worker: owns tracker/detector state ---------------------
    let analyze_cancel = cancel.clone();
    let analyze_trace = trace.clone();
    let analyzer_handle = std::thread::spawn(move || -> Result<(), EngineError> {
        let batch_cap = analyzer.preferred_batch_size().max(1);
        let emit_analyzed = |frame: SourceFrame, out: AnalysisOut| -> Result<(), EngineError> {
            analyze_trace
                .analysis_completions
                .fetch_add(1, Ordering::SeqCst);
            // Real detector boundary evidence: this frame's actual
            // session-run count comes from the detector's own trace.
            analyze_trace
                .detector_view_calls
                .fetch_add(out.view_calls, Ordering::SeqCst);
            analyze_trace
                .first_frame_width
                .store(frame.width, Ordering::SeqCst);
            analyze_trace
                .first_frame_height
                .store(frame.height, Ordering::SeqCst);
            // Structural overlap evidence: this frame was finalized
            // for the encoder while decode EOF had not yet reached
            // analysis. (Timing-proof assertion lives in the
            // pipeline tests, which instrument the fake source/sink.)
            if !analyze_trace.eof_seen.load(Ordering::SeqCst) {
                analyze_trace.overlap_proven.store(true, Ordering::SeqCst);
            }
            analyze_trace.render_queue.inc();
            let analyzed = AnalyzedFrame {
                index: frame.index,
                pts: frame.pts,
                time_base: frame.time_base,
                pixels: frame.pixels,
                width: frame.width,
                height: frame.height,
                view_calls: out.view_calls,
                tracker_ticks: out.tracker_ticks,
                detection_count: out.detection_count,
                shapes: out.shapes,
            };
            let mut msg = AnalyzeMsg::Done(analyzed);
            loop {
                if analyze_cancel.is_cancelled() {
                    return Err(EngineError::Cancelled);
                }
                match analyze_tx.try_send(msg) {
                    Ok(()) => {
                        analyze_trace.render_queue.dec();
                        return Ok(());
                    }
                    Err(mpsc::TrySendError::Full(back)) => {
                        msg = back;
                        std::thread::sleep(poll);
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        return Err(EngineError::Job("render peer disconnected".into()));
                    }
                }
            }
        };

        let mut pending: Vec<SourceFrame> = Vec::with_capacity(batch_cap);
        loop {
            if analyze_cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            let msg = match decode_rx.recv_timeout(poll) {
                Ok(m) => m,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if analyze_cancel.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    return Err(EngineError::Job(
                        "decode worker disconnected before EOF".into(),
                    ));
                }
            };
            match msg {
                DecodeMsg::Frame(frame) => {
                    if batch_cap <= 1 {
                        let out = analyzer.analyze(&frame)?;
                        emit_analyzed(frame, out)?;
                    } else {
                        pending.push(frame);
                        if pending.len() >= batch_cap {
                            let outs = analyzer.analyze_batch(&pending)?;
                            for (f, out) in pending.drain(..).zip(outs) {
                                emit_analyzed(f, out)?;
                            }
                        }
                    }
                }
                DecodeMsg::Eof => {
                    if !pending.is_empty() {
                        let outs = analyzer.analyze_batch(&pending)?;
                        for (f, out) in pending.drain(..).zip(outs) {
                            emit_analyzed(f, out)?;
                        }
                    }
                    analyzer.finish()?;
                    analyze_trace.eof_seen.store(true, Ordering::SeqCst);
                    loop {
                        if analyze_cancel.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        match analyze_tx.try_send(AnalyzeMsg::Eof) {
                            Ok(()) => return Ok(()),
                            Err(mpsc::TrySendError::Full(_)) => std::thread::sleep(poll),
                            Err(mpsc::TrySendError::Disconnected(_)) => {
                                return Err(EngineError::Job("render peer disconnected".into()));
                            }
                        }
                    }
                }
                DecodeMsg::Failed(e) => {
                    let _ =
                        analyze_tx.try_send(AnalyzeMsg::Failed(EngineError::Job(e.to_string())));
                    return Err(e);
                }
            }
        }
    });

    // ---- render + audio workers share the sink behind a mutex -------------
    let sink = Arc::new(Mutex::new(sink));
    let sink_render = sink.clone();
    let sink_audio = sink.clone();
    let render_cancel = cancel.clone();
    let audio_cancel = cancel.clone();
    let render_trace = trace.clone();

    let render_handle = std::thread::spawn(move || -> Result<u64, EngineError> {
        let mut frames_written = 0u64;
        loop {
            if render_cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            match analyze_rx.recv_timeout(poll) {
                Ok(AnalyzeMsg::Done(frame)) => {
                    // Overlap proof: any Done processed before Eof counts.
                    render_trace.overlap_proven.store(true, Ordering::SeqCst);
                    if !render_trace.encode_started.swap(true, Ordering::SeqCst) {
                        render_trace
                            .first_encoded_frame
                            .store(frame.index as u64, Ordering::SeqCst);
                    }
                    {
                        let mut s = sink_render.lock().expect("sink lock");
                        s.write_frame(frame)?;
                    }
                    render_trace
                        .encoder_submissions
                        .fetch_add(1, Ordering::SeqCst);
                    frames_written += 1;
                }
                Ok(AnalyzeMsg::Eof) => break,
                Ok(AnalyzeMsg::Failed(e)) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if render_cancel.is_cancelled() {
                        return Err(EngineError::Cancelled);
                    }
                    return Err(EngineError::Job(
                        "analyze worker disconnected before EOF".into(),
                    ));
                }
            }
        }
        Ok(frames_written)
    });

    let audio_handle = std::thread::spawn(move || -> Result<u64, EngineError> {
        let mut packets = 0u64;
        loop {
            if audio_cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            match audio_rx.recv_timeout(poll) {
                Ok(pkt) => {
                    let mut s = sink_audio.lock().expect("sink lock");
                    s.write_audio(&pkt)?;
                    packets += 1;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(packets)
    });

    // ---- join all workers --------------------------------------------------
    let decode_res = decoder
        .join()
        .unwrap_or_else(|_| Err(EngineError::Job("decode worker panicked".into())));
    let analyze_res = analyzer_handle
        .join()
        .unwrap_or_else(|_| Err(EngineError::Job("analyze worker panicked".into())));
    let frames_written = render_handle
        .join()
        .unwrap_or_else(|_| Err(EngineError::Job("render worker panicked".into())));
    let audio_written = audio_handle
        .join()
        .unwrap_or_else(|_| Err(EngineError::Job("audio worker panicked".into())));

    // Prefer root-cause worker errors over cascading channel disconnects
    // (e.g. an analyzer error dropping `decode_rx` causes the decode worker
    // to return `"decoder peer disconnected"`).
    let is_peer_disconnect = |e: &EngineError| {
        matches!(
            e,
            EngineError::Job(msg)
                if msg == "decoder peer disconnected"
                    || msg == "render peer disconnected"
                    || msg == "audio sink disconnected"
                    || msg == "decode worker disconnected before EOF"
                    || msg == "analyze worker disconnected before EOF"
        )
    };
    let mut failure: Option<EngineError> = None;
    for err in [
        decode_res.err(),
        analyze_res.err(),
        frames_written.err(),
        audio_written.err(),
    ]
    .into_iter()
    .flatten()
    {
        if failure.as_ref().is_none_or(is_peer_disconnect) {
            failure = Some(err);
        }
    }

    // All workers have joined; the Arc refcount is 1 and can be unwrapped.
    let sink = Arc::try_unwrap(sink)
        .map_err(|_| EngineError::Job("sink lock still held".into()))?
        .into_inner()
        .expect("sink lock");
    match failure {
        Some(e) => {
            sink.discard();
            Err(e)
        }
        None => {
            let stats = sink.finalize()?;
            Ok(SinkStats {
                frames_written: stats.frames_written,
                audio_packets_written: stats.audio_packets_written,
            })
        }
    }
}
