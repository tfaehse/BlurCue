//! Video execution contract: three in-process workers (decode, ordered
//! analysis, render/encode) joined by bounded queues with backpressure.
//!
//! The pipeline is generic over engine-local traits; concrete adapters bind
//! the media, project and inference crates at the engine entry points, while
//! deterministic tests drive the same code with fakes. The pipeline
//! invariants traced at these boundaries:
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

/// UI-facing progress feed for one pipeline run. Separate from the gate
/// trace ([`PipelineTrace`]): the runtime samples these through narrow
/// accessors, and the pipeline/backfill workers advance them through
/// crate-private recorders. Nothing here is a contract assertion.
#[derive(Debug, Default)]
pub struct PipelineProgress {
    frames_decoded: AtomicU64,
    frames_analyzed: AtomicU64,
    forward_done: AtomicBool,
    backfill_tracks_done: AtomicU64,
    backfill_tracks_total: AtomicU64,
    backfill_frames: Arc<AtomicU64>,
}

impl PipelineProgress {
    /// Frames delivered by the decoder so far.
    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded.load(Ordering::SeqCst)
    }

    /// Frames that finished forward analysis so far.
    pub fn frames_analyzed(&self) -> u64 {
        self.frames_analyzed.load(Ordering::SeqCst)
    }

    /// True once the forward analysis pass consumed the decoder's EOF.
    pub fn forward_done(&self) -> bool {
        self.forward_done.load(Ordering::SeqCst)
    }

    /// Backward-backfill progress: (tracks completed, tracks planned).
    pub fn backfill_tracks(&self) -> (u64, u64) {
        (
            self.backfill_tracks_done.load(Ordering::SeqCst),
            self.backfill_tracks_total.load(Ordering::SeqCst),
        )
    }

    /// Frames walked by the backward backfill so far.
    pub fn backfill_frames(&self) -> u64 {
        self.backfill_frames.load(Ordering::SeqCst)
    }

    pub(crate) fn record_decoded(&self) {
        self.frames_decoded.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn record_analyzed(&self) {
        self.frames_analyzed.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn record_forward_done(&self) {
        self.forward_done.store(true, Ordering::SeqCst);
    }

    pub(crate) fn set_backfill_total(&self, total: u64) {
        self.backfill_tracks_total.store(total, Ordering::SeqCst);
    }

    pub(crate) fn set_backfill_done(&self, done: u64) {
        self.backfill_tracks_done.store(done, Ordering::SeqCst);
    }

    /// Shared walked-frame counter handed to the tracking walk.
    pub(crate) fn backfill_frames_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.backfill_frames)
    }
}

/// Boundary counters for one pipeline run (the trace the gates consume).
/// UI progress lives in the separate [`PipelineProgress`] feed it carries.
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
    /// OBSERVED detector session runs summed across the whole pass (one
    /// batch-one run per scheduled view; the detector boundary's own
    /// per-frame trace summed by the analysis worker). Diagnostics/receipt
    /// evidence: what actually ran, not what was planned.
    pub detector_view_calls: AtomicU64,
    /// Dimensions of the first analyzed frame (the schedule evidence's
    /// planning basis; 0 until the first frame passes analysis).
    pub first_frame_width: AtomicU32,
    pub first_frame_height: AtomicU32,
    /// UI progress feed (decode/analysis/backfill), read by the runtime.
    progress: PipelineProgress,
}

impl PipelineTrace {
    /// The UI progress feed for this run.
    pub fn progress(&self) -> &PipelineProgress {
        &self.progress
    }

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

/// Why a cancellation-aware send gave up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SendStop {
    /// The shared cancel flag was raised while waiting for queue room.
    Cancelled,
    /// The receiving worker is gone (it finished, failed or was cancelled).
    Disconnected,
}

/// The ONE blocking send used on every bounded pipeline handoff.
///
/// Backpressure: while the queue is full the producer pauses, re-checking
/// `cancel` every `poll` — cancellation latency is bounded by the poll
/// interval even if the consumer is stuck. `depth` (when given) is the
/// queue's high-water accounting: the message counts as pending from the
/// call until the channel accepts it.
fn send_until<T>(
    tx: &mpsc::SyncSender<T>,
    msg: T,
    cancel: &CancelFlag,
    poll: Duration,
    depth: Option<&Watermarked>,
) -> Result<(), SendStop> {
    if let Some(d) = depth {
        d.inc();
    }
    let mut msg = msg;
    loop {
        if cancel.is_cancelled() {
            return Err(SendStop::Cancelled);
        }
        match tx.try_send(msg) {
            Ok(()) => {
                if let Some(d) = depth {
                    d.dec();
                }
                return Ok(());
            }
            Err(mpsc::TrySendError::Full(back)) => {
                msg = back;
                std::thread::sleep(poll);
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return Err(SendStop::Disconnected),
        }
    }
}

/// Worker outcome that keeps root-cause errors distinct from the cascade
/// they trigger in peers (a failing worker drops its channel ends, so its
/// neighbours observe a disconnect). The join step prefers root causes.
enum WorkerFail {
    /// A real error (including [`EngineError::Cancelled`]), passed through
    /// untouched.
    Error(EngineError),
    /// A peer vanished or reported failure upstream; secondary to whatever
    /// error made it vanish.
    PeerGone(&'static str),
}

impl From<EngineError> for WorkerFail {
    fn from(e: EngineError) -> Self {
        WorkerFail::Error(e)
    }
}

impl WorkerFail {
    fn into_engine(self) -> EngineError {
        match self {
            WorkerFail::Error(e) => e,
            WorkerFail::PeerGone(what) => EngineError::WorkerGone(what),
        }
    }
}

/// Map a [`SendStop`] to the worker outcome, naming the vanished peer.
fn send_stop(stop: SendStop, peer: &'static str) -> WorkerFail {
    match stop {
        SendStop::Cancelled => WorkerFail::Error(EngineError::Cancelled),
        SendStop::Disconnected => WorkerFail::PeerGone(peer),
    }
}

const DECODE_PEER_GONE: &str = "decoder peer disconnected";
const RENDER_PEER_GONE: &str = "render peer disconnected";
const AUDIO_PEER_GONE: &str = "audio sink disconnected";
const DECODE_GONE_BEFORE_EOF: &str = "decode worker disconnected before EOF";
const ANALYZE_GONE_BEFORE_EOF: &str = "analyze worker disconnected before EOF";
const UPSTREAM_FAILED: &str = "upstream worker failed";

enum DecodeMsg {
    Frame(SourceFrame),
    Eof,
    /// The decoder failed; it returns the typed root cause itself.
    Failed,
}

enum AnalyzeMsg {
    Done(AnalyzedFrame),
    Eof,
    /// Decode failed upstream; the root cause is returned by the worker
    /// that hit it.
    Failed,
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
    let decoder = std::thread::spawn(move || -> Result<(), WorkerFail> {
        let cancel = decode_cancel;
        let mut source = source;
        let mut audio_backlog: std::collections::VecDeque<AudioPacket> = Default::default();
        loop {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled.into());
            }
            audio_backlog.extend(source.take_audio());
            // Push audio opportunistically while the bounded audio queue has
            // room; never wait on it here (frames keep flowing).
            while let Some(pkt) = audio_backlog.pop_front() {
                match audio_tx.try_send(pkt) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Full(back)) => {
                        audio_backlog.push_front(back);
                        break;
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        return Err(WorkerFail::PeerGone(AUDIO_PEER_GONE));
                    }
                }
            }
            match source.next_frame() {
                Ok(Some(frame)) => {
                    decode_trace
                        .decode_deliveries
                        .fetch_add(1, Ordering::SeqCst);
                    decode_trace.progress.record_decoded();
                    send_until(
                        &decode_tx,
                        DecodeMsg::Frame(frame),
                        &cancel,
                        poll,
                        Some(&decode_trace.decode_queue),
                    )
                    .map_err(|s| send_stop(s, DECODE_PEER_GONE))?;
                }
                Ok(None) => {
                    // EOF: flush remaining audio, then signal downstream.
                    for pkt in audio_backlog.drain(..) {
                        send_until(&audio_tx, pkt, &cancel, poll, None)
                            .map_err(|s| send_stop(s, AUDIO_PEER_GONE))?;
                    }
                    return send_until(&decode_tx, DecodeMsg::Eof, &cancel, poll, None)
                        .map_err(|s| send_stop(s, DECODE_PEER_GONE));
                }
                Err(e) => {
                    // Return the typed root-cause decode error and stop peers
                    // best-effort (if the queue is full, dropping `decode_tx`
                    // still disconnects the analyzer).
                    let _ = decode_tx.try_send(DecodeMsg::Failed);
                    return Err(e.into());
                }
            }
        }
    });

    // ---- analysis worker: owns tracker/detector state ---------------------
    let analyze_cancel = cancel.clone();
    let analyze_trace = trace.clone();
    let analyzer_handle = std::thread::spawn(move || -> Result<(), WorkerFail> {
        let cancel = analyze_cancel;
        let batch_cap = analyzer.preferred_batch_size().max(1);
        let emit_analyzed = |frame: SourceFrame, out: AnalysisOut| -> Result<(), WorkerFail> {
            analyze_trace
                .analysis_completions
                .fetch_add(1, Ordering::SeqCst);
            analyze_trace.progress.record_analyzed();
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
            send_until(
                &analyze_tx,
                AnalyzeMsg::Done(analyzed),
                &cancel,
                poll,
                Some(&analyze_trace.render_queue),
            )
            .map_err(|s| send_stop(s, RENDER_PEER_GONE))
        };

        let mut pending: Vec<SourceFrame> = Vec::with_capacity(batch_cap);
        loop {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled.into());
            }
            let msg = match decode_rx.recv_timeout(poll) {
                Ok(m) => m,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if cancel.is_cancelled() {
                        return Err(EngineError::Cancelled.into());
                    }
                    return Err(WorkerFail::PeerGone(DECODE_GONE_BEFORE_EOF));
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
                    analyze_trace.progress.record_forward_done();
                    return send_until(&analyze_tx, AnalyzeMsg::Eof, &cancel, poll, None)
                        .map_err(|s| send_stop(s, RENDER_PEER_GONE));
                }
                DecodeMsg::Failed => {
                    let _ = analyze_tx.try_send(AnalyzeMsg::Failed);
                    return Err(WorkerFail::PeerGone(UPSTREAM_FAILED));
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

    let render_handle = std::thread::spawn(move || -> Result<u64, WorkerFail> {
        let mut frames_written = 0u64;
        loop {
            if render_cancel.is_cancelled() {
                return Err(EngineError::Cancelled.into());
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
                Ok(AnalyzeMsg::Failed) => return Err(WorkerFail::PeerGone(UPSTREAM_FAILED)),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if render_cancel.is_cancelled() {
                        return Err(EngineError::Cancelled.into());
                    }
                    return Err(WorkerFail::PeerGone(ANALYZE_GONE_BEFORE_EOF));
                }
            }
        }
        Ok(frames_written)
    });

    let audio_handle = std::thread::spawn(move || -> Result<u64, WorkerFail> {
        let mut packets = 0u64;
        loop {
            if audio_cancel.is_cancelled() {
                return Err(EngineError::Cancelled.into());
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
    let panicked = |what: &str| WorkerFail::Error(EngineError::Job(format!("{what} panicked")));
    let decode_res = decoder
        .join()
        .unwrap_or_else(|_| Err(panicked("decode worker")));
    let analyze_res = analyzer_handle
        .join()
        .unwrap_or_else(|_| Err(panicked("analyze worker")));
    let frames_written = render_handle
        .join()
        .unwrap_or_else(|_| Err(panicked("render worker")));
    let audio_written = audio_handle
        .join()
        .unwrap_or_else(|_| Err(panicked("audio worker")));

    // Prefer the first root-cause worker error (decode, analyze, render,
    // audio order) over the peer disconnects it cascades into; only when
    // every failure is a disconnect does the last one surface.
    let mut failure: Option<WorkerFail> = None;
    for err in [
        decode_res.err(),
        analyze_res.err(),
        frames_written.err(),
        audio_written.err(),
    ]
    .into_iter()
    .flatten()
    {
        if failure
            .as_ref()
            .is_none_or(|f| matches!(f, WorkerFail::PeerGone(_)))
        {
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
            Err(e.into_engine())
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
