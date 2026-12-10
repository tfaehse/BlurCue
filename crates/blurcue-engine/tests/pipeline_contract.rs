//! Pipeline contract tests: drive the generic three-worker topology with
//! deterministic fakes and assert the per-frame boundary invariants
//! (one decode, one tracker tick, one encode per frame, in order).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use blurcue_engine::EngineError;
use blurcue_engine::pipeline::{
    AnalysisOut, AnalyzedFrame, AudioPacket, CancelFlag, FrameAnalyzer, FrameSink, FrameSource,
    PipelineTrace, QueueCaps, SinkStats, SourceFrame, run_direct_pipeline,
};

// ---------------------------------------------------------------- fakes ----

struct FakeSource {
    frames: u32,
    next: u32,
    /// Delay each decode by `decode_delay_ms` to let workers run concurrently.
    decode_delay_ms: u64,
    decoder_finished: Arc<AtomicBool>,
    delivered_order: Arc<Mutex<Vec<u32>>>,
}

impl FrameSource for FakeSource {
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, EngineError> {
        if self.decode_delay_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.decode_delay_ms));
        }
        if self.next >= self.frames {
            self.decoder_finished.store(true, Ordering::SeqCst);
            return Ok(None);
        }
        let idx = self.next;
        self.next += 1;
        self.delivered_order.lock().unwrap().push(idx);
        Ok(Some(SourceFrame {
            index: idx,
            pts: idx as i64 * 1001,
            time_base: (1, 60000),
            width: 8,
            height: 8,
            pixels: vec![(idx % 256) as u8; 8 * 8 * 3],
        }))
    }

    fn take_audio(&mut self) -> Vec<AudioPacket> {
        Vec::new()
    }
}

struct FakeAnalyzer {
    /// Analyses run slowly enough for the decode queue to matter.
    analyze_delay_ms: u64,
    calls: Arc<AtomicU64>,
    seen_order: Arc<Mutex<Vec<u32>>>,
    tracker_ticks: Arc<AtomicU64>,
    detections_per_frame: usize,
}

impl FrameAnalyzer for FakeAnalyzer {
    fn analyze(&mut self, frame: &SourceFrame) -> Result<AnalysisOut, EngineError> {
        if self.analyze_delay_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.analyze_delay_ms));
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_order.lock().unwrap().push(frame.index);
        // One tracker tick per frame exactly (analyzer contract).
        self.tracker_ticks.fetch_add(1, Ordering::SeqCst);
        Ok(AnalysisOut {
            view_calls: 1, // one batch-one full-frame view per frame
            tracker_ticks: 1,
            detection_count: self.detections_per_frame,
            shapes: Vec::new(),
        })
    }
}

struct FakeSink {
    writes: Arc<AtomicU64>,
    written_order: Arc<Mutex<Vec<u32>>>,
    /// Records the decoder-finished flag value at FIRST write — the overlap
    /// proof: first encoder submission must happen before input EOF.
    first_write_before_eof: Arc<AtomicBool>,
    decoder_finished: Arc<AtomicBool>,
    /// Optional stall to force backpressure.
    write_delay_ms: u64,
    finalized: Arc<AtomicBool>,
    discarded: Arc<AtomicBool>,
}

impl FrameSink for FakeSink {
    fn write_frame(&mut self, frame: AnalyzedFrame) -> Result<(), EngineError> {
        if self.write_delay_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.write_delay_ms));
        }
        if self.writes.load(Ordering::SeqCst) == 0 {
            self.first_write_before_eof.store(
                !self.decoder_finished.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
        }
        self.writes.fetch_add(1, Ordering::SeqCst);
        self.written_order.lock().unwrap().push(frame.index);
        Ok(())
    }

    fn write_audio(&mut self, _packet: &AudioPacket) -> Result<(), EngineError> {
        Ok(())
    }

    fn finalize(self: Box<Self>) -> Result<SinkStats, EngineError> {
        self.finalized.store(true, Ordering::SeqCst);
        Ok(SinkStats {
            frames_written: self.writes.load(Ordering::SeqCst),
            audio_packets_written: 0,
        })
    }

    fn discard(self: Box<Self>) {
        self.discarded.store(true, Ordering::SeqCst);
    }
}

fn caps() -> QueueCaps {
    QueueCaps {
        decode_queue: 3,
        render_queue: 3,
        poll_ms: 5,
    }
}

// ---------------------------------------------------------------- tests ----

#[test]
fn direct_pipeline_one_delivery_one_tick_one_submission_per_frame() {
    let frames = 40;
    let decoder_finished = Arc::new(AtomicBool::new(false));
    let delivered = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let written = Arc::new(Mutex::new(Vec::new()));
    let analyzer_calls = Arc::new(AtomicU64::new(0));
    let tracker_ticks = Arc::new(AtomicU64::new(0));
    let sink_writes = Arc::new(AtomicU64::new(0));
    let finalized = Arc::new(AtomicBool::new(false));
    let discarded = Arc::new(AtomicBool::new(false));
    let first_before_eof = Arc::new(AtomicBool::new(false));

    let trace = Arc::new(PipelineTrace::default());
    let stats = run_direct_pipeline(
        Box::new(FakeSource {
            frames,
            next: 0,
            decode_delay_ms: 1,
            decoder_finished: decoder_finished.clone(),
            delivered_order: delivered.clone(),
        }),
        Box::new(FakeAnalyzer {
            analyze_delay_ms: 2,
            calls: analyzer_calls.clone(),
            seen_order: seen.clone(),
            tracker_ticks: tracker_ticks.clone(),
            detections_per_frame: 2,
        }),
        Box::new(FakeSink {
            writes: sink_writes.clone(),
            written_order: written.clone(),
            first_write_before_eof: first_before_eof.clone(),
            decoder_finished: decoder_finished.clone(),
            write_delay_ms: 0,
            finalized: finalized.clone(),
            discarded: discarded.clone(),
        }),
        caps(),
        CancelFlag::new(),
        trace.clone(),
    )
    .expect("pipeline completes");

    // Counting invariants: one delivery, one analysis, one submission each.
    assert_eq!(trace.decode_deliveries(), frames as u64);
    assert_eq!(trace.analysis_completions(), frames as u64);
    assert_eq!(trace.encoder_submissions(), frames as u64);
    assert_eq!(tracker_ticks.load(Ordering::SeqCst), frames as u64);
    assert_eq!(analyzer_calls.load(Ordering::SeqCst), frames as u64);
    assert_eq!(sink_writes.load(Ordering::SeqCst), frames as u64);
    assert_eq!(stats.frames_written, frames as u64);

    // Order invariants: presentation order preserved across every boundary.
    let d: Vec<u32> = delivered.lock().unwrap().clone();
    let s: Vec<u32> = seen.lock().unwrap().clone();
    let w: Vec<u32> = written.lock().unwrap().clone();
    assert_eq!(d, (0..frames).collect::<Vec<_>>());
    assert_eq!(s, d);
    assert_eq!(w, d);

    // Overlap: the first encoder submission happened before decode EOF.
    assert!(first_before_eof.load(Ordering::SeqCst));
    assert!(trace.overlap_proven());
    assert!(finalized.load(Ordering::SeqCst));
    assert!(!discarded.load(Ordering::SeqCst));

    // Queue capacities respected.
    assert!(
        trace.decode_queue.high_water_mark() <= caps().decode_queue as u64,
        "decode queue high-water {}",
        trace.decode_queue.high_water_mark()
    );
    assert!(
        trace.render_queue.high_water_mark() <= caps().render_queue as u64,
        "render queue high-water {}",
        trace.render_queue.high_water_mark()
    );
}

#[test]
fn cancellation_terminates_workers_and_discards_output() {
    let frames = 10_000; // long enough to still be running at cancel time
    let decoder_finished = Arc::new(AtomicBool::new(false));
    let discarded = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let sink_writes = Arc::new(AtomicU64::new(0));

    let trace = Arc::new(PipelineTrace::default());
    let cancel = CancelFlag::new();
    let cancel_thread = cancel.clone();
    // Cancel shortly after start; the pipeline must unwind completely.
    let start = std::time::Instant::now();
    let killer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(150));
        cancel_thread.cancel();
    });

    let result = run_direct_pipeline(
        Box::new(FakeSource {
            frames,
            next: 0,
            decode_delay_ms: 5,
            decoder_finished: decoder_finished.clone(),
            delivered_order: Arc::new(Mutex::new(Vec::new())),
        }),
        Box::new(FakeAnalyzer {
            analyze_delay_ms: 5,
            calls: Arc::new(AtomicU64::new(0)),
            seen_order: Arc::new(Mutex::new(Vec::new())),
            tracker_ticks: Arc::new(AtomicU64::new(0)),
            detections_per_frame: 0,
        }),
        Box::new(FakeSink {
            writes: sink_writes.clone(),
            written_order: Arc::new(Mutex::new(Vec::new())),
            first_write_before_eof: Arc::new(AtomicBool::new(false)),
            decoder_finished: decoder_finished.clone(),
            write_delay_ms: 0,
            finalized: finalized.clone(),
            discarded: discarded.clone(),
        }),
        QueueCaps {
            decode_queue: 2,
            render_queue: 2,
            poll_ms: 5,
        },
        cancel,
        trace.clone(),
    );

    killer.join().unwrap();
    let elapsed = start.elapsed();
    assert!(
        matches!(result, Err(EngineError::Cancelled)),
        "got {result:?}"
    );
    assert!(
        discarded.load(Ordering::SeqCst),
        "partial output must be discarded"
    );
    assert!(
        !finalized.load(Ordering::SeqCst),
        "no finalize after cancel"
    );
    // Bounded unwind: workers wake within the poll interval.
    assert!(elapsed.as_millis() < 2_000, "cancel took {elapsed:?}");
}

#[test]
fn backpressure_limits_queue_depth_with_slow_sink() {
    let frames = 60;
    let decoder_finished = Arc::new(AtomicBool::new(false));
    let trace = Arc::new(PipelineTrace::default());
    let result = run_direct_pipeline(
        Box::new(FakeSource {
            frames,
            next: 0,
            decode_delay_ms: 0,
            decoder_finished: decoder_finished.clone(),
            delivered_order: Arc::new(Mutex::new(Vec::new())),
        }),
        Box::new(FakeAnalyzer {
            analyze_delay_ms: 0,
            calls: Arc::new(AtomicU64::new(0)),
            seen_order: Arc::new(Mutex::new(Vec::new())),
            tracker_ticks: Arc::new(AtomicU64::new(0)),
            detections_per_frame: 0,
        }),
        Box::new(FakeSink {
            writes: Arc::new(AtomicU64::new(0)),
            written_order: Arc::new(Mutex::new(Vec::new())),
            first_write_before_eof: Arc::new(AtomicBool::new(false)),
            decoder_finished: decoder_finished.clone(),
            // Slow sink forces the queues to fill; producers must pause.
            write_delay_ms: 15,
            finalized: Arc::new(AtomicBool::new(false)),
            discarded: Arc::new(AtomicBool::new(false)),
        }),
        QueueCaps {
            decode_queue: 2,
            render_queue: 2,
            poll_ms: 5,
        },
        CancelFlag::new(),
        trace.clone(),
    )
    .expect("pipeline completes despite slow sink");

    assert_eq!(result.frames_written, frames as u64);
    assert!(trace.decode_queue.high_water_mark() <= 2);
    assert!(trace.render_queue.high_water_mark() <= 2);
}

#[test]
fn decode_error_terminates_pipeline_with_discard() {
    struct FailingSource {
        delivered: u32,
    }
    impl FrameSource for FailingSource {
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, EngineError> {
            if self.delivered >= 5 {
                return Err(EngineError::Media(blurcue_media::MediaError::Decode(
                    "synthetic decoder failure".into(),
                )));
            }
            self.delivered += 1;
            Ok(Some(SourceFrame {
                index: self.delivered - 1,
                pts: 0,
                time_base: (1, 30),
                width: 4,
                height: 4,
                pixels: vec![0; 4 * 4 * 3],
            }))
        }
        fn take_audio(&mut self) -> Vec<AudioPacket> {
            Vec::new()
        }
    }

    let discarded = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let trace = Arc::new(PipelineTrace::default());
    let result = run_direct_pipeline(
        Box::new(FailingSource { delivered: 0 }),
        Box::new(FakeAnalyzer {
            analyze_delay_ms: 0,
            calls: Arc::new(AtomicU64::new(0)),
            seen_order: Arc::new(Mutex::new(Vec::new())),
            tracker_ticks: Arc::new(AtomicU64::new(0)),
            detections_per_frame: 0,
        }),
        Box::new(FakeSink {
            writes: Arc::new(AtomicU64::new(0)),
            written_order: Arc::new(Mutex::new(Vec::new())),
            first_write_before_eof: Arc::new(AtomicBool::new(false)),
            decoder_finished: Arc::new(AtomicBool::new(false)),
            write_delay_ms: 0,
            finalized: finalized.clone(),
            discarded: discarded.clone(),
        }),
        caps(),
        CancelFlag::new(),
        trace.clone(),
    );

    assert!(result.is_err(), "decode error must fail the pipeline");
    assert!(discarded.load(Ordering::SeqCst));
    assert!(!finalized.load(Ordering::SeqCst));
}
