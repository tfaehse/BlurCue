//! Job executor: the one way a background job runs.
//!
//! A job is a closure run on its own named thread. The registry owns
//! everything around it, identically for every job:
//! - a [`CancelFlag`] the body polls (cooperative cancellation);
//! - an event channel the body emits on ([`JobContext::emit`]), drained one
//!   event per [`JobRegistry::poll`] on the owning (UI) thread;
//! - an optional [`ProgressSource`] sampled on `poll` when no event is
//!   queued (a `Progress` event only when the sample changed — no poller
//!   thread per job);
//! - the terminal outcome: whatever the body returns becomes the job's
//!   `Terminal` event; a panicking body becomes a failed outcome;
//! - the thread handle, joined by [`JobRegistry::shutdown`] (cancel all,
//!   wait up to a timeout) so a quit never cuts a job off mid-write.
//!
//! The registry is generic over the event type ([`JobEvent`]); the runtime
//! instantiates it with `JobEventUi`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::pipeline::{CancelFlag, PipelineTrace};

pub type JobId = u64;

/// The event stream of a job: the executor builds the `Terminal` and
/// `Progress` events itself.
pub trait JobEvent: Send + 'static {
    type Outcome: Send + 'static;
    fn terminal(job: JobId, outcome: Self::Outcome) -> Self;
    fn progress(job: JobId, sample: ProgressSample) -> Self;
    /// The outcome reported for a body that panicked.
    fn failed(message: String) -> Self::Outcome;
}

/// One progress reading: completed units, total when known, named stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressSample {
    pub completed: u64,
    pub total: Option<u64>,
    pub stage: Option<String>,
}

/// Live progress state shared with the job body, sampled on `poll`.
pub enum ProgressSource {
    /// Frames decoded by a pipeline run.
    DecodeTrace {
        trace: Arc<PipelineTrace>,
        total: Option<u64>,
    },
    /// Analysis: frames analyzed during the forward pass, then the
    /// backward backfill stage (track k/n).
    AnalysisTrace {
        trace: Arc<PipelineTrace>,
        total: u64,
    },
    /// A done/total pair the body stores into (total 0 = unknown).
    AtomicPair {
        done: Arc<AtomicU64>,
        total: Arc<AtomicU64>,
        stage: &'static str,
    },
    /// Tracker steps of a forward and a backward walk.
    WalkSteps {
        fwd: Arc<AtomicU64>,
        bwd: Arc<AtomicU64>,
        total: Option<u64>,
    },
}

impl ProgressSource {
    pub fn sample(&self) -> ProgressSample {
        let (completed, total, stage) = match self {
            ProgressSource::DecodeTrace { trace, total } => {
                (trace.progress().frames_decoded(), *total, None)
            }
            ProgressSource::AnalysisTrace { trace, total } => {
                let progress = trace.progress();
                let forward_over =
                    progress.forward_done() || (*total > 0 && progress.frames_analyzed() >= *total);
                if forward_over {
                    let (backfill_done, backfill_total) = progress.backfill_tracks();
                    (
                        backfill_done,
                        (backfill_total > 0).then_some(backfill_total),
                        Some("Backfilling tracks".to_string()),
                    )
                } else {
                    (
                        progress.frames_analyzed(),
                        (*total > 0).then_some(*total),
                        None,
                    )
                }
            }
            ProgressSource::AtomicPair { done, total, stage } => {
                let t = total.load(Ordering::SeqCst);
                (
                    done.load(Ordering::SeqCst),
                    (t > 0).then_some(t),
                    Some((*stage).to_string()),
                )
            }
            ProgressSource::WalkSteps { fwd, bwd, total } => (
                fwd.load(Ordering::SeqCst) + bwd.load(Ordering::SeqCst),
                *total,
                None,
            ),
        };
        ProgressSample {
            completed,
            total,
            stage,
        }
    }
}

/// How a job body ended.
pub enum JobEnd<O> {
    /// Deliver this outcome as the job's `Terminal` event.
    Outcome(O),
    /// The owner delivers the `Terminal` later itself
    /// ([`JobRegistry::emit`]), e.g. after post-processing a result on the
    /// owning thread.
    Deferred,
}

/// What a job body gets: its id, its cancel flag and its event emitter.
pub struct JobContext<E> {
    id: JobId,
    cancel: CancelFlag,
    tx: mpsc::Sender<E>,
}

impl<E> JobContext<E> {
    pub fn id(&self) -> JobId {
        self.id
    }

    pub fn cancel_flag(&self) -> &CancelFlag {
        &self.cancel
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Emit an intermediate event (results, internal hand-offs). Delivery
    /// stops silently once the registry is gone.
    pub fn emit(&self, event: E) {
        let _ = self.tx.send(event);
    }
}

/// Why waiting on a warm-worker reply stopped without a reply.
#[derive(Debug, PartialEq, Eq)]
pub enum WaitError {
    Cancelled,
    /// The worker dropped the reply channel.
    WorkerGone,
}

impl<E> JobContext<E> {
    /// Wait for a warm worker's reply while honouring this job's cancel
    /// flag (checked every 100 ms).
    pub fn await_reply<T>(&self, rx: &mpsc::Receiver<T>) -> Result<T, WaitError> {
        loop {
            if self.is_cancelled() {
                return Err(WaitError::Cancelled);
            }
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(reply) => return Ok(reply),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(WaitError::WorkerGone),
            }
        }
    }
}

struct Entry<E> {
    cancel: CancelFlag,
    events: mpsc::Receiver<E>,
    /// Kept so the owner can deliver deferred events.
    tx: mpsc::Sender<E>,
    progress: Option<ProgressSource>,
    last_progress: Option<ProgressSample>,
    /// The Terminal was handed out (or the owner retired the job).
    finished: bool,
    thread: Option<JoinHandle<()>>,
}

impl<E> Entry<E> {
    fn running(&self) -> bool {
        self.thread.as_ref().is_some_and(|h| !h.is_finished())
    }
}

/// All jobs of one runtime, by id.
pub struct JobRegistry<E> {
    jobs: BTreeMap<JobId, Entry<E>>,
    next_id: JobId,
}

impl<E> Default for JobRegistry<E> {
    fn default() -> Self {
        Self {
            jobs: BTreeMap::new(),
            next_id: 0,
        }
    }
}

impl<E: JobEvent> JobRegistry<E> {
    /// Start `body` on a thread named `blurcue-job-{name}`. Its return value
    /// becomes the job's `Terminal` event (a panic becomes
    /// [`JobEvent::failed`]).
    pub fn spawn<F>(&mut self, name: &str, progress: Option<ProgressSource>, body: F) -> JobId
    where
        F: FnOnce(&JobContext<E>) -> JobEnd<E::Outcome> + Send + 'static,
    {
        self.prune();
        self.next_id += 1;
        let id = self.next_id;
        let (tx, events) = mpsc::channel();
        let cancel = CancelFlag::new();
        let ctx = JobContext {
            id,
            cancel: cancel.clone(),
            tx: tx.clone(),
        };
        let label = name.to_owned();
        let thread = std::thread::Builder::new()
            .name(format!("blurcue-job-{name}"))
            .spawn(move || {
                // Foreground speed while the person works in another window.
                let _activity = crate::power::JobActivity::begin(&format!("BlurCue {label}"));
                let end = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(&ctx)));
                let outcome = match end {
                    Ok(JobEnd::Outcome(outcome)) => outcome,
                    Ok(JobEnd::Deferred) => return,
                    Err(panic) => {
                        let what = panic
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".into());
                        log::error!("job {id} ({label}) panicked: {what}");
                        E::failed(format!("{label} job crashed: {what}"))
                    }
                };
                ctx.emit(E::terminal(id, outcome));
            })
            .expect("spawn job thread");
        self.jobs.insert(
            id,
            Entry {
                cancel,
                events,
                tx,
                progress,
                last_progress: None,
                finished: false,
                thread: Some(thread),
            },
        );
        id
    }

    /// Next event of `job`: a queued event, else a `Progress` event when the
    /// progress sample changed. None when nothing is new, or the job is
    /// unknown or finished.
    pub fn poll(&mut self, job: JobId) -> Option<E> {
        let entry = self.jobs.get_mut(&job)?;
        if entry.finished {
            return None;
        }
        if let Ok(event) = entry.events.try_recv() {
            return Some(event);
        }
        let sample = entry.progress.as_ref()?.sample();
        if entry.last_progress.as_ref() == Some(&sample) {
            return None;
        }
        entry.last_progress = Some(sample.clone());
        Some(E::progress(job, sample))
    }

    /// The job's Terminal was handed out, or its owner retired it: no more
    /// events are delivered.
    pub fn mark_finished(&mut self, job: JobId) {
        if let Some(entry) = self.jobs.get_mut(&job) {
            entry.finished = true;
        }
    }

    /// Known and not finished.
    pub fn is_live(&self, job: JobId) -> bool {
        self.jobs.get(&job).is_some_and(|e| !e.finished)
    }

    /// Queue `event` on the job's stream (deferred Terminal events).
    pub fn emit(&self, job: JobId, event: E) {
        if let Some(entry) = self.jobs.get(&job) {
            let _ = entry.tx.send(event);
        }
    }

    /// Request cancellation (no-op once finished).
    pub fn cancel(&self, job: JobId) {
        if let Some(entry) = self.jobs.get(&job) {
            if !entry.finished {
                entry.cancel.cancel();
            }
        }
    }

    /// Jobs whose thread is still running, except `except`.
    pub fn running_count(&self, except: Option<JobId>) -> usize {
        self.jobs
            .iter()
            .filter(|(id, entry)| Some(**id) != except && entry.running())
            .count()
    }

    /// Cancel every running job and wait (up to `timeout`) for their
    /// threads to unwind, then join them. True when all finished in time.
    pub fn shutdown(&mut self, timeout: Duration) -> bool {
        for entry in self.jobs.values() {
            if entry.running() {
                entry.cancel.cancel();
            }
        }
        let deadline = Instant::now() + timeout;
        while self.jobs.values().any(Entry::running) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        for entry in self.jobs.values_mut() {
            if let Some(h) = entry.thread.take() {
                let _ = h.join();
            }
        }
        true
    }

    /// Forget finished jobs whose thread has exited (polling them yields
    /// None either way).
    fn prune(&mut self) {
        self.jobs
            .retain(|_, entry| !entry.finished || entry.running());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum Ev {
        Note(JobId, &'static str),
        Progress(JobId, ProgressSample),
        Terminal(JobId, Out),
    }

    #[derive(Debug, PartialEq)]
    enum Out {
        Done(u32),
        Cancelled,
        Failed(String),
    }

    impl JobEvent for Ev {
        type Outcome = Out;
        fn terminal(job: JobId, outcome: Out) -> Self {
            Ev::Terminal(job, outcome)
        }
        fn progress(job: JobId, sample: ProgressSample) -> Self {
            Ev::Progress(job, sample)
        }
        fn failed(message: String) -> Out {
            Out::Failed(message)
        }
    }

    /// Poll until the Terminal arrives (marking it finished like the
    /// runtime does); returns every event seen.
    fn drain(reg: &mut JobRegistry<Ev>, job: JobId) -> Vec<Ev> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut seen = Vec::new();
        loop {
            assert!(Instant::now() < deadline, "no terminal; saw {seen:?}");
            match reg.poll(job) {
                Some(ev @ Ev::Terminal(..)) => {
                    reg.mark_finished(job);
                    seen.push(ev);
                    return seen;
                }
                Some(ev) => seen.push(ev),
                None => std::thread::sleep(Duration::from_millis(2)),
            }
        }
    }

    #[test]
    fn body_events_then_terminal_from_return_value() {
        let mut reg = JobRegistry::<Ev>::default();
        let job = reg.spawn("t", None, |ctx| {
            ctx.emit(Ev::Note(ctx.id(), "hello"));
            JobEnd::Outcome(Out::Done(7))
        });
        let events = drain(&mut reg, job);
        assert_eq!(
            events,
            vec![Ev::Note(job, "hello"), Ev::Terminal(job, Out::Done(7))]
        );
        assert!(!reg.is_live(job));
        assert_eq!(reg.poll(job), None, "nothing after the terminal");
    }

    #[test]
    fn cancel_reaches_the_body() {
        let mut reg = JobRegistry::<Ev>::default();
        let job = reg.spawn("cancel", None, |ctx| {
            while !ctx.is_cancelled() {
                std::thread::sleep(Duration::from_millis(1));
            }
            JobEnd::Outcome(Out::Cancelled)
        });
        assert_eq!(reg.running_count(None), 1);
        reg.cancel(job);
        assert_eq!(
            drain(&mut reg, job),
            vec![Ev::Terminal(job, Out::Cancelled)]
        );
    }

    #[test]
    fn await_reply_honours_cancel_and_worker_loss() {
        let mut reg = JobRegistry::<Ev>::default();
        let (keep_tx, rx) = mpsc::channel::<u32>();
        let job = reg.spawn("wait", None, move |ctx| {
            let r = ctx.await_reply(&rx);
            JobEnd::Outcome(match r {
                Err(WaitError::Cancelled) => Out::Cancelled,
                other => Out::Failed(format!("{other:?}")),
            })
        });
        reg.cancel(job);
        assert_eq!(
            drain(&mut reg, job),
            vec![Ev::Terminal(job, Out::Cancelled)]
        );
        drop(keep_tx);

        let (tx, rx) = mpsc::channel::<u32>();
        drop(tx);
        let job = reg.spawn("gone", None, move |ctx| {
            JobEnd::Outcome(match ctx.await_reply(&rx) {
                Err(WaitError::WorkerGone) => Out::Failed("gone".into()),
                other => Out::Failed(format!("{other:?}")),
            })
        });
        assert_eq!(
            drain(&mut reg, job),
            vec![Ev::Terminal(job, Out::Failed("gone".into()))]
        );
    }

    #[test]
    fn panicking_body_fails_the_job() {
        let mut reg = JobRegistry::<Ev>::default();
        let job = reg.spawn("boom", None, |_| -> JobEnd<Out> { panic!("kaput") });
        match drain(&mut reg, job).pop() {
            Some(Ev::Terminal(j, Out::Failed(m))) => {
                assert_eq!(j, job);
                assert!(m.contains("kaput") && m.contains("boom"), "{m}");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn progress_is_sampled_only_when_it_changes() {
        let mut reg = JobRegistry::<Ev>::default();
        let done = Arc::new(AtomicU64::new(0));
        let total = Arc::new(AtomicU64::new(0));
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let (d, t) = (done.clone(), total.clone());
        let job = reg.spawn(
            "progress",
            Some(ProgressSource::AtomicPair {
                done,
                total,
                stage: "Stage",
            }),
            move |_| {
                t.store(4, Ordering::SeqCst);
                d.store(1, Ordering::SeqCst);
                let _ = go_rx.recv();
                JobEnd::Outcome(Out::Done(0))
            },
        );
        // Wait until both stores are visible. A poll can land between them
        // and sample total=4, done=0, so wait for the full sample rather
        // than the first one that has a total.
        let deadline = Instant::now() + Duration::from_secs(10);
        let sample = loop {
            assert!(Instant::now() < deadline);
            if let Some(Ev::Progress(_, s)) = reg.poll(job) {
                if s.total == Some(4) && s.completed == 1 {
                    break s;
                }
            }
        };
        assert_eq!(sample.stage.as_deref(), Some("Stage"));
        assert_eq!(reg.poll(job), None, "unchanged sample is not repeated");
        go_tx.send(()).unwrap();
        assert_eq!(
            drain(&mut reg, job).pop(),
            Some(Ev::Terminal(job, Out::Done(0)))
        );
    }

    #[test]
    fn deferred_terminal_is_delivered_by_the_owner() {
        let mut reg = JobRegistry::<Ev>::default();
        let job = reg.spawn("deferred", None, |_| JobEnd::Deferred);
        let deadline = Instant::now() + Duration::from_secs(10);
        while reg.running_count(None) > 0 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(reg.poll(job), None, "no terminal of its own");
        assert!(reg.is_live(job));
        reg.emit(job, Ev::Terminal(job, Out::Done(1)));
        assert_eq!(drain(&mut reg, job), vec![Ev::Terminal(job, Out::Done(1))]);
    }

    #[test]
    fn retired_jobs_deliver_nothing_and_are_pruned() {
        let mut reg = JobRegistry::<Ev>::default();
        let job = reg.spawn("retired", None, |_| JobEnd::Outcome(Out::Done(0)));
        reg.mark_finished(job);
        assert!(!reg.is_live(job));
        assert_eq!(reg.poll(job), None);
        let deadline = Instant::now() + Duration::from_secs(10);
        while reg.running_count(None) > 0 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        let next = reg.spawn("next", None, |_| JobEnd::Outcome(Out::Done(0)));
        assert!(next > job, "ids are never reused");
        assert!(!reg.jobs.contains_key(&job), "finished, exited job pruned");
    }

    #[test]
    fn shutdown_cancels_and_joins_within_the_timeout() {
        let mut reg = JobRegistry::<Ev>::default();
        let unwound = Arc::new(AtomicU64::new(0));
        for _ in 0..3 {
            let unwound = unwound.clone();
            reg.spawn("worker", None, move |ctx| {
                while !ctx.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                unwound.fetch_add(1, Ordering::SeqCst);
                JobEnd::Outcome(Out::Cancelled)
            });
        }
        assert_eq!(reg.running_count(None), 3);
        assert!(reg.shutdown(Duration::from_secs(10)));
        assert_eq!(unwound.load(Ordering::SeqCst), 3, "every body unwound");
        assert_eq!(reg.running_count(None), 0);
    }

    #[test]
    fn shutdown_reports_a_job_that_ignores_cancel() {
        let mut reg = JobRegistry::<Ev>::default();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let job = reg.spawn("stubborn", None, move |_| {
            let _ = release_rx.recv();
            JobEnd::Outcome(Out::Done(0))
        });
        assert!(!reg.shutdown(Duration::from_millis(50)), "timed out");
        assert_eq!(reg.running_count(Some(job)), 0, "except filter");
        assert_eq!(reg.running_count(None), 1);
        release_tx.send(()).unwrap();
        assert!(reg.shutdown(Duration::from_secs(10)));
    }
}
