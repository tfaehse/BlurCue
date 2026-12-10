//! Background presentation-time indexing and stored-index validation for
//! [`super::EngineRuntime`].

use std::sync::mpsc;

use blurcue_domain::MediaTime;

use crate::EngineError;
use crate::jobs::executor::JobEnd;

use super::jobs::{RuntimeJobEvent, receipt};
use super::types::{
    BridgeResult, DocumentChanges, IndexPoll, JobEventUi, JobKindUi, JobOutcomeUi, JobReceiptUi,
    SINGLE_SOURCE,
};
use super::{EngineRuntime, map_engine_err};

/// What the index worker hands back: a fresh index (build pass) or an
/// index check against the stored rows (validation pass).
pub(super) enum StoredIndexResult {
    Fresh(Result<Vec<MediaTime>, EngineError>),
    Check(Result<(crate::media_index::IndexCheck, Option<Vec<MediaTime>>), String>),
}

impl EngineRuntime {
    /// Presentation times: prefer the project's indexed frames; fall back to
    /// the growing background scan for fresh manual-box projects.
    pub(super) fn times_or_fallback(&self) -> BridgeResult<Vec<MediaTime>> {
        let session = self.session()?;
        let doc_times = session.presentation_times(SINGLE_SOURCE)?;
        if !doc_times.is_empty() {
            return Ok(doc_times);
        }
        Ok(self.times_shared.lock().expect("times lock").clone())
    }

    /// Validation pass landed: rebuild the stored rows in place when the
    /// check disagreed (frame-indexed edits are keyed by presentation index
    /// and survive untouched); a matching index is left alone. The repair
    /// is loudly reported ([`IndexPoll::Repaired`]), never silent.
    fn finish_index_check(
        &mut self,
        check: Result<(crate::media_index::IndexCheck, Option<Vec<MediaTime>>), String>,
        job: Option<u64>,
    ) -> IndexPoll {
        // The validation job always terminates (it produced the check).
        let outcome = match &check {
            Ok((c, _)) if c.matches() => JobOutcomeUi::Completed(JobReceiptUi {
                frames_written: c.stored_frames as u64,
                ..receipt(JobKindUi::Indexing, "frame index check".into())
            }),
            Ok(_) => JobOutcomeUi::Completed(receipt(
                JobKindUi::Indexing,
                "frame index check (rebuild pending)".into(),
            )),
            Err(e) => JobOutcomeUi::Failed(e.clone()),
        };
        // The validation job deferred its Terminal to this point.
        if let Some(id) = job {
            self.jobs.emit(
                id,
                RuntimeJobEvent::Public(JobEventUi::Terminal { job: id, outcome }),
            );
        }
        let Ok((check, fresh)) = check else {
            return IndexPoll::Failed(format!(
                "frame index check: {}",
                check.err().unwrap_or_default()
            ));
        };
        if check.matches() {
            // Nothing to do — the stored rows are trustworthy.
            return IndexPoll::Idle;
        }
        let explanation = check.explanation();
        // Reuse the fresh presentation times already scanned on the worker
        // thread instead of re-demuxing the entire video synchronously on the UI thread.
        let rebuilt = match fresh {
            Some(fresh_times) => self
                .session_mut()
                .and_then(|s| {
                    s.rebuild_presentation_times(SINGLE_SOURCE, &fresh_times)
                        .map_err(map_engine_err)
                })
                .map_err(|e| e.to_string()),
            None => Err("missing fresh presentation times from validation worker".into()),
        };
        match rebuilt {
            Ok(n) => {
                let mut v = self.times_shared.lock().expect("times lock");
                *v = Vec::new(); // poller refresh re-reads from the document
                drop(v);
                self.doc_changes = DocumentChanges::Everything;
                IndexPoll::Repaired(format!(
                    "{explanation} — rebuilt {n} frame row(s) from the source; edits untouched"
                ))
            }
            Err(e) => IndexPoll::Failed(format!("frame index rebuild failed: {e}")),
        }
    }

    /// Kick off (once) the background presentation-index pass that records
    /// real PTS for every presented frame, for projects without a document
    /// frame index (fresh manual-box projects). The pass is a REAL job —
    /// allocated here, incremental `Progress` beats while decoding, and a
    /// `Terminal` when the index lands (or fails).
    ///
    /// A project that already carries an index is VALIDATED against a
    /// fresh demux scan instead of rescanning blindly: a stored index that
    /// disagrees with the source binding (e.g. rows written from a
    /// synthetic timestamp approximation) is rebuilt from the real demuxed
    /// times in place — frame-indexed edits are keyed by presentation
    /// index and survive untouched. The rebuild is reported loudly
    /// ([`IndexPoll::Repaired`]), never silent.
    pub(super) fn start_indexing_if_needed(&mut self) {
        if self.times_job.is_some() || self.times_result_rx.is_some() || self.index_check_done {
            return;
        }
        let Some(info) = self.info.as_ref() else {
            return;
        };
        // Stored rows? Then validate + repair-in-place (no rescan of the
        // shared buffer; the UI keeps the stored times until the check
        // lands). Otherwise run the normal build pass.
        let stored = self
            .session
            .as_ref()
            .and_then(|s| s.presentation_times(SINGLE_SOURCE).ok())
            .unwrap_or_default();
        let validating = !stored.is_empty();
        let video = info.source.path.clone();
        let (result_tx, result_rx) = mpsc::channel();
        self.times_result_rx = Some(result_rx);
        let shared = self.times_shared.clone();
        let id = self.jobs.spawn("index", None, move |ctx| {
            // Real presentation times, one forward demux (container scan
            // fast path; decode fallback only when the container is not
            // trustworthy). Partial times grow into the shared buffer (the
            // UI can play/step/seek while the index grows) and incremental
            // progress drives the indeterminate job bar.
            let mut shared_len = 0usize;
            let mut progress = |times: &[MediaTime], _decoded: u64| {
                if !validating && times.len() > shared_len {
                    let mut v = shared.lock().expect("times lock");
                    v.extend_from_slice(&times[shared_len..]);
                    shared_len = v.len();
                }
            };
            let result = crate::media_index::build_presentation_times(
                &video,
                &mut progress,
                ctx.cancel_flag(),
            );
            // Validation route: compare the fresh scan with the stored rows
            // and ship the check to the poller, which rebuilds when needed
            // and delivers this job's Terminal (`finish_index_check`).
            if validating {
                let check = result.map(|fresh| {
                    let mut first_divergent = None;
                    for (i, (a, b)) in stored.iter().zip(fresh.iter()).enumerate() {
                        if a.pts != b.pts || a.time_base != b.time_base {
                            first_divergent = Some(i as u32);
                            break;
                        }
                    }
                    let c = crate::media_index::IndexCheck {
                        source_frames: fresh.len(),
                        stored_frames: stored.len(),
                        first_divergent,
                    };
                    let payload = if c.matches() { None } else { Some(fresh) };
                    (c, payload)
                });
                let _ = result_tx.send(StoredIndexResult::Check(check.map_err(|e| e.to_string())));
                return JobEnd::Deferred;
            }
            let outcome = match &result {
                Ok(times) => JobOutcomeUi::Completed(JobReceiptUi {
                    frames_written: times.len() as u64,
                    ..receipt(JobKindUi::Indexing, "frame index".into())
                }),
                Err(EngineError::Cancelled) => JobOutcomeUi::Cancelled,
                Err(e) => JobOutcomeUi::Failed(e.to_string()),
            };
            let _ = result_tx.send(StoredIndexResult::Fresh(result));
            JobEnd::Outcome(outcome)
        });
        self.times_job = Some(id);
    }

    pub fn poll_index(&mut self) -> IndexPoll {
        self.start_indexing_if_needed();
        // Final result from the index worker: persist the completed index
        // into the open document (reopen never rescans) and report — or,
        // for the validation pass, rebuild the stored rows in place when
        // they disagree with the demuxed source.
        if let Some(rx) = self.times_result_rx.as_ref() {
            if let Ok(result) = rx.try_recv() {
                let job = self.times_job.take();
                self.times_result_rx = None;
                self.times_job = None;
                // The one pass per open document has landed (built, checked,
                // or failed): never respawn it automatically — a repeat run
                // looped "Complete → indexing → Complete" forever.
                self.index_check_done = true;
                match result {
                    StoredIndexResult::Check(check) => {
                        return self.finish_index_check(check, job);
                    }
                    StoredIndexResult::Fresh(Ok(times)) => {
                        let persisted = self.session_mut().and_then(|s| {
                            s.persist_presentation_times(SINGLE_SOURCE, &times)
                                .map_err(map_engine_err)
                        });
                        match persisted {
                            Ok(_) => {
                                let mut v = self.times_shared.lock().expect("times lock");
                                *v = times;
                                self.index_reported_len = v.len();
                                return IndexPoll::Completed;
                            }
                            Err(e) => {
                                // The scan succeeded but persistence failed:
                                // the in-memory index still serves this
                                // session; the failure is reported.
                                return IndexPoll::Failed(format!("persist frame index: {e}"));
                            }
                        }
                    }
                    StoredIndexResult::Fresh(Err(EngineError::Cancelled)) => {
                        return IndexPoll::Idle;
                    }
                    StoredIndexResult::Fresh(Err(e)) => return IndexPoll::Failed(e.to_string()),
                }
            }
        }
        // Growth beats while the scan runs.
        let len = self.times_shared.lock().expect("times lock").len();
        if len > self.index_reported_len {
            self.index_reported_len = len;
            return IndexPoll::Grew;
        }
        let failed = std::mem::replace(&mut self.index_poll, IndexPoll::Idle);
        if matches!(failed, IndexPoll::Failed(_)) {
            return failed;
        }
        IndexPoll::Idle
    }
}
