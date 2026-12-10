//! `Jobs`: background-job bookkeeping on the UI side — active job rows and
//! their bounded history, the ids already registered, retrack spans being
//! recomputed, interaction latency samples, the last Auto-annotate outcome
//! and model delivery (missing-pack requests + the intent awaiting a pack).

use std::collections::HashSet;
use std::time::Instant;

use blurcue_domain::TrackId;
use blurcue_engine::runtime::{JobKindUi, JobOutcomeUi};

/// Finished rows kept for the diagnostics view.
const HISTORY_LIMIT: usize = 20;
/// How long a completed frame-index pass stays in the Activity strip.
const INDEXING_DWELL_SECS: f64 = 4.0;

/// Job bookkeeping row (active jobs + diagnostics history).
#[derive(Clone)]
pub(super) struct JobRecord {
    pub(super) id: u64,
    pub(super) kind: JobKindUi,
    pub(super) label: String,
    pub(super) completed: u64,
    pub(super) total: Option<u64>,
    /// Named sub-stage for multi-phase jobs (e.g. "backfilling tracks");
    /// rendered inside the progress bar text.
    pub(super) stage: Option<String>,
    pub(super) started: Instant,
    pub(super) finished: Option<JobOutcomeUi>,
    /// When the job reached its terminal outcome (the Activity strip
    /// auto-recedes a finished frame-index pass after a short dwell).
    pub(super) finished_at: Option<Instant>,
    /// Output path when the finished job produced one (Activity strip's
    /// Reveal file).
    pub(super) output: Option<std::path::PathBuf>,
    /// The project this job belongs to (display name captured at start).
    /// A job finishing after a document switch stays labeled with ITS
    /// project — the activity history never attributes it to the open one.
    pub(super) project: Option<String>,
}

impl JobRecord {
    /// A freshly started job row (no progress yet).
    pub(super) fn started(
        id: u64,
        kind: JobKindUi,
        label: String,
        total: Option<u64>,
        project: Option<String>,
    ) -> Self {
        Self {
            id,
            kind,
            label,
            completed: 0,
            total,
            stage: None,
            started: Instant::now(),
            finished: None,
            finished_at: None,
            output: None,
            project,
        }
    }

    /// Activity-strip label: finished/running jobs from ANOTHER project
    /// stay attributed to it (an export of A never masquerades as B's).
    pub(super) fn display_label(&self, open_project: Option<&str>) -> String {
        match &self.project {
            Some(p) if open_project != Some(p.as_str()) => {
                format!("{} · {}", self.label, p)
            }
            _ => self.label.clone(),
        }
    }
}

#[derive(Default)]
pub(super) struct LatencyLog {
    /// Full UI frame durations while a canvas drag was active.
    pub(super) drag_frame_ms: Vec<f64>,
    /// Snap completions: (inference ms, total ms).
    pub(super) snap: Vec<(u64, u64)>,
    /// Walk completions: (inference ms, total ms).
    pub(super) walk: Vec<(u64, u64)>,
    /// Edit commit → dependent-span patch applied (ms).
    pub(super) edit_to_span: Vec<u64>,
    /// Edit commits awaiting their span patch (timestamp at commit).
    pub(super) pending_edits: Vec<(TrackId, Instant)>,
}

impl LatencyLog {
    pub(super) fn push_bounded(v: &mut Vec<f64>, x: f64) {
        v.push(x);
        if v.len() > 256 {
            v.remove(0);
        }
    }

    pub(super) fn p50(v: &[f64]) -> Option<f64> {
        Self::percentile(v, 0.5)
    }

    pub(super) fn p95(v: &[f64]) -> Option<f64> {
        Self::percentile(v, 0.95)
    }

    fn percentile(v: &[f64], p: f64) -> Option<f64> {
        if v.is_empty() {
            return None;
        }
        let mut sorted = v.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
        Some(sorted[idx.min(sorted.len() - 1)])
    }

    /// Reset everything (project switch).
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Default)]
pub(super) struct Jobs {
    /// Active (unfinished) jobs, plus the most recent finished one.
    pub(super) active: Vec<JobRecord>,
    /// Finished job records (diagnostics history, newest last).
    pub(super) history: Vec<JobRecord>,
    /// Every job id ever registered (bridge-started jobs are registered once).
    pub(super) known: HashSet<u64>,
    /// Spans being recomputed by background retracks, per track:
    /// (job id, inclusive range). Marked on the timeline; cleared when the
    /// patch lands, the job fails, or it is superseded.
    pub(super) updating_spans: Vec<(TrackId, u64, (u32, u32))>,
    /// Real interaction timings for the diagnostics readout.
    pub(super) latency: LatencyLog,
    /// One-time explanation when a retrack could not start (no pack).
    pub(super) explained_missing_tracker: bool,
    /// Whether the Activity strip's "+N more" popup is expanded.
    pub(super) activity_expanded: bool,
    /// The outcome of the last Auto-annotate job (the result panel's
    /// content; failure and cancellation stay distinct).
    pub(super) analysis_result: Option<crate::ui::dock::ResultOutcome>,
    /// Model delivery: combined download requests + deferred actions.
    pub(super) delivery: crate::ui::model_delivery::DeliveryUi,
}

impl Jobs {
    /// Add a started job's row to the Activity strip.
    pub(super) fn push_started(&mut self, record: JobRecord) {
        self.active.push(record);
    }

    /// Ids of the jobs still running (their events need draining).
    pub(super) fn running_ids(&self) -> Vec<u64> {
        self.active
            .iter()
            .filter(|j| j.finished.is_none())
            .map(|j| j.id)
            .collect()
    }

    /// Whether any job is still running.
    pub(super) fn any_running(&self) -> bool {
        self.active.iter().any(|j| j.finished.is_none())
    }

    /// True while the background presentation-index pass is running (the
    /// known timeline grows underneath playback).
    pub(super) fn indexing_in_progress(&self) -> bool {
        self.active
            .iter()
            .any(|j| j.kind == JobKindUi::Indexing && j.finished.is_none())
    }

    /// Record a job's terminal outcome on its row; returns the job's kind
    /// (None for an unknown job).
    pub(super) fn finish(&mut self, id: u64, outcome: &JobOutcomeUi) -> Option<JobKindUi> {
        let job = self.active.iter_mut().find(|j| j.id == id)?;
        job.finished = Some(outcome.clone());
        job.finished_at = Some(Instant::now());
        Some(job.kind)
    }

    /// Mark a still-running job cancelled (its own terminal event will not
    /// be drained: the engine or a supersede cancelled it).
    pub(super) fn mark_cancelled(&mut self, id: u64) {
        if let Some(rec) = self
            .active
            .iter_mut()
            .find(|j| j.id == id && j.finished.is_none())
        {
            rec.finished = Some(JobOutcomeUi::Cancelled);
            rec.finished_at = Some(Instant::now());
        }
    }

    /// Drop the retrack span a job was recomputing.
    pub(super) fn clear_updating_span(&mut self, job: u64) {
        self.updating_spans.retain(|(_, j, _)| *j != job);
    }

    /// Retrack jobs currently recomputing a span of `track`.
    pub(super) fn retracks_of(&self, track: TrackId) -> Vec<u64> {
        self.updating_spans
            .iter()
            .filter(|(t, _, _)| *t == track)
            .map(|(_, job, _)| *job)
            .collect()
    }

    /// Move finished jobs to the bounded history (diagnostics view) —
    /// except the MOST RECENT one, which stays in the strip with its
    /// outcome (Reveal file / Retry) until dismissed or replaced. A new
    /// active job clears a stale finished row, and a completed frame-index
    /// pass recedes on its own after a short dwell.
    pub(super) fn retire_finished(&mut self) {
        let mut finished: Vec<JobRecord> = self
            .active
            .iter()
            .filter(|j| j.finished.is_some())
            .cloned()
            .collect();
        if !finished.is_empty() {
            finished.sort_by_key(|j| j.id);
            let keep = finished.pop();
            self.active.retain(|j| j.finished.is_none());
            if let Some(j) = keep {
                self.active.push(j);
            }
            self.extend_history(finished);
        }
        // A new active job clears a stale finished row (one surface; the new
        // foreground job takes it).
        if self.active.iter().any(|j| j.finished.is_none())
            && self.active.iter().any(|j| j.finished.is_some())
        {
            self.active.retain(|j| j.finished.is_none());
        }
        // Completed background indexing RECEDES: after a short dwell its
        // strip row moves to history on its own (the operator never has to
        // dismiss routine bookkeeping; failures stay until replaced).
        let receded: Vec<JobRecord> = self
            .active
            .iter()
            .filter(|j| {
                matches!(j.kind, JobKindUi::Indexing)
                    && matches!(j.finished, Some(JobOutcomeUi::Completed(_)))
                    && j.finished_at
                        .is_some_and(|t| t.elapsed().as_secs_f64() >= INDEXING_DWELL_SECS)
            })
            .cloned()
            .collect();
        if !receded.is_empty() {
            let ids: Vec<u64> = receded.iter().map(|j| j.id).collect();
            self.active.retain(|j| !ids.contains(&j.id));
            self.extend_history(receded);
        }
    }

    fn extend_history(&mut self, records: Vec<JobRecord>) {
        self.history.extend(records);
        if self.history.len() > HISTORY_LIMIT {
            let excess = self.history.len() - HISTORY_LIMIT;
            self.history.drain(0..excess);
        }
    }

    /// Document switch: the per-document editor state (updating ranges,
    /// latency samples, the retrack explanation, the result panel) resets.
    /// Job rows stay — they are labeled with their own project.
    pub(super) fn reset_for_document(&mut self) {
        self.analysis_result = None;
        self.updating_spans.clear();
        self.latency.clear();
        self.explained_missing_tracker = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finished(id: u64, kind: JobKindUi) -> JobRecord {
        let mut r = JobRecord::started(id, kind, format!("job {id}"), None, None);
        r.finished = Some(JobOutcomeUi::Cancelled);
        r.finished_at = Some(Instant::now());
        r
    }

    #[test]
    fn display_label_names_a_foreign_project_only() {
        let mut r = JobRecord::started(1, JobKindUi::DirectExport, "out.mp4".into(), None, None);
        assert_eq!(r.display_label(Some("a")), "out.mp4");
        r.project = Some("a".into());
        assert_eq!(r.display_label(Some("a")), "out.mp4");
        assert_eq!(r.display_label(Some("b")), "out.mp4 · a");
        assert_eq!(r.display_label(None), "out.mp4 · a");
    }

    #[test]
    fn retire_keeps_the_newest_finished_row_and_bounds_history() {
        let mut jobs = Jobs::default();
        for id in 0..30 {
            jobs.push_started(finished(id, JobKindUi::DirectExport));
        }
        jobs.retire_finished();
        assert_eq!(jobs.active.len(), 1);
        assert_eq!(jobs.active[0].id, 29);
        assert_eq!(jobs.history.len(), HISTORY_LIMIT);
        assert_eq!(jobs.history.last().map(|j| j.id), Some(28));
        // A running job clears the stale finished row.
        jobs.push_started(JobRecord::started(
            40,
            JobKindUi::DirectExport,
            "x".into(),
            None,
            None,
        ));
        assert_eq!(jobs.running_ids(), vec![40]);
        jobs.retire_finished();
        assert_eq!(jobs.active.len(), 1);
        assert!(jobs.any_running());
        assert!(!jobs.indexing_in_progress());
    }

    #[test]
    fn finish_and_supersede_bookkeeping() {
        let mut jobs = Jobs::default();
        jobs.push_started(JobRecord::started(
            1,
            JobKindUi::Propagation,
            "a".into(),
            None,
            None,
        ));
        jobs.push_started(JobRecord::started(
            2,
            JobKindUi::Propagation,
            "b".into(),
            None,
            None,
        ));
        jobs.updating_spans = vec![(TrackId(7), 1, (0, 9)), (TrackId(8), 2, (0, 9))];
        assert_eq!(jobs.retracks_of(TrackId(7)), vec![1]);
        jobs.clear_updating_span(1);
        assert!(jobs.retracks_of(TrackId(7)).is_empty());
        assert_eq!(
            jobs.finish(2, &JobOutcomeUi::Cancelled),
            Some(JobKindUi::Propagation)
        );
        assert_eq!(jobs.finish(99, &JobOutcomeUi::Cancelled), None);
        jobs.mark_cancelled(1);
        assert!(!jobs.any_running());
    }

    #[test]
    fn latency_percentiles() {
        assert_eq!(LatencyLog::p50(&[]), None);
        let v = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(LatencyLog::p50(&v), Some(3.0));
        assert_eq!(LatencyLog::p95(&v), Some(5.0));
        let mut bounded = Vec::new();
        for i in 0..300 {
            LatencyLog::push_bounded(&mut bounded, i as f64);
        }
        assert_eq!(bounded.len(), 256);
        assert_eq!(bounded[0], 44.0);
    }
}
