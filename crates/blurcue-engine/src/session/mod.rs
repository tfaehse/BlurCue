//! Editor use cases: committing editor-job results into the open document.
//!
//! Box snaps and tracking walks run on warm workers and come back
//! asynchronously. Before anything lands in the document, each result is
//! checked against the [`ResultPin`] it was started with (same document,
//! head revision unchanged); a stale result is dropped and commits nothing.
//! A result that still matches is committed here as exactly ONE undoable
//! edit, and the caller receives an [`EditorResult`] describing what
//! happened, so a front end only has to present it.
//!
//! "Track both directions" is one operation: its two walk legs are held
//! by [`EditorResults`] until both settled, then combined
//! ([`combine_both_directions`]) and committed as one patch. A cancelled or
//! failed leg discards the whole operation (nothing lands alone).
//!
//! Everything here is UI-agnostic (domain types only) and runs on the
//! thread that owns the single writer [`EditorSession`].

use std::collections::BTreeMap;

use blurcue_domain::{
    DocumentId, EditCommand, EditFootprint, FrameKey, NormalizedRect, RevisionId, TrackId,
    TrackingPatchBox,
};

use crate::EngineError;
use crate::editor::EditorSession;

/// The document state a job result is valid for: the document that was
/// open and its head revision when the job started. Any edit, undo/redo,
/// deletion or project switch in between makes the result stale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultPin {
    pub document_id: DocumentId,
    pub base: RevisionId,
}

impl ResultPin {
    /// Pin the session's current document and head revision.
    pub fn of(session: &EditorSession) -> Result<Self, EngineError> {
        Ok(Self {
            document_id: session.document_id()?,
            base: session.head_revision()?,
        })
    }
}

/// Stopwatch split of one worker result (editor diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResultTiming {
    pub inference_ms: u64,
    pub total_ms: u64,
}

/// A worker's raw result for one editor job. Engine-internal: produced by
/// the runtime's job threads and consumed by [`EditorResults::on_result`];
/// front ends never see its contents.
#[derive(Clone, Debug, PartialEq)]
pub struct RawJobResult(RawKind);

#[derive(Clone, Debug, PartialEq)]
enum RawKind {
    Snap {
        /// None: the snap failed or was empty (the drawn box stays).
        tight: Option<NormalizedRect>,
        timing: ResultTiming,
    },
    Walk {
        boxes: Vec<TrackingPatchBox>,
        /// Each walked direction's stop narration, forward first.
        stop_reasons: Vec<String>,
        timing: ResultTiming,
    },
}

impl RawJobResult {
    pub(crate) fn snap(tight: Option<NormalizedRect>, timing: ResultTiming) -> Self {
        Self(RawKind::Snap { tight, timing })
    }

    pub(crate) fn walk(
        boxes: Vec<TrackingPatchBox>,
        stop_reasons: Vec<String>,
        timing: ResultTiming,
    ) -> Self {
        Self(RawKind::Walk {
            boxes,
            stop_reasons,
            timing,
        })
    }
}

/// The two walk jobs of one "Track both directions" operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BothDirectionsJobs {
    pub forward: u64,
    pub backward: u64,
}

impl BothDirectionsJobs {
    pub fn involves(&self, job: u64) -> bool {
        self.forward == job || self.backward == job
    }

    /// The other leg of `job` (None when `job` is not a leg).
    pub fn sibling(&self, job: u64) -> Option<u64> {
        if job == self.forward {
            Some(self.backward)
        } else if job == self.backward {
            Some(self.forward)
        } else {
            None
        }
    }
}

/// Which editor operation a result belongs to.
#[derive(Clone, Debug, PartialEq)]
pub enum EditorJobKind {
    /// Background box snap of a drawn keyframe.
    BoxSnap { frame: FrameKey },
    /// One tracking walk: an explicit Track forwards/backwards
    /// (`automatic: false`) or the automatic post-edit span retrack.
    Walk { seed: FrameKey, automatic: bool },
    /// "Track both directions" (both legs combined into one result).
    BothDirections {
        seed: FrameKey,
        jobs: BothDirectionsJobs,
    },
}

impl EditorJobKind {
    /// True for the automatic post-edit span retrack (silent success;
    /// failures surface as review gaps).
    pub fn automatic(&self) -> bool {
        matches!(
            self,
            EditorJobKind::Walk {
                automatic: true,
                ..
            }
        )
    }
}

/// Why a result was dropped without touching the document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StaleReason {
    /// No document is open any more.
    NoDocument,
    /// A different document is open.
    DocumentSwitched,
    /// The document moved on (edit, undo/redo) since the job started.
    RevisionMoved { base: RevisionId, head: RevisionId },
}

/// Why a current (non-stale) result changed nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum NoChangeReason {
    /// The snap failed or produced an empty mask; the drawn box stays (the
    /// job's terminal outcome explains why).
    SnapFailed,
    /// The walk accepted no box; carries each direction's stop narration.
    NothingAccepted { stop_reasons: Vec<String> },
    /// A leg of "Track both directions" was cancelled or failed: the whole
    /// operation is discarded.
    BothDirectionsAborted,
    /// The document refused the edit (or could not be read).
    CommitFailed(String),
}

/// A result committed as one undoable edit.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    /// New head revision (exactly one past the pinned base).
    pub revision: RevisionId,
    /// Frames the edit wrote (1 for a snap).
    pub frames: usize,
    /// Each walked direction's stop narration, forward first (empty for
    /// snaps and both-direction runs).
    pub stop_reasons: Vec<String>,
    /// The committed box of a [`EditorJobKind::BoxSnap`] (the keyframe's new
    /// geometry); None for walks.
    pub snapped: Option<NormalizedRect>,
    /// What the commit touched (read models re-read only this).
    pub footprint: EditFootprint,
}

/// What happened to a result.
#[derive(Clone, Debug, PartialEq)]
pub enum ResultOutcome {
    Applied(Applied),
    DroppedStale { reason: StaleReason },
    NoChange { reason: NoChangeReason },
}

/// Outcome event for one editor job result (emitted once per snap, walk
/// or both-direction operation).
#[derive(Clone, Debug, PartialEq)]
pub struct EditorResult {
    pub track: TrackId,
    pub kind: EditorJobKind,
    pub outcome: ResultOutcome,
    /// Timings of every worker result that contributed (both legs for a
    /// both-direction run).
    pub timings: Vec<ResultTiming>,
    /// Jobs the engine cancelled as a consequence (the still-running
    /// sibling leg of a discarded both-direction run).
    pub cancelled_jobs: Vec<u64>,
}

/// What an [`EditorResults`] call asks of the job system besides the
/// returned event.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settle {
    pub event: Option<EditorResult>,
    /// Jobs to cancel now (their results will be ignored).
    pub cancel: Vec<u64>,
}

/// Merge the settled legs of "Track both directions" into ONE patch:
/// per-frame dedup (both walks report the seed frame) ordered by frame.
/// An empty leg contributes nothing; the other side still lands.
pub fn combine_both_directions(
    backward: &[TrackingPatchBox],
    forward: &[TrackingPatchBox],
) -> Vec<TrackingPatchBox> {
    let mut merged: Vec<TrackingPatchBox> = Vec::with_capacity(backward.len() + forward.len());
    for b in backward.iter().chain(forward.iter()) {
        if merged.iter().any(|m| m.frame == b.frame) {
            continue;
        }
        merged.push(b.clone());
    }
    merged.sort_by_key(|b| b.frame.0);
    merged
}

#[derive(Clone, Debug)]
enum Role {
    Snap { frame: FrameKey },
    Walk { seed: FrameKey, automatic: bool },
    BothLeg,
}

#[derive(Clone, Debug)]
struct Registered {
    track: TrackId,
    pin: ResultPin,
    role: Role,
}

#[derive(Clone, Debug, Default)]
struct Leg {
    boxes: Vec<TrackingPatchBox>,
    stop_reasons: Vec<String>,
    timing: Option<ResultTiming>,
}

#[derive(Clone, Debug)]
struct PendingBoth {
    jobs: BothDirectionsJobs,
    track: TrackId,
    seed: FrameKey,
    pin: ResultPin,
    forward: Option<Leg>,
    backward: Option<Leg>,
}

impl PendingBoth {
    /// Both legs reported (result or empty).
    fn settled(&self) -> bool {
        self.forward.is_some() && self.backward.is_some()
    }

    fn leg_mut(&mut self, job: u64) -> &mut Option<Leg> {
        if job == self.jobs.forward {
            &mut self.forward
        } else {
            &mut self.backward
        }
    }

    fn leg_settled(&self, job: u64) -> bool {
        if job == self.jobs.forward {
            self.forward.is_some()
        } else {
            self.backward.is_some()
        }
    }

    fn timings(&self) -> Vec<ResultTiming> {
        [&self.forward, &self.backward]
            .into_iter()
            .flatten()
            .filter_map(|leg| leg.timing)
            .collect()
    }
}

/// Registry of in-flight editor jobs and their pins; settles their results
/// into the document. One per runtime; at most one both-direction
/// operation at a time.
#[derive(Debug, Default)]
pub struct EditorResults {
    jobs: BTreeMap<u64, Registered>,
    both: Option<PendingBoth>,
}

/// Error starting a both-direction run while another one is pending.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a two-direction tracking run is already in progress")]
pub struct BothDirectionsBusy;

impl EditorResults {
    /// Track a box-snap job: its result is applied as one
    /// `SetObservationRect` on `frame` when `pin` still matches.
    pub fn register_snap(&mut self, job: u64, pin: ResultPin, track: TrackId, frame: FrameKey) {
        self.jobs.insert(
            job,
            Registered {
                track,
                pin,
                role: Role::Snap { frame },
            },
        );
    }

    /// Track a single walk: its boxes are applied as one
    /// `ApplyTrackingPatch` seeded at `seed` when `pin` still matches.
    pub fn register_walk(
        &mut self,
        job: u64,
        pin: ResultPin,
        track: TrackId,
        seed: FrameKey,
        automatic: bool,
    ) {
        self.jobs.insert(
            job,
            Registered {
                track,
                pin,
                role: Role::Walk { seed, automatic },
            },
        );
    }

    /// Fails while another both-direction run is pending.
    pub fn ensure_both_idle(&self) -> Result<(), BothDirectionsBusy> {
        match self.both {
            Some(_) => Err(BothDirectionsBusy),
            None => Ok(()),
        }
    }

    /// Track the two legs of a "Track both directions" run (both started
    /// from the same seed and pin).
    pub fn register_both(
        &mut self,
        jobs: BothDirectionsJobs,
        pin: ResultPin,
        track: TrackId,
        seed: FrameKey,
    ) -> Result<(), BothDirectionsBusy> {
        self.ensure_both_idle()?;
        for job in [jobs.forward, jobs.backward] {
            self.jobs.insert(
                job,
                Registered {
                    track,
                    pin: pin.clone(),
                    role: Role::BothLeg,
                },
            );
        }
        self.both = Some(PendingBoth {
            jobs,
            track,
            seed,
            pin,
            forward: None,
            backward: None,
        });
        Ok(())
    }

    /// The pending both-direction run, if any.
    pub fn pending_both(&self) -> Option<BothDirectionsJobs> {
        self.both.as_ref().map(|p| p.jobs)
    }

    /// Forget the pending both-direction run (project switch); returns its
    /// legs so the caller can cancel them.
    pub fn abandon_both(&mut self) -> Option<BothDirectionsJobs> {
        let pending = self.both.take()?;
        self.jobs.remove(&pending.jobs.forward);
        self.jobs.remove(&pending.jobs.backward);
        Some(pending.jobs)
    }

    /// A worker delivered `raw` for `job`: pin-check, combine, commit.
    /// Returns the outcome event (None while a both-direction leg is held,
    /// or for a job this registry does not know).
    pub fn on_result(
        &mut self,
        job: u64,
        raw: RawJobResult,
        session: Option<&mut EditorSession>,
    ) -> Settle {
        let Some(reg) = self.jobs.remove(&job) else {
            return Settle::default();
        };
        match (reg.role, raw.0) {
            (Role::Snap { frame }, RawKind::Snap { tight, timing }) => {
                let outcome = match tight {
                    None => ResultOutcome::NoChange {
                        reason: NoChangeReason::SnapFailed,
                    },
                    Some(rect) => commit(
                        session,
                        &reg.pin,
                        EditCommand::SetObservationRect {
                            track: reg.track,
                            frame,
                            rect,
                        },
                    )
                    .map_or_else(
                        |o| o,
                        |(revision, footprint)| {
                            ResultOutcome::Applied(Applied {
                                revision,
                                frames: 1,
                                stop_reasons: Vec::new(),
                                snapped: Some(rect),
                                footprint,
                            })
                        },
                    ),
                };
                Settle {
                    event: Some(EditorResult {
                        track: reg.track,
                        kind: EditorJobKind::BoxSnap { frame },
                        outcome,
                        timings: vec![timing],
                        cancelled_jobs: Vec::new(),
                    }),
                    cancel: Vec::new(),
                }
            }
            (
                Role::Walk { seed, automatic },
                RawKind::Walk {
                    mut boxes,
                    stop_reasons,
                    timing,
                },
            ) => {
                boxes.sort_by_key(|b| b.frame);
                let outcome = walk_outcome(session, &reg.pin, reg.track, seed, boxes, stop_reasons);
                Settle {
                    event: Some(EditorResult {
                        track: reg.track,
                        kind: EditorJobKind::Walk { seed, automatic },
                        outcome,
                        timings: vec![timing],
                        cancelled_jobs: Vec::new(),
                    }),
                    cancel: Vec::new(),
                }
            }
            (
                Role::BothLeg,
                RawKind::Walk {
                    boxes,
                    stop_reasons,
                    timing,
                },
            ) => {
                let Some(pending) = self.both.as_mut().filter(|p| p.jobs.involves(job)) else {
                    return Settle::default();
                };
                *pending.leg_mut(job) = Some(Leg {
                    boxes,
                    stop_reasons,
                    timing: Some(timing),
                });
                // A newer edit invalidates BOTH legs: discard right away
                // (the sibling's work is useless now).
                if let Err(outcome) = verify(session.as_deref(), &pending.pin) {
                    return self.discard_both(job, outcome);
                }
                self.settle_both(session)
            }
            // A raw result of the wrong shape for its registration cannot
            // be produced by the runtime; ignore it.
            _ => Settle::default(),
        }
    }

    /// `job` ended (`completed`: natural completion; otherwise cancelled
    /// or failed). Snaps and single walks need nothing more (their
    /// terminal outcome speaks for itself). A both-direction leg that
    /// ended without a result counts as an empty leg when it completed;
    /// a cancelled or failed leg discards the whole operation.
    pub fn on_terminal(
        &mut self,
        job: u64,
        completed: bool,
        session: Option<&mut EditorSession>,
    ) -> Settle {
        let Some(reg) = self.jobs.remove(&job) else {
            return Settle::default();
        };
        if !matches!(reg.role, Role::BothLeg) {
            return Settle::default();
        }
        let Some(pending) = self.both.as_mut().filter(|p| p.jobs.involves(job)) else {
            return Settle::default();
        };
        if completed {
            if pending.leg_mut(job).is_none() {
                *pending.leg_mut(job) = Some(Leg::default());
            }
            return self.settle_both(session);
        }
        self.discard_both(
            job,
            ResultOutcome::NoChange {
                reason: NoChangeReason::BothDirectionsAborted,
            },
        )
    }

    /// Drop the pending both-direction run with `outcome`, cancelling the
    /// sibling of `job` when it is still running.
    fn discard_both(&mut self, job: u64, outcome: ResultOutcome) -> Settle {
        let Some(pending) = self.both.take() else {
            return Settle::default();
        };
        let mut cancel = Vec::new();
        if let Some(sibling) = pending.jobs.sibling(job) {
            if !pending.leg_settled(sibling) {
                cancel.push(sibling);
            }
            self.jobs.remove(&sibling);
        }
        Settle {
            event: Some(EditorResult {
                track: pending.track,
                kind: EditorJobKind::BothDirections {
                    seed: pending.seed,
                    jobs: pending.jobs,
                },
                outcome,
                timings: pending.timings(),
                cancelled_jobs: cancel.clone(),
            }),
            cancel,
        }
    }

    /// Commit the held legs as ONE patch once both settled.
    fn settle_both(&mut self, session: Option<&mut EditorSession>) -> Settle {
        if !self.both.as_ref().is_some_and(PendingBoth::settled) {
            return Settle::default();
        }
        let Some(pending) = self.both.take() else {
            return Settle::default();
        };
        let forward = pending.forward.clone().unwrap_or_default();
        let backward = pending.backward.clone().unwrap_or_default();
        let boxes = combine_both_directions(&backward.boxes, &forward.boxes);
        let stop_reasons: Vec<String> = forward
            .stop_reasons
            .into_iter()
            .chain(backward.stop_reasons)
            .collect();
        let outcome = walk_outcome(
            session,
            &pending.pin,
            pending.track,
            pending.seed,
            boxes,
            stop_reasons,
        );
        let outcome = match outcome {
            // The combined run reports its total; per-leg narration is not
            // part of an applied both-direction result.
            ResultOutcome::Applied(applied) => ResultOutcome::Applied(Applied {
                stop_reasons: Vec::new(),
                ..applied
            }),
            other => other,
        };
        Settle {
            event: Some(EditorResult {
                track: pending.track,
                kind: EditorJobKind::BothDirections {
                    seed: pending.seed,
                    jobs: pending.jobs,
                },
                outcome,
                timings: pending.timings(),
                cancelled_jobs: Vec::new(),
            }),
            cancel: Vec::new(),
        }
    }
}

/// Pin check against the open document.
fn verify(session: Option<&EditorSession>, pin: &ResultPin) -> Result<(), ResultOutcome> {
    let stale = |reason| ResultOutcome::DroppedStale { reason };
    let failed = |e: EngineError| ResultOutcome::NoChange {
        reason: NoChangeReason::CommitFailed(e.to_string()),
    };
    let Some(session) = session else {
        return Err(stale(StaleReason::NoDocument));
    };
    if session.document_id().map_err(failed)? != pin.document_id {
        return Err(stale(StaleReason::DocumentSwitched));
    }
    let head = session.head_revision().map_err(failed)?;
    if head != pin.base {
        return Err(stale(StaleReason::RevisionMoved {
            base: pin.base,
            head,
        }));
    }
    Ok(())
}

/// Pin-check and commit one edit at the pinned base revision.
fn commit(
    session: Option<&mut EditorSession>,
    pin: &ResultPin,
    cmd: EditCommand,
) -> Result<(RevisionId, EditFootprint), ResultOutcome> {
    verify(session.as_deref(), pin)?;
    let Some(session) = session else {
        return Err(ResultOutcome::DroppedStale {
            reason: StaleReason::NoDocument,
        });
    };
    match session.apply_edit(cmd, pin.base) {
        Ok(outcome) => Ok((outcome.revision, outcome.footprint)),
        Err(EngineError::StaleEdit { expected, head }) => Err(ResultOutcome::DroppedStale {
            reason: StaleReason::RevisionMoved {
                base: RevisionId(expected),
                head: RevisionId(head),
            },
        }),
        Err(e) => Err(ResultOutcome::NoChange {
            reason: NoChangeReason::CommitFailed(e.to_string()),
        }),
    }
}

/// Outcome of committing a walk's (frame-ordered) boxes as one patch. A
/// walk that confirmed nothing never reads as a success.
fn walk_outcome(
    session: Option<&mut EditorSession>,
    pin: &ResultPin,
    track: TrackId,
    seed: FrameKey,
    boxes: Vec<TrackingPatchBox>,
    stop_reasons: Vec<String>,
) -> ResultOutcome {
    if let Err(stale) = verify(session.as_deref(), pin) {
        return stale;
    }
    if boxes.is_empty() {
        return ResultOutcome::NoChange {
            reason: NoChangeReason::NothingAccepted { stop_reasons },
        };
    }
    let frames = boxes.len();
    match commit(
        session,
        pin,
        EditCommand::ApplyTrackingPatch { track, seed, boxes },
    ) {
        Ok((revision, footprint)) => ResultOutcome::Applied(Applied {
            revision,
            frames,
            stop_reasons,
            snapped: None,
            footprint,
        }),
        Err(outcome) => outcome,
    }
}

#[cfg(test)]
mod tests;
