//! Warm editor workers: one thread per model, sessions opened once and
//! reused across requests.
//!
//! Why: every previous tracking/mask action paid full pack re-verification
//! plus ORT session construction per click (hundreds of ms before any
//! inference). A worker owns its session for the lifetime of the project;
//! the embedding cache then actually hits — embeddings are keyed by source
//! identity + displayed frame + display transform + model revision, NEVER
//! by the prompt box, so different boxes on the same frame share one
//! encoder run.
//!
//! Lifecycle: `reset()` drops sessions, readers and cached embeddings
//! (project switch / pack change); jobs in flight finish against the old
//! state and their results are dropped by the caller's revision checks.
//! Cancellation is cooperative between requests; an in-flight ONNX call
//! finishes (bounded by one frame's step/encode).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, mpsc};
use std::time::Instant;

use blurcue_domain::{FrameIndex, NormalizedRect};
use blurcue_inference::DeviceChoice;
use blurcue_inference::segmentation::EfficientSam;
use blurcue_inference::tracking::UeTrackGraph;

use crate::EngineError;
use crate::pipeline::mask::{MaskCandidate, MaskFrameSource, MaskRefineRequest, probe_mask_with};
use crate::pipeline::retrack::{WalkPlan, WalkReceipt, run_tracking_walk};

/// Snap result: the mask's tight bounds as a normalized display-space rect
/// (box snapping — the redaction stays a box unless the user explicitly
/// refines to a mask).
#[derive(Clone, Debug)]
pub struct SnapBox {
    pub rect: blurcue_domain::NormalizedRect,
    /// Decoder IoU prediction for the prompt.
    pub iou: f32,
    /// Fraction of the prompt ROI the mask covered.
    pub coverage: f32,
    /// Wall-clock split for the editor's diagnostics.
    pub inference_ms: u64,
    pub total_ms: u64,
}

pub enum TrackMsg {
    Walk {
        plan: Box<WalkPlan>,
        respond: Sender<Result<WalkReceipt, EngineError>>,
        cancel: crate::pipeline::CancelFlag,
        progress: Option<Arc<std::sync::atomic::AtomicU64>>,
    },
    /// Drop the session (project switch / pack change).
    Reset,
}

pub enum MaskMsg {
    /// Box snap: decode the frame once, tight-bounds the mask.
    Snap {
        request: MaskRefineRequest,
        respond: Sender<Result<SnapBox, EngineError>>,
        cancel: crate::pipeline::CancelFlag,
    },
    /// Explicit refine-to-mask probe: exact ROI mask candidate.
    Refine {
        request: MaskRefineRequest,
        respond: Sender<Result<MaskCandidate, EngineError>>,
        cancel: crate::pipeline::CancelFlag,
    },
    /// Drop the session and cached embeddings (project switch / pack
    /// change).
    Reset,
}

/// Long-lived handles for the editor's background model work. Cloning the
/// handle shares the same workers.
#[derive(Clone)]
pub struct Workers {
    track_tx: Sender<TrackMsg>,
    mask_tx: Sender<MaskMsg>,
}

impl Workers {
    /// `shared_frames` is where the canvas preview publishes the frame on
    /// screen; mask probes for that frame skip decoding entirely. Packs are
    /// resolved under `dirs` (the runtime's user root).
    pub fn spawn(
        device: DeviceChoice,
        shared_frames: crate::frame_share::RecentRawFrame,
        dirs: crate::resources::UserDirs,
    ) -> Self {
        let mask_dirs = dirs.clone();
        let (track_tx, track_rx) = mpsc::channel::<TrackMsg>();
        let (mask_tx, mask_rx) = mpsc::channel::<MaskMsg>();
        std::thread::Builder::new()
            .name("blurcue-track-worker".into())
            .spawn(move || track_worker(track_rx, device, dirs))
            .expect("spawn track worker");
        std::thread::Builder::new()
            .name("blurcue-mask-worker".into())
            .spawn(move || mask_worker(mask_rx, device, shared_frames, mask_dirs))
            .expect("spawn mask worker");
        Self { track_tx, mask_tx }
    }

    /// Submit a tracker walk. The response arrives on the returned
    /// receiver; the job thread polls it together with its cancel flag.
    pub fn submit_walk(
        &self,
        plan: WalkPlan,
        cancel: crate::pipeline::CancelFlag,
        progress: Option<Arc<std::sync::atomic::AtomicU64>>,
    ) -> Result<Receiver<Result<WalkReceipt, EngineError>>, EngineError> {
        let (tx, rx) = mpsc::channel();
        self.track_tx
            .send(TrackMsg::Walk {
                plan: Box::new(plan),
                respond: tx,
                cancel,
                progress,
            })
            .map_err(|_| EngineError::WorkerGone("tracking worker stopped"))?;
        Ok(rx)
    }

    /// Submit a box snap (background EfficientViT tight bounds).
    pub fn submit_snap(
        &self,
        request: MaskRefineRequest,
        cancel: crate::pipeline::CancelFlag,
    ) -> Result<Receiver<Result<SnapBox, EngineError>>, EngineError> {
        let (tx, rx) = mpsc::channel();
        self.mask_tx
            .send(MaskMsg::Snap {
                request,
                respond: tx,
                cancel,
            })
            .map_err(|_| EngineError::WorkerGone("mask worker stopped"))?;
        Ok(rx)
    }

    /// Submit an explicit refine-to-mask probe.
    pub fn submit_refine(
        &self,
        request: MaskRefineRequest,
        cancel: crate::pipeline::CancelFlag,
    ) -> Result<Receiver<Result<MaskCandidate, EngineError>>, EngineError> {
        let (tx, rx) = mpsc::channel();
        self.mask_tx
            .send(MaskMsg::Refine {
                request,
                respond: tx,
                cancel,
            })
            .map_err(|_| EngineError::WorkerGone("mask worker stopped"))?;
        Ok(rx)
    }

    /// Drop warm sessions and cached embeddings (project switch, pack
    /// import). Cheap: the workers reopen on the next request.
    pub fn reset(&self) {
        let _ = self.track_tx.send(TrackMsg::Reset);
        let _ = self.mask_tx.send(MaskMsg::Reset);
    }
}

fn track_worker(rx: Receiver<TrackMsg>, device: DeviceChoice, dirs: crate::resources::UserDirs) {
    let mut graph: Option<UeTrackGraph> = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            TrackMsg::Reset => {
                graph = None;
            }
            TrackMsg::Walk {
                plan,
                respond,
                cancel,
                progress,
            } => {
                let result =
                    walk_with_warm_session(&mut graph, &dirs, &plan, device, cancel, progress);
                let _ = respond.send(result);
            }
        }
    }
}

fn walk_with_warm_session(
    graph: &mut Option<UeTrackGraph>,
    dirs: &crate::resources::UserDirs,
    plan: &WalkPlan,
    device: DeviceChoice,
    cancel: crate::pipeline::CancelFlag,
    progress: Option<Arc<std::sync::atomic::AtomicU64>>,
) -> Result<WalkReceipt, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    if graph.is_none() {
        // Same variant preference as the analysis path: UETrack-B when
        // installed, UETrack-S as the explicit low-resource fallback.
        let (_kind, pack_dir) = dirs.preferred_tracking_pack().ok_or_else(|| {
            EngineError::Config("tracking requires a tracking model pack (Models → Import)".into())
        })?;
        *graph =
            Some(UeTrackGraph::open_verified(&pack_dir, device).map_err(|e| {
                EngineError::Config(format!("tracking pack failed to activate: {e}"))
            })?);
    }
    run_tracking_walk(plan, graph.as_mut().expect("just opened"), cancel, progress)
}

fn mask_worker(
    rx: Receiver<MaskMsg>,
    device: DeviceChoice,
    shared_frames: crate::frame_share::RecentRawFrame,
    dirs: crate::resources::UserDirs,
) {
    let mut session: Option<EfficientSam> = None;
    let mut frames = MaskFrameSource::new(Some(shared_frames));
    while let Ok(msg) = rx.recv() {
        match msg {
            MaskMsg::Reset => {
                // Sessions and the bounded embedding cache are dropped with
                // the struct; the open video reader goes too.
                session = None;
                frames.reset();
            }
            MaskMsg::Snap {
                request,
                respond,
                cancel,
            } => {
                if cancel.is_cancelled() {
                    let _ = respond.send(Err(EngineError::Cancelled));
                    continue;
                }
                let started = Instant::now();
                let result =
                    probe_with_warm_session(&mut session, &dirs, &mut frames, &request, device)
                        .and_then(|candidate| {
                            candidate
                                .check_centre(&request)
                                .map(|()| candidate)
                                .map_err(EngineError::Job)
                        });
                let out = result.and_then(|candidate| match candidate.tight_snap_box() {
                    Some(rect) if plausible_snap(&request.rect, &rect) => Ok(SnapBox {
                        rect,
                        iou: candidate.iou,
                        coverage: candidate.coverage,
                        inference_ms: candidate.inference_ms,
                        total_ms: started.elapsed().as_millis() as u64,
                    }),
                    Some(rect) => Err(EngineError::Job(format!(
                        "implausible snap (area {:.3} of prompt, drift outside the box; \
                         candidate {:?}) — keeping the drawn box",
                        rect.area() / request.rect.area().max(1e-6),
                        rect
                    ))),
                    None => Err(EngineError::Job(format!(
                        "empty mask (coverage {:.3}) — keeping the drawn box",
                        candidate.coverage
                    ))),
                });
                let _ = respond.send(out);
            }
            MaskMsg::Refine {
                request,
                respond,
                cancel,
            } => {
                if cancel.is_cancelled() {
                    let _ = respond.send(Err(EngineError::Cancelled));
                    continue;
                }
                let result =
                    probe_with_warm_session(&mut session, &dirs, &mut frames, &request, device)
                        .and_then(|candidate| {
                            candidate
                                .check_centre(&request)
                                .map(|()| candidate)
                                .map_err(EngineError::Job)
                        });
                let _ = respond.send(result);
            }
        }
    }
}

fn probe_with_warm_session(
    session: &mut Option<EfficientSam>,
    dirs: &crate::resources::UserDirs,
    frames: &mut MaskFrameSource,
    request: &MaskRefineRequest,
    device: DeviceChoice,
) -> Result<MaskCandidate, EngineError> {
    if session.is_none() {
        let pack_dir = dirs
            .installed_model_pack(crate::resources::PackKind::Segmentation)
            .ok_or_else(|| {
                EngineError::Config(
                    "mask refinement requires the segmentation model pack (Models → Import)".into(),
                )
            })?;
        *session = Some(EfficientSam::open_verified(&pack_dir, device).map_err(|e| {
            EngineError::Config(format!("segmentation pack failed to activate: {e}"))
        })?);
    }
    probe_mask_with(session.as_mut().expect("just opened"), frames, request)
}

/// Canonical embedding-cache key components (see [`MaskRefineRequest`]).
/// `crop` is the ACTUAL integer crop rect the encoder saw (small-prompt
/// path) — a different crop of the same frame is a different embedding.
/// The cache itself stays LRU-bounded, so crop embeddings cannot grow
/// memory without bound.
pub fn embedding_cache_key(
    fingerprint: &str,
    frame: FrameIndex,
    orientation: blurcue_domain::Orientation,
    source_width: u32,
    source_height: u32,
    pack_revision: &str,
    crop: Option<(u32, u32, u32, u32)>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    fingerprint.hash(&mut h);
    frame.0.hash(&mut h);
    orientation.hash(&mut h);
    source_width.hash(&mut h);
    source_height.hash(&mut h);
    pack_revision.hash(&mut h);
    crop.hash(&mut h);
    h.finish()
}

/// Plausibility gate for an accepted snap: the candidate must not
/// implausibly shift, shrink or clip the drawn/detected box. Returns the
/// snap rect when plausible; None means "keep the drawn box" (the editor
/// never silently reduces sensitive coverage to a sliver).
pub fn plausible_snap(prompt: &NormalizedRect, snap: &NormalizedRect) -> bool {
    // Never grow past the frame; sliver results (area below a quarter of
    // the prompt) are a failed snap, not a tighter box.
    if snap.area() < 0.25 * prompt.area() {
        return false;
    }
    // A snap that drifted more than one prompt-size away is a different
    // object.
    let (pcx, pcy) = prompt.center();
    let (scx, scy) = snap.center();
    let drift = ((pcx - scx).powi(2) + (pcy - scy).powi(2)).sqrt();
    if drift > prompt.w.max(prompt.h).max(1e-4) {
        return false;
    }
    true
}

/// Resolve the media path the worker decodes (helper for callers building
/// requests).
pub type MediaPath = PathBuf;
