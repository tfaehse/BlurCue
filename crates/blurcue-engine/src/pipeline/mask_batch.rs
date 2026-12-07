//! Batch box-to-mask refinement: ONE action converts every box on every
//! frame to a SAM-refined mask, with progress.
//!
//! Enumerates all observations that do not carry a mask yet from the
//! document's head revision, decodes the source exactly once (sequential,
//! ascending presentation order — no seeks), refines each box through the
//! EfficientViT-SAM probe, and commits one revision-checked `AcceptMask`
//! edit per refined box. The observation's box stays as the fallback
//! geometry (the mask wraps it; `RevertMaskToBox` undoes per row).
//!
//! Failure semantics mirror the single-refine path: an empty or failed
//! candidate NEVER erases box redaction — the row simply keeps its box and
//! is counted in the receipt. Cancellation is checked between frames;
//! every committed frame is a consistent prior state, and the receipt
//! reports how far the pass got.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use blurcue_domain::{EditCommand, FrameIndex, FrameKey, NormalizedRect, SourceId, TrackId};
use blurcue_inference::segmentation::EfficientSam;
use blurcue_inference::{DeviceChoice, PixelView};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::editor::EditorSession;
use crate::pipeline::CancelFlag;
use crate::pipeline::mask::{MaskRefineRequest, probe_mask_in_view};

/// Refines one box on one decoded frame. A seam so tests can drive the
/// batch logic deterministically (the production impl probes EfficientViT).
pub trait BatchBoxRefiner {
    fn refine(
        &mut self,
        request: &MaskRefineRequest,
        view: &PixelView<'_>,
    ) -> Result<crate::pipeline::mask::MaskCandidate, EngineError>;
}

/// Production refiner over a warm EfficientViT-SAM session.
impl BatchBoxRefiner for EfficientSam {
    fn refine(
        &mut self,
        request: &MaskRefineRequest,
        view: &PixelView<'_>,
    ) -> Result<crate::pipeline::mask::MaskCandidate, EngineError> {
        probe_mask_in_view(self, request, view)
    }
}

/// Running progress of the batch pass (the job strip renders this).
#[derive(Clone, Copy, Debug)]
pub struct BatchMaskProgress {
    pub frames_done: u64,
    pub frames_total: u64,
    pub boxes_masked: u64,
    pub boxes_kept_box: u64,
}

/// Final receipt of one batch pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchMaskReceipt {
    pub frames_total: u64,
    pub frames_processed: u64,
    pub boxes_total: u64,
    pub boxes_masked: u64,
    /// Rows whose candidate came back empty or failed: the box stays.
    pub boxes_kept_box: u64,
    pub total_ms: u64,
}

/// One pending refinement: a box observation without a mask.
struct PendingRow {
    track: TrackId,
    rect: NormalizedRect,
}

/// Refine every unmasked box observation in the document at its head
/// revision. Commits `AcceptMask` edits as it goes; a cancelled pass leaves
/// every already-committed frame intact.
pub fn run_batch_mask_refinement(
    project_path: &Path,
    device: DeviceChoice,
    cancel: CancelFlag,
    progress: Option<&dyn Fn(BatchMaskProgress)>,
) -> Result<BatchMaskReceipt, EngineError> {
    // The pack is required: batch refinement IS the segmentation model at
    // work (the desktop gates the action on the pack and defers until it is
    // installed; this is the engine-side assertion).
    let (_kind, pack_dir) =
        crate::resources::installed_model_pack(crate::resources::PackKind::Segmentation)
            .map(|dir| (crate::resources::PackKind::Segmentation, dir))
            .ok_or_else(|| {
                EngineError::Config(
                    "batch mask refinement requires the segmentation model pack".into(),
                )
            })?;
    let mut session = EfficientSam::open_verified(&pack_dir, device)
        .map_err(|e| EngineError::Config(format!("segmentation pack failed to activate: {e}")))?;
    run_batch_mask_refinement_with(&mut session, project_path, device, cancel, progress)
}

/// The batch body over an injected refiner (production: EfficientViT-SAM;
/// tests: a deterministic fake).
pub fn run_batch_mask_refinement_with<R: BatchBoxRefiner>(
    refiner: &mut R,
    project_path: &Path,
    device: DeviceChoice,
    cancel: CancelFlag,
    progress: Option<&dyn Fn(BatchMaskProgress)>,
) -> Result<BatchMaskReceipt, EngineError> {
    let started = Instant::now();
    // Enumerate pending rows from the head revision.
    let doc_session = EditorSession::open(project_path)?;
    let binding = doc_session.source()?;
    let source_id = SourceId(1);
    let mut rows: BTreeMap<u32, Vec<PendingRow>> = BTreeMap::new();
    let mut boxes_total = 0u64;
    for track in doc_session.tracks()? {
        for obs in doc_session.observations_for_track(track.id)? {
            if obs.mask.is_some() {
                continue;
            }
            rows.entry(obs.frame.index.0).or_default().push(PendingRow {
                track: track.id,
                rect: obs.rect,
            });
            boxes_total += 1;
        }
    }
    drop(doc_session);
    let frames_total = rows.len() as u64;
    let mut receipt = BatchMaskReceipt {
        frames_total,
        boxes_total,
        ..Default::default()
    };
    if rows.is_empty() || cancel.is_cancelled() {
        receipt.total_ms = started.elapsed().as_millis() as u64;
        return Ok(receipt);
    }

    let mut editor = EditorSession::open(project_path)?;
    let mut reader = SourceReader::open(&binding.path)?;
    let mut pending_frames: Vec<u32> = rows.keys().copied().collect();
    pending_frames.sort_unstable();
    let mut frames_iter = pending_frames.into_iter();
    let mut next_frame = frames_iter.next().expect("non-empty rows");

    // Sequential decode from the first needed frame: one pass, no seeks
    // between frames (ascending presentation order).

    loop {
        if cancel.is_cancelled() {
            break;
        }
        // Decode up to the next needed frame.
        let frame = loop {
            match reader.next_video() {
                Ok(Some(f)) => {
                    if f.index.0 >= next_frame {
                        break Some(f);
                    }
                    // A frame we do not refine on: keep streaming.
                }
                Ok(None) => break None,
                Err(e) => return Err(EngineError::from(e)),
            }
        };
        let Some(frame) = frame else {
            // Media ended before a needed frame: stop; the receipt reports
            // how far the pass got.
            break;
        };
        if frame.index.0 > next_frame {
            // The presentation stream skipped past a needed frame (should
            // not happen on a well-formed timeline): drop it, move on.
            for nf in frames_iter.by_ref() {
                next_frame = nf;
                if nf > frame.index.0 {
                    break;
                }
            }
            continue;
        }

        let view = PixelView::new(
            frame.pixels.as_slice(),
            frame.pixels.width(),
            frame.pixels.height(),
            frame.pixels.width() * 3,
        );
        let frame_key = FrameKey::new(source_id, FrameIndex(next_frame));
        let mut frame_edits: Vec<EditCommand> = Vec::new();
        for row in rows.remove(&next_frame).expect("row for scheduled frame") {
            let request = MaskRefineRequest {
                source: binding.path.clone(),
                fingerprint: binding.fingerprint.clone(),
                frame: FrameIndex(next_frame),
                rect: row.rect,
                orientation: binding.orientation,
                source_width: binding.coded_width,
                source_height: binding.coded_height,
                device,
            };
            let candidate = match refiner.refine(&request, &view) {
                Ok(c) => c,
                Err(e) => {
                    log::info!(
                        "batch mask: track {} frame {} probe failed ({e}) — box kept",
                        row.track.0,
                        next_frame
                    );
                    receipt.boxes_kept_box += 1;
                    continue;
                }
            };
            if candidate.is_empty() {
                receipt.boxes_kept_box += 1;
                continue;
            }
            let Some(mask) = candidate.to_roi_mask() else {
                receipt.boxes_kept_box += 1;
                continue;
            };
            frame_edits.push(EditCommand::AcceptMask {
                track: row.track,
                frame: frame_key,
                mask,
            });
        }
        if !frame_edits.is_empty() {
            let count = frame_edits.len() as u64;
            let head = editor.head_revision()?;
            editor.apply_edits_batch(frame_edits, head)?;
            receipt.boxes_masked += count;
        }
        receipt.frames_processed += 1;
        if let Some(p) = progress {
            p(BatchMaskProgress {
                frames_done: receipt.frames_processed,
                frames_total: receipt.frames_total,
                boxes_masked: receipt.boxes_masked,
                boxes_kept_box: receipt.boxes_kept_box,
            });
        }

        match frames_iter.next() {
            Some(nf) => next_frame = nf,
            None => break,
        }
    }

    receipt.total_ms = started.elapsed().as_millis() as u64;
    Ok(receipt)
}
