//! Batch box-to-mask refinement: ONE action converts every box on every
//! frame to a SAM-refined mask, with progress.
//!
//! Enumerates all observations that do not carry a mask yet from the
//! document's head revision, decodes the needed frames once in ascending
//! presentation order on a decode thread (overlapping SAM), refines each box
//! through the EfficientViT-SAM probe, and commits every accepted mask as ONE
//! grouped edit, so a single undo reverts the whole pass. When a track's box
//! barely moved since the previous frame, the previous mask is shifted onto
//! it instead of running SAM again (at most a few frames in a row). The
//! observation's box stays as the fallback geometry (the mask wraps it;
//! `RevertMaskToBox` undoes per row).
//!
//! Failure semantics mirror the single-refine path: an empty or failed
//! candidate NEVER erases box redaction — the row simply keeps its box and
//! is counted in the receipt. Cancellation is checked between frames; a
//! cancelled pass commits what it refined so far, and the receipt reports
//! how far the pass got.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use blurcue_domain::{
    EditCommand, FrameIndex, FrameKey, NormalizedRect, PixelRect, RoiMask, SourceId, TrackId,
};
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
    /// Of `boxes_masked`: masks carried over from the previous frame because
    /// the box barely moved (no SAM run).
    pub masks_reused: u64,
    pub total_ms: u64,
}

/// Frames decoded ahead of SAM.
const DECODE_AHEAD: usize = 3;
/// A mask is carried to the next frame only when the box overlaps the
/// previous one at least this much...
const REUSE_MIN_IOU: f32 = 0.97;
/// ...and at most this many frames in a row before SAM runs again.
const REUSE_MAX_CHAIN: u32 = 4;

/// The last accepted mask of one track, for reuse on the next frame.
struct ReusableMask {
    frame: u32,
    rect: NormalizedRect,
    mask: RoiMask,
    chain: u32,
}

impl ReusableMask {
    /// The mask translated to `rect` on frame `index`, if the box on the
    /// directly following frame barely moved and the shifted mask stays
    /// inside the frame.
    fn shifted_for(&self, index: u32, rect: NormalizedRect, fw: u32, fh: u32) -> Option<RoiMask> {
        if index != self.frame + 1
            || self.chain >= REUSE_MAX_CHAIN
            || self.rect.iou(&rect) < REUSE_MIN_IOU
        {
            return None;
        }
        let dx = ((rect.x + rect.w / 2.0 - self.rect.x - self.rect.w / 2.0) * fw as f32).round();
        let dy = ((rect.y + rect.h / 2.0 - self.rect.y - self.rect.h / 2.0) * fh as f32).round();
        let b = self.mask.bounds;
        let (x, y) = (b.x + dx as i32, b.y + dy as i32);
        if x < 0 || y < 0 || x + b.w > fw as i32 || y + b.h > fh as i32 {
            return None;
        }
        let bounds = PixelRect::new(x, y, b.w, b.h).ok()?;
        RoiMask::new(bounds, self.mask.data.clone()).ok()
    }
}

/// One pending refinement: a box observation without a mask.
struct PendingRow {
    track: TrackId,
    rect: NormalizedRect,
    /// Face/plate: box + centre prompt and the centre-coverage check.
    centre_point: bool,
}

/// Refine every unmasked box observation in the document at its head
/// revision and commit the masks as one grouped edit (one undo step).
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
    let classes = doc_session.class_map()?;
    for track in doc_session.tracks()? {
        // Burned-in text keeps its box (see `class_takes_masks`).
        let class_name = classes.name(track.class).unwrap_or_default();
        if !crate::overlay::class_takes_masks(class_name) {
            continue;
        }
        let centre_point = crate::pipeline::mask::centre_point_for_class(class_name);
        for obs in doc_session.observations_for_track(track.id)? {
            if obs.mask.is_some() {
                continue;
            }
            rows.entry(obs.frame.index.0).or_default().push(PendingRow {
                track: track.id,
                rect: obs.rect,
                centre_point,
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

    // Decode on its own thread so the next frame is ready while SAM runs.
    // Frames come in ascending presentation order; short gaps decode forward
    // without converting the skipped frames, long gaps seek.
    let needed: Vec<u32> = rows.keys().copied().collect();
    let (frame_tx, frame_rx) = std::sync::mpsc::sync_channel::<
        Result<blurcue_media::DecodedVideoFrame, EngineError>,
    >(DECODE_AHEAD);
    let decode_cancel = cancel.clone();
    let source_path = binding.path.clone();
    let index_project = project_path.to_path_buf();
    let decoder = std::thread::spawn(move || {
        let mut reader = match SourceReader::open(&source_path) {
            Ok(r) => r,
            Err(e) => {
                let _ = frame_tx.send(Err(e.into()));
                return;
            }
        };
        // Long gaps between masked frames then seek to the right keyframe
        // instead of decoding everything in between.
        crate::media_index::preload_stored_index(&index_project, &mut reader);
        for index in needed {
            if decode_cancel.is_cancelled() {
                return;
            }
            let next = reader
                .seek_presentation(FrameIndex(index))
                .and_then(|()| reader.next_video());
            let msg = match next {
                Ok(Some(frame)) if frame.index.0 == index => Ok(frame),
                // Media ended (or the timeline skipped the frame): stop; the
                // receipt reports how far the pass got.
                Ok(_) => return,
                Err(e) => Err(e.into()),
            };
            let failed = msg.is_err();
            if frame_tx.send(msg).is_err() || failed {
                return;
            }
        }
    });

    let mut edits: Vec<(TrackId, FrameIndex, EditCommand)> = Vec::new();
    let mut reuse: BTreeMap<TrackId, ReusableMask> = BTreeMap::new();
    let mut failure: Option<EngineError> = None;
    for msg in frame_rx.iter() {
        if cancel.is_cancelled() {
            break;
        }
        let frame = match msg {
            Ok(f) => f,
            Err(e) => {
                failure = Some(e);
                break;
            }
        };
        let index = frame.index.0;
        let (fw, fh) = (frame.pixels.width(), frame.pixels.height());
        let view = PixelView::new(frame.pixels.as_slice(), fw, fh, fw * 3);
        let frame_key = FrameKey::new(source_id, FrameIndex(index));
        for row in rows.remove(&index).unwrap_or_default() {
            // Reuse the previous frame's mask when the box barely moved.
            if let Some(prev) = reuse.get(&row.track)
                && let Some(mask) = prev.shifted_for(index, row.rect, fw, fh)
            {
                let chain = prev.chain + 1;
                reuse.insert(
                    row.track,
                    ReusableMask {
                        frame: index,
                        rect: row.rect,
                        mask: mask.clone(),
                        chain,
                    },
                );
                edits.push((
                    row.track,
                    FrameIndex(index),
                    EditCommand::AcceptMask {
                        track: row.track,
                        frame: frame_key,
                        mask,
                    },
                ));
                receipt.boxes_masked += 1;
                receipt.masks_reused += 1;
                continue;
            }
            let request = MaskRefineRequest {
                source: binding.path.clone(),
                fingerprint: binding.fingerprint.clone(),
                frame: FrameIndex(index),
                rect: row.rect,
                orientation: binding.orientation,
                source_width: binding.coded_width,
                source_height: binding.coded_height,
                device,
                project: Some(project_path.to_path_buf()),
                centre_point: row.centre_point,
            };
            let mask = match refiner.refine(&request, &view) {
                Ok(candidate) if !candidate.is_empty() => match candidate.check_centre(&request) {
                    Ok(()) => candidate.to_roi_mask(),
                    Err(why) => {
                        // An applied mask REPLACES box redaction: a mask that
                        // misses the face (hair only) would leave it visible.
                        log::info!("batch mask: track {} frame {index}: {why}", row.track.0);
                        None
                    }
                },
                Ok(_) => None,
                Err(e) => {
                    log::info!(
                        "batch mask: track {} frame {index} probe failed ({e}) — box kept",
                        row.track.0
                    );
                    None
                }
            };
            let Some(mask) = mask else {
                reuse.remove(&row.track);
                receipt.boxes_kept_box += 1;
                continue;
            };
            reuse.insert(
                row.track,
                ReusableMask {
                    frame: index,
                    rect: row.rect,
                    mask: mask.clone(),
                    chain: 0,
                },
            );
            edits.push((
                row.track,
                FrameIndex(index),
                EditCommand::AcceptMask {
                    track: row.track,
                    frame: frame_key,
                    mask,
                },
            ));
            receipt.boxes_masked += 1;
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
    }
    drop(frame_rx);
    let _ = decoder.join();

    // ONE grouped edit: "Refine all" is a single undo step. Cancellation
    // keeps what was refined so far. Rows the person changed meanwhile
    // (observation gone, or a mask accepted by hand) are left alone.
    let mut editor = EditorSession::open(project_path)?;
    let mut still_open: BTreeMap<TrackId, std::collections::BTreeSet<u32>> = BTreeMap::new();
    for track in edits
        .iter()
        .map(|(t, _, _)| *t)
        .collect::<std::collections::BTreeSet<_>>()
    {
        let open = editor
            .observations_for_track(track)?
            .into_iter()
            .filter(|o| o.mask.is_none())
            .map(|o| o.frame.index.0)
            .collect();
        still_open.insert(track, open);
    }
    let cmds: Vec<EditCommand> = edits
        .into_iter()
        .filter_map(|(track, frame, cmd)| {
            let open = still_open
                .get(&track)
                .is_some_and(|set| set.contains(&frame.0));
            if !open {
                receipt.boxes_masked -= 1;
                receipt.boxes_kept_box += 1;
            }
            open.then_some(cmd)
        })
        .collect();
    if !cmds.is_empty() {
        let head = editor.head_revision()?;
        editor.apply_edits_grouped(cmds, head)?;
    }
    if let Some(e) = failure {
        return Err(e);
    }

    receipt.total_ms = started.elapsed().as_millis() as u64;
    Ok(receipt)
}
