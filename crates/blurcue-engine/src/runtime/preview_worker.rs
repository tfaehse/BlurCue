//! Background preview and thumbnail image workers owned by [`super::EngineRuntime`].
//!
//! Two dedicated threads keep interactive scrubbing responsive:
//! - **canvas worker**: owns the primary `PreviewSession` and coalesces bursts
//!   of seek requests down to the latest tag;
//! - **thumbnail worker**: opens its own `PreviewSession` lazily on first
//!   thumbnail request so thumbnail seeks never starve playhead scrubbing.

use std::path::PathBuf;
use std::sync::mpsc;

use blurcue_domain::{FrameKey, RevisionId};

use super::types::{ImageKind, ImageReply, Settings, frame_key_at};

/// One pending image request as posted to the worker. The worker resolves it
/// against the document state it names (head revision + document id travel
/// with every reply for stale-result discard).
pub(super) struct ImageRequest {
    pub(super) tag: u64,
    pub(super) kind: ImageKind,
    pub(super) key: FrameKey,
    pub(super) settings: Settings,
    pub(super) head: RevisionId,
    pub(super) document_id: String,
}

/// The image workers: one dedicated thread for interactive canvas frames
/// (coalesced to newest request) and a separate low-priority thread with its
/// own decoder for timeline thumbnails so thumbnail seeks never thrash or
/// starve playhead scrubbing.
pub(super) struct ImageWorker {
    pub(super) req_tx: mpsc::Sender<ImageRequest>,
    pub(super) thumb_tx: mpsc::Sender<ImageRequest>,
    canvas_handle: Option<std::thread::JoinHandle<()>>,
    thumb_handle: Option<std::thread::JoinHandle<()>>,
}

impl ImageWorker {
    pub(super) fn start(
        project_path: PathBuf,
        preview: crate::preview::PreviewSession,
        settings: Settings,
        img_tx: mpsc::Sender<ImageReply>,
    ) -> Self {
        let (req_tx, req_rx) = mpsc::channel();
        let canvas_tx = img_tx.clone();
        let canvas_handle = std::thread::Builder::new()
            .name("blurcue-preview-worker".into())
            .spawn(move || canvas_worker_loop(preview, req_rx, canvas_tx))
            .expect("spawn preview worker");

        let (thumb_tx, thumb_rx) = mpsc::channel();
        let thumb_handle = std::thread::Builder::new()
            .name("blurcue-thumb-worker".into())
            .spawn(move || thumb_worker_loop(project_path, settings, thumb_rx, img_tx))
            .expect("spawn thumbnail worker");

        Self {
            req_tx,
            thumb_tx,
            canvas_handle: Some(canvas_handle),
            thumb_handle: Some(thumb_handle),
        }
    }

    /// Close channels and join both preview/thumbnail worker threads so no
    /// transient SQLite read handle can race a Windows file swap.
    pub(super) fn stop_and_join(mut self) {
        drop(self.req_tx);
        drop(self.thumb_tx);
        if let Some(h) = self.canvas_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.thumb_handle.take() {
            let _ = h.join();
        }
    }
}

/// Thumbnail target size: fit within `max_w` px wide, keep aspect ratio.
fn thumbnail_size(width: u32, height: u32, max_w: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (1, 1);
    }
    if width <= max_w {
        return (width, height);
    }
    let th = ((u64::from(height) * u64::from(max_w)) / u64::from(width)).max(1) as u32;
    (max_w, th)
}

/// Nearest-neighbour downsample of packed RGB8 (stride = width·3,
/// half-pixel sample centers — the same convention as the model
/// preprocessing). Bounded output by construction.
fn downsample_rgb(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Result<Vec<u8>, String> {
    let (sw, sh) = (
        usize::try_from(sw).map_err(|e| e.to_string())?,
        usize::try_from(sh).map_err(|e| e.to_string())?,
    );
    let (dw, dh) = (
        usize::try_from(dw).map_err(|e| e.to_string())?,
        usize::try_from(dh).map_err(|e| e.to_string())?,
    );
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err("empty thumbnail geometry".into());
    }
    if src.len() < sw * sh * 3 {
        return Err(format!(
            "thumbnail source {} B < {}x{}x3",
            src.len(),
            sw,
            sh
        ));
    }
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = ((y + 1) * sh / dh).saturating_sub(1).min(sh - 1);
        for x in 0..dw {
            let sx = ((x + 1) * sw / dw).saturating_sub(1).min(sw - 1);
            let s = (sy * sw + sx) * 3;
            let d = (y * dw + x) * 3;
            out[d] = src[s];
            out[d + 1] = src[s + 1];
            out[d + 2] = src[s + 2];
        }
    }
    Ok(out)
}

fn make_image_reply(
    req: &ImageRequest,
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    error: Option<String>,
) -> ImageReply {
    ImageReply {
        tag: req.tag,
        key: req.key,
        kind: req.kind,
        pixels,
        width,
        height,
        error,
        document_id: req.document_id.clone(),
        document_revision: req.head.0,
    }
}

fn canvas_worker_loop(
    mut preview: crate::preview::PreviewSession,
    req_rx: mpsc::Receiver<ImageRequest>,
    img_tx: mpsc::Sender<ImageReply>,
) {
    while let Ok(mut req) = req_rx.recv() {
        // Coalesce seek bursts: only the newest queued canvas request is serviced.
        while let Ok(newer) = req_rx.try_recv() {
            req = newer;
        }
        if let Err(e) = preview.sync_to_revision(req.head) {
            if img_tx
                .send(make_image_reply(
                    &req,
                    Vec::new(),
                    0,
                    0,
                    Some(e.to_string()),
                ))
                .is_err()
            {
                break;
            }
            continue;
        }
        let kind = if req.kind == ImageKind::Raw {
            crate::capabilities::PreviewKind::Raw
        } else {
            crate::capabilities::PreviewKind::Preview
        };
        let reply = match preview.frame_with(req.key, kind, &req.settings) {
            Ok(px) => make_image_reply(&req, px.pixels, px.width, px.height, None),
            Err(e) => make_image_reply(&req, Vec::new(), 0, 0, Some(e.to_string())),
        };
        if img_tx.send(reply).is_err() {
            break;
        }
    }
}

fn thumb_worker_loop(
    project_path: PathBuf,
    settings: Settings,
    thumb_rx: mpsc::Receiver<ImageRequest>,
    img_tx: mpsc::Sender<ImageReply>,
) {
    // Open the dedicated thumbnail reader lazily on the first request so
    // projects that never show thumbnails pay zero extra decoder cost.
    let mut preview: Option<crate::preview::PreviewSession> = None;
    while let Ok(req) = thumb_rx.recv() {
        let ImageKind::Thumbnail { slot } = req.kind else {
            continue;
        };
        if preview.is_none() {
            match crate::preview::PreviewSession::open(&project_path, settings.clone()) {
                Ok(p) => preview = Some(p),
                Err(e) => {
                    if img_tx
                        .send(make_image_reply(
                            &req,
                            Vec::new(),
                            0,
                            0,
                            Some(e.to_string()),
                        ))
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
            }
        }
        let p = preview.as_mut().expect("opened above");
        let _ = p.sync_to_revision(req.head);
        let reply = match p.frame_with(
            frame_key_at(slot),
            crate::capabilities::PreviewKind::Raw,
            &req.settings,
        ) {
            Ok(px) => {
                let (tw, th) = thumbnail_size(px.width, px.height, 160);
                match downsample_rgb(&px.pixels, px.width, px.height, tw, th) {
                    Ok(small) => make_image_reply(&req, small, tw, th, None),
                    Err(e) => make_image_reply(&req, Vec::new(), 0, 0, Some(e)),
                }
            }
            Err(e) => make_image_reply(&req, Vec::new(), 0, 0, Some(e.to_string())),
        };
        if img_tx.send(reply).is_err() {
            break;
        }
    }
}
