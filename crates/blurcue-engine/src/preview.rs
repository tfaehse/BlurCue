//! Preview facade: the desktop layer cannot name media types (dependency
//! rule), so the engine owns the reader and returns plain pixel buffers.
//!
//! `PreviewSession` holds one source reader per editor session (playback has
//! its own seek cursor); preview requests resolve shapes from a pinned
//! snapshot via the same path exports use, guaranteeing pixel equality
//! between preview and reviewed export at the same resolution.
//!
//! The pinned snapshot is NOT frozen at open time: [`PreviewSession::
//! sync_to_revision`] re-pins it whenever the live head revision moved
//! (edit, undo, redo, staged-analysis publish), so the composited preview
//! always re-resolves geometry at the current revision and can never
//! disagree with what an export of that revision renders.

use std::path::{Path, PathBuf};

use blurcue_domain::{FrameKey, RevisionId};
use blurcue_media::SourceReader;
use blurcue_project::snapshot::Snapshot;

use crate::EngineError;
use crate::compositor::{Compositor, RedactEffect};
use crate::pipeline::render::{effect_for_display_height, shapes_for_frame, snapshot_display_size};
use crate::settings::Settings;

/// Plain pixel buffer returned by the preview facade — the desktop layer
/// cannot name media types, so the engine flattens them here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewPixels {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

/// A preview session over one project document. Construct once per editor
/// window; `frame()` seeks and composites on demand.
pub struct PreviewSession {
    reader: SourceReader,
    /// The live document, opened on demand ONLY to re-pin the snapshot when
    /// the head revision moved. Held open transiently so a staged-analysis
    /// publish (which renames the file) never races an open read handle.
    project_path: PathBuf,
    snapshot: Snapshot,
    preloaded_times_len: usize,
    compositor: Compositor,
    settings: Settings,
}

impl PreviewSession {
    /// Open a preview session for a project at its current head revision.
    /// The session re-resolves geometry per current revision via
    /// [`Self::sync_to_revision`]; concurrent edits surface in the very next
    /// request instead of in NEW sessions.
    pub fn open(project_path: &Path, settings: Settings) -> Result<Self, EngineError> {
        let snapshot = Self::pin_snapshot(project_path)?;
        let source = snapshot.source().map_err(EngineError::from)?;
        let mut reader = SourceReader::open(&source.path)?;
        let preloaded_times_len = Self::preload_index_if_available(&snapshot, &mut reader);
        Ok(Self {
            reader,
            project_path: project_path.to_path_buf(),
            snapshot,
            preloaded_times_len,
            compositor: Compositor::new(),
            settings,
        })
    }

    fn preload_index_if_available(snapshot: &Snapshot, reader: &mut SourceReader) -> usize {
        if let Ok(times) = snapshot.presentation_times(blurcue_domain::SourceId(1)) {
            if !times.is_empty() && reader.preload_presentation_index(&times).is_ok() {
                return times.len();
            }
        }
        0
    }

    fn pin_snapshot(project_path: &Path) -> Result<Snapshot, EngineError> {
        let doc = blurcue_project::ProjectDocument::open(project_path)?;
        Ok(doc.snapshot()?)
    }

    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Re-pins the snapshot when the document head moved past the revision
    /// it was pinned at (edit, undo, redo, staged-analysis publish). `head`
    /// is the live head revision observed by the caller — a session has no
    /// other way to learn that edits happened. A no-op when the snapshot is
    /// already current. After a file-replacing publish the caller recreates
    /// the session instead (the old snapshot belongs to the replaced file).
    pub fn sync_to_revision(&mut self, head: RevisionId) -> Result<(), EngineError> {
        if self.snapshot.head_revision()? != head {
            self.snapshot = Self::pin_snapshot(&self.project_path)?;
            if self.preloaded_times_len == 0 {
                self.preloaded_times_len =
                    Self::preload_index_if_available(&self.snapshot, &mut self.reader);
            }
        }
        Ok(())
    }

    /// Pixels for one frame. `Raw` returns the decoded display-oriented
    /// frame untouched; `Preview` returns the composited result (redaction
    /// applied, overlays off) from the same resolved-shape path as export.
    pub fn frame_with(
        &mut self,
        key: FrameKey,
        kind: crate::capabilities::PreviewKind,
        settings: &Settings,
    ) -> Result<PreviewPixels, EngineError> {
        match kind {
            crate::capabilities::PreviewKind::Raw => self.raw(key),
            crate::capabilities::PreviewKind::Preview => self.frame_inner(key, settings),
        }
    }

    /// Composited (redaction applied, overlays off) pixels for one frame.
    pub fn frame(&mut self, key: FrameKey) -> Result<PreviewPixels, EngineError> {
        self.frame_inner(key, &self.settings.clone())
    }

    fn raw(&mut self, key: FrameKey) -> Result<PreviewPixels, EngineError> {
        self.reader.seek_presentation(key.index)?;
        let f = self
            .reader
            .next_video()?
            .ok_or_else(|| EngineError::Job(format!("frame {} beyond EOF", key.index.0)))?;
        Ok(PreviewPixels {
            pixels: f.pixels.as_slice().to_vec(),
            width: f.pixels.width(),
            height: f.pixels.height(),
            stride: f.pixels.stride(),
        })
    }

    fn frame_inner(
        &mut self,
        key: FrameKey,
        settings: &Settings,
    ) -> Result<PreviewPixels, EngineError> {
        let display_size = snapshot_display_size(&self.snapshot)?;
        let effect = effect_for_display_height(&settings.render, display_size.1);
        let resolved = shapes_for_frame(&self.snapshot, key, effect, settings.detector.box_margin)?;
        self.reader.seek_presentation(key.index)?;
        let frame = self
            .reader
            .next_video()?
            .ok_or_else(|| EngineError::Job(format!("frame {} beyond EOF", key.index.0)))?;
        let mut pixels = frame.pixels.as_slice().to_vec();
        let resolved_shapes: Vec<crate::compositor::ResolvedShape> = resolved
            .shapes
            .iter()
            .filter_map(|s| {
                Some(crate::compositor::ResolvedShape {
                    rect_px: blurcue_domain::PixelRect::new(
                        s.rect_px.0,
                        s.rect_px.1,
                        s.rect_px.2,
                        s.rect_px.3,
                    )
                    .ok()?,
                    mask: s.mask.as_ref().and_then(|(b, _w, _h, data)| {
                        Some(
                            blurcue_domain::RoiMask::new(
                                blurcue_domain::PixelRect::new(b.0, b.1, b.2, b.3).ok()?,
                                data.clone(),
                            )
                            .expect("validated mask from project store"),
                        )
                    }),
                    effect: match s.effect {
                        crate::pipeline::EffectForRender::Blur { radius_px } => {
                            RedactEffect::Blur { radius_px }
                        }
                        crate::pipeline::EffectForRender::Pixelate { block_px } => {
                            RedactEffect::Pixelate { block_px }
                        }
                        crate::pipeline::EffectForRender::Blackout => RedactEffect::Blackout,
                    },
                })
            })
            .collect();
        {
            let mut buf = crate::compositor::FrameBuf::new(
                &mut pixels,
                frame.pixels.width(),
                frame.pixels.height(),
            );
            self.compositor.apply(&mut buf, &resolved_shapes);
        }
        Ok(PreviewPixels {
            pixels,
            width: frame.pixels.width(),
            height: frame.pixels.height(),
            stride: frame.pixels.stride(),
        })
    }
}
