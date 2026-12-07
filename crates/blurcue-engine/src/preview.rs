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

use std::collections::VecDeque;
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

/// Bounded LRU raw-frame cache capacity so same-frame edits, slider tweaks,
/// undo/redo, and Raw/Preview toggles never re-seek or re-decode a GOP.
const RAW_FRAME_CACHE_CAP: usize = 4;

/// A preview session over one project document. Construct once per editor
/// window; `frame()` seeks and composites on demand.
pub struct PreviewSession {
    reader: SourceReader,
    /// Path to the live `.blurcue` document, opened transiently in read-only
    /// WAL mode per composited frame so edits never trigger a full-DB backup
    /// into RAM and no persistent handle blocks staged-analysis file swaps.
    project_path: PathBuf,
    synced_head: RevisionId,
    preloaded_times_len: usize,
    compositor: Compositor,
    settings: Settings,
    raw_cache: VecDeque<(FrameKey, PreviewPixels)>,
}

impl PreviewSession {
    /// Open a preview session for a project at its current head revision.
    /// The session reads geometry transiently in read-only WAL mode per
    /// composited frame so edits, undo, and redo surface immediately without
    /// copying the database into memory.
    pub fn open(project_path: &Path, settings: Settings) -> Result<Self, EngineError> {
        let snap = Snapshot::open_read_only(project_path)?;
        let synced_head = snap.head_revision()?;
        let source = snap.source().map_err(EngineError::from)?;
        let mut reader = SourceReader::open(&source.path)?;
        let preloaded_times_len = Self::preload_index_if_available(&snap, &mut reader);
        drop(snap);
        Ok(Self {
            reader,
            project_path: project_path.to_path_buf(),
            synced_head,
            preloaded_times_len,
            compositor: Compositor::new(),
            settings,
            raw_cache: VecDeque::with_capacity(RAW_FRAME_CACHE_CAP),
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

    /// Records the latest observed document head revision and preloads the
    /// presentation-time index once background indexing has persisted it.
    /// O(1): never copies the database into memory.
    pub fn sync_to_revision(&mut self, head: RevisionId) -> Result<(), EngineError> {
        if self.synced_head != head {
            self.synced_head = head;
        }
        if self.preloaded_times_len == 0 {
            let snap = Snapshot::open_read_only(&self.project_path)?;
            self.preloaded_times_len = Self::preload_index_if_available(&snap, &mut self.reader);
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

    fn decode_raw_cached(&mut self, key: FrameKey) -> Result<PreviewPixels, EngineError> {
        if let Some(pos) = self.raw_cache.iter().position(|(k, _)| *k == key) {
            let entry = self.raw_cache.remove(pos).expect("valid index");
            let out = entry.1.clone();
            self.raw_cache.push_back(entry);
            return Ok(out);
        }
        self.reader.seek_presentation(key.index)?;
        let f = self
            .reader
            .next_video()?
            .ok_or_else(|| EngineError::Job(format!("frame {} beyond EOF", key.index.0)))?;
        let (width, height, stride) = (f.pixels.width(), f.pixels.height(), f.pixels.stride());
        let px = PreviewPixels {
            pixels: f.pixels.into_vec(),
            width,
            height,
            stride,
        };
        if self.raw_cache.len() >= RAW_FRAME_CACHE_CAP {
            self.raw_cache.pop_front();
        }
        self.raw_cache.push_back((key, px.clone()));
        Ok(px)
    }

    fn raw(&mut self, key: FrameKey) -> Result<PreviewPixels, EngineError> {
        self.decode_raw_cached(key)
    }

    fn frame_inner(
        &mut self,
        key: FrameKey,
        settings: &Settings,
    ) -> Result<PreviewPixels, EngineError> {
        let resolved = {
            let snap = Snapshot::open_read_only(&self.project_path)?;
            let display_size = snapshot_display_size(&snap)?;
            let effect = effect_for_display_height(&settings.render, display_size.1);
            shapes_for_frame(&snap, key, effect, settings.detector.box_margin)?
        };
        let mut raw = self.decode_raw_cached(key)?;
        if resolved.shapes.is_empty() {
            return Ok(raw);
        }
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
            let mut buf = crate::compositor::FrameBuf::new(&mut raw.pixels, raw.width, raw.height);
            self.compositor.apply(&mut buf, &resolved_shapes);
        }
        Ok(raw)
    }
}
