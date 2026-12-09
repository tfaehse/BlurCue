//! Reviewed export and preview: consume a saved project revision and render
//! accepted geometry with ZERO inference — no detector, ByteTrack or SAM
//! calls. Works with the SAM pack removed after masks were accepted.
//!
//! The export pins a revision at submission (via the project snapshot) and
//! opens its own source reader; concurrent edits afterwards create higher
//! revisions and never affect the running render. Preview requests go
//! through the same resolved-shape path, so reviewed preview and final
//! render agree pixel-for-pixel at the same resolution with overlays off.

use std::path::PathBuf;
use std::sync::Arc;

use blurcue_domain::{FrameIndex, FrameKey};
use blurcue_media::SourceReader;

use crate::EngineError;
use crate::compositor::{Compositor, Outline, RedactEffect, ResolvedShape};
use crate::pipeline::{
    AnalysisOut, AnalyzedFrame, AudioPacket, CancelFlag, FrameAnalyzer, FrameSink, PipelineTrace,
    QueueCaps, ShapeForRender, SinkStats, SourceFrame,
};
use crate::settings::Settings;

/// Options for a reviewed export, frozen at submission.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub project_path: PathBuf,
    pub output_video: PathBuf,
    /// Settings frozen at submission.
    pub settings: Settings,
    pub caps: QueueCaps,
}

/// One frame's accepted geometry resolved from a pinned revision.
#[derive(Clone, Debug)]
pub struct ResolvedFrameShapes {
    pub key: FrameKey,
    pub shapes: Vec<ShapeForRender>,
    /// Review markers attached to this frame (advisory; never rendered as
    /// redaction).
    pub review_markers: Vec<String>,
}

/// Fast frame shape resolver with pre-fetched suppressions and display size
/// (hoisted once per export job instead of re-querying SQLite per frame).
/// Which outline each track's boxes get, resolved once per snapshot.
pub struct OutlinePolicy {
    choice: crate::settings::ShapeChoice,
    /// Tracks drawn as ellipses under `ShapeChoice::Auto` (faces).
    auto_ellipses: std::collections::HashSet<blurcue_domain::TrackId>,
}

impl OutlinePolicy {
    pub fn new(
        snapshot: &blurcue_project::snapshot::Snapshot,
        choice: crate::settings::ShapeChoice,
    ) -> Result<Self, EngineError> {
        let mut auto_ellipses = std::collections::HashSet::new();
        if choice == crate::settings::ShapeChoice::Auto {
            let classes = snapshot.class_map().map_err(EngineError::from)?;
            let face = classes.id_of("face");
            for track in snapshot.tracks().map_err(EngineError::from)? {
                if Some(track.class) == face {
                    auto_ellipses.insert(track.id);
                }
            }
        }
        Ok(Self {
            choice,
            auto_ellipses,
        })
    }

    pub fn outline(&self, track: blurcue_domain::TrackId) -> Outline {
        use crate::settings::ShapeChoice;
        match self.choice {
            ShapeChoice::Rectangle => Outline::Rect,
            ShapeChoice::Ellipse => Outline::Ellipse,
            ShapeChoice::Auto if self.auto_ellipses.contains(&track) => Outline::Ellipse,
            ShapeChoice::Auto => Outline::Rect,
        }
    }
}

fn shapes_for_frame_cached(
    snapshot: &blurcue_project::snapshot::Snapshot,
    key: FrameKey,
    effect: crate::pipeline::EffectForRender,
    margin: f32,
    suppressions: &[blurcue_domain::Suppression],
    (dw, dh): (u32, u32),
    outlines: &OutlinePolicy,
) -> Result<Vec<ShapeForRender>, EngineError> {
    let observations = snapshot.observations_at(key).map_err(EngineError::from)?;
    let mut shapes = Vec::with_capacity(observations.len());
    for obs in observations {
        let idx = FrameIndex(obs.frame.index.0);
        if suppressions
            .iter()
            .any(|s| s.track == obs.track && idx >= s.from && idx <= s.to)
        {
            continue; // explicit user decision: no redaction on this span
        }
        let rect = obs.rect.grow(margin);
        let mask = obs.mask.and_then(|id| snapshot.mask(id).ok().flatten());
        shapes.push(ShapeForRender {
            rect_px: rect.to_pixel(dw, dh).into_tuple(),
            mask: mask.map(|m| (m.bounds.into_tuple(), m.width, m.height, m.data)),
            effect,
            outline: outlines.outline(obs.track),
        });
    }
    Ok(shapes)
}

/// Query accepted shapes for one frame from a pinned snapshot. Shared by
/// preview (single frames) and export (all frames) so both agree.
pub fn shapes_for_frame(
    snapshot: &blurcue_project::snapshot::Snapshot,
    key: FrameKey,
    effect: crate::pipeline::EffectForRender,
    margin: f32,
    shape: crate::settings::ShapeChoice,
) -> Result<ResolvedFrameShapes, EngineError> {
    let suppressions = snapshot.suppressions().map_err(EngineError::from)?;
    let display_size = snapshot_display_size(snapshot)?;
    let outlines = OutlinePolicy::new(snapshot, shape)?;
    let shapes = shapes_for_frame_cached(
        snapshot,
        key,
        effect,
        margin,
        &suppressions,
        display_size,
        &outlines,
    )?;
    let mut markers = Vec::new();
    // Stale coverage on this frame is advisory in previews (the export
    // itself refuses outright): surface it wherever the frame is inspected.
    for span in snapshot.stale_spans().map_err(EngineError::from)? {
        if key.index.0 >= span.from.0 && key.index.0 <= span.to.0 {
            markers.push(format!(
                "stale coverage (track {} predates the seed edit)",
                span.track.0
            ));
        }
    }
    Ok(ResolvedFrameShapes {
        key,
        shapes,
        review_markers: markers,
    })
}

pub(crate) fn snapshot_display_size(
    snapshot: &blurcue_project::snapshot::Snapshot,
) -> Result<(u32, u32), EngineError> {
    let source = snapshot.source().map_err(EngineError::from)?;
    let tf = blurcue_domain::DisplayTransform::new(
        source.orientation,
        source.coded_width,
        source.coded_height,
    );
    Ok(tf.display_size())
}

/// Scale configured redaction strength from the 1080p reference height to the
/// target display height while preserving visible redaction on low-res clips.
pub(crate) fn effect_for_display_height(
    render: &crate::settings::RenderSettings,
    display_height: u32,
) -> crate::pipeline::EffectForRender {
    let scale = (display_height as f32 / 1080.0).max(1.0);
    match render.effect {
        crate::settings::EffectChoice::Blur | crate::settings::EffectChoice::SoftBlur => {
            let radius_px = if render.blur_radius_px == 0 {
                0
            } else {
                ((render.blur_radius_px as f32 * scale).round() as u32).max(1)
            };
            crate::pipeline::EffectForRender::Blur {
                radius_px,
                strong: render.effect == crate::settings::EffectChoice::Blur,
            }
        }
        crate::settings::EffectChoice::Pixelate => {
            let block_px = if render.pixelate_block_px == 0 {
                0
            } else {
                ((render.pixelate_block_px as f32 * scale).round() as u32).max(2)
            };
            crate::pipeline::EffectForRender::Pixelate { block_px }
        }
        crate::settings::EffectChoice::Blackout => crate::pipeline::EffectForRender::Blackout,
    }
}

/// Human-readable list of stale ranges: `track 3 frames 11–14, 16–19`.
pub fn format_stale_ranges(ranges: &[blurcue_domain::StaleSpan]) -> String {
    ranges
        .iter()
        .map(|s| {
            if s.from == s.to {
                format!("track {} frame {}", s.track.0, s.from.0)
            } else {
                format!("track {} frames {}–{}", s.track.0, s.from.0, s.to.0)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Reviewed export: renders the pinned revision through the threaded
/// decode -> shapes -> composite+encode pipeline (one forward decode,
/// presentation order preserved, audio copied alongside).
pub fn run_reviewed_export(
    opts: RenderOptions,
    cancel: CancelFlag,
    trace: Arc<PipelineTrace>,
) -> Result<crate::jobs::JobReceipt, EngineError> {
    // Pin the revision: snapshot at submission time. A concurrent edit afterwards
    // produces a newer revision on the live document — the snapshot is frozen.
    let doc = blurcue_project::ProjectDocument::open(&opts.project_path)?;
    let revision = doc.head_revision()?;
    let snapshot = doc.snapshot()?;
    // Gate BEFORE any output is written: derived frames whose committed
    // coverage predates the seed edit they depend on must never silently
    // reach a reviewed export. The exact ranges are named so the user can
    // finish the pending work (retrack) or review them.
    let stale = snapshot.stale_spans().map_err(EngineError::from)?;
    if !stale.is_empty() {
        return Err(EngineError::StaleCoverage(format_stale_ranges(&stale)));
    }
    let source = snapshot.source().map_err(EngineError::from)?;

    let reader = SourceReader::open(&source.path)?;
    let video = reader.probe().video.clone().ok_or_else(|| {
        EngineError::Media(blurcue_media::MediaError::UnsupportedInput(
            "no video stream".into(),
        ))
    })?;

    let strip_audio = opts.settings.export.strip_audio;
    let nominal_fps = video
        .nominal_fps
        .filter(|r| r.num > 0 && r.den > 0)
        .map(|r| r.num as f32 / r.den as f32);
    let writer = blurcue_media::OutputWriter::create(
        &opts.output_video,
        blurcue_media::EncoderConfig {
            width: video.display_width,
            height: video.display_height,
            time_base: video.time_base,
            nominal_fps,
            crf: opts.settings.export.video_crf,
            preset: opts.settings.export.video_preset.clone(),
            color: video.output_color(),
            audio: if strip_audio || reader.probe().audio_streams.is_empty() {
                blurcue_media::AudioMuxPlan::None
            } else {
                let mut plans = Vec::new();
                for a in &reader.probe().audio_streams {
                    plans.push(reader.audio_copy_plan(a.stream_index)?);
                }
                blurcue_media::AudioMuxPlan::Copy(plans)
            },
        },
    )?;

    let display_size = snapshot_display_size(&snapshot)?;
    let analyzer = ReviewedShapes {
        suppressions: snapshot.suppressions().map_err(EngineError::from)?,
        effect: effect_for_display_height(&opts.settings.render, display_size.1),
        margin: opts.settings.detector.box_margin,
        display_size,
        outlines: OutlinePolicy::new(&snapshot, opts.settings.render.shape)?,
        snapshot,
    };
    let sink = EncodeSink {
        writer: Some(writer),
        compositor: Compositor::new(),
        strip_audio,
        frames: 0,
        audio: 0,
    };
    let stats = super::run_direct_pipeline(
        Box::new(super::direct::MediaFrameSource { reader }),
        Box::new(analyzer),
        Box::new(sink),
        opts.caps,
        cancel,
        trace,
    )?;
    let hash = super::direct::sha256_of(&opts.output_video)?;
    Ok(crate::jobs::JobReceipt {
        kind: crate::jobs::JobKind::Render,
        outputs: vec![opts.output_video.clone()],
        output_sha256: vec![hash],
        frames_written: stats.frames_written,
        audio_packets_written: stats.audio_packets_written,
        revision: Some(revision.0),
        job_tag: format!("render-rev{}", revision.0),
        detector_schedule: None, // zero inference: pure render
    })
}

/// "Analysis" stage of a reviewed export: zero inference, it looks up the
/// pinned revision's accepted shapes for each frame.
struct ReviewedShapes {
    snapshot: blurcue_project::snapshot::Snapshot,
    suppressions: Vec<blurcue_domain::Suppression>,
    effect: crate::pipeline::EffectForRender,
    margin: f32,
    display_size: (u32, u32),
    outlines: OutlinePolicy,
}

impl FrameAnalyzer for ReviewedShapes {
    fn analyze(&mut self, frame: &SourceFrame) -> Result<AnalysisOut, EngineError> {
        let key = FrameKey::new(blurcue_media::SOURCE_ID, FrameIndex(frame.index));
        let shapes = shapes_for_frame_cached(
            &self.snapshot,
            key,
            self.effect,
            self.margin,
            &self.suppressions,
            self.display_size,
            &self.outlines,
        )?;
        Ok(AnalysisOut {
            view_calls: 0,
            tracker_ticks: 0,
            detection_count: shapes.len(),
            shapes,
        })
    }
}

/// Render stage: composites each frame and hands it to the encoder/muxer.
struct EncodeSink {
    writer: Option<blurcue_media::OutputWriter>,
    compositor: Compositor,
    strip_audio: bool,
    frames: u64,
    audio: u64,
}

impl EncodeSink {
    fn writer(&mut self) -> &mut blurcue_media::OutputWriter {
        self.writer.as_mut().expect("writer lives until finalize")
    }
}

impl FrameSink for EncodeSink {
    fn write_frame(&mut self, frame: AnalyzedFrame) -> Result<(), EngineError> {
        let mut pixels = blurcue_media::FramePixels::new(
            frame.pixels,
            frame.width,
            frame.height,
            frame.width * 3,
        )?;
        composite_frame_in_place(&self.compositor, &mut pixels, frame.shapes);
        self.writer().write_video(&pixels, frame.pts)?;
        self.frames += 1;
        Ok(())
    }

    fn write_audio(&mut self, packet: &AudioPacket) -> Result<(), EngineError> {
        if !self.strip_audio {
            self.writer()
                .write_audio_packet(&packet.media, packet.pts_out)?;
            self.audio += 1;
        }
        Ok(())
    }

    fn finalize(mut self: Box<Self>) -> Result<SinkStats, EngineError> {
        if let Some(writer) = self.writer.take() {
            writer.finalize()?;
        }
        Ok(SinkStats {
            frames_written: self.frames,
            audio_packets_written: self.audio,
        })
    }

    fn discard(self: Box<Self>) {
        // Dropping the writer discards the staged temp file (no rename).
    }
}

/// Convert render-handoff shapes into compositor shapes (moves mask data;
/// invalid geometry is skipped and logged instead of panicking).
pub(crate) fn resolve_shapes(shapes: Vec<ShapeForRender>) -> Vec<ResolvedShape> {
    shapes
        .into_iter()
        .filter_map(|s| {
            let rect_px =
                blurcue_domain::PixelRect::new(s.rect_px.0, s.rect_px.1, s.rect_px.2, s.rect_px.3)
                    .ok()?;
            let mask = match s.mask {
                None => None,
                Some((b, _w, _h, data)) => {
                    let bounds = blurcue_domain::PixelRect::new(b.0, b.1, b.2, b.3).ok();
                    match bounds.and_then(|b| blurcue_domain::RoiMask::new(b, data).ok()) {
                        Some(mask) => Some(mask),
                        None => {
                            // Fall back to the box: never less redaction.
                            log::warn!("invalid stored mask; redacting the box instead");
                            None
                        }
                    }
                }
            };
            Some(ResolvedShape {
                rect_px,
                outline: s.outline,
                mask,
                effect: match s.effect {
                    crate::pipeline::EffectForRender::Blur { radius_px, strong } => {
                        RedactEffect::Blur { radius_px, strong }
                    }
                    crate::pipeline::EffectForRender::Pixelate { block_px } => {
                        RedactEffect::Pixelate { block_px }
                    }
                    crate::pipeline::EffectForRender::Blackout => RedactEffect::Blackout,
                },
            })
        })
        .collect()
}

/// Composite one decoded frame in place with resolved shapes; the shared CPU
/// reference compositor guarantees preview/export equality.
pub(crate) fn composite_frame_in_place(
    compositor: &Compositor,
    pixels: &mut blurcue_media::FramePixels,
    shapes: Vec<ShapeForRender>,
) {
    if shapes.is_empty() {
        return;
    }
    let resolved = resolve_shapes(shapes);
    let (w, h) = (pixels.width(), pixels.height());
    let mut buf = crate::compositor::FrameBuf::new(pixels.as_mut_slice(), w, h);
    compositor.apply(&mut buf, &resolved);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn reviewed_export_respects_strip_audio() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/clips/cfr59_94_one_audio.mp4");
        assert!(fixture.is_file(), "fixture missing: {}", fixture.display());

        let dir = std::env::temp_dir().join(format!("blurcue-strip-audio-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tempdir");
        let project_path = dir.join("audio.blurcue");
        let probe = blurcue_media::SourceReader::open(&fixture)
            .expect("open fixture")
            .probe()
            .clone();
        assert!(
            !probe.audio_streams.is_empty(),
            "fixture must contain an audio stream"
        );
        let video = probe.video.expect("video stream");
        let source = blurcue_project::SourceBinding {
            path: fixture.clone(),
            stream_index: video.stream_index,
            fingerprint: probe.fingerprint.content,
            bytes: probe.fingerprint.bytes,
            duration_seconds: probe.duration_seconds,
            coded_width: video.coded_width,
            coded_height: video.coded_height,
            orientation: video.orientation,
            time_base: video.time_base,
            start_pts: video.start_pts,
        };
        blurcue_project::ProjectDocument::create(
            &project_path,
            source,
            &blurcue_domain::ClassMap::application(),
        )
        .expect("create project");

        // 1. Default (strip_audio = false) copies the source audio stream.
        let with_audio = dir.join("with_audio.mp4");
        let mut settings = Settings::default();
        settings.export.strip_audio = false;
        let receipt_keep = run_reviewed_export(
            RenderOptions {
                project_path: project_path.clone(),
                output_video: with_audio.clone(),
                settings: settings.clone(),
                caps: QueueCaps::default(),
            },
            CancelFlag::new(),
            Arc::new(PipelineTrace::default()),
        )
        .expect("export with audio");
        assert!(receipt_keep.audio_packets_written > 0);
        let kept_probe = blurcue_media::SourceReader::open(&with_audio)
            .expect("open kept")
            .probe()
            .clone();
        assert_eq!(kept_probe.audio_streams.len(), 1);

        // 2. strip_audio = true drops all audio streams and packets.
        let muted = dir.join("muted.mp4");
        settings.export.strip_audio = true;
        let receipt_muted = run_reviewed_export(
            RenderOptions {
                project_path,
                output_video: muted.clone(),
                settings,
                caps: QueueCaps::default(),
            },
            CancelFlag::new(),
            Arc::new(PipelineTrace::default()),
        )
        .expect("export stripped audio");
        assert_eq!(receipt_muted.audio_packets_written, 0);
        assert_eq!(receipt_muted.frames_written, receipt_keep.frames_written);
        let muted_probe = blurcue_media::SourceReader::open(&muted)
            .expect("open muted")
            .probe()
            .clone();
        assert!(muted_probe.audio_streams.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
