// Scenario validation at the engine boundary (the same operations the
// installed app drives through the UI): open -> real playback indexing ->
// draw BEFORE analysis -> staged auto-annotate into the SAME document ->
// edits preserved -> suppress/restore -> undo/redo -> preview freshness ->
// export with pixel verification -> reopen with stable IDs.
//
// Runs on the committed CFR fixture (no external media required); the
// "detector" is a deterministic fake analyzer that reproduces a
// late-detection scenario: a plate-like object first detected at frame 30,
// frames 28-29 recovered by hand.

use std::path::PathBuf;
use std::sync::Arc;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, FrameSpan, NormalizedRect, ObservationOrigin,
    SourceId,
};
use blurcue_engine::capabilities::PreviewKind;
use blurcue_engine::editor::EditorSession;
use blurcue_engine::media_index::build_presentation_times;
use blurcue_engine::pipeline::analyze::{
    AnalyzerFactory, StagedAnalysisOptions, run_analyze_staged,
};
use blurcue_engine::pipeline::render::{RenderOptions, run_reviewed_export};
use blurcue_engine::pipeline::{CancelFlag, FrameAnalyzer, PipelineTrace, SourceFrame};
use blurcue_engine::preview::PreviewSession;
use blurcue_engine::settings::{EffectChoice, RenderSettings, Settings};
use blurcue_media::SourceReader;
use blurcue_project::document::{IngestDetection, IngestFrame, ProjectDocument, TrackEvent};

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
    p
}

fn key(i: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(i))
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).unwrap()
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("blurcue-scenario-{}-{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The late-detected object: detection spans 30..85, drifting left. Frames
/// 28-29 are "missed" (the user must draw them by hand).
struct LateDetector {
    project: ProjectDocument,
    first_seen_sent: bool,
}

impl FrameAnalyzer for LateDetector {
    fn analyze(
        &mut self,
        frame: &SourceFrame,
    ) -> Result<blurcue_engine::pipeline::AnalysisOut, blurcue_engine::EngineError> {
        let empty = blurcue_engine::pipeline::AnalysisOut {
            view_calls: 1,
            tracker_ticks: 1,
            detection_count: 0,
            shapes: Vec::new(),
        };
        if !(30..85).contains(&frame.index) {
            return Ok(empty);
        }
        let mut events = Vec::new();
        if !self.first_seen_sent {
            events.push(TrackEvent::SessionFirstSeen {
                session_track: 1,
                class: ClassId(3), // plate
                origin: blurcue_domain::TrackOrigin::Detection,
            });
            self.first_seen_sent = true;
        }
        let t = (frame.index - 30) as f32 / 55.0;
        // 640x360 display space: the object slides right-to-left.
        let x = (0.80 - 0.62 * t).clamp(0.0, 0.6);
        let ingest = IngestFrame {
            key: key(frame.index),
            time: blurcue_domain::MediaTime::new(
                frame.pts,
                blurcue_domain::Rational::new(frame.time_base.0, frame.time_base.1),
            ),
            detections: vec![IngestDetection {
                session_track: 1,
                class: ClassId(3),
                rect: rect(x, 0.55, 0.18, 0.10),
                origin: ObservationOrigin::Detection,
                score: Some(0.94),
                anchor: None,
            }],
            track_events: events,
        };
        self.project
            .ingest_frame(ingest)
            .map_err(blurcue_engine::EngineError::from)?;
        Ok(blurcue_engine::pipeline::AnalysisOut {
            view_calls: 1,
            tracker_ticks: 1,
            detection_count: 1,
            shapes: Vec::new(),
        })
    }
}

fn late_detector_factory() -> AnalyzerFactory {
    Box::new(|staging_path: &std::path::Path, _settings| {
        Ok(Box::new(LateDetector {
            project: ProjectDocument::open(staging_path)?,
            first_seen_sent: false,
        }) as Box<dyn FrameAnalyzer>)
    })
}

fn blackout_settings() -> Settings {
    Settings {
        render: RenderSettings {
            effect: EffectChoice::Blackout,
            ..Settings::default().render
        },
        ..Settings::default()
    }
}

#[test]
fn track_editor_scenario_passes() {
    let work = temp_dir("work");
    let project_path = work.join("scenario.blurcue");

    // --- 1. Open video (project created from media) + playback indexing ---
    let mut session = EditorSession::create_from_video(&project_path, &fixture()).unwrap();
    assert_eq!(
        session.frame_count(SourceId(1)).unwrap(),
        0,
        "a fresh project has an empty timeline until the index lands"
    );
    let cancel = CancelFlag::new();
    let times =
        build_presentation_times(&fixture(), &mut |_, _| {}, &cancel).expect("indexing succeeds");
    assert_eq!(times.len(), 90);
    let inserted = session
        .persist_presentation_times(SourceId(1), &times)
        .unwrap();
    assert_eq!(inserted, 90);
    assert_eq!(session.frame_count(SourceId(1)).unwrap(), 90);

    // --- 2. Draw a manual box BEFORE analysis on a frame the detector will
    //        miss (28) — the box must survive everything that follows. ------
    let manual_rect = rect(0.795, 0.55, 0.18, 0.10);
    let base = session.head_revision().unwrap();
    let out = session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(28),
                class: ClassId(3),
                rect: manual_rect,
            },
            base,
        )
        .unwrap();
    let manual_track = out.created_tracks[0];

    // --- 3. Staged auto-annotate INTO the open document (no sibling DB) ---
    let base = session.head_revision().unwrap();
    let staged = run_analyze_staged(
        StagedAnalysisOptions {
            project_path: project_path.clone(),
            base_revision: base,
            settings: Settings::default(),
            detector_device: blurcue_engine::DeviceChoice::Auto,
            caps: Default::default(),
            backfill: Default::default(),
            user_dirs: blurcue_engine::resources::UserDirs::from_os(),
        },
        CancelFlag::new(),
        Arc::new(PipelineTrace::default()),
        late_detector_factory(),
    )
    .expect("staged analysis");
    session
        .publish_staged(&staged.staging_path, staged.base_revision)
        .unwrap();
    assert_eq!(session.generation().unwrap(), 1);
    assert!(
        !staged.staging_path.exists(),
        "no staging file may survive publish"
    );
    let detector_track = session
        .tracks()
        .unwrap()
        .iter()
        .find(|t| t.origin == blurcue_domain::TrackOrigin::Detection)
        .map(|t| t.id)
        .expect("detector track exists");
    assert_ne!(
        detector_track, manual_track,
        "manual and detected objects keep separate stable tracks"
    );

    // --- 4. Close the gap by hand: anchor at 30 + interpolate 28..=30 so the
    //        missed frame 29 is covered by the MANUAL track. ---------------
    let base = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::AddObservation {
                track: manual_track,
                frame: key(30),
                rect: rect(0.787, 0.55, 0.18, 0.10),
                origin: blurcue_domain::ObservationOrigin::Manual,
            },
            base,
        )
        .unwrap();
    let base = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::InterpolateGeometry {
                track: manual_track,
                from: key(28),
                to: key(30),
            },
            base,
        )
        .unwrap();
    let recovered = session.observations_at(key(29)).unwrap();
    assert_eq!(
        recovered.len(),
        1,
        "interpolation covers the missed frame 29"
    );
    assert_eq!(recovered[0].origin, ObservationOrigin::Interpolated);

    // --- 5. Suppress the manual span and restore it: geometry survives. ---
    let base = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::SuppressSpan {
                track: manual_track,
                span: FrameSpan::new(FrameIndex(28), FrameIndex(30)),
            },
            base,
        )
        .unwrap();
    assert!(session.observations_at(key(29)).unwrap().is_empty());
    let sup = session.suppressions().unwrap().remove(0);
    let base = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::RemoveSuppression {
                suppression: sup.id,
            },
            base,
        )
        .unwrap();
    let restored = session.observations_at(key(29)).unwrap();
    assert_eq!(restored.len(), 1, "removal restores the geometry");
    assert!(restored[0].rect.w > 0.0);

    // --- 6. Undo/redo across the suppression removal with PREVIEW
    //        freshness: the composited preview must follow the head. -------
    let settings = blackout_settings();
    let mut preview = PreviewSession::open(&project_path, settings.clone()).unwrap();
    let frame29_px = |preview: &mut PreviewSession, head| -> bool {
        preview.sync_to_revision(head).unwrap();
        let px = preview
            .frame_with(key(29), PreviewKind::Preview, &settings)
            .unwrap();
        let r = restored[0].rect.to_pixel(px.width, px.height);
        let (cx, cy) = (r.x + r.w / 2, r.y + r.h / 2);
        let off = (cy as usize * px.width as usize * 3) + (cx as usize * 3);
        px.pixels[off..off + 3] == [8, 8, 8]
    };
    let head_restored = session.head_revision().unwrap();
    assert!(
        frame29_px(&mut preview, head_restored),
        "restored span redacts frame 29 in the preview"
    );
    let base = session.head_revision().unwrap();
    let rev_undone = session.undo(base).unwrap().revision;
    assert!(
        !frame29_px(&mut preview, rev_undone),
        "after undo (suppression back) frame 29 must NOT be redacted"
    );
    let base = session.head_revision().unwrap();
    let rev_redone = session.redo(base).unwrap().revision;
    assert!(
        frame29_px(&mut preview, rev_redone),
        "after redo (span restored) frame 29 must be redacted again"
    );

    // --- 7. Export the reviewed project; the missed frame 29 is redacted
    //        in the EXPORT exactly like in the preview. -------------------
    let output = work.join("scenario-export.mp4");
    let receipt = run_reviewed_export(
        RenderOptions {
            project_path: project_path.clone(),
            output_video: output.clone(),
            settings: blackout_settings(),
            caps: Default::default(),
        },
        CancelFlag::new(),
        Arc::new(PipelineTrace::default()),
    )
    .unwrap();
    assert_eq!(receipt.frames_written, 90);

    let mut reader = SourceReader::open(&output).unwrap();
    for _ in 0..=28 {
        reader.next_video().unwrap();
    }
    let f29 = reader.next_video().unwrap().unwrap();
    assert_eq!(f29.index.0, 29);
    let px = restored[0]
        .rect
        .to_pixel(f29.pixels.width(), f29.pixels.height());
    let (cx, cy) = (px.x + px.w / 2, px.y + px.h / 2);
    let off = (cy as usize * f29.pixels.stride() as usize) + (cx as usize * 3);
    let got = &f29.pixels.as_slice()[off..off + 3];
    assert!(
        got.iter().all(|&c| c.abs_diff(8) <= 12),
        "the hand-recovered frame 29 IS redacted in the export: got {got:?}"
    );

    // --- 8. Reopen: all state survives with stable track IDs. -------------
    drop(session);
    drop(preview);
    let reopened = EditorSession::open(&project_path).unwrap();
    let tracks = reopened.tracks().unwrap();
    assert_eq!(tracks.len(), 2, "detector track + manual track");
    assert!(
        tracks.iter().any(|t| t.id == manual_track && t.is_manual()),
        "manual track ID stable across reopen"
    );
    assert!(tracks.iter().any(|t| t.id == detector_track));
    assert_eq!(reopened.frame_count(SourceId(1)).unwrap(), 90);
    assert_eq!(reopened.generation().unwrap(), 1);
    let obs29 = reopened.observations_at(key(29)).unwrap();
    assert_eq!(obs29.len(), 1);
    assert_eq!(
        obs29[0].rect, restored[0].rect,
        "recovered geometry survives reopen"
    );

    println!(
        "SCENARIO PASS: open + index, draw-before-analysis, staged one-project analysis, \
         interpolate over missed frames, suppress/restore, undo/redo preview freshness, \
         export pixel equality, reopen with stable IDs"
    );
    let _ = std::fs::remove_dir_all(&work);
}
