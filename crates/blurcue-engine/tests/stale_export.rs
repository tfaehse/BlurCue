//! Reviewed-export consistency: a reviewed export must never silently render
//! stale coverage. When committed geometry predates the seed edit its
//! dependents were computed from (a cancelled, failed, superseded or
//! never-started retrack), the export is refused BEFORE anything is written
//! and names the exact track/frame ranges. A retrack patch (or undo)
//! resolves the ranges and the export succeeds.
//!
//! Zero inference: the reviewed export consumes a saved revision only.

use std::path::PathBuf;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, NormalizedRect, ObservationOrigin, SourceId,
    TrackId, TrackingPatchBox,
};
use blurcue_media::SourceReader;
use blurcue_project::document::SourceBinding;

use blurcue_engine::editor::EditorSession;
use blurcue_engine::pipeline::CancelFlag;
use blurcue_engine::pipeline::render::{RenderOptions, run_reviewed_export};
use blurcue_engine::settings::Settings;

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(
        p.is_file(),
        "fixture missing: {} (see tests/fixtures/clips/README.md)",
        p.display()
    );
    p
}

fn source_binding(video: &std::path::Path) -> SourceBinding {
    let reader = SourceReader::open(video).unwrap();
    let probe = reader.probe().clone();
    let v = probe.video.clone().unwrap();
    SourceBinding {
        path: video.to_path_buf(),
        stream_index: v.stream_index,
        fingerprint: probe.fingerprint.content.clone(),
        bytes: probe.fingerprint.bytes,
        duration_seconds: probe.fingerprint.duration_seconds,
        coded_width: v.coded_width,
        coded_height: v.coded_height,
        orientation: v.orientation,
        time_base: v.time_base,
        start_pts: v.start_pts,
    }
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).unwrap()
}

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

fn export(
    project: &std::path::Path,
    output: &std::path::Path,
) -> Result<blurcue_engine::jobs::JobReceipt, blurcue_engine::EngineError> {
    run_reviewed_export(
        RenderOptions {
            project_path: project.to_path_buf(),
            output_video: output.to_path_buf(),
            settings: Settings::default(),
            caps: Default::default(),
        },
        CancelFlag::new(),
        std::sync::Arc::new(blurcue_engine::pipeline::PipelineTrace::default()),
    )
}

#[test]
fn reviewed_export_refuses_stale_ranges_then_succeeds_after_the_retrack() {
    let video = fixture();
    let work = std::env::temp_dir().join(format!("blurcue-stale-export-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let project_path = work.join("stale.blurcue");
    let output = work.join("stale-export.mp4");

    // Draw at 0, track forwards through 10 (derived rows), move frame 6:
    // the dependent rows 1–5 and 7–10 hold coverage computed from the OLD
    // seed geometry. No retrack has run (simulates cancelled/failed/pending).
    let mut session = EditorSession::create(&project_path, source_binding(&video)).unwrap();
    let track = session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(0),
                class: ClassId(1),
                rect: rect(0.10, 0.10, 0.20, 0.20),
            },
            session.head_revision().unwrap(),
        )
        .unwrap()
        .created_tracks
        .remove(0);
    for f in 1..=10u32 {
        session
            .apply_edit(
                EditCommand::AddObservation {
                    track,
                    frame: key(f),
                    rect: rect(0.11, 0.10, 0.20, 0.20),
                    origin: ObservationOrigin::Propagation,
                },
                session.head_revision().unwrap(),
            )
            .unwrap();
    }
    session
        .apply_edit(
            EditCommand::SetObservationRect {
                track,
                frame: key(6),
                rect: rect(0.16, 0.12, 0.20, 0.20),
            },
            session.head_revision().unwrap(),
        )
        .unwrap();
    let stale = session.stale_spans().unwrap();
    assert_eq!(
        stale,
        vec![
            blurcue_domain::StaleSpan {
                track,
                from: FrameIndex(1),
                to: FrameIndex(5)
            },
            blurcue_domain::StaleSpan {
                track,
                from: FrameIndex(7),
                to: FrameIndex(10)
            },
        ]
    );
    drop(session);

    // The export is refused and writes NOTHING.
    let err = export(&project_path, &output).expect_err("stale export refused");
    let text = err.to_string();
    assert!(text.contains("stale coverage"), "{text}");
    assert!(
        text.contains("track 1 frames 1–5") && text.contains("7–10"),
        "the exact ranges are named: {text}"
    );
    assert!(!output.exists(), "no output file on refusal");

    // The retrack lands: one undoable patch replaces the flagged rows and
    // clears the flags. The export then succeeds for real.
    let mut session = EditorSession::open(&project_path).unwrap();
    let boxes: Vec<TrackingPatchBox> = [1u32, 2, 3, 4, 5, 7, 8, 9, 10]
        .iter()
        .map(|&f| TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect(0.15, 0.11, 0.20, 0.20),
            confidence: 0.9,
        })
        .collect();
    session
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track: TrackId(track.0),
                seed: key(6),
                boxes,
            },
            session.head_revision().unwrap(),
        )
        .unwrap();
    assert!(
        session.stale_spans().unwrap().is_empty(),
        "the patch resolves the flagged rows"
    );
    drop(session);

    let receipt = export(&project_path, &output).expect("export succeeds after retrack");
    assert_eq!(receipt.frames_written, 90, "fixture has 90 frames");
    assert!(output.is_file());
}
