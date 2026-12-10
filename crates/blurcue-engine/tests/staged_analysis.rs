//! Staged auto-annotate into the OPEN document (one-project analysis):
//! manual anchors, accepted masks and suppressions survive reanalysis; a
//! suppressed interval is never resurrected; an intervening edit makes the
//! staged result stale (prior generation kept); failure/cancellation keeps
//! the open document intact. Deterministic fake analyzers — no detector.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, FrameSpan, NormalizedRect, ObservationOrigin,
    RoiMask, SourceId,
};
use blurcue_engine::editor::EditorSession;
use blurcue_engine::pipeline::analyze::{
    AnalyzerFactory, StagedAnalysisOptions, run_analyze_staged,
};
use blurcue_engine::pipeline::{CancelFlag, FrameAnalyzer, PipelineTrace, SourceFrame};
use blurcue_project::document::{IngestDetection, IngestFrame, ProjectDocument, TrackEvent};

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
    p
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("blurcue-staged-{}-{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn rect(x: f32, y: f32, w: f32, h: f32) -> NormalizedRect {
    NormalizedRect::new(x, y, w, h).unwrap()
}

fn key(i: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(i))
}

/// Deterministic fake "detector": session track `session_track` produces one
/// detection per frame in `frames` (drifting box) with the review events the
/// real pipeline emits on first sight. Ingests into the staged document the
/// factory receives — exactly what the production analyzer does.
struct FakeDetectorAnalyzer {
    project: ProjectDocument,
    session_track: u64,
    class: ClassId,
    frames: std::ops::Range<u32>,
    first_seen_sent: bool,
}

impl FrameAnalyzer for FakeDetectorAnalyzer {
    fn analyze(
        &mut self,
        frame: &SourceFrame,
    ) -> Result<blurcue_engine::pipeline::AnalysisOut, blurcue_engine::EngineError> {
        if !self.frames.contains(&frame.index) {
            return Ok(blurcue_engine::pipeline::AnalysisOut {
                view_calls: 1,
                tracker_ticks: 1,
                detection_count: 0,
                shapes: Vec::new(),
            });
        }
        let mut events = Vec::new();
        if !self.first_seen_sent {
            events.push(TrackEvent::SessionFirstSeen {
                session_track: self.session_track,
                class: self.class,
                origin: blurcue_domain::TrackOrigin::Detection,
            });
            self.first_seen_sent = true;
        }
        let t = (frame.index - self.frames.start) as f32 / 20.0;
        let ingest = IngestFrame {
            key: key(frame.index),
            time: blurcue_domain::MediaTime::new(
                frame.pts,
                blurcue_domain::Rational::new(frame.time_base.0, frame.time_base.1),
            ),
            detections: vec![IngestDetection {
                session_track: self.session_track,
                class: self.class,
                rect: rect((0.2 + 0.3 * t).clamp(0.0, 0.6), 0.3, 0.2, 0.2),
                origin: ObservationOrigin::Detection,
                score: Some(0.9),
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

fn fake_factory(
    session_track: u64,
    class: ClassId,
    frames: std::ops::Range<u32>,
) -> AnalyzerFactory {
    Box::new(move |staging_path: &Path, _settings| {
        Ok(Box::new(FakeDetectorAnalyzer {
            project: ProjectDocument::open(staging_path)?,
            session_track,
            class,
            frames: frames.clone(),
            first_seen_sent: false,
        }) as Box<dyn FrameAnalyzer>)
    })
}

fn staged_opts(project: &Path, base: blurcue_domain::RevisionId) -> StagedAnalysisOptions {
    StagedAnalysisOptions {
        project_path: project.to_path_buf(),
        base_revision: base,
        settings: blurcue_engine::settings::Settings::default(),
        detector_device: blurcue_engine::DeviceChoice::Auto,
        caps: Default::default(),
        backfill: Default::default(),
        user_dirs: blurcue_engine::resources::UserDirs::from_os(),
    }
}

fn trace() -> Arc<PipelineTrace> {
    Arc::new(PipelineTrace::default())
}

/// The full one-project analysis story: draw BEFORE analysis, analyze into
/// the SAME document, accept a mask, suppress an interval, rerun — manual
/// anchor, accepted mask and suppression all survive; the suppressed
/// interval is NOT resurrected; track IDs are stable across generations.
#[test]
fn staged_analysis_preserves_manual_edits_masks_and_suppressions() {
    let work = temp_dir("preserve");
    let project = work.join("one.blurcue");
    let mut session = EditorSession::create_from_video(&project, &fixture()).unwrap();

    // Draw a manual box BEFORE any analysis (the P0 regression scenario).
    let base = session.head_revision().unwrap();
    let manual_rect = rect(0.05, 0.05, 0.15, 0.15);
    let out = session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(10),
                class: ClassId(1),
                rect: manual_rect,
            },
            base,
        )
        .unwrap();
    let manual_track = out.created_tracks[0];

    // Analysis #1 into the OPEN document (frames 0..30 of session track 7).
    let base = session.head_revision().unwrap();
    let staged = run_analyze_staged(
        staged_opts(&project, base),
        CancelFlag::new(),
        trace(),
        fake_factory(7, ClassId(3), 0..30),
    )
    .expect("staged analysis #1");
    session
        .publish_staged(&staged.staging_path, staged.base_revision)
        .unwrap();
    assert_eq!(session.generation().unwrap(), 1);
    assert!(
        !staged.staging_path.exists(),
        "publish consumed the staging file"
    );

    // Stable IDs: the manual track survives untouched; the detector track
    // was allocated as a separate project track.
    let tracks = session.tracks().unwrap();
    assert!(tracks.iter().any(|t| t.id == manual_track && t.is_manual()));
    let detector_track = tracks
        .iter()
        .find(|t| t.id != manual_track && t.origin == blurcue_domain::TrackOrigin::Detection)
        .map(|t| t.id)
        .expect("detector track exists");

    // The manual anchor was NOT touched by reanalysis.
    let anchor = session
        .observations_at(key(10))
        .unwrap()
        .into_iter()
        .find(|o| o.track == manual_track)
        .expect("manual anchor row");
    assert_eq!(anchor.rect, manual_rect);
    assert!(anchor.origin.is_manual());

    // Accept a mask on the detector's frame-12 observation.
    let obs12 = session
        .observations_at(key(12))
        .unwrap()
        .into_iter()
        .find(|o| o.track == detector_track)
        .expect("detector observation at 12");
    let px = obs12.rect.to_pixel(640, 360);
    let stride = RoiMask::stride(px.w as u32) as usize;
    let mask = RoiMask::new(px, vec![0xFF; stride * px.h as usize]).unwrap();
    let base = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::AcceptMask {
                track: detector_track,
                frame: key(12),
                mask,
            },
            base,
        )
        .unwrap();

    // Suppress redaction over frames 15..=20 (false positive span).
    let base = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::SuppressSpan {
                track: detector_track,
                span: FrameSpan::new(FrameIndex(15), FrameIndex(20)),
            },
            base,
        )
        .unwrap();
    assert!(
        session.observations_at(key(17)).unwrap().is_empty(),
        "suppressed span is hidden"
    );

    // Rerun analysis (#2): same session id, same source — reanalysis rules
    // apply to the SAME document.
    let base = session.head_revision().unwrap();
    let staged2 = run_analyze_staged(
        staged_opts(&project, base),
        CancelFlag::new(),
        trace(),
        fake_factory(7, ClassId(3), 0..30),
    )
    .expect("staged analysis #2");
    session
        .publish_staged(&staged2.staging_path, staged2.base_revision)
        .unwrap();
    assert_eq!(
        session.generation().unwrap(),
        2,
        "generation advanced in place"
    );

    // Suppression NOT resurrected: the span stays hidden and the row still
    // exists behind the visibility filter (restorable exactly).
    assert!(session.observations_at(key(17)).unwrap().is_empty());
    assert_eq!(session.suppressions().unwrap().len(), 1);

    // Manual anchor still intact after the rerun.
    let anchor2 = session
        .observations_at(key(10))
        .unwrap()
        .into_iter()
        .find(|o| o.track == manual_track)
        .expect("manual anchor survives the rerun");
    assert_eq!(anchor2.rect, manual_rect);
    assert!(anchor2.origin.is_manual());

    // Accepted mask survived the generated-row replacement on frame 12.
    let obs12_after = session
        .observations_at(key(12))
        .unwrap()
        .into_iter()
        .find(|o| o.track == detector_track)
        .expect("detector observation at 12 after rerun");
    assert!(
        obs12_after.mask.is_some(),
        "accepted mask must survive reanalysis"
    );

    // Removing the suppression restores the geometry exactly (and rerunning
    // analysis once more keeps it restored — nothing resurrects suppression,
    // and nothing deletes the underlying rows either).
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
    let restored = session.observations_at(key(17)).unwrap();
    assert_eq!(restored.len(), 1, "removal restores the geometry");
    assert_eq!(restored[0].origin, ObservationOrigin::Detection);

    let base = session.head_revision().unwrap();
    let staged3 = run_analyze_staged(
        staged_opts(&project, base),
        CancelFlag::new(),
        trace(),
        fake_factory(7, ClassId(3), 0..30),
    )
    .expect("staged analysis #3");
    session
        .publish_staged(&staged3.staging_path, staged3.base_revision)
        .unwrap();
    assert!(
        !session.observations_at(key(17)).unwrap().is_empty(),
        "rerun after suppression removal keeps the span visible"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// An edit between submission and publish makes the staged result stale:
/// publish refuses with a typed StaleEdit, the prior generation stays
/// published, the staging file is discarded, and nothing of the staged
/// generation leaks into the document.
#[test]
fn intervening_edit_makes_staged_result_stale() {
    let work = temp_dir("stale");
    let project = work.join("stale.blurcue");
    let mut session = EditorSession::create_from_video(&project, &fixture()).unwrap();

    let base = session.head_revision().unwrap();
    let staged = run_analyze_staged(
        staged_opts(&project, base),
        CancelFlag::new(),
        trace(),
        fake_factory(3, ClassId(1), 0..20),
    )
    .expect("staged analysis");
    let generation_before = session.generation().unwrap();
    let head_before = session.head_revision().unwrap();

    // The user edits while the result is pending.
    let base2 = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(5),
                class: ClassId(2),
                rect: rect(0.4, 0.4, 0.1, 0.1),
            },
            base2,
        )
        .unwrap();

    // Publish must refuse: the head moved past the pinned base.
    match session.publish_staged(&staged.staging_path, staged.base_revision) {
        Err(blurcue_engine::EngineError::StaleEdit { expected, head }) => {
            assert_eq!(expected, base.0);
            assert!(head > base.0);
        }
        other => panic!("expected StaleEdit, got {other:?}"),
    }
    EditorSession::discard_staged(&staged.staging_path);
    assert!(!staged.staging_path.exists(), "staging file discarded");

    // Prior generation intact: same head as before the attempt + the user's
    // edit, same generation, no detector rows leaked.
    assert_eq!(session.generation().unwrap(), generation_before);
    assert_eq!(
        session.head_revision().unwrap().0,
        head_before.0 + 1,
        "only the user's edit moved the head"
    );
    assert!(
        session
            .tracks()
            .unwrap()
            .iter()
            .all(|t| t.origin != blurcue_domain::TrackOrigin::Detection),
        "staged generation must not leak into the live document"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// A cancelled staged run keeps the open document exactly as it was (head,
/// generation, content) and removes the staging file.
#[test]
fn cancelled_staged_analysis_keeps_prior_generation() {
    let work = temp_dir("cancelled");
    let project = work.join("cancel.blurcue");
    let session = EditorSession::create_from_video(&project, &fixture()).unwrap();

    let head_before = session.head_revision().unwrap();
    let generation_before = session.generation().unwrap();
    let cancel = CancelFlag::new();
    cancel.cancel();
    let err = run_analyze_staged(
        staged_opts(&project, head_before),
        cancel,
        trace(),
        fake_factory(9, ClassId(1), 0..20),
    )
    .expect_err("cancelled run fails");
    assert!(
        matches!(err, blurcue_engine::EngineError::Cancelled),
        "got {err:?}"
    );
    assert_eq!(session.head_revision().unwrap(), head_before);
    assert_eq!(session.generation().unwrap(), generation_before);
    assert!(session.tracks().unwrap().is_empty());
    // No staging leftovers next to the project.
    let leftovers: Vec<PathBuf> = std::fs::read_dir(&work)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.contains("staging"))
                .unwrap_or(false)
        })
        .collect();
    assert!(leftovers.is_empty(), "staging leftovers: {leftovers:?}");
    let _ = std::fs::remove_dir_all(&work);
}

/// A stale submission (base revision already behind at job start) is
/// rejected before any staging file is created.
#[test]
fn stale_submission_is_rejected_without_staging() {
    let work = temp_dir("stale-submission");
    let project = work.join("stale-sub.blurcue");
    let mut session = EditorSession::create_from_video(&project, &fixture()).unwrap();
    let base2 = session.head_revision().unwrap();
    session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(3),
                class: ClassId(1),
                rect: rect(0.2, 0.2, 0.2, 0.2),
            },
            base2,
        )
        .unwrap();
    let outdated_base = blurcue_domain::RevisionId(0);
    let err = run_analyze_staged(
        staged_opts(&project, outdated_base),
        CancelFlag::new(),
        trace(),
        fake_factory(1, ClassId(1), 0..10),
    )
    .expect_err("stale submission refused");
    assert!(
        matches!(
            err,
            blurcue_engine::EngineError::StaleEdit { expected: 0, .. }
        ),
        "got {err:?}"
    );
    assert_eq!(session.generation().unwrap(), 0);
    let _ = std::fs::remove_dir_all(&work);
}
