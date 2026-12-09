//! Burned-in text: detection on generated clips (moving scene, static
//! "text" strokes) and redaction as one undoable edit.

use std::path::{Path, PathBuf};
use std::process::Command;

use blurcue_domain::{FrameIndex, FrameKey, NormalizedRect, SourceId};
use blurcue_engine::editor::EditorSession;
use blurcue_engine::media_index::build_presentation_times;
use blurcue_engine::overlay::{OVERLAY_CLASS, OVERLAY_LABEL, detect_overlays, redact_overlays};
use blurcue_engine::pipeline::CancelFlag;
use blurcue_media::SourceReader;
use blurcue_project::document::SourceBinding;

/// The ffmpeg CLI (same convention as the media tests: required unless
/// `BLURCUE_SKIP_FFMPEG_TESTS=1`).
fn ffmpeg() -> Option<PathBuf> {
    if std::env::var("BLURCUE_SKIP_FFMPEG_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipping: BLURCUE_SKIP_FFMPEG_TESTS=1");
        return None;
    }
    let found = std::env::var_os("BLURCUE_FFMPEG_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::var_os("PATH").and_then(|paths| {
                std::env::split_paths(&paths)
                    .map(|d| {
                        d.join(if cfg!(windows) {
                            "ffmpeg.exe"
                        } else {
                            "ffmpeg"
                        })
                    })
                    .find(|p| p.is_file())
            })
        });
    Some(found.expect("ffmpeg CLI required (or set BLURCUE_SKIP_FFMPEG_TESTS=1)"))
}

/// A 4 s clip of a scrolling cellular-automaton scene (every frame moves),
/// optionally with 30 static vertical "character strokes" top-left.
fn generated_clip(ffmpeg: &Path, out: &Path, with_text: bool) {
    // Rule 30 scrolls a new chaotic row in every frame, so nothing in the
    // scene stays put (seeded: an unseeded grid differs on every run);
    // upscaled and toned down it is a moderately busy,
    // softly textured scene (foliage, asphalt) rather than pixel noise.
    let mut filter = String::from(
        "cellauto=s=160x90:rate=30:rule=30:scroll=1:full=1:seed=1,\
         scale=640:360:flags=bilinear,lutyuv=y=val*0.45+50",
    );
    if with_text {
        for c in 0..30 {
            filter.push_str(&format!(
                ",drawbox=x={}:y=12:w=2:h=14:color=white@1:t=fill",
                10 + c * 9
            ));
        }
    }
    filter.push_str(",format=yuv420p");
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(&filter)
        .args([
            "-t", "4", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        ])
        .arg(out)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "generate {}", out.display());
}

#[test]
fn static_text_on_a_moving_scene_is_found_and_nothing_else() {
    let Some(ffmpeg) = ffmpeg() else { return };
    let dir = std::env::temp_dir().join(format!("blurcue-overlay-detect-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (text, clean) = (dir.join("text.mp4"), dir.join("clean.mp4"));
    generated_clip(&ffmpeg, &text, true);
    generated_clip(&ffmpeg, &clean, false);

    let found = detect_overlays(&text, None, &CancelFlag::new()).unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    let r = found[0].rect;
    // Strokes span x 10..273, y 12..26 of 640x360: covered, still a strip.
    assert!(r.x <= 10.0 / 640.0 && r.x + r.w >= 273.0 / 640.0, "{r:?}");
    assert!(r.y <= 12.0 / 360.0 && r.y + r.h >= 26.0 / 360.0, "{r:?}");
    assert!(r.h < 0.15 && r.w < 0.6, "tight around the text: {r:?}");

    assert!(
        detect_overlays(&clean, None, &CancelFlag::new())
            .unwrap()
            .is_empty()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn source_binding(video: &Path) -> SourceBinding {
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

#[test]
fn redacting_overlays_holds_a_text_box_on_every_frame_as_one_undo_step() {
    let video = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    let dir = std::env::temp_dir().join(format!("blurcue-overlay-redact-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let project = dir.join("p.blurcue");
    let mut session = EditorSession::create(&project, source_binding(&video)).unwrap();
    let times = build_presentation_times(&video, &mut |_, _| {}, &CancelFlag::new()).unwrap();
    session
        .persist_presentation_times(SourceId(1), &times)
        .unwrap();
    let frames = times.len();

    let regions = [
        NormalizedRect::new(0.0, 0.0, 0.25, 0.09).unwrap(),
        NormalizedRect::new(0.84, 0.95, 0.15, 0.04).unwrap(),
    ];
    let base = session.head_revision().unwrap();
    let created = redact_overlays(&mut session, &regions, base).unwrap();
    assert_eq!(created.len(), 2);

    let classes = session.class_map().unwrap();
    let text_class = classes.id_of(OVERLAY_CLASS).expect("text class added");
    let tracks = session.tracks().unwrap();
    for (id, rect) in created.iter().zip(regions) {
        let track = tracks.iter().find(|t| t.id == *id).expect("track exists");
        assert_eq!(track.class, text_class);
        assert_eq!(track.label.as_deref(), Some(OVERLAY_LABEL));
        let obs = session.observations_for_track(*id).unwrap();
        assert_eq!(obs.len(), frames, "held on every frame");
        assert!(obs.iter().all(|o| o.rect == rect));
    }
    // Spot check: the last frame shows both regions.
    let last = FrameKey::new(SourceId(1), FrameIndex(frames as u32 - 1));
    assert_eq!(session.observations_at(last).unwrap().len(), 2);

    // One undo removes everything the redaction added.
    let head = session.head_revision().unwrap();
    session.undo(head).unwrap();
    assert!(session.tracks().unwrap().is_empty());
    // Applying again reuses the class instead of adding another.
    let base = session.head_revision().unwrap();
    redact_overlays(&mut session, &regions[..1], base).unwrap();
    assert_eq!(session.class_map().unwrap().len(), classes.len());
    let _ = std::fs::remove_dir_all(&dir);
}
