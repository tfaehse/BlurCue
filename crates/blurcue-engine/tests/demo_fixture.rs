//! Demo fixture builder (ignored by default): creates an empty manual-box
//! project bound to a moving-target clip so GUI demonstrations and installed
//! smokes can start from a known document. Run:
//!
//! ```sh
//! cargo test -p blurcue-engine --test demo_fixture build_demo_project -- \
//!   --ignored --nocapture
//! ```
//!
//! The target clip is generated with `tools/demo/make_demo_clip.py`
//! (committed; deterministic synthesis + FFmpeg encode). The clip and
//! project paths are overridable via `BLURCUE_DEMO_VIDEO` /
//! `BLURCUE_DEMO_PROJECT`. The recorded GUI demonstration and the export
//! pixel assertions (`tools/demo/assert_export.py`) build on this fixture.

use std::path::{Path, PathBuf};

fn demo_video() -> PathBuf {
    std::env::var_os("BLURCUE_DEMO_VIDEO")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/blurcue-demo/moving_targets.mp4"))
}

fn demo_project() -> PathBuf {
    std::env::var_os("BLURCUE_DEMO_PROJECT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/blurcue-demo/demo.blurcue"))
}

#[test]
#[ignore = "writes a demo fixture document to /tmp (run with --ignored)"]
fn build_demo_project() {
    let video = demo_video();
    let project = demo_project();
    assert!(
        video.is_file(),
        "demo clip missing: {} (generate with ffmpeg)",
        video.display()
    );
    let _ = std::fs::remove_file(&project);
    if project.extension().is_none() {
        panic!("demo project path must name a .blurcue file");
    }
    create_empty_project(&video, &project);
    // Reopen to prove the binding round-trips.
    let session = blurcue_engine::editor::EditorSession::open(&project).expect("reopen");
    let count = session
        .frame_count(blurcue_domain::SourceId(1))
        .expect("frame count");
    eprintln!(
        "[demo-fixture] {} bound to {} ({} frames indexed on first seek)",
        project.display(),
        video.display(),
        count
    );
}

/// Create an empty (manual-box) project bound to `video`.
fn create_empty_project(video: &Path, project: &Path) {
    let session = blurcue_engine::editor::EditorSession::create_from_video(project, video)
        .expect("create project from video");
    let _ = session; // closed on drop; head revision 0, no tracks
}
