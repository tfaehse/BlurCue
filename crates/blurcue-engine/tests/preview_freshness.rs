//! Preview freshness (the P0 stale-preview bug): the composited preview must
//! re-resolve geometry at the CURRENT revision on edit, undo and redo — the
//! snapshot pinned at open time may never outlive an edit. Preview pixels
//! must agree with what an export of the same revision renders.

use std::path::PathBuf;
use std::sync::Arc;

use blurcue_domain::{ClassId, FrameIndex, FrameKey, NormalizedRect, SourceId};
use blurcue_engine::capabilities::PreviewKind;
use blurcue_engine::editor::EditorSession;
use blurcue_engine::pipeline::render::{RenderOptions, run_reviewed_export};
use blurcue_engine::pipeline::{CancelFlag, PipelineTrace};
use blurcue_engine::preview::PreviewSession;
use blurcue_engine::settings::{EffectChoice, RenderSettings, Settings};
use blurcue_media::SourceReader;

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
    p
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("blurcue-preview-{}-{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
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

fn key(i: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(i))
}

/// Center pixel of the box region: blacked out iff redaction is applied.
fn box_center_black(pixels: &[u8], width: u32, height: u32, rect: NormalizedRect) -> bool {
    let px = rect.to_pixel(width, height);
    let (cx, cy) = (px.x + px.w / 2, px.y + px.h / 2);
    let off = (cy as usize * width as usize * 3) + (cx as usize * 3);
    pixels[off..off + 3] == [8, 8, 8]
}

/// Draw -> preview shows redaction -> undo -> preview must NOT -> redo ->
/// preview must again — all through ONE PreviewSession via
/// sync_to_revision, then cross-checked against a reviewed export.
#[test]
fn preview_refreshes_on_edit_undo_and_redo() {
    let work = temp_dir("freshness");
    let project = work.join("fresh.blurcue");
    let mut session = EditorSession::create_from_video(&project, &fixture()).unwrap();

    let base = session.head_revision().unwrap();
    let rect = NormalizedRect::new(0.3, 0.3, 0.2, 0.2).unwrap();
    session
        .apply_edit(
            blurcue_domain::EditCommand::CreateManualTrack {
                frame: key(10),
                class: ClassId(1),
                rect,
            },
            base,
        )
        .unwrap();
    let rev_drawn = session.head_revision().unwrap();

    let settings = blackout_settings();
    let mut preview = PreviewSession::open(&project, settings.clone()).unwrap();
    preview.sync_to_revision(rev_drawn).unwrap();
    let px = preview
        .frame_with(key(10), PreviewKind::Preview, &settings)
        .unwrap();
    assert!(
        box_center_black(&px.pixels, px.width, px.height, rect),
        "drawn box must redact the preview at rev {}",
        rev_drawn.0
    );

    // UNDO (head moves to a new revision where no box exists): the pinned
    // snapshot taken at open must NOT survive — the frame must be clean.
    let base = session.head_revision().unwrap();
    let rev_undone = session.undo(base).unwrap().revision;
    preview.sync_to_revision(rev_undone).unwrap();
    let px = preview
        .frame_with(key(10), PreviewKind::Preview, &settings)
        .unwrap();
    assert!(
        !box_center_black(&px.pixels, px.width, px.height, rect),
        "after undo the preview must show the untouched frame (rev {})",
        rev_undone.0
    );

    // REDO: redaction visible again.
    let base = session.head_revision().unwrap();
    let rev_redone = session.redo(base).unwrap().revision;
    preview.sync_to_revision(rev_redone).unwrap();
    let px = preview
        .frame_with(key(10), PreviewKind::Preview, &settings)
        .unwrap();
    assert!(
        box_center_black(&px.pixels, px.width, px.height, rect),
        "after redo the preview must redact again (rev {})",
        rev_redone.0
    );

    // Preview/export agreement at the same revision: export the redone
    // revision and compare the redacted frame against the preview pixels.
    let output = work.join("export.mp4");
    run_reviewed_export(
        RenderOptions {
            project_path: project.clone(),
            output_video: output.clone(),
            settings: settings.clone(),
            caps: Default::default(),
        },
        CancelFlag::new(),
        Arc::new(PipelineTrace::default()),
    )
    .unwrap();
    let mut reader = SourceReader::open(&output).unwrap();
    for _ in 0..=9 {
        reader.next_video().unwrap();
    }
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 10);
    let off = {
        let px = rect.to_pixel(frame.pixels.width(), frame.pixels.height());
        let (cx, cy) = (px.x + px.w / 2, px.y + px.h / 2);
        (cy as usize * frame.pixels.stride() as usize) + (cx as usize * 3)
    };
    let got = &frame.pixels.as_slice()[off..off + 3];
    assert!(
        got.iter().all(|&c| c.abs_diff(8) <= 12),
        "export at the redone revision redacts frame 10 like the preview: got {got:?}"
    );
    let _ = std::fs::remove_dir_all(&work);
}
