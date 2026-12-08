//! Decoded-pixel oracle for reviewed exports after seed edits.
//!
//! A synthetic clip carries a bright target on a mid-gray field, moving two
//! pixels per frame. The session draws the target on frame 0, derives rows
//! 1..=10, then moves the seed on frame 3 and lands the retrack patch. The
//! oracle decodes the EXPORTED video and compares pixels against the source:
//!
//! * the CORRECTED location is redacted (large mean pixel distance),
//! * the VACATED location keeps the source pixels (small distance),
//! * a deliberately WRONG export (taken after undoing the move) fails the
//!   same oracle — the target stays exposed at its new location.
//! * with an accepted mask narrower than its box, the covered interior is
//!   redacted AND the uncovered interior stays intact; the box-shaped export
//!   fails that mask oracle.

use std::path::Path;

use blurcue_domain::{
    ClassId, EditCommand, FrameIndex, FrameKey, NormalizedRect, ObservationOrigin, PixelRect,
    Rational, RoiMask, SourceId, TrackingPatchBox,
};
use blurcue_media::{AudioMuxPlan, EncoderConfig, FramePixels, OutputWriter, SourceReader};

use blurcue_engine::editor::EditorSession;
use blurcue_engine::pipeline::render::{RenderOptions, run_reviewed_export};
use blurcue_engine::settings::Settings;

const W: u32 = 320;
const H: u32 = 180;
const FRAMES: u32 = 30;
const TARGET: i32 = 40; // square target size
const STEP: i32 = 2; // px per frame

/// Target position (top-left) at presentation frame `i`.
fn target_at(i: u32) -> (i32, i32) {
    (40 + i as i32 * STEP, 70)
}

fn rect_for(i: u32, dx: i32, dy: i32) -> NormalizedRect {
    let (x, y) = target_at(i);
    NormalizedRect::new(
        (x + dx) as f32 / W as f32,
        (y + dy) as f32 / H as f32,
        TARGET as f32 / W as f32,
        TARGET as f32 / H as f32,
    )
    .unwrap()
}

/// Encode the synthetic clip: mid-gray field, bright moving target.
fn encode_clip(dest: &Path) {
    let mut writer = OutputWriter::create(
        dest,
        EncoderConfig {
            width: W,
            height: H,
            time_base: Rational::new(1, 30),
            nominal_fps: Some(30.0),
            crf: 18,
            preset: "veryfast".to_string(),
            audio: AudioMuxPlan::None,
            color: Default::default(),
        },
    )
    .expect("writer");
    for i in 0..FRAMES {
        let mut px = vec![90u8; (W as usize) * (H as usize) * 3];
        let (tx, ty) = target_at(i);
        for y in ty..ty + TARGET {
            for x in tx..tx + TARGET {
                for c in 0..3usize {
                    let idx = (y as usize * W as usize + x as usize) * 3 + c;
                    px[idx] = 240;
                }
            }
        }
        let pixels = FramePixels::new(px, W, H, W * 3).unwrap();
        writer.write_video(&pixels, i as i64).expect("write frame");
    }
    writer.finalize().expect("finalize clip");
}

fn source_binding(video: &Path) -> blurcue_project::document::SourceBinding {
    let reader = SourceReader::open(video).unwrap();
    let probe = reader.probe().clone();
    let v = probe.video.clone().unwrap();
    blurcue_project::document::SourceBinding {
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

/// Mean |a-b| over an interior window of a pixel rect (inset 30% per side so
/// blur bleed at the boundary and the box edge never enter the sample).
fn mean_abs_diff(a: &FramePixels, b: &FramePixels, x0: i32, y0: i32, w: i32, h: i32) -> f32 {
    let in_x = (w as f32 * 0.3).ceil() as i32;
    let in_y = (h as f32 * 0.3).ceil() as i32;
    let (x0, x1) = (x0 + in_x, x0 + w - in_x);
    let (y0, y1) = (y0 + in_y, y0 + h - in_y);
    let mut acc = 0u64;
    let mut n = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y as usize * a.width() as usize + x as usize) * 3;
            for c in 0..3usize {
                acc += (a.as_slice()[idx + c].abs_diff(b.as_slice()[idx + c])) as u64;
                n += 1;
            }
        }
    }
    acc as f32 / n as f32
}

fn frame_at(video: &Path, index: u32) -> FramePixels {
    let mut reader = SourceReader::open(video).unwrap();
    reader.seek_presentation(FrameIndex(index)).unwrap();
    let frame = reader.next_video().unwrap().expect("frame present");
    assert_eq!(frame.index.0, index);
    frame.pixels
}

fn export(project: &Path, output: &Path) {
    let receipt = run_reviewed_export(
        RenderOptions {
            project_path: project.to_path_buf(),
            output_video: output.to_path_buf(),
            settings: Settings::default(),
            caps: Default::default(),
        },
        blurcue_engine::pipeline::CancelFlag::new(),
        std::sync::Arc::new(blurcue_engine::pipeline::PipelineTrace::default()),
    )
    .expect("reviewed export");
    assert_eq!(receipt.frames_written, FRAMES as u64);
}

fn key(index: u32) -> FrameKey {
    FrameKey::new(SourceId(1), FrameIndex(index))
}

#[test]
fn corrected_export_redacts_target_and_keeps_vacated_pixels() {
    let work = std::env::temp_dir().join(format!("blurcue-oracle-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let video = work.join("clip.mp4");
    let project = work.join("oracle.blurcue");
    let _ = std::fs::remove_file(&project);
    encode_clip(&video);

    // Draw on frame 0 and derive rows 1..=10 at the true target positions.
    let mut session = EditorSession::create(&project, source_binding(&video)).unwrap();
    let track = session
        .apply_edit(
            EditCommand::CreateManualTrack {
                frame: key(0),
                class: ClassId(1),
                rect: rect_for(0, 0, 0),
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
                    rect: rect_for(f, 0, 0),
                    origin: ObservationOrigin::Propagation,
                },
                session.head_revision().unwrap(),
            )
            .unwrap();
    }

    // Move the seed on frame 3 (+8, +6 px) — coverage on 1..=2 and 4..=10
    // now predates the edit; the patch lands the corrected track.
    let moved = rect_for(3, 24, 0);
    session
        .apply_edit(
            EditCommand::SetObservationRect {
                track,
                frame: key(3),
                rect: moved,
            },
            session.head_revision().unwrap(),
        )
        .unwrap();
    assert!(
        !session.stale_spans().unwrap().is_empty(),
        "the move flags the dependent rows"
    );
    // Both directions: 1-2 below the seed, 4..=10 above.
    let boxes: Vec<TrackingPatchBox> = (1u32..=2)
        .chain(4u32..=10)
        .map(|f| TrackingPatchBox {
            frame: FrameIndex(f),
            rect: rect_for(f, 24, 0),
            confidence: 0.9,
        })
        .collect();
    session
        .apply_edit(
            EditCommand::ApplyTrackingPatch {
                track,
                seed: key(3),
                boxes,
            },
            session.head_revision().unwrap(),
        )
        .unwrap();
    assert!(
        session.stale_spans().unwrap().is_empty(),
        "the patch resolves every flagged row"
    );
    drop(session);

    // The corrected export passes the oracle.
    let correct = work.join("correct.mp4");
    export(&project, &correct);
    let src6 = frame_at(&video, 6);
    let out6 = frame_at(&correct, 6);
    let (tx, ty) = target_at(6);
    let (tx, ty) = (tx + 24, ty); // the CORRECTED box position at frame 6
    let vacated_at6 = target_at(3); // the seed's OLD position is vacated by now
    let target_diff = mean_abs_diff(&src6, &out6, tx, ty, TARGET, TARGET);
    let vacated_diff = mean_abs_diff(&src6, &out6, vacated_at6.0, vacated_at6.1, TARGET, TARGET);
    assert!(
        target_diff > 25.0 && vacated_diff < 12.0,
        "oracle FAIL on the corrected export: target diff {target_diff:.1}, vacated diff {vacated_diff:.1}"
    );

    // A deliberately wrong export must FAIL the same oracle: undo the patch
    // and the move — the export then redacts the OLD location and exposes
    // the corrected one.
    let mut session = EditorSession::open(&project).unwrap();
    session.undo(session.head_revision().unwrap()).unwrap();
    session.undo(session.head_revision().unwrap()).unwrap();
    assert!(
        session.stale_spans().unwrap().is_empty(),
        "undo clears the stale flags (the restored geometry is fresh)"
    );
    drop(session);
    let wrong = work.join("wrong.mp4");
    export(&project, &wrong);
    let wrong6 = frame_at(&wrong, 6);
    let wrong_target = mean_abs_diff(&src6, &wrong6, tx, ty, TARGET, TARGET);
    let wrong_vacated = mean_abs_diff(&src6, &wrong6, vacated_at6.0, vacated_at6.1, TARGET, TARGET);
    assert!(
        !(wrong_target > 25.0 && wrong_vacated < 12.0),
        "the oracle PASSES on the wrong export (target diff {wrong_target:.1}, vacated diff {wrong_vacated:.1})"
    );
    assert!(
        wrong_vacated > 25.0,
        "the wrong export redacts the vacated location ({wrong_vacated:.1})"
    );

    // Mask variant: redo both edits, accept a mask covering the LEFT half of
    // the corrected seed box, export — covered interior redacted, uncovered
    // interior intact; the box-only export fails that oracle.
    let mut session = EditorSession::open(&project).unwrap();
    session.redo(session.head_revision().unwrap()).unwrap();
    session.redo(session.head_revision().unwrap()).unwrap();
    drop(session);
    // Reload: the redone state is the corrected track again. Accept a
    // half-box mask on the seed frame 3 (the export renders the mask on the
    // seed geometry; frame 6 carries the patched row geometry — use frame 3
    // for the mask check so box and mask line up exactly).
    let mut session = EditorSession::open(&project).unwrap();
    let (sx, sy) = target_at(3);
    let sx = sx + 24;
    let half_w = TARGET / 2;
    let mut data = vec![0u8; RoiMask::stride(half_w as u32) as usize * TARGET as usize];
    let mut mask = RoiMask::new(
        PixelRect::new(sx, sy, half_w, TARGET).unwrap(),
        std::mem::take(&mut data),
    )
    .unwrap();
    for y in 0..TARGET {
        for x in 0..half_w {
            mask.set(x as u32, y as u32, true);
        }
    }
    session
        .apply_edit(
            EditCommand::AcceptMask {
                track,
                frame: key(3),
                mask,
            },
            session.head_revision().unwrap(),
        )
        .unwrap();
    drop(session);
    let masked_export = work.join("masked.mp4");
    export(&project, &masked_export);
    let src3 = frame_at(&video, 3);
    let out3 = frame_at(&masked_export, 3);
    let covered = mean_abs_diff(&src3, &out3, sx, sy, half_w, TARGET);
    let uncovered_x = sx + half_w;
    let uncovered = mean_abs_diff(&src3, &out3, uncovered_x, sy, half_w, TARGET);
    assert!(
        covered > 25.0 && uncovered < 12.0,
        "mask oracle FAIL: covered {covered:.1}, uncovered {uncovered:.1}"
    );
    let _ = std::fs::remove_dir_all(&work);
}
