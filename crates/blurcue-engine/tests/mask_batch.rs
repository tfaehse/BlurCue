//! Batch box-to-mask refinement: one action converts every unmasked box
//! observation into a SAM-refined accepted mask, with per-frame progress
//! and keep-the-box semantics for empty/failed candidates. This test drives
//! the batch logic deterministically through a synthetic refiner — no SAM
//! pack or ONNX runtime involved.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use blurcue_domain::{ClassId, FrameIndex, FrameKey, NormalizedRect, SourceId};
use blurcue_media::SourceReader;
use blurcue_project::document::SourceBinding;

use blurcue_engine::EngineError;
use blurcue_engine::editor::EditorSession;
use blurcue_engine::pipeline::CancelFlag;
use blurcue_engine::pipeline::mask::{MaskCandidate, MaskRefineRequest};
use blurcue_engine::pipeline::mask_batch::{BatchBoxRefiner, run_batch_mask_refinement_with};
use blurcue_inference::{DeviceChoice, PixelView};

fn fixture() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips/cfr30_silent.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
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

/// Deterministic refiner: the mask covers the prompt box grown by 8 px
/// (frame pixels) EXCEPT when the box is degenerate-width (simulates an
/// empty SAM result → keep the box).
struct FakeRefiner {
    empty_for: Option<NormalizedRect>,
}

impl BatchBoxRefiner for FakeRefiner {
    fn refine(
        &mut self,
        request: &MaskRefineRequest,
        view: &PixelView<'_>,
    ) -> Result<MaskCandidate, EngineError> {
        use blurcue_inference::tracking::PixelBox;
        if self.empty_for == Some(request.rect) {
            // Empty candidate: full-ROI grid with zero set pixels.
            let (w, h) = (16u32, 16u32);
            return Ok(MaskCandidate {
                roi_x: 0,
                roi_y: 0,
                width: w,
                height: h,
                data: vec![false; (w * h) as usize],
                iou: 0.1,
                coverage: 0.0,
                frame_width: view.width,
                frame_height: view.height,
                inference_ms: 1,
            });
        }
        let box_px = PixelBox::new(
            request.rect.x * view.width as f32,
            request.rect.y * view.height as f32,
            request.rect.w * view.width as f32,
            request.rect.h * view.height as f32,
        )
        .clipped_to(view.width, view.height);
        let roi = PixelBox::new(
            box_px.x - 8.0,
            box_px.y - 8.0,
            box_px.w + 16.0,
            box_px.h + 16.0,
        )
        .clipped_to(view.width, view.height);
        let (w, h) = (roi.w.max(1.0) as u32, roi.h.max(1.0) as u32);
        Ok(MaskCandidate {
            roi_x: roi.x.max(0.0) as u32,
            roi_y: roi.y.max(0.0) as u32,
            width: w,
            height: h,
            data: vec![true; (w * h) as usize],
            iou: 0.95,
            coverage: 1.0,
            frame_width: view.width,
            frame_height: view.height,
            inference_ms: 2,
        })
    }
}

#[test]
fn batch_mask_refines_all_boxes_and_keeps_boxes_on_empty_candidates() {
    let video = fixture();
    let work = std::env::temp_dir().join(format!(
        "blurcue-mask-batch-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&work).unwrap();
    let project_path = work.join("batch.blurcue");
    let _ = std::fs::remove_file(&project_path);

    // Three manual boxes on three frames (manual tracks: the batch pass is
    // class- and origin-agnostic — every unmasked box gets refined).
    let mut session = EditorSession::create(&project_path, source_binding(&video)).unwrap();
    let mut head = session.head_revision().unwrap();
    let boxes = [
        (
            FrameIndex(0),
            NormalizedRect::new(0.2, 0.2, 0.2, 0.2).unwrap(),
        ),
        (
            FrameIndex(10),
            NormalizedRect::new(0.4, 0.4, 0.1, 0.1).unwrap(),
        ),
        (
            FrameIndex(30),
            NormalizedRect::new(0.6, 0.5, 0.05, 0.05).unwrap(),
        ),
    ];
    for (frame, rect) in &boxes {
        let key = FrameKey::new(SourceId(1), *frame);
        session
            .draw_manual_box(key, ClassId(3), *rect, head)
            .expect("manual box");
        head = session.head_revision().unwrap();
    }
    drop(session);

    // Run the batch with the fake refiner; the middle box "fails" (empty).
    let empty_for = Some(boxes[1].1);
    let mut refiner = FakeRefiner { empty_for };
    let progress: Arc<Mutex<Vec<(u64, u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&progress);
    let receipt = run_batch_mask_refinement_with(
        &mut refiner,
        &project_path,
        DeviceChoice::Cpu,
        CancelFlag::new(),
        Some(&move |p| {
            sink.lock()
                .unwrap()
                .push((p.frames_done, p.frames_total, p.boxes_masked));
        }),
    )
    .expect("batch refinement");

    assert_eq!(receipt.frames_total, 3);
    assert_eq!(
        receipt.frames_processed, 3,
        "every scheduled frame decoded once"
    );
    assert_eq!(receipt.boxes_total, 3);
    assert_eq!(receipt.boxes_masked, 2, "two boxes refined and accepted");
    assert_eq!(
        receipt.boxes_kept_box, 1,
        "the empty candidate keeps its box"
    );

    // Progress fired once per frame, ascending, with the running mask count.
    let calls = progress.lock().unwrap().clone();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0], (1, 3, 1));
    assert_eq!(calls[1], (2, 3, 1), "the empty candidate adds no mask");
    assert_eq!(calls[2], (3, 3, 2));

    // Persisted state: the two refined rows carry masks, the failed one
    // still carries its box.
    let reopened = EditorSession::open(&project_path).unwrap();
    for (i, (frame, _)) in boxes.iter().enumerate() {
        let key = FrameKey::new(SourceId(1), *frame);
        let rows = reopened.observations_at(key).unwrap();
        assert_eq!(rows.len(), 1);
        if i == 1 {
            assert!(rows[0].mask.is_none(), "kept box has no mask");
        } else {
            assert!(
                rows[0].mask.is_some(),
                "refined row carries an accepted mask"
            );
        }
    }
    drop(reopened);
    std::fs::remove_dir_all(&work).ok();
}

#[test]
fn batch_mask_with_no_pending_rows_is_a_no_op() {
    let video = fixture();
    let work =
        std::env::temp_dir().join(format!("blurcue-mask-batch-empty-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let project_path = work.join("empty.blurcue");
    let _ = std::fs::remove_file(&project_path);
    let session = EditorSession::create(&project_path, source_binding(&video)).unwrap();
    drop(session);

    let mut refiner = FakeRefiner { empty_for: None };
    let receipt = run_batch_mask_refinement_with(
        &mut refiner,
        &project_path,
        DeviceChoice::Cpu,
        CancelFlag::new(),
        None,
    )
    .expect("no-op batch");
    assert_eq!(receipt.frames_total, 0);
    assert_eq!(receipt.boxes_total, 0);

    std::fs::remove_dir_all(&work).ok();
}

/// Counts SAM calls so the reuse path can be observed.
struct CountingRefiner {
    inner: FakeRefiner,
    calls: usize,
}

impl BatchBoxRefiner for CountingRefiner {
    fn refine(
        &mut self,
        request: &MaskRefineRequest,
        view: &PixelView<'_>,
    ) -> Result<MaskCandidate, EngineError> {
        self.calls += 1;
        self.inner.refine(request, view)
    }
}

#[test]
fn batch_mask_is_one_undo_step_and_reuses_masks_for_still_boxes() {
    let video = fixture();
    let work = std::env::temp_dir().join(format!(
        "blurcue-mask-batch-reuse-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&work).unwrap();
    let project_path = work.join("reuse.blurcue");
    let _ = std::fs::remove_file(&project_path);

    // One track, a still box on frames 0..=9 (10 consecutive frames).
    let rect = NormalizedRect::new(0.3, 0.3, 0.2, 0.2).unwrap();
    let mut session = EditorSession::create(&project_path, source_binding(&video)).unwrap();
    let head = session.head_revision().unwrap();
    let outcome = session
        .draw_manual_box(
            FrameKey::new(SourceId(1), FrameIndex(0)),
            ClassId(3),
            rect,
            head,
        )
        .unwrap();
    let track = outcome.created_tracks[0];
    for i in 1..10u32 {
        let head = session.head_revision().unwrap();
        session
            .apply_edit(
                blurcue_domain::EditCommand::AddObservation {
                    track,
                    frame: FrameKey::new(SourceId(1), FrameIndex(i)),
                    rect,
                    origin: blurcue_domain::ObservationOrigin::Manual,
                },
                head,
            )
            .unwrap();
    }
    let before = session.head_revision().unwrap();
    drop(session);

    let mut refiner = CountingRefiner {
        inner: FakeRefiner { empty_for: None },
        calls: 0,
    };
    let receipt = run_batch_mask_refinement_with(
        &mut refiner,
        &project_path,
        DeviceChoice::Cpu,
        CancelFlag::new(),
        None,
    )
    .expect("batch refinement");
    assert_eq!(receipt.boxes_masked, 10);
    // SAM on frame 0, reuse on 1..=4, SAM on 5, reuse on 6..=9.
    assert_eq!(refiner.calls, 2, "still box: SAM runs once per reuse chain");
    assert_eq!(receipt.masks_reused, 8);

    let mut session = EditorSession::open(&project_path).unwrap();
    let after = session.head_revision().unwrap();
    assert_eq!(after.0, before.0 + 1, "the whole pass is one revision");
    let masked = |s: &EditorSession| {
        s.observations_for_track(track)
            .unwrap()
            .iter()
            .filter(|o| o.mask.is_some())
            .count()
    };
    assert_eq!(masked(&session), 10);
    session.undo(after).unwrap();
    assert_eq!(masked(&session), 0, "one undo reverts every mask");
    drop(session);
    std::fs::remove_dir_all(&work).ok();
}

/// Refiner whose masks surround the box but leave its middle empty (the
/// "hair around a blurry face" failure); records each request's prompt.
struct RingRefiner {
    centre_points: Arc<Mutex<Vec<bool>>>,
}

impl BatchBoxRefiner for RingRefiner {
    fn refine(
        &mut self,
        request: &MaskRefineRequest,
        view: &PixelView<'_>,
    ) -> Result<MaskCandidate, EngineError> {
        self.centre_points
            .lock()
            .unwrap()
            .push(request.centre_point);
        let (fw, fh) = (view.width as f32, view.height as f32);
        let (x0, y0) = ((request.rect.x * fw) as u32, (request.rect.y * fh) as u32);
        let (w, h) = ((request.rect.w * fw) as u32, (request.rect.h * fh) as u32);
        let data = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    // Only the outer sixth on each side is set.
                    x < w / 6 || x >= w - w / 6 || y < h / 6 || y >= h - h / 6
                })
            })
            .collect::<Vec<_>>();
        Ok(MaskCandidate {
            roi_x: x0,
            roi_y: y0,
            width: w,
            height: h,
            data,
            iou: 0.8,
            coverage: 0.3,
            frame_width: view.width,
            frame_height: view.height,
            inference_ms: 1,
        })
    }
}

#[test]
fn batch_mask_keeps_face_boxes_whose_mask_misses_the_face() {
    let video = fixture();
    let work = std::env::temp_dir().join(format!("blurcue-mask-ring-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let project_path = work.join("ring.blurcue");
    let mut session = EditorSession::create(&project_path, source_binding(&video)).unwrap();
    // ClassId(1) = face (centre point + centre check), ClassId(0) = bicycle
    // (box-only prompt; its centre may legitimately be background).
    for (class, rect) in [
        (ClassId(1), NormalizedRect::new(0.1, 0.1, 0.3, 0.3).unwrap()),
        (ClassId(0), NormalizedRect::new(0.5, 0.5, 0.3, 0.3).unwrap()),
    ] {
        let head = session.head_revision().unwrap();
        session
            .draw_manual_box(FrameKey::new(SourceId(1), FrameIndex(5)), class, rect, head)
            .unwrap();
    }
    drop(session);

    let centre_points = Arc::new(Mutex::new(Vec::new()));
    let mut refiner = RingRefiner {
        centre_points: centre_points.clone(),
    };
    let receipt = run_batch_mask_refinement_with(
        &mut refiner,
        &project_path,
        DeviceChoice::Cpu,
        CancelFlag::new(),
        None,
    )
    .unwrap();

    let mut seen = centre_points.lock().unwrap().clone();
    seen.sort();
    assert_eq!(
        seen,
        [false, true],
        "face asks for the centre point, bicycle does not"
    );
    assert_eq!(receipt.boxes_total, 2);
    assert_eq!(receipt.boxes_masked, 1, "the bicycle takes its mask");
    assert_eq!(
        receipt.boxes_kept_box, 1,
        "the face keeps full box redaction"
    );
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn batch_mask_leaves_burned_in_text_as_boxes() {
    let video = fixture();
    let work = std::env::temp_dir().join(format!(
        "blurcue-mask-batch-text-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&work).unwrap();
    let project_path = work.join("text.blurcue");
    let _ = std::fs::remove_file(&project_path);

    let mut session = EditorSession::create(&project_path, source_binding(&video)).unwrap();
    let times = blurcue_engine::media_index::build_presentation_times(
        &video,
        &mut |_, _| {},
        &CancelFlag::new(),
    )
    .unwrap();
    session
        .persist_presentation_times(SourceId(1), &times)
        .unwrap();
    // One ordinary box and one burned-in text region held over the clip.
    let head = session.head_revision().unwrap();
    let face = NormalizedRect::new(0.4, 0.4, 0.1, 0.1).unwrap();
    let key = FrameKey::new(SourceId(1), FrameIndex(5));
    session
        .draw_manual_box(key, ClassId(3), face, head)
        .expect("manual box");
    let head = session.head_revision().unwrap();
    let text = NormalizedRect::new(0.0, 0.0, 0.25, 0.09).unwrap();
    let created = blurcue_engine::overlay::redact_overlays(&mut session, &[text], head).unwrap();
    drop(session);

    let mut refiner = FakeRefiner { empty_for: None };
    let receipt = run_batch_mask_refinement_with(
        &mut refiner,
        &project_path,
        DeviceChoice::Cpu,
        CancelFlag::new(),
        None,
    )
    .expect("batch refinement");
    assert_eq!(receipt.boxes_total, 1, "only the ordinary box is pending");
    assert_eq!(receipt.boxes_masked, 1);

    let reopened = EditorSession::open(&project_path).unwrap();
    let text_obs = reopened.observations_for_track(created[0]).unwrap();
    assert_eq!(text_obs.len(), times.len());
    assert!(
        text_obs.iter().all(|o| o.mask.is_none()),
        "text keeps boxes"
    );
    drop(reopened);
    std::fs::remove_dir_all(&work).ok();
}
