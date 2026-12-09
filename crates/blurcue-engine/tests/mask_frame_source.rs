//! Mask probes fetch exactly the requested frame, whichever way they get it:
//! shared from the canvas preview, or decoded by a warm reader with or
//! without the project's stored presentation index.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blurcue_domain::{FrameIndex, NormalizedRect, SourceId};
use blurcue_engine::editor::EditorSession;
use blurcue_engine::frame_share::RecentRawFrame;
use blurcue_engine::media_index::build_presentation_times;
use blurcue_engine::pipeline::CancelFlag;
use blurcue_engine::pipeline::mask::{MaskFrame, MaskFrameSource, MaskRefineRequest};
use blurcue_engine::preview::PreviewPixels;
use blurcue_media::SourceReader;
use blurcue_project::document::SourceBinding;

fn fixture() -> PathBuf {
    let p =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/clips/bframes.mp4");
    assert!(p.is_file(), "fixture missing: {}", p.display());
    p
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

/// Every frame of the fixture, decoded sequentially (the ground truth).
fn reference_frames(video: &Path) -> Vec<Vec<u8>> {
    let mut reader = SourceReader::open(video).unwrap();
    let mut out = Vec::new();
    while let Some(f) = reader.next_video().unwrap() {
        assert_eq!(f.index.0 as usize, out.len());
        let (w, h, s) = (
            f.pixels.width() as usize,
            f.pixels.height() as usize,
            f.pixels.stride() as usize,
        );
        let mut tight = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            tight.extend_from_slice(&f.pixels.as_slice()[y * s..y * s + w * 3]);
        }
        out.push(tight);
    }
    out
}

fn tight_pixels(frame: &MaskFrame) -> Vec<u8> {
    let v = frame.view();
    let (w, h, s) = (v.width as usize, v.height as usize, v.stride as usize);
    (0..h)
        .flat_map(|y| v.data[y * s..y * s + w * 3].to_vec())
        .collect()
}

struct Fixture {
    work: PathBuf,
    project: PathBuf,
    binding: SourceBinding,
}

impl Fixture {
    fn new(tag: &str, store_index: bool) -> Self {
        let video = fixture();
        let work =
            std::env::temp_dir().join(format!("blurcue-maskfs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).unwrap();
        let project = work.join("p.blurcue");
        let binding = source_binding(&video);
        let mut session = EditorSession::create(&project, binding.clone()).unwrap();
        if store_index {
            let times =
                build_presentation_times(&video, &mut |_, _| {}, &CancelFlag::new()).unwrap();
            session
                .persist_presentation_times(SourceId(1), &times)
                .unwrap();
        }
        drop(session);
        Self {
            work,
            project,
            binding,
        }
    }

    fn request(&self, frame: u32, with_project: bool) -> MaskRefineRequest {
        MaskRefineRequest {
            source: self.binding.path.clone(),
            fingerprint: self.binding.fingerprint.clone(),
            frame: FrameIndex(frame),
            rect: NormalizedRect::new(0.4, 0.4, 0.2, 0.2).unwrap(),
            orientation: self.binding.orientation,
            source_width: self.binding.coded_width,
            source_height: self.binding.coded_height,
            device: blurcue_inference::DeviceChoice::Cpu,
            project: with_project.then(|| self.project.clone()),
            centre_point: true,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.work);
    }
}

/// Out-of-order fetches, backward jumps, repeats and short forward steps.
const ORDER: [u32; 10] = [97, 3, 60, 61, 64, 119, 0, 60, 33, 118];

#[test]
fn warm_reader_fetches_exact_frames_with_the_stored_index() {
    let fx = Fixture::new("indexed", true);
    let truth = reference_frames(&fixture());
    let mut frames = MaskFrameSource::new(None);
    for n in ORDER {
        let got = frames.fetch(&fx.request(n, true)).unwrap();
        assert!(matches!(got, MaskFrame::Decoded(_)));
        assert!(
            tight_pixels(&got) == truth[n as usize],
            "frame {n} differs from sequential decode"
        );
    }
}

#[test]
fn warm_reader_is_exact_without_any_index_too() {
    // No stored index (indexing still running) and no project at all.
    let fx = Fixture::new("unindexed", false);
    let truth = reference_frames(&fixture());
    for with_project in [true, false] {
        let mut frames = MaskFrameSource::new(None);
        for n in ORDER {
            let got = frames.fetch(&fx.request(n, with_project)).unwrap();
            assert!(
                tight_pixels(&got) == truth[n as usize],
                "frame {n} (project {with_project})"
            );
        }
    }
}

#[test]
fn index_stored_mid_session_is_picked_up() {
    let fx = Fixture::new("late-index", false);
    let truth = reference_frames(&fixture());
    let mut frames = MaskFrameSource::new(None);
    let got = frames.fetch(&fx.request(40, true)).unwrap();
    assert!(tight_pixels(&got) == truth[40]);
    // Background indexing finishes while the worker's reader is open.
    let times = build_presentation_times(&fixture(), &mut |_, _| {}, &CancelFlag::new()).unwrap();
    let mut session = EditorSession::open(&fx.project).unwrap();
    session
        .persist_presentation_times(SourceId(1), &times)
        .unwrap();
    drop(session);
    for n in [110, 5, 77] {
        let got = frames.fetch(&fx.request(n, true)).unwrap();
        assert!(
            tight_pixels(&got) == truth[n as usize],
            "frame {n} after the index landed"
        );
    }
}

#[test]
fn the_frame_on_screen_is_shared_only_when_it_matches() {
    let fx = Fixture::new("shared", true);
    let (w, h) = (fx.binding.coded_width, fx.binding.coded_height);
    let slot = RecentRawFrame::default();
    let marker = Arc::new(PreviewPixels {
        pixels: vec![7u8; (w * h * 3) as usize],
        width: w,
        height: h,
        stride: w * 3,
    });
    slot.publish(&fx.binding.fingerprint, 50, marker.clone());
    let mut frames = MaskFrameSource::new(Some(slot.clone()));

    // Same video, same frame, same size: no decode, the preview's pixels.
    let got = frames.fetch(&fx.request(50, true)).unwrap();
    assert!(matches!(got, MaskFrame::Shared(_)));
    assert_eq!(tight_pixels(&got), marker.pixels);

    // Any mismatch decodes the real frame instead.
    let truth = reference_frames(&fixture());
    let got = frames.fetch(&fx.request(51, true)).unwrap();
    assert!(matches!(got, MaskFrame::Decoded(_)) && tight_pixels(&got) == truth[51]);
    slot.publish("another-video", 50, marker.clone());
    let got = frames.fetch(&fx.request(50, true)).unwrap();
    assert!(matches!(got, MaskFrame::Decoded(_)) && tight_pixels(&got) == truth[50]);
    let wrong_size = Arc::new(PreviewPixels {
        pixels: vec![7u8; 12],
        width: 2,
        height: 2,
        stride: 6,
    });
    slot.publish(&fx.binding.fingerprint, 50, wrong_size);
    let got = frames.fetch(&fx.request(50, true)).unwrap();
    assert!(matches!(got, MaskFrame::Decoded(_)) && tight_pixels(&got) == truth[50]);
}
