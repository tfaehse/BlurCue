//! Seek integration: `seek_presentation` must make the *next* `next_video`
//! return exactly the requested presentation index, with the exact recorded
//! timestamp of a full forward decode as the oracle.

mod common;

use blurcue_domain::FrameIndex;
use blurcue_media::SourceReader;
use common::{fixture_cfr30, test_env};

/// Decode the whole fixture once; returns (pts, seconds) per frame.
fn reference_decode(path: &std::path::Path) -> Vec<(i64, f64)> {
    let mut reader = SourceReader::open(path).unwrap();
    let mut out = Vec::new();
    while let Some(frame) = reader.next_video().unwrap() {
        out.push((frame.time.pts, frame.time.seconds_f64()));
    }
    out
}

#[test]
fn seek_to_known_and_unknown_indices() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_cfr30(&env, dir.path());
    let reference = reference_decode(&path);
    assert_eq!(reference.len(), 90);

    let mut reader = SourceReader::open(&path).unwrap();
    // Warm up the decode frontier at index 10.
    for i in 0..=10u32 {
        let frame = reader.next_video().unwrap().expect("frame {i}");
        assert_eq!(frame.index.0, i);
    }
    assert_eq!(reader.presentation_count(), 11);

    // Forward into the unknown region.
    reader.seek_presentation(FrameIndex(50)).unwrap();
    let frame = reader.next_video().unwrap().expect("frame after seek");
    assert_eq!(frame.index.0, 50);
    assert_eq!(
        frame.time.pts, reference[50].0,
        "exact PTS after forward seek"
    );

    // Continue sequentially: indices and timestamps must match the reference.
    for i in 51..56u32 {
        let frame = reader.next_video().unwrap().expect("frame {i}");
        assert_eq!(frame.index.0, i);
        assert_eq!(frame.time.pts, reference[i as usize].0);
    }

    // Backward into the known region.
    reader.seek_presentation(FrameIndex(5)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 5);
    assert_eq!(frame.time.pts, reference[5].0);
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 6);
    assert_eq!(frame.time.pts, reference[6].0);

    // Seek to the current position is a no-op fast path.
    reader.seek_presentation(FrameIndex(7)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 7);
    assert_eq!(frame.time.pts, reference[7].0);

    // Backward then forward again, crossing the frontier both ways.
    reader.seek_presentation(FrameIndex(0)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 0);
    assert_eq!(frame.time.pts, reference[0].0);
    reader.seek_presentation(FrameIndex(85)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 85);
    assert_eq!(frame.time.pts, reference[85].0);
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 86);
    assert_eq!(frame.time.pts, reference[86].0);
}

#[test]
fn seek_from_fresh_reader_to_late_index() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_cfr30(&env, dir.path());
    let reference = reference_decode(&path);

    // A reader that only decoded the very first frame can still seek
    // anywhere; the scan decodes (and records) the intermediate frames.
    let mut reader = SourceReader::open(&path).unwrap();
    reader.next_video().unwrap().unwrap();
    reader.seek_presentation(FrameIndex(70)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 70);
    assert_eq!(frame.time.pts, reference[70].0);
    // The skipped frames were counted, not lost.
    assert_eq!(reader.presentation_count(), 71);
    // And the next frame continues correctly.
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 71);
    assert_eq!(frame.time.pts, reference[71].0);
}

#[test]
fn seek_past_end_is_an_error() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_cfr30(&env, dir.path());

    let mut reader = SourceReader::open(&path).unwrap();
    reader.next_video().unwrap().unwrap();
    reader.seek_presentation(FrameIndex(90)).unwrap();
    let err = reader.next_video().expect_err("seek past EOF must fail");
    assert!(
        err.to_string().contains("beyond end of stream"),
        "unexpected error: {err}"
    );
    // The reader is still usable after the failed seek.
    reader.seek_presentation(FrameIndex(3)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 3);
}

#[test]
fn seek_preserves_audio_for_later_reads() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = common::fixture_ntsc_audio1(&env, dir.path());

    let mut reader = SourceReader::open(&path).unwrap();
    reader.next_video().unwrap().unwrap();
    reader.seek_presentation(FrameIndex(30)).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    assert_eq!(frame.index.0, 30);
    // Audio packets after the seek are demuxed as usual.
    let mut seen_audio = false;
    while reader.next_video().unwrap().is_some() {
        seen_audio |= !reader.take_audio_packets().is_empty();
    }
    seen_audio |= !reader.take_audio_packets().is_empty();
    assert!(seen_audio, "audio must still be demuxed after seeks");
}
