//! Probe + decode integration: fixtures synthesized by the ffmpeg CLI,
//! presentation counts cross-checked against `ffprobe -count_frames`, real
//! PTS verified against the stream time base.

mod common;

use blurcue_media::SourceReader;
use common::{
    ffprobe_video_frames, fixture_cfr30, fixture_ntsc_audio1, fixture_ntsc_audio2, test_env,
};

#[test]
fn cfr30_probe_and_fingerprint() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_cfr30(&env, dir.path());

    let reader = SourceReader::open(&path).expect("open cfr30 fixture");
    let probe = reader.probe();

    assert!(
        probe.container.contains("mp4"),
        "container {}",
        probe.container
    );
    assert!(
        (probe.duration_seconds - 3.0).abs() < 0.2,
        "duration {}",
        probe.duration_seconds
    );
    let video = probe.video.as_ref().expect("video stream");
    assert_eq!(video.coded_width, 640);
    assert_eq!(video.coded_height, 360);
    assert_eq!(video.display_width, 640);
    assert_eq!(video.display_height, 360);
    assert_eq!(video.orientation, blurcue_domain::Orientation::Deg0);
    assert_eq!(video.codec, "h264");
    let fps = video.nominal_fps.expect("nominal fps");
    assert!((fps.value_f64() - 30.0).abs() < 1e-6, "fps {fps:?}");
    assert!(probe.audio_streams.is_empty());

    // Fingerprint: stable per file, distinct across files, 64 hex chars.
    let fp1 = &probe.fingerprint;
    assert_eq!(fp1.content.len(), 64);
    assert_eq!(fp1.bytes, std::fs::metadata(&path).unwrap().len());
    let reopened = SourceReader::open(&path).unwrap();
    assert_eq!(reopened.probe().fingerprint.content, fp1.content);
    let other = fixture_ntsc_audio1(&env, dir.path());
    let other_reader = SourceReader::open(&other).unwrap();
    assert_ne!(other_reader.probe().fingerprint.content, fp1.content);
}

#[test]
fn cfr30_decode_matches_ffprobe_count_and_pts() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_cfr30(&env, dir.path());
    let expected_frames = ffprobe_video_frames(&env, &path);
    assert_eq!(expected_frames, 90, "fixture must be 90 frames");

    let mut reader = SourceReader::open(&path).unwrap();
    let probe = reader.probe();
    let video = probe.video.clone().unwrap();
    let tb = video.time_base;
    let start_pts = video.start_pts;

    let mut frames = Vec::new();
    while let Some(frame) = reader.next_video().unwrap() {
        frames.push(frame);
    }
    assert_eq!(frames.len() as u64, expected_frames);
    assert_eq!(reader.presentation_count(), expected_frames);

    // Presentation indices are contiguous from 0 and PTS-based.
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.index.0 as usize, i);
        assert_eq!(frame.key.index.0 as usize, i);
        assert_eq!(frame.time.time_base, tb);
        assert_eq!(frame.pixels.width(), 640);
        assert_eq!(frame.pixels.height(), 360);
        assert_eq!(frame.pixels.stride(), 640 * 3);
        assert_eq!(frame.pixels.as_slice().len(), 640 * 360 * 3);
    }

    // Real PTS from the stream: strictly increasing, starting at stream start.
    assert_eq!(
        frames[0].time.pts, start_pts,
        "first frame PTS == stream start"
    );
    for pair in frames.windows(2) {
        let delta = pair[1].time.pts - pair[0].time.pts;
        assert!(delta > 0, "PTS not strictly increasing");
        let seconds = delta as f64 * tb.value_f64();
        assert!(
            (seconds - 1.0 / 30.0).abs() < 1e-6,
            "inter-frame duration {seconds} s, expected 1/30 s (tb {tb:?})"
        );
    }

    // The presentation index map mirrors what was decoded.
    let index = reader.presentation_index();
    assert_eq!(index.len(), frames.len() as u64);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(
            index.time_of(blurcue_domain::FrameIndex(i as u32)),
            Some(frame.time)
        );
    }
    assert!(
        reader.take_audio_packets().is_empty(),
        "silent fixture has no audio"
    );
}

#[test]
fn ntsc_decode_count_and_audio_packets() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_ntsc_audio1(&env, dir.path());
    let expected_frames = ffprobe_video_frames(&env, &path);

    let mut reader = SourceReader::open(&path).unwrap();
    let probe = reader.probe().clone();
    let video = probe.video.clone().unwrap();
    let fps = video.nominal_fps.unwrap();
    assert!(
        (fps.value_f64() - 60000.0 / 1001.0).abs() < 1e-6,
        "fps {fps:?}"
    );

    assert_eq!(probe.audio_streams.len(), 1);
    let audio = &probe.audio_streams[0];
    assert_eq!(audio.codec, "aac");
    assert_eq!(audio.sample_rate, 48000);
    assert_eq!(audio.channels, 1);

    let mut count = 0u64;
    let mut last_pts = i64::MIN;
    let mut audio_packets = Vec::new();
    while let Some(frame) = reader.next_video().unwrap() {
        assert!(frame.time.pts > last_pts, "PTS not strictly increasing");
        last_pts = frame.time.pts;
        count += 1;
        audio_packets.extend(reader.take_audio_packets());
    }
    audio_packets.extend(reader.take_audio_packets());
    assert_eq!(count, expected_frames);

    // Audio packets are intact encoded AAC for the audio stream.
    assert!(!audio_packets.is_empty(), "audio packets must be demuxed");
    for pkt in &audio_packets {
        assert_eq!(pkt.stream_index, audio.stream_index);
        assert_eq!(pkt.time_base, audio.time_base);
        assert!(!pkt.data.is_empty());
        assert!(pkt.keyframe, "AAC frames are sync samples");
        assert!(pkt.duration_pts > 0, "AAC packets carry their duration");
    }
    // Packet PTS increase monotonically and span roughly the clip duration.
    let first = audio_packets.first().unwrap();
    let last = audio_packets.last().unwrap();
    assert!(last.pts > first.pts);
    let span = (last.pts - first.pts) as f64 * first.time_base.value_f64();
    assert!((span - 2.0).abs() < 0.2, "audio span {span} s");
}

#[test]
fn dual_audio_streams_demuxed() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture_ntsc_audio2(&env, dir.path());

    let mut reader = SourceReader::open(&path).unwrap();
    let probe = reader.probe().clone();
    assert_eq!(probe.audio_streams.len(), 2, "both audio streams probed");
    let idx: Vec<usize> = probe.audio_streams.iter().map(|a| a.stream_index).collect();
    assert_ne!(idx[0], idx[1]);

    let mut packets = Vec::new();
    while reader.next_video().unwrap().is_some() {
        packets.extend(reader.take_audio_packets());
    }
    packets.extend(reader.take_audio_packets());

    let first_count = packets.iter().filter(|p| p.stream_index == idx[0]).count();
    let second_count = packets.iter().filter(|p| p.stream_index == idx[1]).count();
    assert!(first_count > 40, "first audio stream packets {first_count}");
    assert!(
        second_count > 40,
        "second audio stream packets {second_count}"
    );
}
