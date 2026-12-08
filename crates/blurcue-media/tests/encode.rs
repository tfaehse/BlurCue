//! Encode/mux integration: full round trips through `OutputWriter`, output
//! validation, PTS preservation within one output tick, audio copy with A/V
//! offset preservation, temp-file staging and atomic publish.

mod common;

use blurcue_domain::Rational;
use blurcue_media::{AudioMuxPlan, EncoderConfig, MediaResult, OutputWriter, SourceReader};
use common::{
    ffprobe_first_packet_time, ffprobe_video_frames, fixture_bframes, fixture_cfr30,
    fixture_ntsc_audio1, fixture_rotated_deg, test_env,
};
use std::path::Path;

fn video_config(
    width: u32,
    height: u32,
    time_base: Rational,
    audio: AudioMuxPlan,
) -> EncoderConfig {
    EncoderConfig {
        width,
        height,
        time_base,
        nominal_fps: None,
        crf: 20,
        preset: "veryfast".to_string(),
        audio,
        color: Default::default(),
    }
}

/// Collect every video frame of `path` as (pts, pixels).
fn decode_all(path: &Path) -> (Vec<i64>, Vec<blurcue_media::FramePixels>) {
    let mut reader = SourceReader::open(path).unwrap();
    let mut pts = Vec::new();
    let mut pixels = Vec::new();
    while let Some(frame) = reader.next_video().unwrap() {
        pts.push(frame.time.pts);
        pixels.push(frame.pixels);
    }
    (pts, pixels)
}

fn encode_frames(
    source: &Path,
    dest: &Path,
    audio: AudioMuxPlan,
) -> MediaResult<blurcue_media::FinalizedOutput> {
    let reader = SourceReader::open(source)?;
    let video = reader.probe().video.clone().unwrap();
    let config = video_config(
        video.display_width,
        video.display_height,
        video.time_base,
        audio,
    );
    let mut writer = OutputWriter::create(dest, config)?;
    let mut reader = SourceReader::open(source)?;
    let start_pts = reader.probe().video.as_ref().unwrap().start_pts;
    while let Some(frame) = reader.next_video()? {
        writer.write_video(&frame.pixels, frame.time.pts - start_pts)?;
    }
    writer.finalize()
}

fn assert_pts_preserved(source: &Path, output: &Path) {
    let src_reader = SourceReader::open(source).unwrap();
    let src_video = src_reader.probe().video.clone().unwrap();
    let (src_pts, _) = decode_all(source);

    let out_reader = SourceReader::open(output).unwrap();
    let out_video = out_reader.probe().video.clone().unwrap();
    let (out_pts, _) = decode_all(output);

    assert_eq!(src_pts.len(), out_pts.len(), "frame counts must match");
    let out_tick = 1.0 / (out_video.time_base.num as f64 / out_video.time_base.den as f64);
    let out_tick_seconds = 1.0 / out_video.time_base.value_f64();
    let _ = out_tick;
    let src_start = src_video.start_pts;
    let out_start = out_video.start_pts;
    for (i, (sp, op)) in src_pts.iter().zip(out_pts.iter()).enumerate() {
        let src_sec = (sp - src_start) as f64 * src_video.time_base.value_f64();
        let out_sec = (op - out_start) as f64 * out_video.time_base.value_f64();
        assert!(
            (src_sec - out_sec).abs() <= out_tick_seconds,
            "frame {i}: source {src_sec:.6}s vs output {out_sec:.6}s (tick {out_tick_seconds:.6}s)"
        );
    }
}

#[test]
fn cfr30_full_roundtrip_preserves_frames_and_pts() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_cfr30(&env, dir.path());
    let dest = dir.path().join("out.mp4");

    let finalized = encode_frames(&src, &dest, AudioMuxPlan::None).expect("encode");
    assert_eq!(finalized.path, dest);
    assert_eq!(finalized.video_frames_written, 90);
    assert_eq!(finalized.audio_packets_written, 0);
    assert!(
        (finalized.duration_seconds - 3.0).abs() < 0.3,
        "duration {}",
        finalized.duration_seconds
    );
    assert!(!dir.path().join("out.mp4.tmp-any").exists());
    assert!(dest.exists());

    // Independent validation read.
    let validation = blurcue_media::validate_output(&dest).expect("validate");
    assert_eq!(validation.frames, 90);
    assert_eq!(validation.audio_streams, 0);
    assert_eq!(validation.display_size, (640, 360));
    // Cross-check against the source count from ffprobe.
    assert_eq!(ffprobe_video_frames(&env, &dest), 90);

    assert_pts_preserved(&src, &dest);
}

#[test]
fn ntsc_roundtrip_with_audio_copy() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_ntsc_audio1(&env, dir.path());
    let dest = dir.path().join("out.mp4");

    let expected_frames = ffprobe_video_frames(&env, &src);
    let expected_audio = ffprobe_first_packet_time(&env, &src, 1);

    // Build the plan from the reader so extradata travels with it.
    let mut reader = SourceReader::open(&src).unwrap();
    let plan = reader
        .audio_copy_plan(reader.probe().audio_streams[0].stream_index)
        .unwrap();
    assert_eq!(plan.codec, "aac");
    assert!(
        !plan.extradata.is_empty(),
        "AAC copy requires AudioSpecificConfig"
    );
    assert_eq!(plan.sample_rate, 48000);
    assert_eq!(plan.channels, 1);
    let config = video_config(
        reader.probe().video.as_ref().unwrap().display_width,
        reader.probe().video.as_ref().unwrap().display_height,
        reader.probe().video.as_ref().unwrap().time_base,
        AudioMuxPlan::Copy(vec![plan]),
    );
    let start_pts = reader.probe().video.as_ref().unwrap().start_pts;
    let audio_start_pts = reader.probe().audio_streams[0].start_pts;

    let mut writer = OutputWriter::create(&dest, config).unwrap();
    let mut video_pts = Vec::new();
    let mut audio_written = 0u64;
    while let Some(frame) = reader.next_video().unwrap() {
        video_pts.push(frame.time.pts);
        writer
            .write_video(&frame.pixels, frame.time.pts - start_pts)
            .unwrap();
        for pkt in reader.take_audio_packets() {
            writer
                .write_audio_packet(&pkt, pkt.pts - audio_start_pts)
                .unwrap();
            audio_written += 1;
        }
    }
    for pkt in reader.take_audio_packets() {
        writer
            .write_audio_packet(&pkt, pkt.pts - audio_start_pts)
            .unwrap();
        audio_written += 1;
    }
    let finalized = writer.finalize().unwrap();
    assert_eq!(finalized.video_frames_written, video_pts.len() as u64);
    assert_eq!(finalized.audio_packets_written, audio_written);
    assert!(audio_written > 40, "audio packets {audio_written}");

    let validation = blurcue_media::validate_output(&dest).unwrap();
    assert_eq!(validation.frames, expected_frames, "video frame count");
    assert_eq!(validation.audio_streams, 1, "audio stream count preserved");

    // A/V offset: source audio start minus source video start must equal the
    // output difference within one audio packet (~1024/48000 s).
    let audio_packet_seconds = 1024.0 / 48000.0;
    let src_video_start = ffprobe_first_packet_time(&env, &src, 0).unwrap_or(0.0);
    let out_video_start = ffprobe_first_packet_time(&env, &dest, 0).unwrap_or(0.0);
    let src_audio_start = expected_audio.unwrap_or(0.0);
    let out_audio_start = ffprobe_first_packet_time(&env, &dest, 1).unwrap_or(0.0);
    let src_offset = src_audio_start - src_video_start;
    let out_offset = out_audio_start - out_video_start;
    assert!(
        (src_offset - out_offset).abs() <= audio_packet_seconds + 1.0 / 60000.0,
        "A/V offset drifted: source {src_offset:.6}s vs output {out_offset:.6}s"
    );

    assert_pts_preserved(&src, &dest);
}

#[test]
fn rotated_roundtrip_keeps_display_geometry() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_rotated_deg(&env, dir.path(), -90);
    let dest = dir.path().join("out.mp4");

    let finalized = encode_frames(&src, &dest, AudioMuxPlan::None).expect("encode");
    assert!(finalized.video_frames_written > 0);

    // The output is written in display orientation: 480x640, no matrix.
    let validation = blurcue_media::validate_output(&dest).unwrap();
    assert_eq!(validation.display_size, (480, 640));

    // Decode the output: the red marker sits at the same display position as
    // in the decoded source (the rotation was applied exactly once).
    let (src_pts, src_pixels) = decode_all(&src);
    let (out_pts, out_pixels) = decode_all(&dest);
    assert_eq!(src_pts.len(), out_pts.len());
    assert_eq!(out_pixels[0].width(), 480);
    assert_eq!(out_pixels[0].height(), 640);
    for (s, o) in src_pixels.iter().zip(out_pixels.iter()) {
        let sc = s.rgb(449, 30);
        let oc = o.rgb(449, 30);
        assert!(
            sc[0] > 150 && oc[0] > 150 && sc[1] < 80 && oc[1] < 80,
            "red marker position changed after round trip: src {sc:?} out {oc:?}"
        );
    }
}

#[test]
fn bframes_roundtrip_preserves_pts_order() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_bframes(&env, dir.path());
    let dest = dir.path().join("out.mp4");

    let expected = ffprobe_video_frames(&env, &src);
    let finalized = encode_frames(&src, &dest, AudioMuxPlan::None).unwrap();
    assert_eq!(finalized.video_frames_written, expected);
    assert_pts_preserved(&src, &dest);

    // Reopened output decodes in presentation order with increasing PTS.
    let mut reader = SourceReader::open(&dest).unwrap();
    let mut last = i64::MIN;
    let mut count = 0u64;
    while let Some(frame) = reader.next_video().unwrap() {
        assert!(frame.time.pts > last, "output PTS not strictly increasing");
        assert_eq!(frame.index.0 as u64, count);
        last = frame.time.pts;
        count += 1;
    }
    assert_eq!(count, expected);
}

#[test]
fn writer_drop_discards_temp_file() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_cfr30(&env, dir.path());
    let dest = dir.path().join("dropped.mp4");
    let expected_tmp_suffix = format!("tmp-{}", std::process::id());
    let temp_path = dir
        .path()
        .join(format!("dropped.mp4.{expected_tmp_suffix}"));

    let mut reader = SourceReader::open(&src).unwrap();
    let video = reader.probe().video.clone().unwrap();
    let config = video_config(
        video.display_width,
        video.display_height,
        video.time_base,
        AudioMuxPlan::None,
    );
    let mut writer = OutputWriter::create(&dest, config).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    writer.write_video(&frame.pixels, 0).unwrap();
    assert!(temp_path.exists(), "temp file must be staged as sibling");
    assert!(!dest.exists(), "nothing may be published before finalize");
    drop(writer);
    assert!(!temp_path.exists(), "drop must discard the temp file");
    assert!(!dest.exists(), "drop must never publish");
}

#[test]
fn finalize_publishes_exactly_once() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_cfr30(&env, dir.path());
    let dest = dir.path().join("published.mp4");
    let temp_path = dir
        .path()
        .join(format!("published.mp4.tmp-{}", std::process::id()));

    let (pts, pixels) = decode_all(&src);
    let reader = SourceReader::open(&src).unwrap();
    let video = reader.probe().video.clone().unwrap();
    let config = video_config(
        video.display_width,
        video.display_height,
        video.time_base,
        AudioMuxPlan::None,
    );
    let mut writer = OutputWriter::create(&dest, config).unwrap();
    for (i, px) in pixels.iter().enumerate() {
        writer.write_video(px, pts[i] - video.start_pts).unwrap();
    }
    writer.finalize().unwrap();
    assert!(dest.exists());
    assert!(!temp_path.exists(), "temp file is gone after publish");
}

#[test]
fn create_rejects_bad_configs() {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("bad.mp4");
    // Odd height is not representable in yuv420p.
    let config = video_config(640, 361, Rational::new(1, 30), AudioMuxPlan::None);
    let err = OutputWriter::create(&dest, config)
        .err()
        .expect("odd height rejected");
    assert!(err.to_string().contains("yuv420p"), "error: {err}");

    // Unknown container extension cannot be muxed.
    let dest2 = dir.path().join("bad.definitely-not-a-container");
    let config = video_config(640, 360, Rational::new(1, 30), AudioMuxPlan::None);
    let err = OutputWriter::create(&dest2, config)
        .err()
        .expect("unknown muxer rejected");
    assert!(err.to_string().contains("cannot infer"), "error: {err}");

    // validate_output on a missing file fails cleanly.
    let missing = dir.path().join("missing.mp4");
    assert!(blurcue_media::validate_output(&missing).is_err());
}

#[test]
fn mp4_export_places_moov_before_mdat_faststart() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = fixture_cfr30(&env, dir.path());
    let dest = dir.path().join("faststart.mp4");
    encode_frames(&src, &dest, AudioMuxPlan::None).expect("encode");

    let bytes = std::fs::read(&dest).expect("read mp4");
    let moov = bytes
        .windows(4)
        .position(|w| w == b"moov")
        .expect("moov atom present");
    let mdat = bytes
        .windows(4)
        .position(|w| w == b"mdat")
        .expect("mdat atom present");
    assert!(
        moov < mdat,
        "expected +faststart (moov at {moov} before mdat at {mdat})"
    );
}
