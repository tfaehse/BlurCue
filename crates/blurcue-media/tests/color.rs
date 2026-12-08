//! Colour handling integration: signalled matrix/range are honoured on
//! decode, exports are tagged, and HDR (HLG) sources are tone mapped to SDR
//! instead of being shown washed out.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use blurcue_domain::Rational;
use blurcue_media::{AudioMuxPlan, EncoderConfig, OutputWriter, SourceReader};
use common::{TestEnv, test_env};

/// Encode a flat mid-grey 10-bit HLG clip, or `None` when the local ffmpeg
/// has no 10-bit HEVC encoder (minimal/LGPL builds).
fn fixture_hlg(env: &TestEnv, dir: &Path) -> Option<PathBuf> {
    let out = dir.join("hlg.mp4");
    let status = Command::new(&env.ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            // 75% HLG signal (reference white), neutral chroma.
            // setparams tags the frames themselves: ffmpeg 8 takes colour
            // metadata from the frames and ignores the -color_* flags below
            // when the frames say "unspecified".
            "color=c=0xBFBFBF:s=320x240:r=30:d=0.2,format=yuv420p10le,\
             setparams=color_primaries=bt2020:color_trc=arib-std-b67:\
             colorspace=bt2020nc:range=tv",
            "-c:v",
            "libx265",
            // Signal the colour in the HEVC VUI as well as the container:
            // some ffmpeg builds (seen on Windows CI) only carry the matrix
            // through the -color_* flags.
            "-x265-params",
            "log-level=none:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "arib-std-b67",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            "-movflags",
            "+write_colr",
        ])
        .arg(&out)
        .status()
        .ok()?;
    status.success().then_some(out)
}

/// Full-range (pc) yuv420p clip of a single grey level.
fn fixture_full_range(env: &TestEnv, dir: &Path, level: u8) -> PathBuf {
    let out = dir.join("full_range.mp4");
    let status = Command::new(&env.ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!(
            "color=c=0x{level:02x}{level:02x}{level:02x}:s=320x240:r=30:d=0.2"
        ))
        .args([
            "-vf",
            "scale=out_range=pc,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-qp",
            "0",
            "-color_range",
            "pc",
            "-colorspace",
            "bt709",
        ])
        .arg(&out)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "full-range fixture");
    out
}

fn first_frame_mean(path: &Path) -> f64 {
    let mut reader = SourceReader::open(path).unwrap();
    let frame = reader.next_video().unwrap().expect("first frame");
    let px = frame.pixels.as_slice();
    px.iter().map(|&v| v as f64).sum::<f64>() / px.len() as f64
}

#[test]
fn hlg_source_is_tone_mapped() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let Some(path) = fixture_hlg(&env, dir.path()) else {
        eprintln!("skipping: ffmpeg has no libx265");
        return;
    };
    let reader = SourceReader::open(&path).unwrap();
    let video = reader.probe().video.clone().unwrap();
    assert!(video.is_hdr(), "HLG transfer detected: {:?}", video.color);
    drop(reader);
    // HLG 75% is reference white. Tone mapped like Apple's SDR rendering it
    // lands on a bright grey (~160) with headroom left for highlights;
    // showing the raw signal as SDR instead (no tone mapping) gives ~191.
    let mean = first_frame_mean(&path);
    assert!(
        (148.0..=175.0).contains(&mean),
        "tone-mapped HLG reference white mean {mean}"
    );
}

#[test]
fn full_range_source_keeps_its_levels() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    for level in [8u8, 250] {
        let path = fixture_full_range(&env, dir.path(), level);
        let mean = first_frame_mean(&path);
        assert!(
            (mean - level as f64).abs() <= 3.0,
            "full-range level {level} decoded as {mean}"
        );
    }
}

#[test]
fn export_is_colour_tagged() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("tagged.mp4");
    let mut writer = OutputWriter::create(
        &out,
        EncoderConfig {
            width: 64,
            height: 64,
            time_base: Rational::new(1, 30),
            nominal_fps: Some(30.0),
            crf: 20,
            preset: "veryfast".into(),
            audio: AudioMuxPlan::None,
            color: Default::default(),
        },
    )
    .unwrap();
    for i in 0..3 {
        let px = blurcue_media::FramePixels::new(vec![128u8; 64 * 64 * 3], 64, 64, 64 * 3).unwrap();
        writer.write_video(&px, i).unwrap();
    }
    writer.finalize().unwrap();
    let probe = Command::new(&env.ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=color_space,color_primaries,color_transfer,color_range",
            "-of",
            "default=nw=1",
        ])
        .arg(&out)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&probe.stdout);
    for expected in [
        "color_range=tv",
        "color_space=bt709",
        "color_primaries=bt709",
        "color_transfer=bt709",
    ] {
        assert!(text.contains(expected), "missing {expected} in {text}");
    }
    // Round trip: grey stays grey.
    let mean = first_frame_mean(&out);
    assert!((mean - 128.0).abs() <= 2.0, "grey round trip {mean}");
}
