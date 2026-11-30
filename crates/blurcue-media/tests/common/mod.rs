//! Shared helpers for the blurcue-media integration tests.
//!
//! Fixtures are synthesized with the ffmpeg CLI at test time into a temp dir.
//! Tests run by default; `BLURCUE_SKIP_FFMPEG_TESTS=1` skips them gracefully
//! (CI installs ffmpeg, so the variable is only for local no-ffmpeg runs).
//! When the variable is not set and the CLI is missing, tests fail with a
//! clear message instead of silently passing.

#![allow(dead_code)] // helper surface shared across several test binaries

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub struct TestEnv {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

const CANDIDATE_DIRS: [&str; 2] = ["/opt/homebrew/bin", "/usr/local/bin"];

fn find_in_path(name: &str) -> Option<PathBuf> {
    let exe = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    if let Ok(paths) = std::env::var("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(&exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for dir in CANDIDATE_DIRS {
        let candidate = Path::new(dir).join(&exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Returns the test environment, or `None` when the caller should skip.
///
/// # Panics
/// Panics with a clear message when the ffmpeg CLI is required (skip
/// variable unset) but not installed.
pub fn test_env() -> Option<TestEnv> {
    if std::env::var("BLURCUE_SKIP_FFMPEG_TESTS").is_ok_and(|v| v == "1") {
        eprintln!("skipping: BLURCUE_SKIP_FFMPEG_TESTS=1");
        return None;
    }
    let ffmpeg = std::env::var_os("BLURCUE_FFMPEG_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| find_in_path("ffmpeg"));
    let ffprobe = std::env::var_os("BLURCUE_FFPROBE_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| find_in_path("ffprobe"));
    match (ffmpeg, ffprobe) {
        (Some(ffmpeg), Some(ffprobe)) => Some(TestEnv { ffmpeg, ffprobe }),
        _ => panic!(
            "ffmpeg/ffprobe CLI not found on PATH (or /opt/homebrew/bin, \
             /usr/local/bin). Install FFmpeg or set BLURCUE_FFMPEG_BIN and \
             BLURCUE_FFPROBE_BIN. To skip these tests locally, set \
             BLURCUE_SKIP_FFMPEG_TESTS=1."
        ),
    }
}

fn run(_env: &TestEnv, mut cmd: Command, what: &str) -> Output {
    cmd.output()
        .unwrap_or_else(|e| panic!("{what}: failed to spawn: {e}"))
}

fn assert_ok(out: &Output, what: &str) {
    if !out.status.success() {
        panic!(
            "{what} failed ({}):\nstdout: {}\nstderr: {}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Generate the 30 fps CFR silent fixture: 640x360 h264, 90 frames,
/// keyframes every 30 frames.
pub fn fixture_cfr30(env: &TestEnv, dir: &Path) -> PathBuf {
    let out = dir.join("cfr30.mp4");
    let mut cmd = Command::new(&env.ffmpeg);
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=640x360:rate=30",
        "-t",
        "3",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-x264-params",
        "keyint=30:min-keyint=30",
        "-an",
    ])
    .arg(&out);
    assert_ok(&run(env, cmd, "fixture_cfr30"), "fixture_cfr30");
    out
}

/// 60000/1001 fps h264 fixture with one AAC audio stream, ~2 s.
pub fn fixture_ntsc_audio1(env: &TestEnv, dir: &Path) -> PathBuf {
    let out = dir.join("ntsc_audio1.mp4");
    let mut cmd = Command::new(&env.ffmpeg);
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=60000/1001",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "2",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
    ])
    .arg(&out);
    assert_ok(&run(env, cmd, "fixture_ntsc_audio1"), "fixture_ntsc_audio1");
    out
}

/// Same as `fixture_ntsc_audio1` but with two AAC audio streams.
pub fn fixture_ntsc_audio2(env: &TestEnv, dir: &Path) -> PathBuf {
    let out = dir.join("ntsc_audio2.mp4");
    let mut cmd = Command::new(&env.ffmpeg);
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=60000/1001",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000",
        "-t",
        "2",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
    ])
    .arg(&out);
    assert_ok(&run(env, cmd, "fixture_ntsc_audio2"), "fixture_ntsc_audio2");
    out
}

/// Rotated fixture: coded 640x480 with a display matrix for `degrees`
/// counter-clockwise display rotation (per `av_display_rotation_get`), so the
/// display size is 480x640. Painted red box near the coded top-left corner
/// and lime box near the coded bottom-right make the rotation direction
/// observable in the decoded display pixels.
///
/// `-display_rotation` (an input option, available since FFmpeg 6.0) writes
/// the display matrix; the plain `-metadata:s:v rotate=` tag is no longer
/// translated to a matrix by newer movenc builds. Note the sign: a matrix
/// with `av_display_rotation_get() == -90` means the display shows the coded
/// frame rotated 90 degrees CLOCKWISE (domain `Orientation::Deg90`).
pub fn fixture_rotated_deg(env: &TestEnv, dir: &Path, degrees: i32) -> PathBuf {
    let plain = dir.join(format!("rotated-{degrees}-plain.mp4"));
    let mut gen_cmd = Command::new(&env.ffmpeg);
    gen_cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x480:r=30:d=2,drawbox=x=10:y=10:w=40:h=40:color=red:t=fill,drawbox=x=580:y=420:w=40:h=40:color=lime:t=fill",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
    ])
    .arg(&plain);
    assert_ok(
        &run(env, gen_cmd, "fixture_rotated generate"),
        "fixture_rotated generate",
    );

    let out = dir.join(format!("rotated-{degrees}.mp4"));
    let mut remux = Command::new(&env.ffmpeg);
    remux
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-display_rotation",
            &degrees.to_string(),
            "-i",
        ])
        .arg(&plain)
        .args(["-c", "copy"])
        .arg(&out);
    assert_ok(
        &run(env, remux, "fixture_rotated remux"),
        "fixture_rotated remux",
    );

    // Sanity: the muxer must have materialized a display matrix.
    let mut probe = Command::new(&env.ffprobe);
    probe
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream_side_data=side_data_type",
            "-of",
            "csv=p=0",
        ])
        .arg(&out);
    let side = String::from_utf8_lossy(&run(env, probe, "side_data probe").stdout).to_string();
    assert!(
        side.to_ascii_lowercase()
            .replace(' ', "")
            .contains("displaymatrix"),
        "fixture_rotated: no display matrix side data found (ffprobe said: {side:?})"
    );
    out
}

/// B-frame-heavy fixture with a deterministic GOP structure.
pub fn fixture_bframes(env: &TestEnv, dir: &Path) -> PathBuf {
    let out = dir.join("bframes.mp4");
    let mut cmd = Command::new(&env.ffmpeg);
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=352x288:rate=30",
        "-t",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-x264-params",
        "bframes=3:b-adapt=0:ref=2:keyint=30:min-keyint=30",
    ])
    .arg(&out);
    assert_ok(&run(env, cmd, "fixture_bframes"), "fixture_bframes");
    out
}

/// `ffprobe -count_frames` of the first video stream: exact presented frame
/// count as an independent oracle.
pub fn ffprobe_video_frames(env: &TestEnv, path: &Path) -> u64 {
    let mut cmd = Command::new(&env.ffprobe);
    cmd.args([
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
    ])
    .arg(path);
    let out = run(env, cmd, "ffprobe_video_frames");
    assert_ok(&out, "ffprobe_video_frames");
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .expect("ffprobe nb_read_frames should be a number")
}

/// First packet `pts_time` of a stream (by stream index), as f64 seconds.
pub fn ffprobe_first_packet_time(env: &TestEnv, path: &Path, stream: u32) -> Option<f64> {
    let mut cmd = Command::new(&env.ffprobe);
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        &format!("{stream}"),
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
    ])
    .arg(path);
    let out = run(env, cmd, "ffprobe_first_packet_time");
    assert_ok(&out, "ffprobe_first_packet_time");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .and_then(|l| l.trim().parse::<f64>().ok())
}
