//! Rotation integration: the container display matrix must surface as a
//! domain Orientation, decoded pixels must be in display orientation, and a
//! painted marker must land exactly where the clockwise mapping predicts.
//! The ffmpeg CLI decode (auto-rotation applied) serves as the independent
//! pixel oracle.
//!
//! Marker geometry: the coded red box center is at (30, 30) in a 640x480
//! coded frame. For `Orientation::Deg90` (display = coded rotated 90°
//! clockwise, display 480x640) it appears at display (449, 30); for
//! `Orientation::Deg270` (90° counter-clockwise) at (30, 609).

mod common;

use blurcue_domain::Orientation;
use blurcue_media::SourceReader;
use common::{fixture_rotated_deg, test_env};

#[test]
fn rotated_probe_reports_orientation_and_display_size() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();

    // av_display_rotation_get == -90 -> coded rotated 90 degrees clockwise.
    let cw = fixture_rotated_deg(&env, dir.path(), -90);
    let reader = SourceReader::open(&cw).unwrap();
    let video = reader.probe().video.clone().unwrap();
    assert_eq!(video.orientation, Orientation::Deg90, "matrix angle -90");
    assert_eq!(video.coded_width, 640);
    assert_eq!(video.coded_height, 480);
    assert_eq!(video.display_width, 480);
    assert_eq!(video.display_height, 640);
    let tf = reader.display_transform();
    assert_eq!(tf.display_size(), (480, 640));
    assert_eq!(tf.orientation, Orientation::Deg90);

    // av_display_rotation_get == +90 -> coded rotated 90 degrees
    // counter-clockwise.
    let ccw = fixture_rotated_deg(&env, dir.path(), 90);
    let reader = SourceReader::open(&ccw).unwrap();
    let video = reader.probe().video.clone().unwrap();
    assert_eq!(video.orientation, Orientation::Deg270, "matrix angle +90");
    assert_eq!(video.display_width, 480);
    assert_eq!(video.display_height, 640);
}

#[test]
fn rotated_pixels_match_ffmpeg_autorotate() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();
    for degrees in [-90, 90] {
        let path = fixture_rotated_deg(&env, dir.path(), degrees);
        let mut reader = SourceReader::open(&path).unwrap();
        let frame = reader.next_video().unwrap().expect("first frame");
        assert_eq!(frame.pixels.width(), 480);
        assert_eq!(frame.pixels.height(), 640);
        assert_eq!(frame.pixels.stride(), 480 * 3);

        // Independent oracle: the ffmpeg CLI applies the display matrix by
        // default; dump the same frame as raw rgb24 and compare.
        let mut cmd = std::process::Command::new(&env.ffmpeg);
        cmd.args(["-v", "error", "-i"]).arg(&path).args([
            "-vf",
            "format=rgb24",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
        let out = cmd.output().expect("spawn ffmpeg oracle");
        assert!(
            out.status.success(),
            "oracle ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let oracle = out.stdout;
        let expected_len = 480 * 640 * 3;
        assert_eq!(oracle.len(), expected_len, "oracle raw rgb24 length");

        let mine = frame.pixels.as_slice();
        let mut total_diff = 0u64;
        let mut large_diffs = 0u64;
        for (a, b) in mine.iter().zip(oracle.iter()) {
            let d = (i32::from(*a) - i32::from(*b)).unsigned_abs() as u64;
            total_diff += d;
            if d > 12 {
                large_diffs += 1;
            }
        }
        let mean = total_diff as f64 / expected_len as f64;
        assert!(mean < 1.0, "mean channel difference {mean} too high");
        assert!(
            // < 0.5% of samples: the reader interpolates chroma fully before
            // rotating, the CLI rotates the 4:2:0 planes first, so the two
            // legitimately differ on the hard red/green box edges.
            large_diffs * 200 < expected_len as u64,
            "{large_diffs} samples differ by more than 12 (degrees {degrees})"
        );
    }
}

#[test]
fn rotated_marker_lands_where_clockwise_mapping_predicts() {
    let Some(env) = test_env() else { return };
    let dir = tempfile::tempdir().unwrap();

    let near = |px: &blurcue_media::FramePixels, x: u32, y: u32| -> [i32; 3] {
        let c = px.rgb(x, y);
        [i32::from(c[0]), i32::from(c[1]), i32::from(c[2])]
    };

    // Deg90: display = coded rotated 90 degrees clockwise.
    let cw = fixture_rotated_deg(&env, dir.path(), -90);
    let mut reader = SourceReader::open(&cw).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    let px = &frame.pixels;

    let red = near(px, 449, 30);
    assert!(
        red[0] > 150 && red[1] < 80 && red[2] < 80,
        "red marker expected at display (449,30), got {red:?}"
    );
    // A counter-clockwise mapping would paint the coded red box at display
    // (30, 625) (black here), and the unrotated position (30, 30) is black:
    // both prove the direction and that rotation happened.
    for spot in [(30u32, 625u32), (30, 30)] {
        let c = near(px, spot.0, spot.1);
        assert!(
            c.iter().all(|v| *v < 60),
            "unexpected red at {spot:?}: {c:?}"
        );
    }
    // Coded lime box center (600, 440) -> display (39, 600).
    let lime = near(px, 39, 600);
    assert!(
        lime[1] > 150 && lime[0] < 100 && lime[2] < 100,
        "lime marker expected at display (39,600), got {lime:?}"
    );

    // Deg270: display = coded rotated 90 degrees counter-clockwise.
    let ccw = fixture_rotated_deg(&env, dir.path(), 90);
    let mut reader = SourceReader::open(&ccw).unwrap();
    let frame = reader.next_video().unwrap().unwrap();
    let px = &frame.pixels;
    let red = near(px, 30, 609);
    assert!(
        red[0] > 150 && red[1] < 80 && red[2] < 80,
        "red marker expected at display (30,609), got {red:?}"
    );
    // A clockwise mapping would paint the coded red box at display (465, 12)
    // (black here), and the unrotated position (30, 30) is black.
    for spot in [(465u32, 12u32), (30, 30)] {
        let c = near(px, spot.0, spot.1);
        assert!(
            c.iter().all(|v| *v < 60),
            "unexpected red at {spot:?}: {c:?}"
        );
    }
    // Deg270: display(dx,dy) = coded(W-1-dy, dx); coded lime center (600,440)
    // lands at display (440, 640-1-600) = (440, 39).
    let lime = near(px, 440, 39);
    assert!(
        lime[1] > 150 && lime[0] < 100 && lime[2] < 100,
        "lime marker expected at display (440,39), got {lime:?}"
    );
}
