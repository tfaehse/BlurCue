//! Hardware decode must be invisible to every consumer: the same frames, in
//! the same order, with the same indices, timestamps and pixels as software
//! decode. Machines without a usable hardware decoder (CI VMs, GPU-less
//! hosts) fall back to software, which this test also covers.

use std::path::{Path, PathBuf};

use blurcue_media::{HardwareDecode, SourceReader};

fn clip(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/clips")
        .join(name)
}

struct Decoded {
    hardware: Option<&'static str>,
    frames: Vec<(u64, i64, Vec<u8>)>,
}

fn decode_all(path: &Path, hardware: HardwareDecode) -> Decoded {
    let mut reader = SourceReader::open_with_hardware(path, hardware).unwrap();
    let hardware = reader.hardware_decoder();
    let mut frames = Vec::new();
    while let Some(f) = reader.next_video().unwrap() {
        frames.push((f.index.0 as u64, f.time.pts, f.pixels.into_vec()));
    }
    Decoded { hardware, frames }
}

#[test]
fn hardware_decode_matches_software_decode() {
    for name in [
        "bframes.mp4",
        "cfr30_silent.mp4",
        "rot90.mp4",
        "vfr_two_audio.mp4",
    ] {
        let path = clip(name);
        let sw = decode_all(&path, HardwareDecode::Never);
        assert_eq!(sw.hardware, None, "{name}: software decode was requested");
        let hw = decode_all(&path, HardwareDecode::Always);
        eprintln!("{name}: hardware decoder = {:?}", hw.hardware);

        assert_eq!(hw.frames.len(), sw.frames.len(), "{name}: frame count");
        for ((hi, hp, hpx), (si, sp, spx)) in hw.frames.iter().zip(&sw.frames) {
            assert_eq!((hi, hp), (si, sp), "{name}: index/pts");
            assert_eq!(hpx.len(), spx.len(), "{name}: frame {si} size");
            // H.264 decode is bit-exact; only the YUV→RGB conversion input
            // layout differs (NV12 from the GPU, planar from software), so
            // allow a rounding step.
            let max_diff = hpx
                .iter()
                .zip(spx)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(max_diff <= 2, "{name}: frame {si} differs by {max_diff}");
        }
    }
}

#[test]
fn hardware_reader_seeks_backwards_exactly() {
    let path = clip("bframes.mp4");
    let reference = decode_all(&path, HardwareDecode::Never);
    let mut reader = SourceReader::open_with_hardware(&path, HardwareDecode::Always).unwrap();
    for target in [100u64, 37, 36, 5, 0, 119] {
        reader
            .seek_presentation(blurcue_domain::FrameIndex(target as _))
            .unwrap();
        let f = reader.next_video().unwrap().unwrap();
        let (ri, rp, _) = &reference.frames[target as usize];
        assert_eq!((f.index.0 as u64, f.time.pts), (*ri, *rp), "seek {target}");
    }
}

#[test]
fn automatic_policy_keeps_light_streams_in_software() {
    // Small H.264 decodes faster in software; Auto must not move it.
    let reader =
        SourceReader::open_with_hardware(&clip("cfr30_silent.mp4"), HardwareDecode::Auto).unwrap();
    assert_eq!(reader.hardware_decoder(), None);
}
