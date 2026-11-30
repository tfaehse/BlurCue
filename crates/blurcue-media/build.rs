//! Link configuration and ABI-version detection for the FFmpeg libraries.
//!
//! Resolves libavformat/libavcodec/libavutil/libswscale/libswresample through
//! pkg-config so the crate builds against the system FFmpeg development
//! libraries on every supported OS (homebrew on macOS, distro packages on
//! Linux, a pinned developer distribution on Windows CI).
//!
//! Hand-rolled FFI structs must match the exact field layout of the linked
//! libav version. `pkg-config` reports each library's version, so this script
//! emits `cargo:rustc-cfg` flags that the `ffi` module branches on:
//!
//! - `ff_avutil_ge_60` — libavutil >= 60 (FFmpeg >= 8): AVFrame without the
//!   deprecated `key_frame` member.
//! - `ff_avcodec_61` — libavcodec == 61 (FFmpeg 7.x): AVCodecContext with
//!   `pkt_timebase`/`framerate` and the deprecated `ticks_per_frame`.
//! - `ff_avcodec_ge_62` — libavcodec >= 62 (FFmpeg >= 8): `ticks_per_frame`
//!   removed.
//! - `ff_avcodec_ge_61` — libavcodec >= 61: AVCodecParameters without the
//!   deprecated `channel_layout`/`channels` members.
//! - `ff_avformat_ge_61` — libavformat >= 61 (FFmpeg >= 7): AVFormatContext
//!   carries stream groups and chapters between `streams` and `url`.
//!
//! Without version information (pkg-config unavailable, plain `-l` fallback
//! used by the Windows vendored-headers CI path) the build assumes the newest
//! layout set. That fallback is therefore only correct for FFmpeg >= 8;
//! users of older distributions must install pkg-config.

fn major(version: &str) -> Option<u32> {
    version
        .split('.')
        .next()
        .and_then(|m| m.trim().parse::<u32>().ok())
}

fn main() {
    // Allow an explicit override (used by CI and exotic toolchains).
    if let Ok(dir) = std::env::var("BLURCUE_FFMPEG_LIB_DIR") {
        for lib in ["avformat", "avcodec", "avutil", "swscale", "swresample"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        println!("cargo:rustc-link-search=native={dir}");
        // No version information is available in this mode; assume the newest
        // struct layouts (see module docs above).
        emit_cfgs(None, None, None);
        return;
    }

    // Version floors: libav* track the FFmpeg release (>= 6.0), but
    // libswscale/libswresample version independently (6.x/4.x on FFmpeg 6.1)
    // — requiring 6.0 of them would fail on Ubuntu 24.04 and silently
    // downgrade the whole build to the FFmpeg-8 layout fallback.
    let floors: [(&str, u32); 5] = [
        ("libavformat", 6),
        ("libavcodec", 6),
        ("libavutil", 6),
        ("libswscale", 5),
        ("libswresample", 4),
    ];
    debug_assert_eq!(floors.len(), 5);
    let mut versions: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut all_probed = true;
    for (lib, floor) in floors {
        match pkg_config::Config::new()
            .atleast_version(&format!("{floor}.0"))
            .probe(lib)
        {
            Ok(meta) => match major(&meta.version) {
                Some(major) => {
                    versions.insert(lib, major);
                }
                None => all_probed = false,
            },
            Err(err) => {
                all_probed = false;
                println!(
                    "cargo:warning=ffmpeg pkg-config probe failed for {lib}: {err}; falling back to plain -l flags"
                );
            }
        }
    }

    if all_probed {
        emit_cfgs(
            versions.get("libavutil").copied(),
            versions.get("libavcodec").copied(),
            versions.get("libavformat").copied(),
        );
        return;
    }

    for lib in ["avformat", "avcodec", "avutil", "swscale", "swresample"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    // Unversioned fallback: assume the newest layouts (see module docs).
    emit_cfgs(None, None, None);
}

/// `None` means "version unknown, assume the newest layout".
fn emit_cfgs(avutil: Option<u32>, avcodec: Option<u32>, avformat: Option<u32>) {
    if avutil.is_none_or(|m| m >= 60) {
        println!("cargo:rustc-cfg=ff_avutil_ge_60");
    }

    match avcodec {
        Some(m) if m >= 62 => {
            println!("cargo:rustc-cfg=ff_avcodec_ge_62");
            println!("cargo:rustc-cfg=ff_avcodec_ge_61");
        }
        Some(61) => {
            println!("cargo:rustc-cfg=ff_avcodec_61");
            println!("cargo:rustc-cfg=ff_avcodec_ge_61");
        }
        Some(_) => {}
        None => {
            println!("cargo:rustc-cfg=ff_avcodec_ge_62");
            println!("cargo:rustc-cfg=ff_avcodec_ge_61");
        }
    }

    if avformat.is_none_or(|m| m >= 61) {
        println!("cargo:rustc-cfg=ff_avformat_ge_61");
    }
}
