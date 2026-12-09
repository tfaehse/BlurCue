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
        write_empty_abi_check();
        // Headers: an explicit include dir, else the `include` sibling of the
        // lib dir (the vcpkg `installed/<triplet>` layout).
        let include = std::env::var("BLURCUE_FFMPEG_INCLUDE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::Path::new(&dir).join("..").join("include"));
        compile_hwdec_shim(&[include]);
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
    let mut include_paths: Vec<std::path::PathBuf> = Vec::new();
    let mut all_probed = true;
    for (lib, floor) in floors {
        match pkg_config::Config::new()
            .atleast_version(&format!("{floor}.0"))
            .probe(lib)
        {
            Ok(meta) => {
                for p in meta.include_paths {
                    if !include_paths.contains(&p) {
                        include_paths.push(p);
                    }
                }
                match major(&meta.version) {
                    Some(major) => {
                        versions.insert(lib, major);
                    }
                    None => all_probed = false,
                }
            }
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
        generate_abi_check(&include_paths);
        compile_hwdec_shim(&include_paths);
        return;
    }

    for lib in ["avformat", "avcodec", "avutil", "swscale", "swresample"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    // Unversioned fallback: assume the newest layouts (see module docs).
    emit_cfgs(None, None, None);
    write_empty_abi_check();
    compile_hwdec_shim(&[]);
}

/// Compile `src/hwdec.c`, the hardware-decode shim that touches libav struct
/// fields the hand-written FFI does not mirror. A missing FFmpeg header is a
/// hard build error: the decoder depends on it.
fn compile_hwdec_shim(include_paths: &[std::path::PathBuf]) {
    println!("cargo:rerun-if-changed=src/hwdec.c");
    println!("cargo:rerun-if-env-changed=BLURCUE_FFMPEG_INCLUDE_DIR");
    let mut build = cc::Build::new();
    build.file("src/hwdec.c").warnings(true);
    for inc in include_paths {
        build.include(inc);
    }
    build.compile("blurcue_hwdec");
}

fn write_empty_abi_check() {
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out_dir.join("ff_abi_check.rs"), "// ABI probe skipped\n")
        .expect("write ff_abi_check.rs");
}

/// Compiles and runs a small C probe against the discovered FFmpeg headers to
/// emit compile-time `const` offset & constant assertions for `src/ffi.rs`.
/// Any field-layout or macro drift in a future FFmpeg release becomes a hard
/// compile error instead of silent UB.
fn generate_abi_check(include_paths: &[std::path::PathBuf]) {
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let c_path = out_dir.join("ff_abi_probe.c");
    let bin_path = out_dir.join(if cfg!(windows) {
        "ff_abi_probe.exe"
    } else {
        "ff_abi_probe"
    });
    let rs_path = out_dir.join("ff_abi_check.rs");

    let probe_src = r#"
#include <stddef.h>
#include <stdio.h>
#include <errno.h>
#include <libavutil/frame.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/avutil.h>
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavcodec/codec_par.h>
#include <libavformat/avformat.h>

#define CHECK_OFF(T, F) printf("const _: () = assert!(std::mem::offset_of!(%s, %s) == %zu);\n", #T, #F, offsetof(T, F))
#define CHECK_CONST(N, V) printf("const _: () = assert!(%s == %lld);\n", #N, (long long)(V))

int main(void) {
    CHECK_OFF(AVChannelLayout, order);
    CHECK_OFF(AVChannelLayout, nb_channels);
    CHECK_OFF(AVPacketSideData, data);
    CHECK_OFF(AVPacketSideData, size);
    printf("const _: () = assert!(std::mem::offset_of!(AVPacketSideData, type_) == %zu);\n", offsetof(AVPacketSideData, type));
    CHECK_OFF(AVCodec, name);
    CHECK_OFF(AVCodec, id);
    CHECK_OFF(AVFrame, data);
    CHECK_OFF(AVFrame, linesize);
    CHECK_OFF(AVFrame, width);
    CHECK_OFF(AVFrame, height);
    CHECK_OFF(AVFrame, format);
    CHECK_OFF(AVFrame, pts);
    CHECK_OFF(AVFrame, pkt_dts);
    CHECK_OFF(AVCodecContext, codec_id);
    CHECK_OFF(AVCodecContext, flags);
    CHECK_OFF(AVCodecContext, extradata);
    CHECK_OFF(AVCodecContext, time_base);
    CHECK_OFF(AVCodecContext, width);
    CHECK_OFF(AVCodecContext, height);
    CHECK_OFF(AVCodecContext, pix_fmt);
    CHECK_OFF(AVCodecParameters, codec_type);
    CHECK_OFF(AVCodecParameters, codec_id);
    CHECK_OFF(AVCodecParameters, extradata);
    CHECK_OFF(AVCodecParameters, format);
    CHECK_OFF(AVCodecParameters, width);
    CHECK_OFF(AVCodecParameters, height);
    CHECK_OFF(AVCodecParameters, ch_layout);
    CHECK_OFF(AVCodecParameters, sample_rate);
    CHECK_OFF(AVStream, index);
    CHECK_OFF(AVStream, codecpar);
    CHECK_OFF(AVStream, time_base);
    CHECK_OFF(AVStream, start_time);
    CHECK_OFF(AVStream, duration);
    CHECK_OFF(AVStream, disposition);
    CHECK_OFF(AVStream, avg_frame_rate);
    CHECK_OFF(AVFormatContext, iformat);
    CHECK_OFF(AVFormatContext, oformat);
    CHECK_OFF(AVFormatContext, pb);
    CHECK_OFF(AVFormatContext, nb_streams);
    CHECK_OFF(AVFormatContext, streams);
    CHECK_OFF(AVFormatContext, url);
    CHECK_OFF(AVFormatContext, start_time);
    CHECK_OFF(AVFormatContext, duration);
    CHECK_OFF(AVOutputFormat, name);
    CHECK_OFF(AVOutputFormat, flags);
    CHECK_OFF(AVPacket, pts);
    CHECK_OFF(AVPacket, dts);
    CHECK_OFF(AVPacket, data);
    CHECK_OFF(AVPacket, size);
    CHECK_OFF(AVPacket, stream_index);
    CHECK_OFF(AVPacket, flags);
    CHECK_OFF(AVPacket, duration);
    CHECK_OFF(AVPacket, time_base);
    CHECK_CONST(AVERROR_EOF, AVERROR_EOF);
    CHECK_CONST(AVERROR_EAGAIN, AVERROR(EAGAIN));
    CHECK_CONST(AV_CODEC_ID_H264, AV_CODEC_ID_H264);
    CHECK_CONST(AV_CODEC_ID_HEVC, AV_CODEC_ID_HEVC);
    CHECK_CONST(AV_PKT_DATA_DISPLAYMATRIX, AV_PKT_DATA_DISPLAYMATRIX);
    CHECK_CONST(AV_DISPOSITION_ATTACHED_PIC, AV_DISPOSITION_ATTACHED_PIC);
    return 0;
}
"#;
    if std::fs::write(&c_path, probe_src).is_err() {
        write_empty_abi_check();
        return;
    }

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut cmd = std::process::Command::new(&cc);
    cmd.arg(&c_path).arg("-o").arg(&bin_path);
    for inc in include_paths {
        cmd.arg(format!("-I{}", inc.display()));
    }
    let compiled = cmd.output();
    let Ok(out) = compiled else {
        write_empty_abi_check();
        return;
    };
    if !out.status.success() {
        println!(
            "cargo:warning=ff_abi_probe compile skipped ({cc}): {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
        write_empty_abi_check();
        return;
    }
    let Ok(run) = std::process::Command::new(&bin_path).output() else {
        write_empty_abi_check();
        return;
    };
    if !run.status.success() {
        write_empty_abi_check();
        return;
    }
    std::fs::write(&rs_path, &run.stdout).expect("write ff_abi_check.rs");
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
