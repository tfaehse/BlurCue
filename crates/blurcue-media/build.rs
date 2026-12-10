//! Link configuration, ABI-version detection and the mandatory ABI probe for
//! the FFmpeg libraries.
//!
//! FFmpeg is located in one of two ways:
//!
//! - **pkg-config** (default; homebrew or the LGPL source build on macOS,
//!   distro packages or the LGPL source build on Linux): libavformat,
//!   libavcodec, libavutil, libswscale and libswresample are probed; their
//!   versions and include paths come from the `.pc` files.
//! - **Explicit override** (Windows vcpkg CI/release, exotic toolchains):
//!   `BLURCUE_FFMPEG_LIB_DIR` names the directory holding the (import)
//!   libraries and `BLURCUE_FFMPEG_INCLUDE_DIR` the header root, defaulting to
//!   `<BLURCUE_FFMPEG_LIB_DIR>/../include` (the vcpkg `installed/<triplet>`
//!   layout). Library major versions are read from the headers
//!   (`libavutil/version.h`, `libavcodec/version_major.h`,
//!   `libavformat/version_major.h`) — never assumed.
//!
//! Hand-rolled FFI structs must match the exact field layout of the linked
//! libav version, so this script emits `cargo:rustc-cfg` flags that the `ffi`
//! module branches on:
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
//! On top of the cfgs, a small C probe is compiled against the discovered
//! headers with the target C compiler (from the `cc` crate, so cl.exe works
//! on Windows) and run; it prints `offset_of!`/constant assertions that
//! `src/ffi.rs` includes, turning any layout drift into a hard compile error.
//! The probe is mandatory: FFmpeg is a required dependency (AGENTS.md), so a
//! failed pkg-config lookup, unreadable version header, missing C compiler or
//! failing probe aborts the build with an actionable message instead of
//! silently building against unchecked layouts.
//!
//! The probe binary runs on the build host, so cross-compiling to a target
//! the host cannot execute is not supported.

use std::path::{Path, PathBuf};

const LIBS: [&str; 5] = ["avformat", "avcodec", "avutil", "swscale", "swresample"];

const HELP: &str = "FFmpeg development libraries (headers + libraries) are required. \
Install them so pkg-config finds libavformat, libavcodec, libavutil, libswscale and \
libswresample (e.g. `brew install ffmpeg pkg-config`, or `apt install pkg-config \
libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev`), or set \
BLURCUE_FFMPEG_LIB_DIR to the library directory (plus BLURCUE_FFMPEG_INCLUDE_DIR when the \
headers are not in <lib>/../include).";

fn major(version: &str) -> Option<u32> {
    version
        .split('.')
        .next()
        .and_then(|m| m.trim().parse::<u32>().ok())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=BLURCUE_FFMPEG_LIB_DIR");
    println!("cargo:rerun-if-env-changed=BLURCUE_FFMPEG_INCLUDE_DIR");

    let include_paths = match std::env::var_os("BLURCUE_FFMPEG_LIB_DIR") {
        Some(dir) => configure_override(Path::new(&dir)),
        None => configure_pkg_config(),
    };
    generate_abi_check(&include_paths);
}

/// Explicit-directory mode: link against `lib_dir` and derive the libav major
/// versions from the headers. Returns the include paths for the probe.
fn configure_override(lib_dir: &Path) -> Vec<PathBuf> {
    assert!(
        lib_dir.is_dir(),
        "BLURCUE_FFMPEG_LIB_DIR={} is not a directory. {HELP}",
        lib_dir.display()
    );
    let include_dir = match std::env::var_os("BLURCUE_FFMPEG_INCLUDE_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => lib_dir.join("..").join("include"),
    };
    assert!(
        include_dir.join("libavcodec").join("avcodec.h").is_file(),
        "FFmpeg headers not found: {} has no libavcodec/avcodec.h \
         (BLURCUE_FFMPEG_LIB_DIR={}). Set BLURCUE_FFMPEG_INCLUDE_DIR to the FFmpeg \
         header root. {HELP}",
        include_dir.display(),
        lib_dir.display()
    );

    for lib in LIBS {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    let avutil = header_major(&include_dir, "libavutil/version.h", "LIBAVUTIL");
    let avcodec = header_major(&include_dir, "libavcodec/version_major.h", "LIBAVCODEC");
    let avformat = header_major(&include_dir, "libavformat/version_major.h", "LIBAVFORMAT");
    // Same floors as the pkg-config path (FFmpeg >= 6.0).
    for (lib, found) in [
        ("libavutil", avutil),
        ("libavcodec", avcodec),
        ("libavformat", avformat),
    ] {
        assert!(
            found >= 58,
            "{lib} major version {found} is older than the supported FFmpeg 6.0 baseline"
        );
    }
    emit_cfgs(avutil, avcodec, avformat);
    vec![include_dir]
}

/// Reads `#define <PREFIX>_VERSION_MAJOR <n>` from `include_dir/rel`.
fn header_major(include_dir: &Path, rel: &str, prefix: &str) -> u32 {
    let path = include_dir.join(rel);
    println!("cargo:rerun-if-changed={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "cannot read FFmpeg version header {}: {err}. {HELP}",
            path.display()
        )
    });
    let macro_name = format!("{prefix}_VERSION_MAJOR");
    text.lines()
        .find_map(|line| {
            let mut tokens = line.split_whitespace();
            match (tokens.next(), tokens.next(), tokens.next()) {
                (Some("#define"), Some(name), Some(value)) if name == macro_name => {
                    value.parse::<u32>().ok()
                }
                _ => None,
            }
        })
        .unwrap_or_else(|| {
            panic!(
                "{} does not define a numeric {macro_name}; cannot determine the libav \
                 struct layout",
                path.display()
            )
        })
}

/// pkg-config mode. Returns the union of the libraries' include paths.
fn configure_pkg_config() -> Vec<PathBuf> {
    // Version floors: libav* track the FFmpeg release (>= 6.0), but
    // libswscale/libswresample version independently (6.x/4.x on FFmpeg 6.1)
    // — requiring 6.0 of them would fail on Ubuntu 24.04.
    let floors: [(&str, u32); 5] = [
        ("libavformat", 6),
        ("libavcodec", 6),
        ("libavutil", 6),
        ("libswscale", 5),
        ("libswresample", 4),
    ];
    let mut versions: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut include_paths: Vec<PathBuf> = Vec::new();
    for (lib, floor) in floors {
        let meta = pkg_config::Config::new()
            .atleast_version(&format!("{floor}.0"))
            .probe(lib)
            .unwrap_or_else(|err| panic!("pkg-config probe for {lib} failed: {err}\n{HELP}"));
        for p in meta.include_paths {
            if !include_paths.contains(&p) {
                include_paths.push(p);
            }
        }
        let found = major(&meta.version).unwrap_or_else(|| {
            panic!(
                "pkg-config reported an unparsable version {:?} for {lib}",
                meta.version
            )
        });
        versions.insert(lib, found);
    }
    emit_cfgs(
        versions["libavutil"],
        versions["libavcodec"],
        versions["libavformat"],
    );
    include_paths
}

/// Compiles and runs a small C probe against the discovered FFmpeg headers to
/// emit compile-time `const` offset & constant assertions for `src/ffi.rs`.
/// Any field-layout or macro drift in a future FFmpeg release becomes a hard
/// compile error instead of silent UB. Panics if the probe cannot be written,
/// compiled or run: the assertions are not optional.
fn generate_abi_check(include_paths: &[PathBuf]) {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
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
    CHECK_CONST(AV_PKT_DATA_DISPLAYMATRIX, AV_PKT_DATA_DISPLAYMATRIX);
    CHECK_CONST(AV_DISPOSITION_ATTACHED_PIC, AV_DISPOSITION_ATTACHED_PIC);
    return 0;
}
"#;
    std::fs::write(&c_path, probe_src)
        .unwrap_or_else(|err| panic!("cannot write {}: {err}", c_path.display()));

    let compiler = cc::Build::new()
        .cargo_metadata(false)
        .cargo_warnings(false)
        .try_get_compiler()
        .unwrap_or_else(|err| {
            panic!(
                "no C compiler available for the mandatory FFmpeg ABI probe: {err}. \
                 Install a C toolchain (Xcode Command Line Tools, build-essential, MSVC \
                 Build Tools) or set CC."
            )
        });
    let msvc = compiler.is_like_msvc();
    let mut cmd = compiler.to_command();
    for inc in include_paths {
        cmd.arg(format!(
            "{}{}",
            if msvc { "/I" } else { "-I" },
            inc.display()
        ));
    }
    cmd.arg(&c_path);
    if msvc {
        // cl.exe writes the object file into the CWD unless told otherwise.
        let mut fo = std::ffi::OsString::from("/Fo");
        fo.push(out_dir.join("ff_abi_probe.obj"));
        let mut fe = std::ffi::OsString::from("/Fe");
        fe.push(&bin_path);
        cmd.arg(fo).arg(fe);
    } else {
        cmd.arg("-o").arg(&bin_path);
    }
    let out = cmd.output().unwrap_or_else(|err| {
        panic!(
            "cannot launch C compiler {} for the FFmpeg ABI probe: {err}",
            compiler.path().display()
        )
    });
    assert!(
        out.status.success(),
        "FFmpeg ABI probe failed to compile (include paths {include_paths:?}).\n\
         command: {cmd:?}\nstdout:\n{}\nstderr:\n{}\n{HELP}",
        String::from_utf8_lossy(&out.stdout).trim(),
        String::from_utf8_lossy(&out.stderr).trim()
    );
    let run = std::process::Command::new(&bin_path)
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "cannot run FFmpeg ABI probe {}: {err} (cross-compiling to a target the \
                 build host cannot execute is not supported)",
                bin_path.display()
            )
        });
    assert!(
        run.status.success() && !run.stdout.is_empty(),
        "FFmpeg ABI probe {} failed ({}): {}",
        bin_path.display(),
        run.status,
        String::from_utf8_lossy(&run.stderr).trim()
    );
    std::fs::write(&rs_path, &run.stdout)
        .unwrap_or_else(|err| panic!("cannot write {}: {err}", rs_path.display()));
}

fn emit_cfgs(avutil: u32, avcodec: u32, avformat: u32) {
    if avutil >= 60 {
        println!("cargo:rustc-cfg=ff_avutil_ge_60");
    }
    if avcodec >= 62 {
        println!("cargo:rustc-cfg=ff_avcodec_ge_62");
    } else if avcodec == 61 {
        println!("cargo:rustc-cfg=ff_avcodec_61");
    }
    if avcodec >= 61 {
        println!("cargo:rustc-cfg=ff_avcodec_ge_61");
    }
    if avformat >= 61 {
        println!("cargo:rustc-cfg=ff_avformat_ge_61");
    }
}
