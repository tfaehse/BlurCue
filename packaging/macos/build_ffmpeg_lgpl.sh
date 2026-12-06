#!/usr/bin/env bash
# Build pinned LGPL-2.1+ FFmpeg 7.1.1 with Cisco libopenh264 (BSD-2-Clause)
# for macOS packaging — zero GPL, zero nonfree components.
#
# Matches the Linux AppImage FFmpeg build (7.1.1, --disable-gpl --disable-nonfree
# --enable-libopenh264) so macOS, Windows, and Linux ship the same LGPL-only
# license posture and H.264 encoder behavior.
#
# Prerequisites:
#   brew install openh264 pkg-config nasm
#
# Output:
#   ${FFMPEG_PREFIX:-/opt/ffmpeg-lgpl}/{include,lib,share/ffmpeg}
#
# Usage:
#   bash packaging/macos/build_ffmpeg_lgpl.sh
#   PKG_CONFIG_PATH=/opt/ffmpeg-lgpl/lib/pkgconfig \
#     MACOSX_DEPLOYMENT_TARGET=13.4 \
#     cargo build --release -p blurcue-desktop --features coreml
set -euo pipefail

FFMPEG_VERSION="7.1.1"
FFMPEG_URL="https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
PREFIX="${FFMPEG_PREFIX:-/opt/ffmpeg-lgpl}"
DEPLOY_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.4}"

# Ensure pkg-config can locate Homebrew's openh264 (BSD-2-Clause).
if command -v brew >/dev/null 2>&1; then
  OPENH264_PREFIX="$(brew --prefix openh264 2>/dev/null || true)"
  if [ -n "$OPENH264_PREFIX" ] && [ -d "$OPENH264_PREFIX/lib/pkgconfig" ]; then
    export PKG_CONFIG_PATH="${OPENH264_PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
  fi
fi

if ! pkg-config --exists openh264; then
  echo "FATAL: openh264 not found via pkg-config. Install with: brew install openh264 pkg-config nasm" >&2
  exit 1
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/blurcue-ffmpeg-lgpl.XXXXXX")"
trap 'rm -rf "$WORKDIR"' EXIT

echo "Downloading FFmpeg ${FFMPEG_VERSION}..."
curl -fsSL "$FFMPEG_URL" -o "$WORKDIR/ffmpeg.tar.xz"
tar -C "$WORKDIR" -xf "$WORKDIR/ffmpeg.tar.xz"

cd "$WORKDIR/ffmpeg-${FFMPEG_VERSION}"

CONFIGURE_FLAGS=(
  "--prefix=${PREFIX}"
  "--enable-shared"
  "--disable-static"
  "--disable-gpl"
  "--disable-nonfree"
  "--disable-programs"
  "--disable-doc"
  "--disable-avdevice"
  "--disable-avfilter"
  "--enable-libopenh264"
  "--enable-videotoolbox"
  "--disable-debug"
  "--extra-cflags=-mmacosx-version-min=${DEPLOY_TARGET}"
  "--extra-ldflags=-mmacosx-version-min=${DEPLOY_TARGET}"
)

echo "Configuring FFmpeg ${FFMPEG_VERSION} (LGPL-2.1+, libopenh264, macOS >= ${DEPLOY_TARGET})..."
./configure "${CONFIGURE_FLAGS[@]}"

JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
make -j"$JOBS"

# Use sudo only if the target prefix parent directory is not writable.
SUDO=""
PARENT_DIR="$(dirname "$PREFIX")"
if [ ! -w "$PARENT_DIR" ] && [ ! -w "$PREFIX" ]; then
  SUDO="sudo"
fi

$SUDO mkdir -p "$PREFIX"
$SUDO make install
$SUDO mkdir -p "$PREFIX/share/ffmpeg"
$SUDO cp "$WORKDIR/ffmpeg-${FFMPEG_VERSION}/COPYING.LGPLv2.1" "$PREFIX/share/ffmpeg/COPYING.LGPLv2.1"
printf 'FFmpeg %s\n./configure %s\n' "$FFMPEG_VERSION" "${CONFIGURE_FLAGS[*]}" \
  | $SUDO tee "$PREFIX/share/ffmpeg/BUILD_CONFIG.txt" >/dev/null

# Immediate sanity check: confirm no GPL symbols/strings were compiled in.
AVCODEC_DYLIB="$(ls "$PREFIX"/lib/libavcodec.*.dylib | head -1)"
if strings "$AVCODEC_DYLIB" | grep -q -- '--enable-gpl'; then
  echo "FATAL: built libavcodec contains --enable-gpl" >&2
  exit 1
fi

echo "Installed LGPL FFmpeg ${FFMPEG_VERSION} to ${PREFIX}"
echo "Export PKG_CONFIG_PATH=${PREFIX}/lib/pkgconfig before cargo build."
