#!/usr/bin/env bash
# Build pinned LGPL-2.1+ FFmpeg 7.1.1 with Cisco libopenh264 (BSD-2-Clause)
# for the Linux AppImage and for CI, so the tests run against the FFmpeg that
# ships — zero GPL, zero nonfree components. Mirrors
# packaging/macos/build_ffmpeg_lgpl.sh.
#
# Prerequisites (Ubuntu 24.04):
#   sudo apt-get install pkg-config nasm yasm build-essential curl xz-utils libopenh264-dev
#
# Output:
#   ${FFMPEG_PREFIX:-/opt/ffmpeg-lgpl}/{include,lib,share/ffmpeg}
#
# Usage:
#   bash packaging/linux/build_ffmpeg_lgpl.sh
#   PKG_CONFIG_PATH=/opt/ffmpeg-lgpl/lib/pkgconfig \
#     LD_LIBRARY_PATH=/opt/ffmpeg-lgpl/lib \
#     cargo build --release -p blurcue-desktop --features cuda
set -euo pipefail

FFMPEG_VERSION="7.1.1"
FFMPEG_URL="https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
PREFIX="${FFMPEG_PREFIX:-/opt/ffmpeg-lgpl}"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/blurcue-ffmpeg-lgpl.XXXXXX")"
trap 'rm -rf "$WORKDIR"' EXIT

echo "Downloading FFmpeg ${FFMPEG_VERSION}..."
curl -fsSL "$FFMPEG_URL" -o "$WORKDIR/ffmpeg.tar.xz"
tar -C "$WORKDIR" -xf "$WORKDIR/ffmpeg.tar.xz"
cd "$WORKDIR/ffmpeg-${FFMPEG_VERSION}"

./configure \
  --prefix="$PREFIX" \
  --enable-shared --disable-static \
  --disable-gpl --disable-nonfree \
  --disable-programs --disable-doc \
  --disable-avdevice --disable-avfilter \
  --enable-libopenh264 \
  --disable-debug
make -j"$(nproc)"
make install
mkdir -p "$PREFIX/share/ffmpeg"
cp COPYING.LGPLv2.1 "$PREFIX/share/ffmpeg/"
echo "LGPL FFmpeg ${FFMPEG_VERSION} installed to ${PREFIX}"
