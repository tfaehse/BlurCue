#!/usr/bin/env bash
# Build the Windows Inno Setup 6 installer (candidate packaging).
# Expects: release binary at target/release/blurcue-desktop.exe, ffmpeg DLLs in
# the vcpkg installed x64-windows bin dir. When dist/ort-providers and
# dist/cuda-runtime are present, they are bundled directly alongside
# blurcue-desktop.exe (zero extra disk copy) so CUDA works out-of-the-box.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/../.."

VERSION=$(cargo metadata --locked --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['packages'][0]['version'])")
SHA=$(git rev-parse HEAD)

STAGE="$PWD/dist/stage-windows"
rm -rf "$STAGE"
mkdir -p "$STAGE/resources"

cp target/release/blurcue-desktop.exe "$STAGE/"
cp config/desktop.toml "$STAGE/resources/"

# Bundle the LGPL FFmpeg runtime DLLs the app links against. The installer
# ships LGPL-only FFmpeg: GPL components (x264/x265) are excluded here AND
# caught by the CI GPL audit; H.264 encoding goes through libopenh264.
VCPKG_BIN="${VCPKG_INSTALLATION_ROOT:-C:/vcpkg}/installed/x64-windows/bin"
shopt -s nullglob
for f in "$VCPKG_BIN"/*.dll; do
  base=$(basename "$f")
  lower=$(printf '%s' "$base" | tr '[:upper:]' '[:lower:]')
  case "$lower" in
    *x264*|*x265*|*gpl*) echo "FATAL: refusing to stage GPL component $base" >&2; exit 1 ;;
    *) cp "$f" "$STAGE/" ;;
  esac
done
shopt -u nullglob
echo "Staged Windows DLLs:"
ls -la "$STAGE"/*.dll

# License & LGPL compliance artifacts: Apache-2.0 LICENSE, FFmpeg LGPLv2.1+,
# OpenH264 BSD-2-Clause, IBM Plex OFL-1.1, and unified NOTICE.txt.
mkdir -p "$STAGE/resources/licenses/ffmpeg" "$STAGE/resources/licenses/openh264" "$STAGE/resources/licenses/fonts"
cp LICENSE "$STAGE/resources/licenses/LICENSE"

VCPKG_SHARE="${VCPKG_BIN}/../share"
if [ -f "${VCPKG_SHARE}/ffmpeg/COPYING.LGPLv2.1" ]; then
  cp "${VCPKG_SHARE}/ffmpeg/COPYING.LGPLv2.1" "$STAGE/resources/licenses/ffmpeg/COPYING.LGPLv2.1"
elif [ -f "${VCPKG_SHARE}/ffmpeg/copyright" ]; then
  cp "${VCPKG_SHARE}/ffmpeg/copyright" "$STAGE/resources/licenses/ffmpeg/COPYING.LGPLv2.1"
else
  echo "FATAL: FFmpeg LGPL license missing under ${VCPKG_SHARE}/ffmpeg" >&2
  exit 1
fi
if [ -f "${VCPKG_SHARE}/ffmpeg/copyright" ]; then
  cp "${VCPKG_SHARE}/ffmpeg/copyright" "$STAGE/resources/licenses/ffmpeg/copyright"
fi

if [ -f "${VCPKG_SHARE}/openh264/copyright" ]; then
  cp "${VCPKG_SHARE}/openh264/copyright" "$STAGE/resources/licenses/openh264/LICENSE-OpenH264.txt"
else
  echo "FATAL: OpenH264 license missing at ${VCPKG_SHARE}/openh264/copyright" >&2
  exit 1
fi

cp apps/desktop/assets/fonts/OFL.txt "$STAGE/resources/licenses/fonts/OFL-IBMPlex.txt"

cat > "$STAGE/resources/licenses/NOTICE.txt" <<'EOF'
BlurCue Desktop
Copyright (C) the BlurCue authors. Licensed under the Apache License, Version 2.0 (see LICENSE).

Bundled third-party components:
- FFmpeg shared libraries (LGPL-2.1+; see ffmpeg\COPYING.LGPLv2.1)
  Built via vcpkg: ffmpeg[core,avcodec,avformat,swresample,swscale,openh264]
  (x64-windows, dynamic, zero GPL/nonfree components).
  Corresponding FFmpeg source: https://ffmpeg.org
- Cisco OpenH264 shared library (BSD-2-Clause; see openh264\LICENSE-OpenH264.txt)
- ONNX Runtime (MIT, statically linked core + optional CUDA provider; https://onnxruntime.ai)
- Optional NVIDIA CUDA 13 / cuDNN 9 runtime libraries (see gpu-runtime\NOTICE-GPU.txt)
- IBM Plex Sans & Mono fonts (SIL OFL 1.1; see fonts\OFL-IBMPlex.txt)
- egui / epaint default fonts (SIL OFL 1.1 and Ubuntu Font License 1.0)
- Rust crates: see Cargo.lock in the BlurCue source repository

Model weights are NOT bundled. The optional BlurCue packs (RF-DETR
Large/Medium/Nano detectors, UETrack-B/S trackers, EfficientViT-SAM-L0 masks;
Apache-2.0) download on explicit user request from pinned Hugging Face
revisions listed in the app's signed model catalog, or import from a verified
local folder. Licenses and notices travel inside each pack.
EOF

printf '%s' "$VERSION" > dist/version.txt
printf '%s\n' "$SHA" > dist/revision.txt

# Locate Inno Setup 6 compiler (ISCC.exe — preinstalled on windows-2025 runners).
if [ -z "${ISCC:-}" ]; then
  if command -v ISCC >/dev/null 2>&1; then
    ISCC="ISCC"
  elif command -v iscc >/dev/null 2>&1; then
    ISCC="iscc"
  elif [ -f "/c/Program Files (x86)/Inno Setup 6/ISCC.exe" ]; then
    ISCC="/c/Program Files (x86)/Inno Setup 6/ISCC.exe"
  elif [ -f "/c/Program Files/Inno Setup 6/ISCC.exe" ]; then
    ISCC="/c/Program Files/Inno Setup 6/ISCC.exe"
  fi
fi
[ -n "${ISCC:-}" ] || { echo "FATAL: ISCC.exe not found (install Inno Setup 6 or set ISCC)"; exit 1; }

to_win_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -w "$1"
  else
    printf '%s' "$1"
  fi
}

OUT_NAME="BlurCue-${VERSION}-g${SHA:0:7}-windows-x64-setup"
ISCC_ARGS=(
  "-DVERSION=${VERSION}"
  "-DREVISION=${SHA}"
  "-DSTAGE=$(to_win_path "$STAGE")"
  "-DOUT_DIR=$(to_win_path "$PWD/dist")"
  "-DOUT_NAME=${OUT_NAME}"
)

# Bundle the ONNX Runtime CUDA provider + CUDA 13 / cuDNN 9 runtime directly
# from their CI staging directories (no extra copy on disk).
if [ -d "$PWD/dist/ort-providers" ] && [ -d "$PWD/dist/cuda-runtime" ]; then
  ISCC_ARGS+=(
    "-DGPU_PROVIDERS_DIR=$(to_win_path "$PWD/dist/ort-providers")"
    "-DGPU_RUNTIME_DIR=$(to_win_path "$PWD/dist/cuda-runtime")"
    "-DGPU_NOTICE=$(to_win_path "$PWD/packaging/windows/NOTICE-GPU.txt")"
  )
  echo "Bundling CUDA runtime from dist/ort-providers and dist/cuda-runtime"
else
  echo "Building CPU-only installer (dist/ort-providers or dist/cuda-runtime absent)"
fi

MSYS_NO_PATHCONV=1 "$ISCC" "${ISCC_ARGS[@]}" "$(to_win_path "$PWD/packaging/windows/installer.iss")"

echo "installer built: dist/${OUT_NAME}.exe"
