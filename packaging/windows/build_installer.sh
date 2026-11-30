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

# LGPL compliance artifact: the exact FFmpeg build configuration travels
# with the installer so the corresponding source + config can be offered.
mkdir -p "$STAGE/resources/licenses/ffmpeg"
for lic in "${VCPKG_BIN}/../share/ffmpeg/COPYING.LGPLv2.1" "${VCPKG_BIN}/../share/ffmpeg/copyright"; do
  if [ -f "$lic" ]; then
    cp "$lic" "$STAGE/resources/licenses/ffmpeg/"
  fi
done
mkdir -p "$STAGE/resources/licenses/fonts"
cp apps/desktop/assets/fonts/OFL.txt "$STAGE/resources/licenses/fonts/OFL.txt"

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
