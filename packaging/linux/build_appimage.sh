#!/usr/bin/env bash
# Build the Linux AppImage (candidate packaging) for x86-64.
#
# Uses linuxdeploy to assemble the AppDir and deploy shared library
# dependencies (libav* etc.) into the image, so the AppImage runs on a
# documented base distribution without a developer toolchain. The GPU driver
# remains a host prerequisite (declared in the release notes).
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/../.."

VERSION=$(cargo metadata --locked --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['packages'][0]['version'])")
SHA=$(git rev-parse HEAD)

TOOLDIR=dist/tools
mkdir -p "$TOOLDIR" dist
# Pinned tool versions (recorded digests in packaging/linux/TOOLS.md).
LINUXDEPLOY="$TOOLDIR/linuxdeploy-x86_64.AppImage"
APPIMAGETOOL="$TOOLDIR/appimagetool-x86_64.AppImage"
if [ ! -f "$LINUXDEPLOY" ] || ! head -c 4 "$LINUXDEPLOY" | grep -q ELF; then
  curl -fL -o "$LINUXDEPLOY" \
    "https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage"
fi
if [ ! -f "$APPIMAGETOOL" ] || ! head -c 4 "$APPIMAGETOOL" | grep -q ELF; then
  curl -fL -o "$APPIMAGETOOL" \
    "https://github.com/AppImage/AppImageKit/releases/download/continuous/appimagetool-x86_64.AppImage"
fi
chmod +x "$LINUXDEPLOY" "$APPIMAGETOOL"
export APPIMAGE_EXTRACT_AND_RUN=1

APPDIR=dist/AppDir
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/blurcue" \
         "$APPDIR/usr/share/licenses/blurcue"

cp target/release/blurcue-desktop "$APPDIR/usr/bin/"
cp config/desktop.toml "$APPDIR/usr/share/blurcue/"
cp LICENSE "$APPDIR/usr/share/licenses/blurcue/LICENSE"
cp apps/desktop/assets/fonts/OFL.txt "$APPDIR/usr/share/licenses/blurcue/OFL-IBMPlex.txt"
if [ ! -f /opt/ffmpeg-lgpl/share/ffmpeg/COPYING.LGPLv2.1 ]; then
  echo "FATAL: FFmpeg LGPL license missing at /opt/ffmpeg-lgpl/share/ffmpeg/COPYING.LGPLv2.1" >&2
  exit 1
fi
cp /opt/ffmpeg-lgpl/share/ffmpeg/COPYING.LGPLv2.1 "$APPDIR/usr/share/licenses/blurcue/COPYING.LGPLv2.1"

OPENH264_LIC=""
for cand in /usr/share/doc/libopenh264-dev/copyright /usr/share/doc/libopenh264-*/copyright /usr/share/doc/libopenh264/copyright; do
  if [ -f "$cand" ]; then
    OPENH264_LIC="$cand"
    break
  fi
done
if [ -z "$OPENH264_LIC" ]; then
  echo "FATAL: OpenH264 BSD-2-Clause license not found under /usr/share/doc/libopenh264*" >&2
  exit 1
fi
cp "$OPENH264_LIC" "$APPDIR/usr/share/licenses/blurcue/LICENSE-OpenH264.txt"

cat > "$APPDIR/usr/share/licenses/blurcue/NOTICE.txt" <<'EOF'
BlurCue Desktop
Copyright (C) the BlurCue authors. Licensed under the Apache License, Version 2.0 (see LICENSE).

Bundled third-party components:
- FFmpeg 7.1.1 shared libraries (LGPL-2.1+; see COPYING.LGPLv2.1)
  Built from source: --enable-shared --disable-static --disable-gpl
  --disable-nonfree --disable-programs --disable-doc --disable-avdevice
  --disable-avfilter --enable-libopenh264 --disable-debug
  Corresponding FFmpeg source: https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz
- Cisco OpenH264 shared library (BSD-2-Clause; see LICENSE-OpenH264.txt)
- ONNX Runtime (MIT, statically linked core + optional CUDA provider; https://onnxruntime.ai)
- Optional NVIDIA CUDA 13 / cuDNN 9 runtime libraries (see gpu-runtime/NOTICE-GPU.txt)
- IBM Plex Sans & Mono fonts (SIL OFL 1.1; see OFL-IBMPlex.txt)
- egui / epaint default fonts (SIL OFL 1.1 and Ubuntu Font License 1.0)
- Rust crates: see Cargo.lock in the BlurCue source repository

Model weights are NOT bundled. The optional BlurCue packs (RF-DETR
Large/Medium/Nano detectors, UETrack-B/S trackers, EfficientViT-SAM-L0 masks;
Apache-2.0) download on explicit user request from pinned Hugging Face
revisions listed in the app's signed model catalog, or import from a verified
local folder. Licenses and notices travel inside each pack.
EOF

cat > "$APPDIR/usr/share/applications/blurcue.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=BlurCue
Comment=Local-first video anonymization
Exec=blurcue-desktop
TryExec=blurcue-desktop
Icon=blurcue
Categories=Video;Utility;
EOF

if [ -f packaging/linux/blurcue.png ]; then
  cp packaging/linux/blurcue.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/blurcue.png"
else
  echo "WARNING: packaging/linux/blurcue.png missing; AppImage has no icon"
fi

# linuxdeploy: bundles the binary's shared library dependencies and fixes rpath.
"$LINUXDEPLOY" \
  --appdir "$APPDIR" \
  --executable "$APPDIR/usr/bin/blurcue-desktop" \
  --desktop-file "$APPDIR/usr/share/applications/blurcue.desktop" \
  --icon-file "$APPDIR/usr/share/icons/hicolor/256x256/apps/blurcue.png" 2>/dev/null \
  || "$LINUXDEPLOY" --appdir "$APPDIR" \
       --executable "$APPDIR/usr/bin/blurcue-desktop" \
       --desktop-file "$APPDIR/usr/share/applications/blurcue.desktop"

# Bundle the ONNX Runtime CUDA provider + pinned CUDA 13 / cuDNN 9 runtime
# libraries AFTER linuxdeploy so linuxdeploy does not scan CUDA libs or pull
# in host libcuda.so.1. Provider .so files sit beside usr/bin/blurcue-desktop
# (where ORT's PosixEnv::GetRuntimePath() resolves them); CUDA/cuDNN .so files
# sit in usr/lib and are exposed via both RUNPATH and AppRun's LD_LIBRARY_PATH.
if [ -d "dist/ort-providers" ] && [ -d "dist/cuda-runtime" ]; then
  echo "Bundling CUDA runtime into AppImage from dist/ort-providers and dist/cuda-runtime"
  mkdir -p "$APPDIR/usr/lib" "$APPDIR/usr/share/licenses/blurcue/gpu-runtime"
  cp -a dist/ort-providers/libonnxruntime_providers_*.so "$APPDIR/usr/bin/"
  # Hardlink when on the same filesystem (0 extra disk space in CI), else copy.
  cp -al dist/cuda-runtime/*.so* "$APPDIR/usr/lib/" 2>/dev/null \
    || cp -a dist/cuda-runtime/*.so* "$APPDIR/usr/lib/"
  if [ -d "dist/cuda-runtime/licenses" ]; then
    cp -a dist/cuda-runtime/licenses/. "$APPDIR/usr/share/licenses/blurcue/gpu-runtime/"
  fi
  cp packaging/linux/NOTICE-GPU.txt "$APPDIR/usr/share/licenses/blurcue/gpu-runtime/NOTICE-GPU.txt"
  if command -v patchelf >/dev/null 2>&1; then
    for lib in "$APPDIR/usr/bin"/libonnxruntime_providers_*.so; do
      [ -f "$lib" ] && patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "$lib" || true
    done
  fi
else
  echo "Building CPU-only AppImage (dist/ort-providers or dist/cuda-runtime absent)"
fi

# Replace linuxdeploy's bare AppRun symlink with a wrapper that exports
# LD_LIBRARY_PATH so dlopened CUDA/cuDNN libraries (including libcudnn_*
# sub-libraries loaded by bare soname) resolve from inside the AppImage.
rm -f "$APPDIR/AppRun"
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="${HERE}/usr/lib:${HERE}/usr/bin${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${HERE}/usr/bin/blurcue-desktop" "$@"
EOF
chmod +x "$APPDIR/AppRun"

printf '%s' "$VERSION" > dist/version.txt
printf '%s\n' "$SHA" > dist/revision.txt

NAME="BlurCue-${VERSION}-g${SHA:0:7}-linux-x86_64.AppImage"
rm -f "dist/$NAME"
"$APPIMAGETOOL" "$APPDIR" "dist/$NAME"

# Quick structural sanity: the runtime must be executable and present.
chmod +x "dist/$NAME"
file "dist/$NAME"
ls -lh "dist/$NAME"
echo "AppImage built: dist/$NAME"
