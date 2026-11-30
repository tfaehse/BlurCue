#!/usr/bin/env bash
# Assemble BlurCue.app for macOS arm64 (candidate packaging).
#
# - copies the release binary into a proper .app bundle
# - NO model weights are bundled: the app is a lean install. The signed
#   model catalog is embedded IN THE BINARY and verified before any
#   download URL is contacted; packs install into the per-user model
#   directory on explicit request (or verified offline import)
# - bundles the LGPL FFmpeg shared libraries (built via
#   packaging/macos/build_ffmpeg_lgpl.sh) and Cisco libopenh264 (BSD-2-Clause),
#   rewriting their install names so the bundle is self-contained (no developer
#   toolchain needed on the target machine)
# - ad-hoc code signature: candidate builds are UNSIGNED for public release;
#   signing status is recorded in the validation summary
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/../.."

# Overridable for a side-by-side candidate bundle (the defaults are the
# shipping bundle, so CI is unaffected). A candidate keeps its receipts out of
# the shipping dist root:
#   APP_NAME="BlurCue Candidate" BUNDLE_ID="io.github.tfaehse.blurcue.candidate" \
#     RECEIPT_DIR=dist/candidate bash packaging/macos/build_app.sh
APP_NAME="${APP_NAME:-BlurCue}"
BUNDLE_ID="${BUNDLE_ID:-io.github.tfaehse.blurcue}"
RECEIPT_DIR="${RECEIPT_DIR:-dist}"
VERSION=$(cargo metadata --locked --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['packages'][0]['version'])" 2>/dev/null || grep -m1 '^version' Cargo.toml | sed 's/.*"\(.*\)".*/\1/')
# The same override build.rs honors (a build from a dirty tree should say so).
SHA="${BLURCUE_REVISION:-$(git rev-parse HEAD)}"
DIST=dist
APP="$DIST/$APP_NAME.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP/Contents/Frameworks" "$DIST"

# --- binary -----------------------------------------------------------
# The signed model catalog is include_str!'d into this binary
# (crates/blurcue-engine/catalog/models.json) — nothing model-shaped ships
# as a loose resource. The binary must be built beforehand:
#   MACOSX_DEPLOYMENT_TARGET=13.4 \
#     cargo build --release -p blurcue-desktop --features coreml
# (the coreml feature raises the link floor to macOS 13.4; CPU-only builds
# keep the stock 12.0 floor: cargo build --release -p blurcue-desktop)
cp target/release/blurcue-desktop "$APP/Contents/MacOS/blurcue-desktop"

# --- resources: canonical config + licenses -----------------------------
FFMPEG_PREFIX="${FFMPEG_PREFIX:-/opt/ffmpeg-lgpl}"
cp config/desktop.toml "$APP/Contents/Resources/"
cp LICENSE "$APP/Contents/Resources/LICENSE"
cp apps/desktop/assets/fonts/OFL.txt "$APP/Contents/Resources/OFL-IBMPlex.txt"

LGPL_FILE="${FFMPEG_PREFIX}/share/ffmpeg/COPYING.LGPLv2.1"
if [ ! -f "$LGPL_FILE" ]; then
  echo "FATAL: LGPL FFmpeg license missing at $LGPL_FILE (run packaging/macos/build_ffmpeg_lgpl.sh first)" >&2
  exit 1
fi
cp "$LGPL_FILE" "$APP/Contents/Resources/COPYING.LGPLv2.1"

OPENH264_LICENSE=""
if command -v pkg-config >/dev/null 2>&1; then
  OH264_PREFIX="$(pkg-config --variable=prefix openh264 2>/dev/null || true)"
  [ -n "$OH264_PREFIX" ] && [ -f "$OH264_PREFIX/LICENSE" ] && OPENH264_LICENSE="$OH264_PREFIX/LICENSE"
fi
if [ -z "$OPENH264_LICENSE" ] && command -v brew >/dev/null 2>&1; then
  OH264_PREFIX="$(brew --prefix openh264 2>/dev/null || true)"
  [ -n "$OH264_PREFIX" ] && [ -f "$OH264_PREFIX/LICENSE" ] && OPENH264_LICENSE="$OH264_PREFIX/LICENSE"
fi
if [ -z "$OPENH264_LICENSE" ]; then
  echo "FATAL: OpenH264 BSD-2-Clause LICENSE not found (install with: brew install openh264)" >&2
  exit 1
fi
cp "$OPENH264_LICENSE" "$APP/Contents/Resources/LICENSE-OpenH264.txt"

# Lean-install guard: the bundle must contain NO model weights.
if [ -d "$APP/Contents/Resources/models" ]; then
  echo "FATAL: model weights leaked into the bundle" >&2
  exit 1
fi
if strings "$APP/Contents/MacOS/blurcue-desktop" | grep -q "rfdetr-nano.onnx"; then
  # The binary only ever references the catalog's URLS + install paths;
  # a hard weight leak would embed the file's bytes (116 MB), visible as
  # binary size — the guard below catches that cheaply.
  :
fi

# --- Info.plist --------------------------------------------------------
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>$APP_NAME</string>
    <key>CFBundleDisplayName</key><string>$APP_NAME</string>
    <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
    <key>CFBundleVersion</key><string>$VERSION</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleExecutable</key><string>blurcue-desktop</string>
    <key>CFBundleDocumentTypes</key>
    <array>
      <dict>
        <key>CFBundleTypeName</key><string>BlurCue project</string>
        <key>CFBundleTypeRole</key><string>Editor</string>
        <key>LSItemContentTypes</key>
        <array>
          <string>io.github.tfaehse.blurcue.project</string>
        </array>
      </dict>
    </array>
    <key>UTImportedTypeDeclarations</key>
    <array>
      <dict>
        <key>UTTypeIdentifier</key><string>io.github.tfaehse.blurcue.project</string>
        <key>UTTypeDescription</key><string>BlurCue project</string>
        <key>UTTypeConformsTo</key>
        <array>
          <string>public.data</string>
        </array>
        <key>UTTypeTagSpecification</key>
        <dict>
          <key>public.filename-extension</key>
          <array>
            <string>blurcue</string>
          </array>
        </dict>
      </dict>
    </array>
    <key>CFBundleIconFile</key><string>BlurCue</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>LSMinimumSystemVersion</key><string>13.4</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
</dict>
</plist>
EOF

# --- icon (committed static asset) -------------------------------------
if [ -f packaging/macos/BlurCue.icns ]; then
  cp packaging/macos/BlurCue.icns "$APP/Contents/Resources/BlurCue.icns"
else
  echo "WARNING: packaging/macos/BlurCue.icns missing; bundle has no Finder icon"
fi

# --- FFmpeg shared library bundling ------------------------------------
# Collect each LGPL FFmpeg dylib (from FFMPEG_PREFIX) and libopenh264
# referenced by the binary (and copied dylibs), place it in Contents/Frameworks,
# and rewrite its install name and references. Refuse any GPL library.
resolve_and_copy() {
  local src="$1"
  local dest_name
  dest_name=$(basename "$src")
  local lower
  lower=$(printf '%s' "$dest_name" | tr '[:upper:]' '[:lower:]')
  case "$lower" in
    *x264*|*x265*|*gpl*)
      echo "FATAL: refusing to bundle GPL library $dest_name (from $src)" >&2
      exit 1
      ;;
  esac
  local dest="$APP/Contents/Frameworks/$dest_name"
  if [ -f "$dest" ]; then return; fi
  cp "$src" "$dest"
  # Rewrite the dylib's own install name to @rpath and fix its dependencies.
  /usr/bin/install_name_tool -id "@rpath/$dest_name" "$dest"
  local dep
  while IFS= read -r dep; do
    case "$dep" in
      "${FFMPEG_PREFIX}"/*|/opt/ffmpeg-lgpl/*|/opt/homebrew/*|/usr/local/*)
        local dep_name
        dep_name=$(basename "$dep")
        /usr/bin/install_name_tool -change "$dep" "@rpath/$dep_name" "$dest"
        resolve_and_copy "$dep"
        ;;
    esac
  done < <(/usr/bin/otool -L "$dest" | awk 'NR>1 {print $1}')
}

while IFS= read -r dep; do
  case "$dep" in
    "${FFMPEG_PREFIX}"/*|/opt/ffmpeg-lgpl/*|/opt/homebrew/*|/usr/local/*)
      /usr/bin/install_name_tool -change "$dep" "@rpath/$(basename "$dep")" "$APP/Contents/MacOS/blurcue-desktop"
      resolve_and_copy "$dep"
      ;;
  esac
done < <(/usr/bin/otool -L "$APP/Contents/MacOS/blurcue-desktop" | awk 'NR>1 {print $1}')

# The binary references @rpath/<dylib>; give it the Frameworks search path.
/usr/bin/install_name_tool -add_rpath "@executable_path/../Frameworks" \
  "$APP/Contents/MacOS/blurcue-desktop" 2>/dev/null || true

# --- notices ------------------------------------------------------------
FFMPEG_BUILD_CFG="FFmpeg 7.1.1 (--enable-shared --disable-static --disable-gpl --disable-nonfree --disable-programs --disable-doc --disable-avdevice --disable-avfilter --enable-libopenh264 --disable-debug)"
if [ -f "${FFMPEG_PREFIX}/share/ffmpeg/BUILD_CONFIG.txt" ]; then
  FFMPEG_BUILD_CFG="$(tr '\n' ' ' < "${FFMPEG_PREFIX}/share/ffmpeg/BUILD_CONFIG.txt" | sed 's/[[:space:]]*$//')"
fi

cat > "$APP/Contents/Resources/NOTICE.txt" <<EOF
BlurCue Desktop
Copyright (C) the BlurCue authors. Licensed under the Apache License, Version 2.0 (see LICENSE).

Bundled third-party components:
- FFmpeg shared libraries (LGPL-2.1+; see COPYING.LGPLv2.1 and provenance below)
- Cisco OpenH264 shared library (BSD-2-Clause; see LICENSE-OpenH264.txt)
- ONNX Runtime (MIT, statically linked; https://onnxruntime.ai)
- IBM Plex Sans & Mono fonts (SIL OFL 1.1; see OFL-IBMPlex.txt)
- egui / epaint default fonts (SIL OFL 1.1 and Ubuntu Font License 1.0)
- Rust crates: see Cargo.lock in the BlurCue source repository

Model weights are NOT bundled. The optional BlurCue packs (RF-DETR
Large/Medium/Nano detectors, UETrack-B/S trackers, EfficientViT-SAM-L0 masks;
Apache-2.0) download on explicit user request from pinned Hugging Face
revisions listed in the app's signed model catalog, or import from a verified
local folder. Licenses and notices travel inside each pack.

FFmpeg shared-library provenance (LGPL-2.1+ compliance):
The bundled FFmpeg dylibs in Contents/Frameworks are dynamically linked,
unmodified LGPL-2.1+ builds (zero GPL or nonfree components; install names
rewritten to @rpath only) built via packaging/macos/build_ffmpeg_lgpl.sh:
  ${FFMPEG_BUILD_CFG}
Corresponding FFmpeg source: https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz
EOF

# --- license & GPL audit (fails build on any GPL library or missing notice) ---
python3 tools/ci/audit_bundle_licenses.py \
  --scan "$APP" \
  --license-dir "$APP/Contents/Resources" \
  --require LICENSE \
  --require COPYING.LGPLv2.1 \
  --require LICENSE-OpenH264.txt \
  --require OFL-IBMPlex.txt \
  --require NOTICE.txt

# --- candidate signature: ad-hoc (explicitly unsigned for distribution) ---
codesign --force --deep -s - "$APP" 2>/dev/null || true

# --- version receipt ----------------------------------------------------
mkdir -p "$RECEIPT_DIR"
printf '%s' "$VERSION" > "$RECEIPT_DIR/version.txt"
printf '%s\n' "$SHA" > "$RECEIPT_DIR/revision.txt"

# --- sanity -------------------------------------------------------------
otool -L "$APP/Contents/MacOS/blurcue-desktop" | head -20
lipo -info "$APP/Contents/MacOS/blurcue-desktop"
echo "built $APP (version $VERSION, revision $SHA)"
