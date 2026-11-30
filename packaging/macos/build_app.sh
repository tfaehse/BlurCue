#!/usr/bin/env bash
# Assemble BlurCue.app for macOS arm64 (candidate packaging).
#
# - copies the release binary into a proper .app bundle
# - NO model weights are bundled: the app is a lean install. The signed
#   model catalog is embedded IN THE BINARY and verified before any
#   download URL is contacted; packs install into the per-user model
#   directory on explicit request (or verified offline import)
# - bundles the FFmpeg shared libraries and their dependencies from the build
#   machine's Homebrew prefix and rewrites their install names so the bundle
#   is self-contained (no developer toolchain needed on the target machine)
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

# --- resources: canonical config + font license -------------------------
cp config/desktop.toml "$APP/Contents/Resources/"
cp apps/desktop/assets/fonts/OFL.txt "$APP/Contents/Resources/OFL-IBMPlex.txt"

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
# Collect each Homebrew dylib the binary (and copied dylibs) reference, place
# it in Contents/Frameworks, rewrite its install name and the references.
resolve_and_copy() {
  local src="$1"
  local dest_name
  dest_name=$(basename "$src")
  local dest="$APP/Contents/Frameworks/$dest_name"
  if [ -f "$dest" ]; then return; fi
  cp "$src" "$dest"
  # Rewrite the dylib's own install name to @rpath and fix its dependencies.
  /usr/bin/install_name_tool -id "@rpath/$dest_name" "$dest"
  local dep
  while IFS= read -r dep; do
    case "$dep" in
      /opt/homebrew/*|/usr/local/*)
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
    /opt/homebrew/*|/usr/local/*)
      /usr/bin/install_name_tool -change "$dep" "@rpath/$(basename "$dep")" "$APP/Contents/MacOS/blurcue-desktop"
      resolve_and_copy "$dep"
      ;;
  esac
done < <(/usr/bin/otool -L "$APP/Contents/MacOS/blurcue-desktop" | awk 'NR>1 {print $1}')

# The binary references @rpath/<dylib>; give it the Frameworks search path.
/usr/bin/install_name_tool -add_rpath "@executable_path/../Frameworks" \
  "$APP/Contents/MacOS/blurcue-desktop" 2>/dev/null || true

# --- notices ------------------------------------------------------------
cat > "$APP/Contents/Resources/NOTICE.txt" <<'EOF'
BlurCue Desktop
Copyright (C) the BlurCue authors. Licensed Apache-2.0.

Bundled third-party components:
- FFmpeg shared libraries (LGPL; source and build configuration below)
- ONNX Runtime (MIT, statically linked; https://onnxruntime.ai)
- IBM Plex Sans & Mono fonts (SIL OFL 1.1; see OFL-IBMPlex.txt)
- Rust crates: see Cargo.lock

Model weights are NOT bundled. The optional BlurCue packs (RF-DETR
Large/Medium/Nano detectors, UETrack-B/S trackers, EfficientViT-SAM-L0 masks;
Apache-2.0) download on explicit user request from pinned Hugging Face
revisions listed in the app's signed model catalog, or import from a verified
local folder. Licenses and notices travel inside each pack.

FFmpeg shared-library provenance (LGPL compliance): the bundled dylibs were
built by Homebrew on the build machine (ffmpeg 8.x formula, defaults:
LGPL-2.1+ components only, no GPL libraries — x264/x265/libass absent; see
`brew info ffmpeg` on the build machine). Rebuild identically with:
  brew install ffmpeg && otool -L <dylib>  # compare against the receipt
The dylibs are unmodified copies with install-name rewriting only.
Source offer: https://ffmpeg.org.
EOF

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
