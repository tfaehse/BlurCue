#!/usr/bin/env bash
# Verify the candidate DMG hash, mount it read-only, copy the app into a clean
# path, and unmount. Leaves the copied app at "$HOME/Applications-candidate".
set -euo pipefail
DOWNLOAD_DIR="${1:?download dir}"
mkdir -p smoke

ENTRY=$(ls "$DOWNLOAD_DIR"/macos-entry.json)
python3 - "$ENTRY" "$DOWNLOAD_DIR" <<'EOF'
import hashlib, json, pathlib, sys
e = json.load(open(sys.argv[1]))
search_root = pathlib.Path(sys.argv[2])
# CI download layout differs from the staging path; resolve by NAME.
p = pathlib.Path(e["path"]).name
hits = list(search_root.rglob(p))
assert hits, f"artifact {p} not found under {search_root.resolve()}"
p = str(hits[0])
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
assert h == e["sha256"], f"hash mismatch: {h} != {e['sha256']}"
assert e["bytes"] == len(open(p, "rb").read())
print(f"verified {p}: sha256 {h}")
EOF

DMG=$(ls "$DOWNLOAD_DIR"/*.dmg)
MOUNT="/Volumes/BlurCue"
[ -d "$MOUNT" ] && hdiutil detach "$MOUNT" -force || true
hdiutil attach -readonly -nobrowse -mountpoint "$MOUNT" "$DMG"
trap 'hdiutil detach "$MOUNT" -force || true' EXIT

test -d "$MOUNT/BlurCue.app"
rm -rf "$HOME/Applications-candidate"
mkdir -p "$HOME/Applications-candidate"
cp -R "$MOUNT/BlurCue.app" "$HOME/Applications-candidate/"

hdiutil detach "$MOUNT"

# Architecture + linkage of the COPIED app (outside the DMG).
lipo -info "$HOME/Applications-candidate/BlurCue.app/Contents/MacOS/blurcue-desktop"
otool -L "$HOME/Applications-candidate/BlurCue.app/Contents/MacOS/blurcue-desktop" | tee smoke/linked-libraries.txt
test "$(wc -l < smoke/linked-libraries.txt)" -gt 3
grep -q "arm64" smoke/linked-libraries.txt || lipo -info \
  "$HOME/Applications-candidate/BlurCue.app/Contents/MacOS/blurcue-desktop" | grep -q arm64
echo "mount+copy verification complete (app at $HOME/Applications-candidate/BlurCue.app)"
