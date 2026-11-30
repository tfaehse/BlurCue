#!/usr/bin/env bash
# Exercise the INSTALLED macOS app:
#   1. headless engine selfcheck through the installed binary (normal entry
#      point, working directory elsewhere, assets resolved from the installed
#      location);
#   2. GUI launch evidence: window render + screenshot capture.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/../.."
mkdir -p smoke

APP="$HOME/Applications-candidate/BlurCue.app"
BIN="$APP/Contents/MacOS/blurcue-desktop"
REVISION=$(git rev-parse HEAD)

FIXTURE="tests/fixtures/clips/cfr30_silent.mp4"
if [ ! -f "$FIXTURE" ]; then
  echo "fixture missing: $FIXTURE (baseline lane regenerates; see tests/fixtures/clips/README.md)"
  exit 1
fi

# --- 1. headless selfcheck from a foreign working directory -----------------
mkdir -p smoke/cwd
cd smoke/cwd
"$BIN" --selfcheck --fixture "$OLDPWD/$FIXTURE" --receipt "$OLDPWD/smoke/receipt-macos-arm64.json"
cd "$OLDPWD"

python3 - smoke/receipt-macos-arm64.json "$REVISION" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get("selfcheck") == "pass", r
assert r.get("revision", "")[:7] == sys.argv[2][:7], r
assert r.get("platform") == "macos-arm64", r
# Lean install: the SIGNED CATALOG must verify inside the installed binary
# and the detector state must be reported explicitly. A detector-less
# install (detector_state "absent", empty model_sha256) is a PASS for the
# lean app — media + compositor are verified without it; when a detector
# IS present (user-installed, legacy bundle, dev checkout), its digest is
# recorded.
assert r.get("catalog_verified") is True, r
assert r.get("detector_state") in ("installed", "absent"), r
if r.get("detector_state") == "installed":
    assert r.get("model_sha256"), r
    print("selfcheck receipt ok:", r["app_version"], r.get("provider"), r.get("model_sha256")[:12])
else:
    print("selfcheck receipt ok (lean, detector absent):", r["app_version"])
EOF

# --- 2. GUI evidence --------------------------------------------------------
open "$APP"
sleep 6
pgrep -f blurcue-desktop >/dev/null || { echo "app process not running"; exit 1; }
if ! screencapture -x smoke/gui-evidence.png 2>/dev/null || [ ! -s smoke/gui-evidence.png ]; then
  # TCC screen-recording permission may be absent locally (CI runners grant
  # it); the process-alive check above remains the window-render evidence.
  echo "screencapture unavailable (TCC permission); process-alive evidence recorded" \
    | tee smoke/gui-evidence-gap.txt
fi
osascript -e 'tell application "BlurCue" to quit' 2>/dev/null || pkill -f blurcue-desktop || true
sleep 2
echo "macOS installed smoke complete"
