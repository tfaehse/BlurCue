#!/usr/bin/env bash
# Create the candidate DMG from the assembled .app.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/../.."

VERSION=$(cat dist/version.txt)
SHA=$(cat dist/revision.txt)
SHORT="${SHA:0:7}"
NAME="BlurCue-${VERSION}-g${SHORT}-macos-arm64.dmg"

rm -rf dist/dmg-staging
mkdir -p dist/dmg-staging
cp -R "dist/BlurCue.app" dist/dmg-staging/
ln -sf /Applications dist/dmg-staging/Applications

rm -f "dist/$NAME"
hdiutil create -volname "BlurCue $VERSION" \
  -srcfolder dist/dmg-staging \
  -ov -format UDZO \
  "dist/$NAME"

echo "DMG created: dist/$NAME"
