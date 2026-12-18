# BlurCue

<p align="center">
  <img src="docs/assets/blurcue-icon.png" alt="BlurCue logo" width="140" height="140" />
</p>

**BlurCue Desktop** is a local-first native Rust application for video
anonymization: RF-DETR detects faces and license plates as boxes, ByteTrack
follows them through the video, a person corrects the result in a review
editor, and the reviewed anonymization is exported. UETrack-B / UETrack-S can
recover a lost track, backfill missing track prefixes, or propagate a box in
either direction; EfficientViT-SAM-L0 can refine a box into a pixel mask.
Model packs install on demand from an Ed25519-signed catalog (or offline
import), and all manual box editing and reviewed exports work completely
offline without any model weights — no Python, Node, Docker, server, or
account is involved.

<p align="center">
  <img src="docs/assets/blurcue-0.4.0-editor.webp" alt="BlurCue 0.4.0 review editor: a dashcam clip from a racetrack with two redacted license plates, the object list and track inspector on the right, and the timeline below" width="900" />
</p>

## Features

- Lean native install across macOS, Windows, and Linux with first-launch
  onboarding and an Ed25519-signed model catalog: user-selectable
  **RF-DETR Large (704 px)**, **Medium (576 px)**, or **Nano (384 px)**
  bbox-only detection with face + plate selected by default; CPU, CoreML
  (macOS), and CUDA (Windows/Linux) execution providers
  with automatic fallback.
- ByteTrack with class isolation, deterministic assignment, bounded
  UETrack-B / UETrack-S recovery of dropped tracks, offline tracklet linking
  before automatic backward backfill, and zero-phase RTS Kalman smoothing.
- Manual editing & fast review triage: draw/move/resize boxes, right-click
  canvas context menu, 1-click "Keep unblurred" whole-track exclusion,
  `Alt+Arrows` pixel nudging, `\` hold-to-peek raw/redacted preview,
  `N`/`Shift+N` issue navigation, `Manual`/`Stale` dock filter chips,
  split/merge/trim tracks, propagate or interpolate geometry, accept or
  revert SAM masks, recent projects, `?` keyboard shortcuts cheatsheet, and
  full undo/redo — all persisted in a portable `.blurcue` project (SQLite).
- One-pass direct export (default: video only; "Also save editable
  project" is opt-in) and inference-free reviewed export pinned to a saved
  revision, with live fps/ETA progress, optional audio stripping for audio
  privacy, and `+faststart` MP4/MOV output for instant web/mobile playback.
- Gaussian blur (three-pass), pixelation, and blackout as ellipses or
  rectangles (Auto: ovals for faces, rectangles for plates), full strength
  inside the shape with a soft edge outside it, and preview/export pixel
  equality; source timing preserved and hardware
  encoder bitrate scaled to effective frame rate (VideoToolbox, NVENC, QSV,
  AMF, VAAPI, Media Foundation, with automatic software fallback).
- Native installers per platform: macOS arm64 DMG, Windows x64 installer
  (with bundled CUDA 13 / cuDNN 9 runtime), and Linux x86-64 AppImage (with
  bundled CUDA 13 / cuDNN 9 runtime).

## First launch & unsigned releases

- **Download models in-app**: Launch BlurCue and use the first-launch
  **Set up offline AI models** card (or **Settings ▸ Models & device**) to
  download the detector (`Large 1280`, `Large 704`, `Medium 576`, or `Nano 384`),
  tracker (`UETrack-B` / `UETrack-S`), and mask refinement
  (`EfficientViT-SAM-L0`) packs once over HTTPS from Hugging Face. All
  downloads are verified against the embedded Ed25519 signature and per-file
  SHA-256 digests; once installed, BlurCue runs 100% offline.
- **macOS Gatekeeper (unsigned builds)**: Right-click `BlurCue.app` →
  **Open** (or allow via **System Settings ▸ Privacy & Security ▸ Open
  Anyway**, or run `xattr -cr /Applications/BlurCue.app`).
- **Windows SmartScreen (unsigned builds)**: Click **More info → Run anyway**
  on the SmartScreen prompt.
- **NVIDIA GPU acceleration (Windows/Linux)**: The Windows installer and
  Linux AppImage both bundle the CUDA 13 / cuDNN 9 runtime out of the box
  (requires an NVIDIA driver supporting CUDA 13, R580+); machines without an
  NVIDIA GPU fall back to CPU automatically.

## Build

```sh
# prerequisites: Rust 1.93 (see rust-toolchain.toml), FFmpeg dev libraries
./tools/ci/assemble_detector.sh   # reassemble + verify the pinned detector
cargo build --release -p blurcue-desktop
```

Run tests with `cargo test --workspace`; lint with `cargo clippy --workspace --all-targets -- -D warnings`.

## Usage

See `docs/desktop-usage.md`. Short version: open a video, Detect & Review,
correct tracks on the timeline, export. Direct export writes only the video
by default.

## Documentation

- User guide: `docs/desktop-usage.md`

## License

Apache-2.0. Bundled FFmpeg follows its LGPL terms; see the notices in
each package. Model packs (RF-DETR, UETrack-B / UETrack-S,
EfficientViT-SAM-L0) are user-installed under their upstream Apache-2.0
terms and never enter release installer assets.
