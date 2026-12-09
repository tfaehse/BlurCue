# BlurCue Desktop — usage

## Install

One installer per platform, no Python/Node/Docker/server/environment setup:

- macOS (Apple silicon): `BlurCue-<version>-macos-arm64.dmg` — open, drag to
  Applications.
- Windows (x64, NVIDIA or CPU): `BlurCue-<version>-windows-x64-setup.exe` —
  run the installer. NVIDIA driver requirement is documented on the release.
- Linux (x86-64): `BlurCue-<version>-linux-x86_64.AppImage` — make
  executable and run (FUSE required; see release notes for the oldest
  supported distribution).

Model packs (RF-DETR detector, UETrack-B / UETrack-S visual tracker, and
EfficientViT-SAM-L0 mask segmenter) are downloaded on demand from the
Ed25519-signed catalog or imported offline from a local directory — never
downloaded silently at launch. Without any model packs installed, playback,
manual box editing, and reviewed exports are fully available offline.

## Basic flow

1. **Open a video** — File ▸ Open Video. One video maps to one project. The
   presentation index (real per-frame timestamps) is built by a background,
   cancellable scan: the first frame shows immediately, and play, step and
   time-based seeking work while the index grows. The completed index is
   stored in the project, so reopening never rescans; an indexing failure is
   reported, never silent.
2. **Detect** — Auto-annotate runs one forward analysis pass INTO the open
   project (no second file is created). Faces and plates are selected by
   default; class selection, confidence filtering, tiled detection and box
   margin are in Model Settings. Manual boxes and masks drawn before the run
   are preserved, a rerun never resurrects a suppressed span, and an edit
   made while a run is pending keeps the prior result (rerun to refresh).
3. **Review** — scrub the timeline or press `N` / `Shift+N` to jump through
   stale spans and object entrances. Filter the object dock by `At playhead`,
   `All`, `Manual`, or `Stale`, double-click any row to jump to its first
   frame, or hold `\` to temporarily peek at the opposite raw/redacted view.
4. **Correct** — draw a manual box anywhere (`B`), move/resize, nudge with
   `Alt+Arrows` (1 px) / `Shift+Alt+Arrows` (5 px), right-click any box for a
   quick context menu, exclude a frame (`O`) or click **Keep unblurred** to
   exclude an object across the whole clip, split/merge/trim/delete a track,
   or track/propagate geometry forward/backward. Press `?` anytime for the
   full keyboard shortcuts cheatsheet. Undo and redo cover every edit, and
   the composited preview re-resolves at the current revision (it can never
   disagree with the export).
5. **Masks (optional, SAM pack required)** — select a box and press `M` (or
   click **Refine to mask**): the box shows immediately, the candidate mask
   appears when ready; accept (`Enter`), cancel (`Esc`), or revert to the
   box. The mask inspector renders the committed mask on the canvas (the
   fallback box stays visible underneath) and always states quality
   explicitly.
6. **Export** — reviewed export writes the anonymized video from the saved
   revision with zero inference, live fps/ETA progress, `+faststart` MP4/MOV
   layout for instant web/mobile playback, and an optional **Mute / strip
   audio** privacy toggle. Preview and export use the same resolved shapes,
   margins, and effect (Gaussian blur, pixelation, blackout). **Settings ▸
   Redaction & export ▸ Box shape** picks the outline: `Auto` (default) draws
   faces as ovals and plates and everything else as rectangles; `Ellipse` or
   `Rectangle` force one outline. Everything inside the outline is redacted
   at full strength and blurred shapes fade out softly just outside it.
   Refined masks always keep their own outline.

## Burned-in text (dashcam overlays)

Many dashcams burn the date, time, speed and GPS position into every frame.
**File ▸ Find burned-in text…** looks for text that stays at the same place
for the whole video while the scene moves, outlines what it found on the
video, and asks before changing anything. **Redact** adds one box per ticked
region over every frame, as a "text" track you can edit like any other;
undo removes it in one step. Text tracks always stay boxes: snapping and mask
refinement skip them, since a mask around individual letters would leave the
text readable. The scan samples a handful of frames and needs
no model download. Footage from a camera that doesn't move (a tripod shot)
is skipped, because overlays can't be told apart from text in the scene.

## Direct export (one pass)

File ▸ Direct Export runs a single forward decode: detection, tracking,
recovery and rendering overlap; the default writes only the video. Selecting
“Also save editable project” writes the video plus one reopenable project
from the same pass. Reopen the project, correct a track, export again.

## Engine diagnostics

Help ▸ Diagnostics shows the app version, model IDs and digests, the
requested and actual execution provider, effective settings and output
paths. CPU box mode is always available; a missing optional GPU library
never prevents the app from starting.

Video decoding moves to the GPU (VideoToolbox on macOS, D3D11VA or NVDEC on
Windows, NVDEC or VAAPI on Linux when the FFmpeg build includes them) only
for 4K-class HEVC, where it is as fast as software decoding while leaving
the CPU almost idle; lighter streams decode faster in software. Set
`BLURCUE_HW_DECODE=1` to use GPU decode whenever possible, or `0` to never
use it. Frames are identical either way.

## Command line (optional)

`blurcue-cli <inputs...>` loops ordinary direct-export jobs over independent
input files (independent tracker state and output paths per file), with
`--strip-audio`, `--effect blur|pixelate|blackout`, `--shape auto|rectangle|ellipse`,
`--crf`, `--device`,
`--detector`, and `--tracker` overrides. It is a batch adapter, not a
required desktop component.

## Project files

- One source video per project, stored by reference; media stays external.
- Recent projects are remembered automatically on the welcome screen and under
  **File ▸ Open recent**.
- Save As produces one portable file from a consistent snapshot.
- Relinking moved media verifies the content fingerprint and asks before
  applying coordinates against a different file: a matching fingerprint
  relinks directly; a mismatch is displayed (stored vs found) and requires
  an explicit confirmation — the recorded fingerprint is only updated when
  you accept an unverified replacement.
- Autosave keeps edits; reopening restores tracks, suppressions, stale spans,
  and accepted masks exactly.

## Model packs (detection, tracking + masks)

- Base installers contain no model weights. On first launch, the
  onboarding card on the empty screen lets you choose an RF-DETR detector
  model (`Large 704`, `Medium 576`, or `Nano 384`) and download all required
  packs (`RF-DETR`, `UETrack-B`, and `EfficientViT-SAM-L0`) from the
  embedded Ed25519-signed catalog. Individual packs can also be downloaded
  or imported from disk under **Settings ▸ Models & device**.
- Every download and offline folder import is digest-verified against the
  signed catalog (`crates/blurcue-engine/catalog/models.json`) before
  activation into the OS user data directory. An interrupted or mismatched
  pack fails with a named error and leaves existing installations intact.
- **Selectable detectors**: under **Settings ▸ Detection**, pick `Automatic`
  (prefers `Large 704` → `Medium 576` → `Nano 384`) or lock a specific
  installed model (`Large 704`, `Medium 576`, or `Nano 384`) to trade speed
  vs. small-target accuracy on your hardware.
- **Visual tracking (`UETrack-B` preferred, `UETrack-S` fallback)**: when a
  tracking pack is installed, automatic annotation uses it to recover
  dropped tracks under the same ID (bounded gap, plausibility gates) and
  backfill missed track starts, and Propagate ▸ Tracker extends any track
  forward or backward from a seed box.
- **Masks (`EfficientViT-SAM-L0`)**: the inspector's "Refine to mask"
  probes SAM on the current frame; accepting applies the mask, discarding
  keeps the box. An empty or failed probe never removes box redaction.
- **NVIDIA GPU acceleration**: Both the Windows installer and Linux AppImage
  bundle the CUDA 13 / cuDNN 9 runtime out of the box (requires an NVIDIA
  driver supporting CUDA 13, R580+; falls back to CPU automatically when
  absent).
- No packs installed is a supported state: playback, manual box editing,
  review, and reviewed export all keep working offline.
- Timeline thumbnails load lazily in a bounded cache (oldest evicted) and
  never block playback or seeking.

## Schema versions

- Project files record a schema version. Files from an older version are
  migrated forward on open; files from a newer version are refused with an
  explicit error before anything is written.
