# Agent Instructions for BlurCue

Canonical repository: https://github.com/tfaehse/BlurCue. All
development starts from `main`.

## Overview
BlurCue Desktop is a native Rust video-anonymization application (egui/eframe
frontend + Rust engine, in-process inference): RF-DETR detects faces and
plates as boxes, ByteTrack follows them, UETrack-B / UETrack-S recovers and
backfills tracks, EfficientViT-SAM-L0 refines boxes into masks, a person
reviews and corrects the result, and the reviewed anonymization is exported.
Primary language is Rust (edition 2024). There is no Python/Node/HTTP backend.

## Repo layout
- `crates/blurcue-domain/`: shared types (frames, geometry, tracks, edits, revisions). No SQLite/UI/inference/codec deps.
- `crates/blurcue-media/`: FFmpeg-backed demux/decode/seek/encode/mux. No libav types escape its API.
- `crates/blurcue-project/`: `.blurcue` SQLite document (schema, edits/undo, generations, snapshots). The only crate issuing project SQL.
- `crates/blurcue-inference/`: box-only RF-DETR detector (batch-one), device probing, model-pack verification, SAM session contract.
- `crates/blurcue-engine/`: jobs, ByteTrack + recovery, compositor, the three video paths, editor facade, preview, diagnostics.
- `apps/desktop/`: egui desktop app (the shipping product; default workspace member).
- `apps/cli/`: optional batch direct-export adapter.
- `config/desktop.toml`: canonical shipping defaults.
- `models/detection/`: pinned detector manifest + digest-verified chunks (`tools/ci/assemble_detector.sh` reassembles and verifies).
- `models/sam/`: pack provenance metadata; weights install into OS user dirs, never this repo.
- `tests/fixtures/`: redistributable clips + scripted tracker traces (see their READMEs).
- `tests/installed/`: per-OS clean-install smoke harnesses.
- `tools/ci/`: dependency-graph check, detector assembly, bundle license audit.
- `tools/model-export/`: dev-only Python (model probing/export); never the product inference path.
- `packaging/{macos,windows,linux}/`: native installer recipes.
- `docs/`: user guide and README visual assets.

## Environment setup
- Rust: 1.93.0 (pinned in `rust-toolchain.toml`)
- FFmpeg dev libraries (pkg-config): LGPL source build via `packaging/macos/build_ffmpeg_lgpl.sh` (`brew install openh264 pkg-config nasm`) for macOS packaging (Homebrew's `ffmpeg` formula is GPLv3 and must never be bundled), LGPL source build on Linux via `packaging/linux/build_ffmpeg_lgpl.sh` (CI links and tests against this LGPL 7.1.1 build on Linux and macOS; distro 6.1+ packages still build locally but are no longer covered by CI), vcpkg `ffmpeg[core,avcodec,avformat,swresample,swscale,openh264]` on Windows (`BLURCUE_FFMPEG_LIB_DIR` + optional `BLURCUE_FFMPEG_INCLUDE_DIR` override supported; the build-time ABI probe needs a C compiler).

## Common commands
- Build desktop: `cargo build --release -p blurcue-desktop` (or `cargo build` from the root — desktop is the default member)
- Run desktop: `cargo run -p blurcue-desktop`
- Batch export: `cargo run -p blurcue-cli -- <inputs...>`
- Assemble detector: `./tools/ci/assemble_detector.sh` (required before model tests)
- Tests: `cargo test --workspace`
- Lint: `cargo clippy --workspace --all-targets -- -D warnings`
- Format: `cargo fmt --all` / `--check`
- Architecture check: `python3 tools/ci/check_workspace.py`

## Project conventions
- Rust formatting: rustfmt; warnings are errors (`RUSTFLAGS=-D warnings` in CI).
- The workspace dependency graph (domain -> media/project/inference -> engine -> desktop/cli) is enforced by `tools/ci/check_workspace.py`; do not add edges outside it.
- Desktop and CLI call the engine only — no media/project/inference types cross that boundary.
- Prefer `std::path`; positions are normalized display-space; rational media times come from the demuxer — never nominal fps.
- Detection runs at batch size one per scheduled view; ByteTrack ticks exactly once per presented frame.
- Do not guard against missing dependencies; crash if a required dependency is missing.
- Model packs and private media never enter the repository.
