# Architecture review and fix plan (2026-12-09)

Baseline at review time (`main` @ 4e2b784): clippy clean (`-D warnings`),
`tools/ci/check_workspace.py` passes, `cargo test --workspace` 510 passed / 6 ignored.

## Verdict

No rewrite. The lower layers (domain, project store, media, inference,
pipelines, compositor) are sound. The weak spot is the missing application
layer between the engine and the egui app: `EngineRuntime`
(`crates/blurcue-engine/src/runtime/`, ~3.5k lines, UI-shaped `*Ui` types)
and `BlurCueApp` (`apps/desktop/src/app/`, 73 fields, impl over six files,
~6.7k lines) absorb every feature. Fix that seam incrementally and fix the
point defects below. Keep: crate graph, SQLite document + edit log, media
layer, pipeline traits, compositor, egui.

## Findings and actions

Each action has an ID; work branches and commits reference it.

### Structural

- **F1 No application layer.** Job results (box snap, track walk, both-direction
  walks, automatic span retracks) are pin-checked, combined and committed by the
  UI (`apps/desktop/src/app/job_loop.rs::handle_job_event`). Not headlessly
  testable, not reusable by the CLI.
  - **A-USECASE**: engine-side use-case API commits job results itself
    (pin check, both-direction combine, commit, outcome event); UI only presents.
  - **A-SPLITAPP**: split `BlurCueApp` into owned sub-states (document view,
    playback, selection/tools, jobs, dialogs) instead of one struct with impls
    spread over six files.
- **F2 Full reload per edit.** `BlurCueApp::refresh()` re-reads every track with
  one query per track on the UI thread after each revision change and swallows
  errors with `unwrap_or_default`; `start_track_walk` loads every other track's
  observations.
  - **A-READMODEL**: incremental read model driven by what an edit touched
    (bulk query instead of N+1, per-track invalidation), surface query errors,
    scope the walk snapshot to the frames the walk can visit.
- **F3 Hand-rolled concurrency.** 21 `thread::spawn` sites in the engine, each with
  its own cancel/progress/result plumbing; pipeline backpressure is copy-pasted
  `try_send` + `sleep(20ms)` loops; `PipelineTrace` is both test oracle and UI
  progress feed.
  - **A-PIPESEND**: one cancellation-aware send helper in `pipeline/mod.rs`;
    separate progress reporting from the gate trace.
  - **A-JOBEXEC**: one job abstraction (cancel + progress + events) used by the
    runtime's job starters.

### Point defects

- **F4 Reanalysis moves suppressions to other objects (privacy).**
  `resolve_session` (`crates/blurcue-project/src/document.rs`) maps a new
  generation's tracker session id to an existing project track by number
  alone. Verified: two faces, right one suppressed, rerun with swapped
  numbering -> real face unredacted, poster face redacted.
  - **A-IDENTITY**: reconcile by class + spatial overlap with earlier-generation
    rows, never by session number; regression test with renumbered sessions.
- **F5 Windows skips the FFmpeg ABI probe.** `BLURCUE_FFMPEG_LIB_DIR` path (used by
  Windows CI/release) and other failure paths call `write_empty_abi_check` and
  assume FFmpeg >= 8 layouts; on 7.x `AVCodecContext.width/height/pix_fmt` are
  4 bytes off. Violates AGENTS.md "crash if a required dependency is missing".
  - **A-FFABI**: include dir for the override, versions from headers, mandatory
    probe (build fails if it cannot run), wire into workflows.
- **F6 Automatic tracklet merges land on the user's undo stack**
  (`pipeline/offline_refine.rs::run_tracklet_linking` uses `apply_edit`).
  - **A-UNDO**: analysis-internal merges are not user-undoable edits.

### Smaller

- **F7 Settings in three shapes**: engine `Settings`, lossy `SettingsUi` mirror
  (`settings_to_engine` back-fills defaults), `desktop.toml` bundled + compiled
  in + CWD lookup, separate JSON files; CLI and desktop read different sources.
  - **A-SETTINGS**: one settings model, lossless round trip, no CWD lookup in
    installed builds, CLI and desktop share the same source.
- **F8 Errors**: `EngineError::Job(String)` catch-all, `Result<_, String>` in
  `resources.rs` / `catalog.rs`, `BridgeError::NoProject` for a missing track.
  **F9 Global state**: user-data-dir override mutex + `OnceLock` caches force test locks.
  - **A-ERRORS**: typed errors for resources/catalog, correct variants.
    **A-ENV**: pass the user data dir explicitly where feasible; keep test override minimal.
- **F10 Undo history format** is serde JSON keyed on Rust enum names, unversioned.
  - **A-UNDO** (same agent as F6): add a format version and a compatibility test.
- **F11 Dead weight / drift**: unused deps (`objc2*` x3, `image` in desktop and
  inference non-dev, `thiserror` desktop, `log` cli); `tests/sam_cuda_e2e.rs`
  imports a removed module; stale comments (`feature \`engine\``, "Generic over
  the bridge", misplaced `apply_edits_batch` doc); ~48 references to an
  out-of-repo spec (G1-G9, "plan section 4", F05...).
  - **A-HYGIENE**: remove/fix all of the above, add an unused-dependency check to CI.

## Work log

Agents append one entry per finished item: ID, branch, summary, tests run,
anything left open.

- **A-FFABI** (43fe3d1): ABI probe mandatory on every path (`cc`-located compiler, MSVC flags); lib-dir override reads majors from headers via `BLURCUE_FFMPEG_INCLUDE_DIR`; wired into Windows CI/candidate. Verified on macOS incl. a real FFmpeg 7.1 and a forged-version negative test. Windows/MSVC not run locally.
- **A-HYGIENE** (ebbca93): unused deps removed (objc2 x3, image, thiserror, serde, log, cli domain edge); dead SAM3 CUDA tests deleted; stale docs and all out-of-repo spec ids rewritten; `cargo machete` + `--all-targets --features cuda` check in CI.
- **A-UNDO** (93b5dd6): machine edits (`apply_machine_edits`, `merge_machine_tracks`) for linking, gap bridging and backfill: no undo rows, head unchanged; merges refused for tracks referenced by undo/redo history. Edit log format version (schema v3) + golden decode test.
- **A-IDENTITY** (c57dd8c): reanalysis reconciles first-sight sessions by class + IoU >= 0.3 within +-2 frames against earlier-generation analysis tracks, never by session number; regression tests incl. the swapped-session repro.
- **A-USECASE** (4bee2ec): engine `session` module pin-checks, combines both-direction legs and commits snap/walk results; UI presents `EditorResult` outcomes only.
- **A-SETTINGS** (4688182): one lossless `UserSettings { engine, preferences }` in `settings.toml`; resolution user -> installed desktop.toml -> compiled defaults; no CWD lookup in release; CLI shares it, rejects broken files and unknown option values.
- **A-PIPESEND** (bb8b9d5): single cancellation-aware `send_until`; typed worker errors; `PipelineProgress` separated from the gate trace.
- **A-ERRORS / A-ENV** (56fc0c2): typed `ResourceError`/`CatalogError`/`PackImportError`/`DeliveryError::WorkerSpawn`, `EngineError::WorkerGone`, `BridgeError::UnknownTrack`; explicit `UserDirs` replaces the global override and test locks.
- **A-SPLITAPP** (cdc1bdb): `BlurCueApp` reduced to 12 fields over `DocumentView`, `Playback`, `Selection`, `Jobs`, `Dialogs`.
- **A-JOBEXEC** (8af9f67): `jobs::JobRegistry`/`JobContext` run every runtime job (cancel, progress, terminal, panic -> Failed, shutdown join); jobs resolve models from the runtime's `UserDirs`.
- **A-READMODEL** (79bbab7): `EditFootprint` on every edit outcome; bulk/range observation queries; incremental `DocumentView` with surfaced errors; walk snapshot scoped to reachable frames.
- **Orchestrator**: per-process temp dirs in engine integration tests (c7bfa52); merge conflict in settings UI resolved; `nearest_anchor_frame` logs query errors instead of treating them as "no rows".

### Known remaining items (accepted, not fixed)
- Windows MSVC path of the ABI probe unverified until a Windows CI run; cross-compiling to a non-executable target now fails by design.
- Reconciliation thresholds (IoU 0.3, +-2 frames) untuned on real footage.
- Batch-size probe thread not joined on shutdown; `diagnostics` self-check still reads OS user dirs; mask-refine worker cancellation reported as Failed("cancelled"); `Fetcher` in download.rs still returns `String` errors.
- Large coordinating methods (`handle_job_event`, `handle_delivery`, draw functions) still live on `BlurCueApp`.
