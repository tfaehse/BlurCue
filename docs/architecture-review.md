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
