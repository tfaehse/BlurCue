# Architecture review follow-up fixes (2026-12-10)

Branch: `fix/architecture-review-followup` (branched from `fix/architecture-review` @ `81ebd59`).

This writeup records the follow-up fixes addressing the gaps found during the audit of `docs/architecture-review.md` and the initial `fix/architecture-review` implementation.

## Summary of fixes

### 1. Reanalysis track reconciliation, stale-generation pruning, and `session_map` index (F4 follow-up)

- **Problem:**
  - `resolve_session` / `reconcile_track` only reconciled tracks on first sight within `±2` frames (`RECONCILE_FRAME_WINDOW = 2`). A rerun that first detected an object earlier or later than the previous generation allocated a duplicate `TrackId`, leaving suppressions and user edits stranded on the old track.
  - Neither `ingest_frame` nor `finish_generation` pruned un-refreshed generated observations from earlier generations, so objects dropped by a higher-threshold rerun remained in `observations` as ghosts.
  - `reconcile_track` filtered `session_map` by `(track_id, generation)`, while the table only had `PRIMARY KEY (generation, session_track)`.
- **Changes:**
  - Added schema v4 migration `crates/blurcue-project/schema/004_session_map_index.sql` (`CREATE INDEX IF NOT EXISTS session_map_track ON session_map (track_id, generation)`) and bumped `SCHEMA_VERSION` to `4` in `crates/blurcue-project/src/schema.rs`.
  - Deferred all cross-generation track reconciliation out of `ingest_frame` (removing eager 1-frame `reconcile_track`) into `ProjectDocument::finish_generation` in `crates/blurcue-project/src/document.rs`, which now runs two transactional passes whenever `generation > 0`:
    1. **`reconcile_new_tracks_at_finish`**: matches newly allocated analysis tracks against unclaimed earlier-generation analysis tracks of the same class using full-trajectory spatial overlap (`IoU >= 0.3` within `±2` frames, requiring `RECONCILE_MIN_COVERAGE` = 60% of time-overlapping frames and at least `RECONCILE_MIN_MATCHED` = 3 frames, or all overlapping frames when fewer exist). Merges observations onto the winning track under the exact replacement/mask-preservation rules (preserving `obs_id` in place for generated rows so accepted masks and undo history stay valid, and skipping any empty `(track, frame)` slot in `HistoryProtected::frames` so user deletes and undone additions on the redo stack are never clobbered), transfers ended status (respecting `has_manual_anchor_after`), updates `session_map`, and removes the temporary track row.
    2. **`prune_stale_generation_observations`**: deletes un-refreshed earlier-generation generated observations (`origin IN ('detection', 'recovery')`, `mask_id IS NULL`) while strictly sparing manual rows, user-accepted masks, and any observation id or `(track, frame)` slot referenced by live undo/redo history; then deletes any non-manual analysis track left completely empty (0 observations, 0 suppressions, not in `HistoryProtected::tracks`) so stricter reruns do not leave ghost lanes in the track list.
  - Added regression tests in `crates/blurcue-project/tests/session_identity.rs`:
    - `earlier_first_sight_reconciles_at_finish_generation`
    - `stale_generation_observations_pruned_at_finish`
    - `passing_object_never_inherits_a_suppression_at_finish`
    - `passer_by_entering_over_suppressed_poster_stays_redacted`
    - `finish_matching_preserves_history_slots_without_duplicating_track`
- **Open product decision:** `prune_stale_generation_observations` deletes earlier detections a rerun did not find. That removes ghosts after a stricter rerun (the expected behavior when tuning thresholds up), but a rerun with a weaker model (e.g. Nano after Large) will also drop earlier detections the weaker run missed (manual edits and accepted masks still survive).

### 2. Protect live undo/redo slots from machine-only edits (F6 follow-up)

- **Problem:**
  - `merge_machine_tracks` guarded against tracks referenced by undo/redo history, but `apply_machine_edits` (backfill `ApplyTrackingPatch` and offline gap-bridging `AddObservation`) and `smooth_machine_observations` did not. If a user deleted or undid an edit on a `(track, frame)` slot and then ran reanalysis, machine edits could write into or mutate that slot and break subsequent Redo/Undo with a uniqueness or missing-row error.
- **Changes:**
  - Expanded `HistoryRefs` in `crates/blurcue-project/src/edits/mod.rs` into `HistoryProtected` (`tracks`, `observations`, and `(TrackId, FrameKey)` `frames`), exposed crate-internally via `edits::history_protected`.
  - Updated `apply_machine_edits` to skip machine `AddObservation` writes and filter out `ApplyTrackingPatch` boxes targeting any `(track, frame)` in `HistoryProtected::frames`.
  - Updated `ProjectDocument::smooth_machine_observations` in `crates/blurcue-project/src/document.rs` to skip any row or slot referenced by `HistoryProtected`.
  - Added regression test `reanalysis_and_machine_edits_preserve_user_undo_redo` in `crates/blurcue-project/tests/session_identity.rs` exercising live undo entries, redo-stack entries, reanalysis, backfill, gap bridging, smoothing, full Redo, and full Undo.

### 3. Decompose `EngineRuntime` and hide internal job events (F1 follow-up)

- **Problem:**
  - `crates/blurcue-engine/src/runtime/mod.rs` remained a 2,804-line monolith mixing preview workers, indexing, job orchestration, settings, and tests.
  - Engine-internal job handoffs (`JobEventUi::EditorRaw` and `JobEventUi::StagedReady`) leaked into the public `JobEventUi` enum, forcing dead no-op match arms in `apps/desktop/src/app/job_loop.rs`.
- **Changes:**
  - Split `crates/blurcue-engine/src/runtime/` into cohesive submodules:
    - `runtime/mod.rs` (~734 lines): `EngineRuntime` struct, lifecycle, document queries/edits, settings, capabilities, delivery.
    - `runtime/preview_worker.rs` (~244 lines): dedicated canvas and thumbnail decode/composite workers.
    - `runtime/indexing.rs` (~249 lines): background presentation-time indexing and stored-index validation/repair.
    - `runtime/jobs.rs` (~975 lines): crate-internal `RuntimeJobEvent`, staged-analysis publication, job starters, polling, and editor settlement.
    - `runtime/tests.rs` (~554 lines): runtime unit and `in_app_flow` integration tests.
  - Introduced crate-private `RuntimeJobEvent { Public(JobEventUi), StagedReady { .. }, EditorRaw(RawJobResult) }` as the `JobRegistry` event type, removed `EditorRaw` and `StagedReady` from `JobEventUi` in `crates/blurcue-engine/src/runtime/types.rs`, and deleted the dead match arms in `apps/desktop/src/app/job_loop.rs`.

### 4. Remaining hygiene and error-typing leftovers (F3/F8/F9)

- **Mask-refine / snap worker cancellation:**
  - `start_mask_refine` now routes worker replies through `outcome_of`, and `start_box_snap` short-circuits `Err(EngineError::Cancelled)` before emitting `EditorRaw`, so worker-side cancellation reports `JobOutcomeUi::Cancelled` instead of `JobOutcomeUi::Failed("cancelled")`. Added unit test `worker_cancellation_maps_to_cancelled_outcome` in `crates/blurcue-engine/src/runtime/tests.rs`.
- **Explicit `UserDirs` in diagnostics selfcheck:**
  - Added `user_dirs: crate::resources::UserDirs` to `SelfcheckRequest` in `crates/blurcue-engine/src/diagnostics.rs` and wired `UserDirs::from_os()` in `apps/desktop/src/selfcheck.rs`, resolving the detector atomically via `req.user_dirs.resolve_detector()`.
- **Typed `FetchError` in model delivery:**
  - Replaced `Result<u64, String>` and the string sentinel `CANCELLED_FETCH = "cancelled"` on `Fetcher` / `fetch_to_file` in `crates/blurcue-engine/src/download.rs` with a typed `FetchError` (`Cancelled`, `Http`, `Transport`, `Io`), and updated test fetchers in `crates/blurcue-engine/tests/delivery_negative.rs`.

## Verification

- `cargo fmt --all --check`: pass
- `python3 tools/ci/check_workspace.py`: pass (7 packages, layered graph preserved)
- `cargo clippy --workspace --all-targets -- -D warnings`: pass
- `cargo test --workspace`: all non-loopback unit, integration, and doc tests pass (including 10/10 in `session_identity` and the new runtime cancellation test). Note: the 2 loopback HTTP tests in `crates/blurcue-engine/tests/delivery_negative.rs` (`download_installs_atomically_and_survives_across_events`, `wrong_bytes_fail_and_existing_install_survives`) require local socket access outside the sandbox and should be confirmed on CI.

## Notes for merge / CI

- Run GitHub Actions on all three OSes (especially `windows-2025` for the MSVC `build.rs` ABI probe, Linux `cargo machete`, and the loopback `delivery_negative` tests).
- The deletion of `crates/blurcue-inference/tests/cuda_bench.rs` in `ebbca93` was verified: it was a dead SAM 3.1 CUDA harness targeting the removed `sam` module.
- Local `.claude/worktrees/agent-*` worktrees and `worktree-agent-*` branches from the earlier multi-agent run were intentionally left untouched; remove them with `git worktree remove` / `git branch -d` once no longer needed.
