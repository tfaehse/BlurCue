# Tracking fixtures (UETrack-S golden contract)

Deterministic, commit-able references for the UETrack-S tracking module.

## What is here

| File | Contents |
|---|---|
| `reference_case{0..3}.npz` | One tracker step each: u8 source frames (`frame0`/`frame1`, the target moved by `motion`), the graph's normalized inputs (`template`, `search`, `template_anno`), crop geometry (`*_origin`, `*_resize_factor`), and — when generated against the pinned graph — its outputs (`pred_box`, `conf_score`, `score_map`). |
| `fixture_manifest.json` | Generation metadata: per-file digests, the four cases (edge-touching, tiny, large targets included), tolerance notes. |

## Determinism contract

The frames are pure formula textures (`tools/model-export/generate_inference_fixtures.py::synthetic_frame_u8`) — no RNG. The Rust tests rebuild them bit-exactly (`tests/tracking_golden.rs`), so a fixture mismatch is always a Rust-side deviation:

- preprocessing parity runs everywhere (crop → resize → normalize vs the stored tensors; tolerance 1e-4);
- graph-output parity runs when the exported graph is available
  (`BLURCUE_UETRACK_GRAPH` env or the user models dir); frozen tolerances:
  box 5e-4, confidence 5e-4, score map 5e-4 (measured ≤ 4.2e-7 at export).

## Regeneration

With the pinned checkpoint and reference source, re-export and regenerate:

```sh
python tools/model-export/export_uetrack_onnx.py --uetrack-src … --checkpoint … --out-dir …
python tools/model-export/generate_inference_fixtures.py \
    --uetrack-graph …/uetrack_s.onnx --evitsam-dir …/efficientvit-hf --out tests/fixtures
```

No private footage, no dataset media: synthetic textures only. Graph outputs
are frozen references to the pinned graph revision, kept so CI can verify the
Rust contract without the (downloadable) weights.
