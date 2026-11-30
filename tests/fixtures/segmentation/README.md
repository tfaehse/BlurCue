# Segmentation fixtures (EfficientViT-SAM-L0 golden contract)

Deterministic, commit-able references for the mask-refinement module.

| File | Contents |
|---|---|
| `evitsam_l0_reference.npz` | u8 source frame (`frame`), the encoder's normalized input (`image`) and prepadded extent, encoder output embeddings, and three box-prompt decoder cases (`center`, `edge` touching the frame edge, `wide` sliver): corner points (1024-convention), labels, mask logits (256²) and IoU predictions — generated against the publisher's pinned ONNX pair. |

## Determinism contract

Same formula-texture frame as the tracking fixtures; rebuilt bit-exactly in
Rust. Preprocessing parity (aspect resize → normalize → zero pad) always
runs; encoder/decoder parity runs when the pack is available
(`BLURCUE_EVITSAM_DIR` env or the user models dir). Frozen tolerances:
encoder input 1e-4, embeddings 5e-3, mask logits 5e-2, IoU 5e-3, plus a
functional thresholded-ROI gate.

Regenerate with `tools/model-export/generate_inference_fixtures.py` (see
`tests/fixtures/tracking/README.md`). Synthetic textures only — no private
footage.
