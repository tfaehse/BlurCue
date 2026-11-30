#!/usr/bin/env python3
"""Generate golden parity fixtures for the UETrack-S and EfficientViT-SAM-L0
Rust modules.

Development-only tool. The fixtures pair synthetic u8 frames (deterministic
formula textures — no RNG, reproducible bit-exactly in Rust) with the
reference graph inputs/outputs produced by the pinned Python pipeline:

- tracking: `reference_case{i}.npz` — frame (u8), template/search crops and
  annotation as the exported graph consumes them, graph outputs, and the
  search-crop geometry needed to reproduce them in Rust.
- segmentation: `evitsam_l0_reference.npz` — frame (u8), encoder input
  tensor, encoder output embeddings, three box-prompt decoder cases.

When run against the real graphs, this pins the Rust preprocessing AND the
ORT execution contracts. The stored tensors come from the same crop/resize/
normalize math the Rust code implements (float resize on /255 values,
half-pixel-center bilinear, cv2-compatible mapping), so a fixture mismatch
is always a Rust-side deviation, never a pipeline difference.

Usage:
    python tools/model-export/generate_inference_fixtures.py \
        --uetrack-graph ~/Downloads/uetrack-export-out/uetrack_s.onnx \
        --evitsam-dir ~/Downloads/efficientvit-hf \
        --out tests/fixtures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


def synthetic_frame_u8(width: int, height: int) -> np.ndarray:
    """Deterministic u8 texture: integer-hash gradient + bright target.

    The formula must stay in lockstep with the Rust test helpers
    (`tests/fixtures/tracking/README.md` documents the contract).
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.int64)
    r = ((xx * 13 + yy * 7) % 64).astype(np.float32) * (255.0 / 64.0)
    g = ((xx * 5 + yy * 31 + 17) % 64).astype(np.float32) * (255.0 / 64.0)
    b = ((xx * 29 + yy * 3 + 41) % 64).astype(np.float32) * (255.0 / 64.0)
    frame = np.stack([r, g, b], axis=-1).astype(np.uint8)
    # Bright target with dark border at a fixed spot.
    frame[100:220, 300:440] = 235
    frame[100:112, 300:440] = 40
    frame[208:220, 300:440] = 40
    frame[100:220, 300:312] = 40
    frame[100:220, 428:440] = 40
    return np.ascontiguousarray(frame)


def move_target(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Move the bright target region by (dx, dy), restoring the background."""
    out = frame.copy()
    # Wipe the original target area with the hash texture.
    h0, h1, w0, w1 = 100, 220, 300, 440
    yy, xx = np.mgrid[h0:h1, w0:w1].astype(np.int64)
    r = ((xx * 13 + yy * 7) % 64).astype(np.float32) * (255.0 / 64.0)
    g = ((xx * 5 + yy * 31 + 17) % 64).astype(np.float32) * (255.0 / 64.0)
    b = ((xx * 29 + yy * 3 + 41) % 64).astype(np.float32) * (255.0 / 64.0)
    out[h0:h1, w0:w1] = np.stack([r, g, b], axis=-1).astype(np.uint8)
    # Draw it at the new position.
    y0, y1 = h0 + dy, h1 + dy
    x0, x1 = w0 + dx, w1 + dx
    assert 0 <= y0 and y1 <= out.shape[0] and 0 <= x0 and x1 <= out.shape[1]
    out[y0:y1, x0:x1] = 235
    out[y0:y0 + 12, x0:x1] = 40
    out[y1 - 12:y1, x0:x1] = 40
    out[y0:y1, x0:x0 + 12] = 40
    out[y0:y1, x1 - 12:x1] = 40
    return np.ascontiguousarray(out)


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EVIT_MEAN = np.array([123.675 / 255, 116.28 / 255, 103.53 / 255], dtype=np.float32)
EVIT_STD = np.array([58.395 / 255, 57.12 / 255, 57.375 / 255], dtype=np.float32)


def round_py(v: float) -> float:
    floor = math.floor(v)
    diff = v - floor
    if diff > 0.5:
        return floor + 1.0
    if diff < 0.5:
        return floor
    if floor % 2 == 0:
        return floor
    return floor + 1.0


def resize_bilinear_np(img: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Half-pixel-center bilinear (the exact math the Rust modules use:
    float weights, border replicate). Replaces cv2 so fixtures match the
    Rust path bit-for-bit instead of carrying cv2's fixed-point quantization."""
    src_h, src_w = img.shape[:2]
    ch = img.shape[2]
    sx = (np.arange(dst_w, dtype=np.float64) + 0.5) * (src_w / dst_w) - 0.5
    sy = (np.arange(dst_h, dtype=np.float64) + 0.5) * (src_h / dst_h) - 0.5
    sx = np.clip(sx, 0, src_w - 1)
    sy = np.clip(sy, 0, src_h - 1)
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)
    fx = (sx - x0).astype(np.float32)[None, :]
    fy = (sy - y0).astype(np.float32)[:, None]
    out = np.empty((dst_h, dst_w, ch), dtype=np.float32)
    for c in range(ch):
        plane = img[..., c].astype(np.float32)
        top = plane[np.ix_(y0, x0)] * (1 - fx) + plane[np.ix_(y0, x1)] * fx
        bot = plane[np.ix_(y1, x0)] * (1 - fx) + plane[np.ix_(y1, x1)] * fx
        out[..., c] = top * (1 - fy) + bot * fy
    return out


def sample_target_u8(image: np.ndarray, box, factor: float, out_sz: int):
    """Rust-equivalent crop: u8 gather with black padding, then float resize
    of /255 values (the production path), half-pixel-center bilinear."""
    x, y, w, h = box
    crop_sz = math.ceil(math.sqrt(w * h) * factor)
    x1 = round_py(x + 0.5 * w - crop_sz * 0.5)
    y1 = round_py(y + 0.5 * h - crop_sz * 0.5)
    x2, y2 = x1 + crop_sz, y1 + crop_sz
    x1_pad, y1_pad = max(0.0, -x1), max(0.0, -y1)
    x2_pad = max(x2 - image.shape[1] + 1, 0.0)
    y2_pad = max(y2 - image.shape[0] + 1, 0.0)
    sx0, sy0 = int(x1 + x1_pad), int(y1 + y1_pad)
    sx1, sy1 = int(x2 - x2_pad), int(y2 - y2_pad)
    crop = np.zeros((crop_sz, crop_sz, 3), dtype=np.float32)
    crop[
        int(y1_pad):int(y1_pad) + (sy1 - sy0),
        int(x1_pad):int(x1_pad) + (sx1 - sx0),
    ] = image[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
    resize_factor = out_sz / crop_sz
    if crop_sz != out_sz:
        crop = resize_bilinear_np(crop, out_sz, out_sz)
    return crop, resize_factor, (x1, y1, crop_sz)


def normalize_uetrack(crop: np.ndarray) -> np.ndarray:
    out = ((crop - MEAN) / STD).astype(np.float32)
    return np.ascontiguousarray(out.transpose(2, 0, 1))[None]


def transform_image_to_crop(box, resize_factor: float, crop_sz: int) -> np.ndarray:
    box = np.asarray(box, dtype=np.float64)
    center = box[0:2] + 0.5 * box[2:4]
    # Init crop: the extract center IS the box center, so the displacement
    # term vanishes (upstream subtracts box_extract_center).
    out_center = (crop_sz - 1) / 2 + (center - center) * resize_factor
    out_wh = box[2:4] * resize_factor
    out = np.concatenate([out_center - 0.5 * out_wh, out_wh])
    return (out / (crop_sz - 1)).astype(np.float32)


def generate_tracking(graph_path: Path | None, out_dir: Path) -> list[dict]:
    import onnxruntime as ort

    sess = (
        ort.InferenceSession(str(graph_path), providers=["CPUExecutionProvider"])
        if graph_path
        else None
    )

    W, H = 640, 480
    frame0 = synthetic_frame_u8(W, H)
    cases = [
        {"init": (300.0, 100.0, 140.0, 120.0), "motion": (18, -12)},
        {"init": (460.0, 340.0, 80.0, 60.0), "motion": (-14, 6)},
        {"init": (40.0, 360.0, 56.0, 44.0), "motion": (4, 5)},
        {"init": (200.0, 140.0, 240.0, 180.0), "motion": (-25, 18)},
    ]
    report = []
    for i, case in enumerate(cases):
        bx, by, bw, bh = case["init"]
        dx, dy = case["motion"]
        frame1 = move_target(frame0, dx, dy)
        tmpl, rf_t, (tx1, ty1, tcsz) = sample_target_u8(frame0, case["init"], 2.0, 112)
        anno = transform_image_to_crop(case["init"], rf_t, 112)
        srch, rf_s, (sx1, sy1, scsz) = sample_target_u8(frame1, case["init"], 4.0, 224)
        tmpl_n = normalize_uetrack(tmpl)
        srch_n = normalize_uetrack(srch)

        payload = {
            "frame0": frame0,
            "frame1": frame1,
            "template": tmpl_n,
            "search": srch_n,
            "template_anno": anno.reshape(1, 4).astype(np.float32),
            "init_box": np.array(case["init"], dtype=np.float64),
            "motion": np.array([dx, dy], dtype=np.int64),
            "template_origin": np.array([tx1, ty1, tcsz], dtype=np.float64),
            "search_origin": np.array([sx1, sy1, scsz], dtype=np.float64),
            "template_resize_factor": np.float64(rf_t),
            "search_resize_factor": np.float64(rf_s),
            "frame_shape": np.array([H, W, 3], dtype=np.int64),
        }
        if sess is not None:
            outs = sess.run(
                None,
                {
                    "template": tmpl_n,
                    "search": srch_n,
                    "template_anno": payload["template_anno"],
                },
            )
            payload["pred_box"] = outs[0]
            payload["conf_score"] = outs[1]
            payload["score_map"] = outs[2]
        path = out_dir / "tracking" / f"reference_case{i}.npz"
        np.savez_compressed(path, **payload)
        entry = {
            "file": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
            "case": case,
            "has_graph_outputs": sess is not None,
        }
        if sess is not None:
            entry["pred_box"] = outs[0].tolist()
            entry["conf_score"] = float(outs[1][0, 0])
        report.append(entry)
        print(f"[tracking] wrote {path} ({entry['bytes']} bytes)")
    return report


def evit_preprocess(frame_u8: np.ndarray, size: int = 512):
    long = max(frame_u8.shape[0], frame_u8.shape[1])
    scale = size / long
    nh = int(frame_u8.shape[0] * scale + 0.5)
    nw = int(frame_u8.shape[1] * scale + 0.5)
    x = resize_bilinear_np(frame_u8.astype(np.float32) / 255.0, nw, nh)
    x = (x - EVIT_MEAN) / EVIT_STD
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[:nh, :nw] = x
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))[None], nh, nw


def generate_segmentation(evit_dir: Path, out_dir: Path, with_graph: bool) -> dict:
    import onnxruntime as ort

    W, H = 640, 480
    frame = synthetic_frame_u8(W, H)
    inp, nh, nw = evit_preprocess(frame)

    enc_path = evit_dir / "l0_encoder.onnx"
    dec_path = evit_dir / "l0_decoder.onnx"
    enc = (
        ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        if with_graph and enc_path.exists()
        else None
    )
    dec = (
        ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
        if with_graph and dec_path.exists()
        else None
    )

    payload = {
        "frame": frame,
        "image": inp,
        "prepadded": np.array([nh, nw], dtype=np.int64),
        "frame_shape": np.array([H, W, 3], dtype=np.int64),
    }

    if enc is not None:
        emb = enc.run(None, {"input_image": inp})[0]
        payload["image_embeddings"] = emb
        print(f"[segmentation] embeddings {emb.shape} range "
              f"[{emb.min():.3f}, {emb.max():.3f}]")

    # Box prompts in frame pixels (origin size), corners in the 1024 conv.
    scale = 1024.0 / max(W, H)
    cases = {
        "center": (300.0, 100.0, 140.0, 120.0),
        "edge": (500.0, 360.0, 140.0, 120.0),   # touches right/bottom
        "wide": (0.0, 250.0, 640.0, 20.0),      # full-width sliver
    }
    ious = {}
    for name, (x, y, w, h) in cases.items():
        pts = np.array(
            [[[x * scale, y * scale], [(x + w) * scale, (y + h) * scale]]],
            dtype=np.float32,
        )
        labels = np.array([[2.0, 3.0]], dtype=np.float32)
        payload[f"pts_{name}"] = pts
        payload[f"labels_{name}"] = labels
        if dec is not None and "image_embeddings" in payload:
            masks, iou = dec.run(
                None,
                {
                    "image_embeddings": payload["image_embeddings"],
                    "point_coords": pts,
                    "point_labels": labels,
                },
            )
            payload[f"masks_{name}"] = masks
            payload[f"iou_{name}"] = iou
            ious[name] = float(iou[0, 0])

    path = out_dir / "segmentation" / "evitsam_l0_reference.npz"
    np.savez_compressed(path, **payload)
    entry = {
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "prepadded": [nh, nw],
        "has_graph_outputs": enc is not None,
        "ious": ious,
    }
    print(f"[segmentation] wrote {path} ({entry['bytes']} bytes)")
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uetrack-graph", type=Path, default=None)
    ap.add_argument("--evitsam-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-graph", action="store_true",
                    help="generate preprocessing-only fixtures")
    args = ap.parse_args()
    (args.out / "tracking").mkdir(parents=True, exist_ok=True)
    (args.out / "segmentation").mkdir(parents=True, exist_ok=True)

    with_graph = not args.no_graph
    tracking = generate_tracking(
        args.uetrack_graph if with_graph else None, args.out
    )
    evit_dir = args.evitam_dir if hasattr(args, "evitam_dir") else args.evitsam_dir
    segmentation = (
        generate_segmentation(evit_dir, args.out, with_graph)
        if evit_dir is not None
        else None
    )
    manifest = {
        "tracking": tracking,
        "segmentation": segmentation,
        "notes": {
            "frames": "deterministic u8 formula textures (see synthetic_frame_u8)",
            "crops": "Rust-equivalent: u8 gather, /255, cv2 INTER_LINEAR float resize",
            "graph_outputs": "generated with the pinned ONNX graphs when present",
        },
    }
    (args.out / "tracking" / "fixture_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print("[done]")


if __name__ == "__main__":
    main()
