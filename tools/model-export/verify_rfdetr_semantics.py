"""Definitive RF-DETR Nano semantics probe + golden reference generation (dev-only).

Stage A records evidence for the measured semantics on labeled COCO images:
  - preprocess: stretch-to-384 (RF-DETR predict default) vs letterbox contrast
  - decode: per-class sigmoid, no-object slot excluded, normalized cxcywh boxes
Stage B generates the committed golden-test fixture: a deterministic synthetic
RGB frame plus a reference JSON (preprocess tensor digest + decoded detections)
produced by the exact same pipeline the Rust detector implements.

Usage:
    uv run --with onnxruntime --with numpy --with pillow --no-project \
        python tools/model-export/verify_rfdetr_semantics.py \
        --model models/detection/rfdetr-nano.onnx \
        --images-dir /tmp/blurcue-probe/images --gt /tmp/blurcue-probe/gt.json \
        --out-dir /tmp/blurcue-probe \
        --fixture-out tests/fixtures/detector
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODEL_SIZE = 384
CLASS_NAMES = ["bicycle", "face", "person", "plate", "vehicle"]
BACKGROUND_SLOT = 5  # num_classes(5) + 1; untrained no-object slot for 0-based IDs
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_half_pixel(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize with half-pixel centers, antialias=False (torchvision semantics)."""
    in_h, in_w = src.shape[:2]
    ys = (np.arange(out_h, dtype=np.float64) + 0.5) * in_h / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float64) + 0.5) * in_w / out_w - 0.5
    ys = np.clip(ys, 0, in_h - 1)
    xs = np.clip(xs, 0, in_w - 1)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]
    top = src[y0][:, x0] * (1 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1 - wx) + src[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def preprocess_stretch(img: np.ndarray) -> np.ndarray:
    """Official RF-DETR predict preprocessing: stretch to 384x384, ImageNet norm."""
    scaled = resize_half_pixel(img.astype(np.float32) / 255.0, MODEL_SIZE, MODEL_SIZE)
    scaled = (scaled - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(scaled, (2, 0, 1))[None], dtype=np.float32)


def preprocess_letterbox(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Contrast variant: keep aspect, pad right/bottom with zeros (post-normalization)."""
    h, w = img.shape[:2]
    s = MODEL_SIZE / max(w, h)
    rw, rh = int(round(w * s)), int(round(h * s))
    resized = resize_half_pixel(img.astype(np.float32) / 255.0, rh, rw)
    canvas = np.zeros((MODEL_SIZE, MODEL_SIZE, 3), dtype=np.float32)
    canvas[:rh, :rw] = (resized - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None], dtype=np.float32), s


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-x, -88.0, 88.0)))


def decode_official(dets: np.ndarray, labels: np.ndarray, threshold: float):
    """Official RF-DETR decode: sigmoid, drop background slot, top-k query/class pairs."""
    scores_all = sigmoid(labels[0].astype(np.float32))
    foreground = [c for c in range(scores_all.shape[1]) if c != BACKGROUND_SLOT]
    scores_fg = scores_all[:, foreground]
    # Rank all query x class pairs, descending, stable (mirrors _select_topk).
    flat = scores_fg.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:300]
    out = []
    for idx in order:
        q, c = divmod(int(idx), scores_fg.shape[1])
        score = float(scores_fg[q, c])
        if score <= threshold:
            break
        cx, cy, bw, bh = dets[0, q]
        out.append(
            {
                "class": foreground[c],
                "class_name": CLASS_NAMES[foreground[c]],
                "score": score,
                "query": q,
                "cxcywh": [float(cx), float(cy), float(bw), float(bh)],
            }
        )
    return out


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def stage_a_evidence(sess, images_dir: Path, gt: dict) -> dict:
    """Compare stretch (official) vs letterbox on labeled images; report evidence."""
    variants = {"stretch-imagenet": None, "letterbox-imagenet": None}
    per_variant: dict[str, dict] = {k: {"found": 0, "total": 0, "ious": [], "matched": []}
                                    for k in variants}
    for name, ann in sorted(gt.items()):
        img = np.asarray(Image.open(images_dir / name).convert("RGB"))
        inputs = {
            "stretch-imagenet": preprocess_stretch(img),
            "letterbox-imagenet": preprocess_letterbox(img)[0],
        }
        for vkey, nchw in inputs.items():
            dets, labels = sess.run(None, {"input": nchw})
            preds = decode_official(dets, labels, 0.3)
            # normalized cxcywh -> source pixels via direct stretch mapping
            for b in ann["boxes"]:
                x1, y1, x2, y2 = b["xyxy"]
                gt_norm = [x1 / ann["width"], y1 / ann["height"],
                           x2 / ann["width"], y2 / ann["height"]]
                gt_xyxy_n = gt_norm
                best_iou, best_pred = 0.0, None
                for p in preds:
                    if p["class_name"] != b["cat_name"]:
                        continue
                    cx, cy, bw, bh = p["cxcywh"]
                    pxyxy_n = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                    v = iou_xyxy(pxyxy_n, gt_xyxy_n)
                    if v > best_iou:
                        best_iou, best_pred = v, p
                rec = per_variant[vkey]
                rec["total"] += 1
                rec["ious"].append(best_iou)
                if best_iou > 0.5:
                    rec["found"] += 1
                if best_pred is not None:
                    # score on GT class vs max other class at the matched query
                    row = sigmoid(labels[0, best_pred["query"]].astype(np.float32))
                    gt_score = float(row[CLASS_NAMES.index(b["cat_name"])])
                    others = [float(row[c]) for c in range(6) if c != BACKGROUND_SLOT
                              and c != CLASS_NAMES.index(b["cat_name"])]
                    rec["matched"].append({
                        "image": name, "class": b["cat_name"], "iou": round(best_iou, 3),
                        "score_gt_class": round(gt_score, 4),
                        "max_other_class_score": round(max(others), 4),
                    })
    evidence = {}
    for vkey, rec in per_variant.items():
        evidence[vkey] = {
            "found_at_iou50": rec["found"],
            "total_gt": rec["total"],
            "mean_iou": float(np.mean(rec["ious"])) if rec["ious"] else 0.0,
            "matched": rec["matched"],
        }
    return evidence


def make_synthetic_fixture(path: Path) -> tuple[np.ndarray, list[dict]]:
    """Deterministic synthetic scene: textured background + strong rectangles."""
    rng = np.random.default_rng(0xC0FFEE)
    w, h = 320, 240
    img = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    rects = [
        (20, 20, 90, 90, (230, 40, 40)),
        (150, 40, 230, 120, (40, 200, 80)),
        (60, 150, 130, 220, (60, 80, 240)),
        (200, 160, 280, 230, (240, 220, 60)),
    ]
    for x1, y1, x2, y2, color in rects:
        draw.rectangle([x1, y1, x2, y2], fill=color)
        draw.rectangle([x1 + 10, y1 + 10, x2 - 10, y2 - 10],
                       fill=(color[2], color[0], color[1]))
    arr = np.asarray(pil)
    return arr, [{"x1": r[0], "y1": r[1], "x2": r[2], "y2": r[3]} for r in rects]


def decode_topk_pairs(dets: np.ndarray, labels: np.ndarray, limit: int):
    """Decode the highest-scoring query/class pairs with NO score threshold.

    Used for the golden parity reference: the committed test compares the Rust
    implementation's decoded output against these pairs regardless of any
    production score threshold.
    """
    scores_all = sigmoid(labels[0].astype(np.float32))
    foreground = [c for c in range(scores_all.shape[1]) if c != BACKGROUND_SLOT]
    scores_fg = scores_all[:, foreground]
    flat = scores_fg.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:limit]
    out = []
    for idx in order:
        q, c = divmod(int(idx), scores_fg.shape[1])
        cx, cy, bw, bh = dets[0, q]
        out.append({
            "class": foreground[c],
            "score": float(scores_fg[q, c]),
            "query": q,
            "cxcywh": [float(cx), float(cy), float(bw), float(bh)],
        })
    return out


def stage_b_fixture(sess, out_dir: Path, fixture_out: Path) -> dict:
    """Generate synthetic fixture + golden reference JSON."""
    fixture_out.mkdir(parents=True, exist_ok=True)
    arr, rects = make_synthetic_fixture(None)
    rgb_path = fixture_out / "synthetic_scene.rgb"
    rgb_path.write_bytes(arr.tobytes())

    nchw = preprocess_stretch(arr)
    digest = hashlib.sha256(nchw.tobytes()).hexdigest()
    dets, labels = sess.run(None, {"input": nchw})
    pairs = decode_topk_pairs(dets, labels, 40)

    detections = []
    for p in pairs:
        cx, cy, bw, bh = p["cxcywh"]
        detections.append({
            "class": p["class"],
            "score": round(p["score"], 6),
            # normalized frame rect (xywh) — the space the Rust detector emits
            "rect": [round(cx - bw / 2, 6), round(cy - bh / 2, 6),
                     round(bw, 6), round(bh, 6)],
            "query": p["query"],
        })

    ref = {
        "model_sha256": "b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77",
        "fixture": {
            "file": "synthetic_scene.rgb",
            "width": arr.shape[1],
            "height": arr.shape[0],
            "stride_bytes": arr.shape[1] * 3,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "note": "raw RGB24 pixels, deterministic synthetic scene (rng seed 0xC0FFEE)",
        },
        "preprocess": {
            "input_tensor_sha256": digest,
            "shape": [1, 3, MODEL_SIZE, MODEL_SIZE],
        },
        "decode": {
            "background_slot": BACKGROUND_SLOT,
            "activation": "sigmoid",
            "pairs_limit": 40,
            "tolerance": {"score_abs": 0.02, "coord_abs": 0.01},
        },
        "detections": detections,
    }
    (fixture_out / "reference.json").write_text(json.dumps(ref, indent=1))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "golden-reference.json").write_text(json.dumps(ref, indent=1))
    return ref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images-dir", default=None)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--out-dir", default="/tmp/blurcue-probe")
    ap.add_argument("--fixture-out", required=True)
    ap.add_argument("--skip-evidence", action="store_true")
    args = ap.parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])

    result = {}
    if not args.skip_evidence and args.images_dir and args.gt:
        gt = json.loads(Path(args.gt).read_text())
        result["evidence"] = stage_a_evidence(sess, Path(args.images_dir), gt)
        for vkey, e in result["evidence"].items():
            print(f"{vkey}: found@IoU50 {e['found_at_iou50']}/{e['total_gt']} "
                  f"meanIoU={e['mean_iou']:.3f}")
        for m in result["evidence"]["stretch-imagenet"]["matched"]:
            print("  ", m)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "semantics-evidence.json").write_text(json.dumps(result, indent=1))
        print("wrote", out / "semantics-evidence.json")

    ref = stage_b_fixture(sess, Path(args.out_dir), Path(args.fixture_out))
    print(f"fixture: {ref['fixture']}")
    print(f"preprocess sha256: {ref['preprocess']['input_tensor_sha256']}")
    print(f"detections ({len(ref['detections'])}):")
    for d in ref["detections"]:
        print("  ", d)


if __name__ == "__main__":
    main()
