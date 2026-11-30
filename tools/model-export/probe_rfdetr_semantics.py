"""Empirically measure the RF-DETR Nano ONNX output semantics (dev-only).

Runs the pinned detector on labeled COCO images under a grid of candidate
preprocessings, then scores every candidate decoding of `dets`/`labels`
against the ground truth. The winning interpretation (highest count of
class-matched detections with IoU > 0.5, tie-broken by mean IoU) is reported
with raw-tensor statistics and per-image evidence.

Usage (dev only, never a production path):
    uv run --with onnxruntime --with numpy --with pillow --no-project \
        python tools/model-export/probe_rfdetr_semantics.py \
        --model models/detection/rfdetr-nano.onnx \
        --images-dir /tmp/blurcue-probe/images \
        --gt /tmp/blurcue-probe/gt.json \
        --out /tmp/blurcue-probe/probe-results.json

Ground truth JSON: {name: {width, height, boxes: [{cat_name, xyxy}]}} with
xyxy in absolute pixels of the exported image.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_SIZE = 384
CLASS_NAMES = ["bicycle", "face", "person", "plate", "vehicle"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: np.ndarray, aspect: str, channel: str, norm: str):
    """Return ((1,3,384,384) float32 input, geometry dict).

    Geometry maps model-input pixel (x, y) back to source pixels:
      letterbox: ((x - pad_x) / scale, (y - pad_y) / scale)
      stretch:   (x / scale_x, y / scale_y)
    """
    h, w = img.shape[:2]
    if aspect == "letterbox":
        scale = MODEL_SIZE / max(w, h)
        rw, rh = int(round(w * scale)), int(round(h * scale))
        resized = np.asarray(
            Image.fromarray(img).resize((rw, rh), Image.BILINEAR), dtype=np.float32
        )
        canvas = np.zeros((MODEL_SIZE, MODEL_SIZE, 3), dtype=np.float32)
        canvas[:rh, :rw] = resized
        geom = {"aspect": aspect, "scale": float(scale), "pad_x": 0.0, "pad_y": 0.0}
    else:  # stretch
        canvas = np.asarray(
            Image.fromarray(img).resize((MODEL_SIZE, MODEL_SIZE), Image.BILINEAR),
            dtype=np.float32,
        )
        geom = {
            "aspect": aspect,
            "scale": float(MODEL_SIZE / w),
            "scale_x": float(MODEL_SIZE / w),
            "scale_y": float(MODEL_SIZE / h),
        }

    if channel == "bgr":
        canvas = canvas[:, :, ::-1]

    if norm == "imagenet":
        canvas = (canvas / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    elif norm == "unit":
        canvas = canvas / 255.0
    # "raw255": leave as-is

    nchw = np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None], dtype=np.float32)
    return nchw, geom


def gt_to_input(gt_boxes: list[dict], geom: dict) -> list[tuple[str, list[float]]]:
    """Map GT xyxy (source pixels) into NORMALIZED [0,1] model-input space."""
    out = []
    for b in gt_boxes:
        x1, y1, x2, y2 = b["xyxy"]
        if geom["aspect"] == "stretch":
            sx, sy = geom["scale_x"], geom["scale_y"]
            out.append(
                (
                    b["cat_name"],
                    [x1 * sx / MODEL_SIZE, y1 * sy / MODEL_SIZE,
                     x2 * sx / MODEL_SIZE, y2 * sy / MODEL_SIZE],
                )
            )
        else:
            s = geom["scale"]
            out.append(
                (
                    b["cat_name"],
                    [x1 * s / MODEL_SIZE, y1 * s / MODEL_SIZE,
                     x2 * s / MODEL_SIZE, y2 * s / MODEL_SIZE],
                )
            )
    return out


def activate(labels: np.ndarray, activation: str) -> np.ndarray:
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-labels))
    if activation == "softmax":
        e = np.exp(labels - labels.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    return labels  # raw


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def decode_boxes(dets_row: np.ndarray, box_param: str) -> list[float]:
    """Decode one query's box to xyxy in model-input pixel space."""
    box = dets_row
    if box_param in ("cxcywh-norm", "cxcywh-px"):
        cx, cy, w, h = box
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", default="/tmp/blurcue-probe/probe-results.json")
    ap.add_argument("--score-threshold", type=float, default=0.5)
    args = ap.parse_args()

    import onnxruntime as ort

    gt = json.loads(Path(args.gt).read_text())
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print("inputs:", [(i.name, i.shape) for i in sess.get_inputs()])
    print("outputs:", [(o.name, o.shape) for o in sess.get_outputs()])

    variants = list(
        itertools.product(
            ["letterbox", "stretch"], ["rgb", "bgr"], ["imagenet", "unit", "raw255"]
        )
    )
    decodes = list(
        itertools.product(
            ["cxcywh-norm", "xyxy-norm", "cxcywh-px", "xyxy-px"],
            ["sigmoid", "softmax", "raw"],
            [5, 0, None],
        )
    )

    # Raw tensor statistics from one run.
    first_img = sorted(gt.keys())[0]
    img = np.asarray(Image.open(Path(args.images_dir) / first_img).convert("RGB"))
    nchw, _ = preprocess(img, "letterbox", "rgb", "imagenet")
    outs = sess.run(None, {"input": nchw})
    dets0, labels0 = outs[0], outs[1]
    stats = {
        "dets_shape": list(dets0.shape),
        "labels_shape": list(labels0.shape),
        "dets_min": float(dets0.min()),
        "dets_max": float(dets0.max()),
        "labels_min": float(labels0.min()),
        "labels_max": float(labels0.max()),
        "labels_channel_min": [float(labels0[:, :, c].min()) for c in range(labels0.shape[2])],
        "labels_channel_max": [float(labels0[:, :, c].max()) for c in range(labels0.shape[2])],
        "labels_channel_mean": [float(labels0[:, :, c].mean()) for c in range(labels0.shape[2])],
        "labels_rowsum_range": [float(labels0.sum(axis=-1).min()), float(labels0.sum(axis=-1).max())],
        "dets_row0": dets0[0, :3].tolist(),
    }
    print(json.dumps(stats, indent=1))

    # Run all preprocess variants once, keep raw outputs.
    per_variant: dict[str, list[dict]] = {}
    for aspect, channel, norm in variants:
        key = f"{aspect}|{channel}|{norm}"
        recs = []
        for name, ann in sorted(gt.items()):
            img = np.asarray(Image.open(Path(args.images_dir) / name).convert("RGB"))
            nchw, geom = preprocess(img, aspect, channel, norm)
            outs = sess.run(None, {"input": nchw})
            recs.append(
                {
                    "name": name,
                    "geom": geom,
                    "dets": outs[0],
                    "labels": outs[1],
                    "gt_input": gt_to_input(ann["boxes"], geom),
                }
            )
        per_variant[key] = recs

    thr = args.score_threshold
    results = {}
    for box_param, activation, background in decodes:
        dkey = f"{box_param}|{activation}|bg={background}"
        ious_all = []
        found = 0
        total_gt = 0
        per_variant_found: dict[str, list[int]] = {}
        for vkey, recs in per_variant.items():
            vf = 0
            vt = 0
            for rec in recs:
                scores = activate(rec["labels"], activation)
                n = rec["dets"].shape[1]
                preds = []
                for i in range(n):
                    chans = [c for c in range(scores.shape[2]) if c != background]
                    c = int(np.argmax(scores[0, i, chans]))
                    cls_channel = chans[c]
                    score = float(scores[0, i, cls_channel])
                    preds.append(
                        (CLASS_NAMES[cls_channel] if cls_channel < 5 else f"ch{cls_channel}",
                         score, decode_boxes(rec["dets"][0, i], box_param))
                    )
                confident = [p for p in preds if p[1] >= thr]
                for cls_name, gt_xyxy in rec["gt_input"]:
                    total_gt += 1
                    vt += 1
                    best = 0.0
                    for pcls, _pscore, pxyxy in confident:
                        if pcls != cls_name:
                            continue
                        best = max(best, iou(pxyxy, gt_xyxy))
                    if best > 0.5:
                        found += 1
                        vf += 1
                    ious_all.append(best)
            per_variant_found[vkey] = [vf, vt]
        results[dkey] = {
            "mean_iou_all_gt": float(np.mean(ious_all)) if ious_all else 0.0,
            "found_at_iou50": found,
            "total_gt": total_gt,
            "per_variant_found": per_variant_found,
        }

    ranked = sorted(
        results.items(),
        key=lambda kv: (-kv[1]["found_at_iou50"], -kv[1]["mean_iou_all_gt"]),
    )
    print("\nTop 12 interpretations by (found@IoU>0.5, mean IoU):")
    for k, v in ranked[:12]:
        print(f"  {v['found_at_iou50']:3d}/{v['total_gt']}  meanIoU={v['mean_iou_all_gt']:.3f}  {k}")
    print("\nBottom 5:")
    for k, v in ranked[-5:]:
        print(f"  {v['found_at_iou50']:3d}/{v['total_gt']}  meanIoU={v['mean_iou_all_gt']:.3f}  {k}")

    # Stage 2: detailed evidence for the winner.
    best_key = ranked[0][0]
    box_param, activation, bg_part = best_key.split("|")
    background = None if bg_part == "bg=None" else int(bg_part.split("=")[1])
    print(f"\n=== Evidence for winner: {best_key} ===")
    evidence = []
    for recs in per_variant.values():
        for rec in recs:
            scores = activate(rec["labels"], activation)
            n = rec["dets"].shape[1]
            preds = []
            for i in range(n):
                chans = [c for c in range(scores.shape[2]) if c != background]
                c = int(np.argmax(scores[0, i, chans]))
                cls_channel = chans[c]
                preds.append(
                    (
                        CLASS_NAMES[cls_channel] if cls_channel < 5 else f"ch{cls_channel}",
                        float(scores[0, i, cls_channel]),
                        decode_boxes(rec["dets"][0, i], box_param),
                        scores[0, i].tolist(),
                    )
                )
            confident = [p for p in preds if p[1] >= thr]
            for cls_name, gt_xyxy in rec["gt_input"]:
                best_iou, best_pred = 0.0, None
                for p in confident:
                    if p[0] != cls_name:
                        continue
                    v = iou(p[2], gt_xyxy)
                    if v > best_iou:
                        best_iou, best_pred = v, p
                evidence.append(
                    {
                        "image": rec["name"],
                        "class": cls_name,
                        "matched_iou": round(float(best_iou), 4),
                        "matched_score": (
                            round(float(best_pred[1]), 4) if best_pred else None
                        ),
                        "matched_all_channels": (
                            [round(float(s), 4) for s in best_pred[3]] if best_pred else None
                        ),
                    }
                )
    for e in evidence:
        print(e)

    Path(args.out).write_text(
        json.dumps({"stats": stats, "results": results, "evidence": evidence}, indent=1)
    )
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
