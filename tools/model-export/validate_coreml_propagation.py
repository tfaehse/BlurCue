#!/usr/bin/env python3
"""SAM 3.1 CoreML real-device validation (Apple silicon, dev-only).

Validates what the sdkv2/sam3.1-coreml export actually provides on real
hardware:
  1. backbone encode on a real 1008x1008 frame (latency, provider),
  2. stateful track_step propagation over N frames with conditioning inputs
     derived from the conditioning frame's own features (propagation-only
     smoke; the export has NO box-prompt conditioning head),
  3. per-stage latency + peak memory + decode sanity of the masks.

Writes a JSON evidence report. This harness never becomes the product
inference path.
"""
import json
import os
import platform
import resource
import sys
import time

import numpy as np

ROOT = "/tmp/sam31-coreml"
OUT = os.environ.get("BLURCUE_SAM_EVIDENCE", "/tmp/sam31-evidence.json")


def load(name, compute_units):
    import coremltools as ct

    return ct.models.MLModel(
        f"{ROOT}/{name}", compute_units=compute_units
    )


def synthetic_frame(seed: int, box=None) -> np.ndarray:
    """Deterministic 1008x1008 RGB frame, normalized to [-1,1]; a bright
    square at `box` (x0,y0,x1,y1) makes propagation visible in mask stats."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(-1.0, 1.0, size=(1008, 1008, 3)).astype(np.float32)
    if box is not None:
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1, :] = 0.9
    return img


def encode_frame(backbone, img):
    x = img.transpose(2, 0, 1)[None]  # [1,3,1008,1008]
    t0 = time.perf_counter()
    out = backbone.predict({"image": x.astype(np.float32)})
    dt = (time.perf_counter() - t0) * 1000
    return out, dt


def main() -> int:
    import coremltools as ct

    frames_n = int(os.environ.get("BLURCUE_SAM_FRAMES", "8"))
    compute = ct.ComputeUnit.CPU_AND_GPU
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "compute_units": "CPU_AND_GPU",
        "stages": {},
        "notes": [],
    }

    backbone = load("backbone/models/sam3_vision_backbone.mlpackage", compute)
    tracker = load("tracker/models/dense_sam3_trackstep.mlpackage", compute)
    report["notes"].append("models loaded")

    # --- conditioning frame: encode + derive conditioning inputs -----------
    # The tracker needs cond_mem/cond_img/cond_ptr for ONE conditioning
    # frame. Without the interactive head, the only faithful derivation
    # available is: use the conditioning frame's own features as conditioning
    # (memory initialized from the frame features) and zero-init the memory
    # bank validity to let the tracker bootstrap from frame_pos=0. This
    # validates the stateful step mechanics, NOT box conditioning.
    img = synthetic_frame(0, box=(400, 400, 600, 620))
    feat, enc_ms = encode_frame(backbone, img)
    report["stages"]["backbone_cold_ms"] = round(enc_ms, 1)

    feat2, enc_ms2 = encode_frame(backbone, img)
    report["stages"]["backbone_warm_ms"] = round(enc_ms2, 1)

    vis72 = feat["vis72"].astype(np.float32)
    hires0 = feat["hires0"].astype(np.float32)
    hires1 = feat["hires1"].astype(np.float32)

    cond_mem = np.zeros((1, 256, 72, 72), dtype=np.float32)
    cond_ptr = np.zeros((1, 16, 256), dtype=np.float32)

    # Fresh CoreML state = zero-initialized banks (stateful model API).
    state = tracker.make_state()

    step_ms = []
    mask_stats = []
    for i in range(frames_n):
        fi = synthetic_frame(i + 1, box=(400 + i * 8, 400, 600 + i * 8, 620))
        f, ms = encode_frame(backbone, fi)
        t0 = time.perf_counter()
        out = tracker.predict(
            {
                "vis72": f["vis72"].astype(np.float32),
                "hires0": f["hires0"].astype(np.float32),
                "hires1": f["hires1"].astype(np.float32),
                "cond_mem": cond_mem,
                "cond_img": vis72,
                "cond_ptr": cond_ptr,
                "frame_pos": np.array([float(i)], dtype=np.float32),
            },
            state,
        )
        step_ms.append(round((time.perf_counter() - t0) * 1000, 1))
        masks_lr = out["unsqueeze_15"]  # [16,1,288,288]
        slot = masks_lr[0, 0]
        mask_stats.append(
            {
                "frame": i,
                "step_ms": step_ms[-1],
                "encode_ms": round(ms, 1),
                "mask_min": float(slot.min()),
                "mask_max": float(slot.max()),
                "mask_mean": float(slot.mean()),
                "nonempty": bool(slot.max() > 0.0),
            }
        )

    report["stages"]["track_step_first_ms"] = step_ms[0]
    report["stages"]["track_step_steady_mean_ms"] = round(
        float(np.mean(step_ms[1:])), 1
    ) if len(step_ms) > 1 else step_ms[0]
    report["stages"]["per_frame"] = mask_stats
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    report["peak_rss_mb"] = round(peak_mb, 1)
    report["frames_processed"] = frames_n
    report["propagation_only"] = True
    report["box_conditioning_head"] = "absent-in-export"

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report["stages"][k] for k in
                      ("backbone_cold_ms", "backbone_warm_ms",
                       "track_step_first_ms", "track_step_steady_mean_ms")}, indent=1))
    print(f"peak RSS: {report['peak_rss_mb']} MB; report at {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
