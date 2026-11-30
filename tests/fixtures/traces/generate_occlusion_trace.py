#!/usr/bin/env python3
"""Generate the occlusion-plate scripted detector trace: a plate tracked on
frames 0..=29, DETECTED-NO-THING while occluded behind another vehicle
(frames 30..=79 — longer than the shipped 45-frame recovery gap, so the
tracker MUST retire the ID), and re-detected on frames 80..=104 continuing
the same trajectory.

Pair with tools/demo/make_occlusion_clip.py (same geometry): the clip
supplies the real pixels, the trace the scripted detector input. Running
auto-annotate with BLURCUE_SCRIPTED_TRACE=<this file> drives the REAL
pipeline (association, recovery, retirement, offline reverse pass, review-
gap ingest) deterministically — the Review queue receives the recovery-
retired tail of the first ID and the unverifiable backfilled prefix of the
reappearing one.

Usage: python3 generate_occlusion_trace.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAME_W, FRAME_H = 640, 360
N = 105
VISIBLE_BEFORE = range(0, 30)      # inclusive
OCCLUDED = range(30, 80)           # inclusive; 50 frames > recovery gap 45
VISIBLE_AFTER = range(80, 105)     # inclusive
SPEED = 5                          # px per frame
X0, Y, W, H = 40, 140, 56, 56


def det(x: float, y: float, w: float, h: float, cls: str, score: float) -> dict:
    return {
        "rect": [round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2)],
        "class": cls,
        "score": round(float(score), 3),
    }


def main() -> None:
    frames = []
    for n in range(N):
        detections = []
        if n in VISIBLE_BEFORE or n in VISIBLE_AFTER:
            detections.append(det(X0 + n * SPEED, Y, W, H, "plate", 0.9))
        frames.append({"index": n, "detections": detections})
    payload = {
        "fps_hint": 30,
        "frame_size": [FRAME_W, FRAME_H],
        "classes": ["plate"],
        "frames": frames,
    }
    path = HERE / "occluding_plate.json"
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(frames)} frames; occlusion {OCCLUDED.start}-{OCCLUDED.stop - 1})")


if __name__ == "__main__":
    main()
