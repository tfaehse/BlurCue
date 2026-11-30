#!/usr/bin/env python3
"""Generate deterministic scripted ByteTrack input traces for engine tests (G3).

All coordinates are PIXELS [x, y, w, h] (top-left origin) on the virtual
frame size declared per trace. Outputs are stable: pure arithmetic, no
randomness. Rerunning this script must produce byte-identical JSON.

Usage: python3 generate_traces.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAME_W, FRAME_H = 640, 360


def frame(index: int, detections: list[dict]) -> dict:
    return {"index": index, "detections": detections}


def det(x: float, y: float, w: float, h: float, cls: str, score: float) -> dict:
    return {
        "rect": [round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2)],
        "class": cls,
        "score": round(float(score), 3),
    }


def write(name: str, payload: dict) -> None:
    path = HERE / name
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(payload['frames'])} frames)")


def crossing_faces() -> None:
    """Two faces swap positions over 40 frames (perfect overlap at midpoint)."""
    frames = []
    for i in range(40):
        t = i / 39.0
        ax = 80.0 + t * (420.0 - 80.0)
        bx = 420.0 - t * (420.0 - 80.0)
        frames.append(
            frame(
                i,
                [
                    det(ax, 148, 64, 64, "face", 0.9),
                    det(bx, 148, 64, 64, "face", 0.85),
                ],
            )
        )
    write(
        "crossing_faces.json",
        {
            "fps_hint": 30,
            "frame_size": [FRAME_W, FRAME_H],
            "classes": ["face"],
            "frames": frames,
            "notes": "Two faces swap positions over 40 frames; identical y, perfect "
            "overlap around frame 19-20. Expected: two stable IDs that survive the "
            "cross (deterministic tie-breaking required) - or at worst a documented "
            "single switch; no third ID, no dropped tail.",
        },
    )


def dropout_plate() -> None:
    """One plate track with a 12-frame detector gap, then return (linkable)."""
    frames = {}
    for i in range(0, 30):  # frames 0..29 present
        x = 200.0 + 2.0 * i
        frames[i] = frame(i, [det(x, 250, 80, 32, "plate", 0.88)])
    for i in range(30, 42):  # frames 30..41: detector gap (no detections)
        frames[i] = frame(i, [])
    for i in range(42, 60):  # frames 42..59: returns with continuous motion
        x = 200.0 + 2.0 * i
        frames[i] = frame(i, [det(x, 250, 80, 32, "plate", 0.86)])
    write(
        "dropout_plate.json",
        {
            "fps_hint": 30,
            "frame_size": [FRAME_W, FRAME_H],
            "classes": ["plate"],
            "frames": [frames[i] for i in range(60)],
            "notes": "Plate visible 0-29, detector gap 30-41 (12 frames), returns 42-59 "
            "with continued 2 px/frame motion. Expected: one track ID for the whole "
            "sequence (via prediction and/or offline linking); gap frames must still be "
            "ticked and, per policy, either covered or flagged - never silently skipped.",
        },
    )


def empty_tail() -> None:
    """60 frames; last 20 frames have zero detections (empty tail)."""
    frames = []
    for i in range(40):
        frames.append(frame(i, [det(300.0 + i, 120, 64, 64, "face", 0.91)]))
    for i in range(40, 60):
        frames.append(frame(i, []))
    write(
        "empty_tail.json",
        {
            "fps_hint": 30,
            "frame_size": [FRAME_W, FRAME_H],
            "classes": ["face"],
            "frames": frames,
            "notes": "One face frames 0-39 (1 px/frame drift), frames 40-59 empty. "
            "Expected: tracker ticks all 60 frames; ID ends/retires per policy after "
            "max_misses; no activity after the tail is fabricated.",
        },
    )


def adjacent_plates() -> None:
    """Two plates 24 px apart drifting together for 30 frames."""
    frames = []
    for i in range(30):
        x = 200.0 + 1.0 * i
        frames.append(
            frame(
                i,
                [
                    det(x, 240, 72, 28, "plate", 0.9),
                    det(x + 96, 240, 72, 28, "plate", 0.87),
                ],
            )
        )
    write(
        "adjacent_plates.json",
        {
            "fps_hint": 30,
            "frame_size": [FRAME_W, FRAME_H],
            "classes": ["plate"],
            "frames": frames,
            "notes": "Two plates 24 px apart (same class) drifting 1 px/frame for 30 "
            "frames. Expected: exactly two IDs for the whole clip; no cross-assignment.",
        },
    )


def main() -> None:
    crossing_faces()
    dropout_plate()
    empty_tail()
    adjacent_plates()


if __name__ == "__main__":
    main()
