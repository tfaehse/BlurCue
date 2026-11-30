#!/usr/bin/env python3
"""Generate the occlusion acceptance fixture: a plate (red target) that
disappears behind another vehicle (a large gray box it slides under) and
reappears on the far side, continuing the same trajectory.

Geometry (deterministic, 640x360 @ 30 fps):
- frames 0..=29:   red target visible, x = 40 + n*5 (56x56, white feature)
- frames 30..=79:  target OCCLUDED — a big gray "vehicle" covers the lane;
  the target keeps moving underneath (its true position is 40 + n*5)
- frames 80..=104: target REAPPEARS past the vehicle, same trajectory

At the shipped settings (recovery gap 45 < the 50-frame occlusion) the
tracker must retire the ID inside the occlusion and start a NEW track at
reappearance, with real uncertainty on both sides: the recovery-retired
tail of the first ID and the unverifiable backfilled prefix of the second.
Those are the persisted Review items the journey asserts.

The green secondary target and the static markers are unchanged from
moving_targets (the wrong-export negative control asserts against them).

Usage:
    python3 tools/demo/make_occlusion_clip.py /tmp/blurcue-occlusion/occluding_plate.mp4
"""

import subprocess
import sys
import tempfile
import os

W, H, N = 640, 360, 105
BG = (0x30, 0x38, 0x46)
RED = (0xE8, 0x4D, 0x4D)
GREEN = (0x3F, 0xBF, 0x6F)
WHITE = (255, 255, 255)
BLACK = (8, 8, 8)
GRAY = (0x4A, 0x50, 0x58)  # the occluding "vehicle"
GRAY_DARK = (0x3E, 0x44, 0x4C)
OCCLUDE_FROM, OCCLUDE_TO = 30, 79  # inclusive; 50 frames > recovery gap 45
LANE_Y = 140
LANE_H = 56


def fill(px, x0, y0, w, h, c):
    for y in range(max(0, y0), min(H, y0 + h)):
        base = y * W
        for x in range(max(0, x0), min(W, x0 + w)):
            i = (base + x) * 3
            px[i : i + 3] = bytes(c)


def target_x(n):
    return 40 + n * 5


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    frames_path = tempfile.mktemp(suffix=".raw")
    with open(frames_path, "wb") as f:
        for n in range(N):
            px = bytearray(bytes(BG) * (W * H))
            fill(px, 40, 40, 80, 60, WHITE)  # static marker
            fill(px, 560, 280, 50, 50, BLACK)  # static marker
            rx = target_x(n)
            if not (OCCLUDE_FROM <= n <= OCCLUDE_TO):
                # The target is visible before the occlusion and after it.
                fill(px, rx, LANE_Y, 56, 56, RED)
                fill(px, rx + 6, LANE_Y + 6, 18, 18, WHITE)
                fill(px, rx + 40, LANE_Y + 38, 6, 6, WHITE)
            if OCCLUDE_FROM <= n <= OCCLUDE_TO:
                # The occluding vehicle slides across the lane, covering the
                # target (the target keeps moving underneath).
                vx = min(640, rx - 20)
                fill(px, vx, LANE_Y - 24, 200, LANE_H + 48, GRAY)
                fill(px, vx + 10, LANE_Y + LANE_H + 20, 40, 14, GRAY_DARK)
                fill(px, vx + 150, LANE_Y + LANE_H + 20, 40, 14, GRAY_DARK)
            fill(px, rx, 250, 40, 30, GREEN)  # second target (below the lane)
            f.write(bytes(px))
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30",
            "-i", frames_path,
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-flags:v", "+bitexact", "-fflags", "+bitexact",
            out,
        ],
        check=True,
    )
    os.unlink(frames_path)
    print(f"wrote {out} ({N} frames, {W}x{H} @ 30 fps; occlusion {OCCLUDE_FROM}-{OCCLUDE_TO})")


if __name__ == "__main__":
    main()
