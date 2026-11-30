#!/usr/bin/env python3
"""Generate the keyframe-editor demo clip: a 90-frame, 640x360, 30 fps H.264
clip with a red moving target (5 px/frame, with a white highlight inside —
a recoverable feature), a green secondary target and two static markers.

Deterministic raw-frame synthesis + FFmpeg encode. The committed pixel
assertions (`tools/demo/assert_export.py`) are keyed to this geometry.

Usage:
    python3 tools/demo/make_demo_clip.py /tmp/blurcue-demo/moving_targets.mp4
"""

import subprocess
import sys
import tempfile
import os

W, H, N = 640, 360, 90
BG = (0x30, 0x38, 0x46)
RED = (0xE8, 0x4D, 0x4D)
GREEN = (0x3F, 0xBF, 0x6F)
WHITE = (255, 255, 255)
BLACK = (8, 8, 8)
# Edit-pixel marker: a moderate-contrast CHECKERBOARD band (6 px cells) in
# the x-range the MOVED box covers exclusively (the +0.06 normalized frame-6
# edit lands its right edge past the un-moved box). The contrast is close to
# the background so the visual tracker ignores it, but the compositor blur
# (0.5*row-mean + 0.5*column-mean) averages BOTH axes over a checkerboard,
# collapsing it to flat — a reviewed export redacts the band; a wrong export
# that redacts only the ORIGINAL box leaves it intact.
BG_BRIGHT = (88, 96, 110)
CELL = 6
MARKER_X, MARKER_W = 127, 30   # band x-range
MARKER_Y, MARKER_H = 140, 52   # band y-range (covers the tracked box band)


def fill(px, x0, y0, w, h, c):
    for y in range(max(0, y0), min(H, y0 + h)):
        base = y * W
        for x in range(max(0, x0), min(W, x0 + w)):
            i = (base + x) * 3
            px[i : i + 3] = bytes(c)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    frames_path = tempfile.mktemp(suffix=".raw")
    with open(frames_path, "wb") as f:
        for n in range(N):
            px = bytearray(bytes(BG) * (W * H))
            fill(px, 40, 40, 80, 60, WHITE)  # static marker
            fill(px, 520, 260, 60, 60, BLACK)  # static marker
            # edit-marker checkerboard band
            for cy in range(MARKER_Y, MARKER_Y + MARKER_H, CELL):
                for cx in range(MARKER_X, MARKER_X + MARKER_W, CELL):
                    if ((cx // CELL) + (cy // CELL)) % 2 == 0:
                        fill(px, cx, cy, CELL, CELL, BG_BRIGHT)
            rx = 40 + n * 5  # the tracked target: 5 px/frame
            fill(px, rx, 140, 56, 56, RED)
            fill(px, rx + 6, 146, 18, 18, WHITE)  # recoverable feature
            fill(px, rx + 40, 178, 6, 6, WHITE)  # silhouette probe dot
            fill(px, rx, 230, 40, 30, GREEN)  # second target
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
    print(f"wrote {out} ({N} frames, {W}x{H} @ 30 fps)")


if __name__ == "__main__":
    main()
