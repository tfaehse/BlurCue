#!/usr/bin/env python3
"""Gate-5 edit pixel assertions: a human box edit must MOVE the redaction.

Driven by the real committed geometry (edit_meta.json written by the UI
driver from the drive log), this decodes the source and an export at the
edited frame and checks the two regions covered EXCLUSIVELY by one box:

1. OLD-ONLY strip (inside the pre-edit box, vacated by the move): the
   original texture must SURVIVE — the target's white highlight band
   (generator: x in [rx+6, rx+24], y in [146, 164] at the edited frame)
   sits inside it. In a correct export it is unredacted (pixel ~= source).
2. NEW-ONLY strip (inside the moved box, outside the pre-edit box): the
   magenta marker block (generator: 142,166,30x38) must be REDACTED —
   locally smoothed (contrast collapsed) and shifted away from the source.

Run the SAME assertions against the deliberately wrong export that redacts
only the original box (the reviewed export taken before the edit): check 1
must fail there (the old strip got redacted) and check 2 must fail there
(the new strip was left clean) — a wrong export cannot pass.

Usage:
    python3 tools/demo/assert_edit_pixels.py <source.mp4> <export.mp4> \
        --meta edit_meta.json [--frame 6]

Exits 0 when all assertions hold (correct export), 1 otherwise (wrong
export or a degenerate geometry — never a silent pass).
"""

import argparse
import json
import subprocess
import sys
import tempfile
import os

W, H = 640, 360
# Generator constants (tools/demo/make_demo_clip.py).
TARGET_X0, TARGET_DX, TARGET_W = 40, 5, 56
HIGHLIGHT_DX, HIGHLIGHT_W = 6, 18  # highlight spans [rx+6, rx+24]
HIGHLIGHT_Y0, HIGHLIGHT_Y1 = 146, 164
MARKER = (127, 157, 140, 192)  # checkerboard band: x0, x1, y0, y1
BLUR_GUARD = 2  # keep sample points away from shape edges


def decode_frame(video: str, index: int) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        raw = os.path.join(td, "f.raw")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", video,
                "-vf", f"select=eq(n\\,{index})",
                "-frames:v", "1", "-pix_fmt", "rgb24",
                "-f", "rawvideo", raw,
            ],
            check=True,
        )
        data = open(raw, "rb").read()
    if len(data) != W * H * 3:
        raise SystemExit(f"{video}: frame {index} decoded {len(data)} B, expected {W*H*3}")
    return data


def px(data: bytes, x: int, y: int):
    o = (y * W + x) * 3
    return data[o], data[o + 1], data[o + 2]


def dist(a, b):
    return sum(abs(a[i] - b[i]) for i in range(3))


def scan_range(data, y, x_from, x_to):
    """Luminance spread ALONG one scanline: the stripe band alternates
    bright/dark pixels (spread ~= the stripe contrast); a blur collapses
    it. (Within-pixel channel spread would be blind to flat stripes.)"""
    vals = [sum(px(data, x, y)) / 3.0 for x in range(x_from, x_to)]
    return max(vals) - min(vals)


def run_mask_checks(args, check, src, out, frame, old_only, new_only,
                    new_x, new_y, new_w, new_h):
    """MASK-shaped redaction at the edited frame: the accepted silhouette
    covers the tracked object but not the whole box. Three probes:
    1. the vacated strip (old box only) keeps its background — the move
       took the redaction away;
    2. the bright dot ON the target (generator: rx+40, inside the moved
       box) is redacted — the silhouette covers the object;
    3. the checkerboard band (inside the box, outside the silhouette) is
       intact — the mask is narrower than its ROI.
    A full-box redaction fails 3 (band collapsed); no redaction fails 2
    (dot intact).
    """
    # 1. background in the vacated strip stays original.
    bx = old_only[0] + 3
    by = 300
    s, o = px(src, bx, by), px(out, bx, by)
    check(
        f"frame {frame}: vacated strip background intact at ({bx},{by})",
        dist(s, o) <= 12,
        f"source {s} export {o}",
    )
    # 2+3. interior block scan over the committed box (6 px margin): the
    # accepted silhouette must cover PART of the box (>=2 blocks clearly
    # changed) but not the WHOLE box (>=2 blocks intact). Shape-agnostic:
    # works whatever region the model segmented. A full-box redaction
    # changes every textured interior block (intact == 0); no redaction or
    # a flat-content box fails the "redacted" side.
    MARGIN, CELL = 6, 8
    intact, redacted = [], []
    for by in range(int(new_y) + MARGIN, int(new_y + new_h) - MARGIN - CELL + 1, CELL):
        for bx in range(int(new_x) + MARGIN, int(new_x + new_w) - MARGIN - CELL + 1, CELL):
            acc, n = 0, 0
            for y in range(by, by + CELL, 2):
                for x in range(bx, bx + CELL, 2):
                    s, o = px(src, x, y), px(out, x, y)
                    acc += sum(abs(s[i] - o[i]) for i in range(3))
                    n += 1
            mean = acc / n
            if mean < 12:
                intact.append((bx, by, round(mean)))
            elif mean > 40:
                redacted.append((bx, by, round(mean)))
    check(
        f"frame {frame}: mask covers part of the box ({len(redacted)} blocks redacted)",
        len(redacted) >= 2,
        f"redacted={redacted[:4]}",
    )
    check(
        f"frame {frame}: mask narrower than the box ({len(intact)} blocks intact)",
        len(intact) >= 2,
        f"intact={intact[:4]}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("export")
    ap.add_argument("--meta", required=True, help="edit_meta.json from the UI driver")
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument(
        "--expect-mask", action="store_true",
        help="assert MASK-shaped redaction (accepted silhouette narrower than "
             "its box): the highlight inside the box is redacted, the marker "
             "outside the silhouette survives")
    args = ap.parse_args()

    meta = json.load(open(args.meta))
    frame = args.frame if args.frame is not None else meta["frame"]
    old_x, old_y, old_w, old_h = meta["old_box"]
    new_x, new_y, new_w, new_h = meta["new_box"]

    failures = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
        if not ok:
            failures.append(name)

    src = decode_frame(args.source, frame)
    out = decode_frame(args.export, frame)

    # Exclusive strips in frame pixels (boxes arrive normalized; the meta
    # already carries pixel rects at the 640x360 display size).
    old_right = old_x + old_w
    new_right = new_x + new_w
    old_only = (int(old_x) + BLUR_GUARD, int(new_x) - BLUR_GUARD)
    new_only = (int(old_right) + BLUR_GUARD, int(new_right) - BLUR_GUARD)

    if args.expect_mask:
        run_mask_checks(args, check, src, out, frame, old_only, new_only,
                        new_x, new_y, new_w, new_h)
        if failures:
            print(f"\n{len(failures)} assertion(s) FAILED — {args.export}")
            sys.exit(1)
        print(f"\nall edit pixel assertions passed — {args.export}")
        return

    # --- check 1: old-only strip keeps the ORIGINAL texture -----------------
    # The white highlight band of the tracked target lies inside the old box;
    # its intersection with the old-only strip must be unredacted.
    rx = TARGET_X0 + frame * TARGET_DX
    hx0 = max(old_only[0], rx + HIGHLIGHT_DX + BLUR_GUARD)
    hx1 = min(old_only[1], rx + HIGHLIGHT_DX + HIGHLIGHT_W - BLUR_GUARD)
    if hx1 - hx0 < 6:
        check(
            f"frame {frame}: old-only strip has a usable highlight window",
            False,
            f"window [{hx0}, {hx1}) too narrow for boxes old=({old_x:.1f}) new=({new_x:.1f})",
        )
    else:
        hx = (hx0 + hx1) // 2
        hy = (HIGHLIGHT_Y0 + HIGHLIGHT_Y1) // 2
        s, o = px(src, hx, hy), px(out, hx, hy)
        check(
            f"frame {frame}: OLD-only strip keeps the original texture at ({hx},{hy})",
            dist(s, o) <= 15,
            f"source {s} export {o} (dist {dist(s, o)}; wrong exports blur this >40)",
        )
        # The vacated strip must NOT be redacted in a second sense: its local
        # contrast (white highlight vs red target) survives.
        s_rng = scan_range(src, hy, hx0, hx1)
        o_rng = scan_range(out, hy, hx0, hx1)
        check(
            f"frame {frame}: OLD-only strip keeps local contrast",
            o_rng >= s_rng * 0.6,
            f"source range {s_rng} export range {o_rng}",
        )

    # --- check 2: new-only strip is REDACTED --------------------------------
    mx0 = max(new_only[0], MARKER[0] + BLUR_GUARD)
    mx1 = min(new_only[1], MARKER[0] + MARKER[1] - BLUR_GUARD)
    if mx1 - mx0 < 6:
        check(
            f"frame {frame}: new-only strip has a usable marker window",
            False,
            f"window [{mx0}, {mx1}) too narrow for boxes old_right={old_right:.1f} new_right={new_right:.1f}",
        )
    else:
        # Sample the scanline through the band center; clamp into the band
        # (the tracker's y drift is bounded by the demo geometry).
        my = min(max(int(new_y + new_h / 2), MARKER[2] + 2), MARKER[3] - 2)
        s_rng = scan_range(src, my, mx0, mx1)
        o_rng = scan_range(out, my, mx0, mx1)
        check(
            f"frame {frame}: NEW-only band redacted (checkerboard collapsed)",
            s_rng >= 20 and o_rng <= max(8, s_rng * 0.45),
            f"source range {s_rng} export range {o_rng} "
            "(an export redacting only the old box leaves the checkerboard intact)",
        )

    # --- sanity: outside both boxes nothing changed --------------------------
    sx, sy = 60, 60  # static white marker
    check(
        f"frame {frame}: static marker untouched (sanity)",
        dist(px(src, sx, sy), px(out, sx, sy)) <= 8,
        f"source {px(src, sx, sy)} export {px(out, sx, sy)}",
    )

    if failures:
        print(f"\n{len(failures)} assertion(s) FAILED — {args.export}")
        sys.exit(1)
    print(f"\nall edit pixel assertions passed — {args.export}")


if __name__ == "__main__":
    main()
