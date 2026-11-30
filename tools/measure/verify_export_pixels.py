#!/usr/bin/env python3
"""Decoded-pixel verification of an exported video against its source.

Usage: python3 -I tools/measure/verify_export_pixels.py <source.mp4> <export.mp4> <frames.csv>

frames.csv rows: frame_index,x,y,w,h,label   (source-scale pixel box)
For each row: compare source vs export inside the box (must DIFFER —
redaction applied) and inside a control box (same size, offset +40% frame
width, must be IDENTICAL modulo codec noise).

Pure stdlib: decodes raw RGB via ffmpeg subprocess.
"""
import csv
import subprocess
import sys


def probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True).stdout.strip()
    w, h, n = out.split(",")
    return int(w), int(h), n


def frame_rgb(path, index, w, h):
    """Decode one frame as raw RGB (presentation index)."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", f"select=eq(n\\,{index})", "-vframes", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    data = p.stdout
    if len(data) < w * h * 3:
        raise RuntimeError(f"frame {index} short decode: {len(data)}")
    return data


def mean_abs_diff(a, b, x, y, w, h, fw):
    total = 0
    n = 0
    for row in range(y, y + h):
        off = (row * fw + x) * 3
        for i in range(w * 3):
            total += abs(a[off + i] - b[off + i])
            n += 1
    return total / max(n, 1)


def main():
    src, exp, csv_path = sys.argv[1], sys.argv[2], sys.argv[3]
    sw, sh, sn = probe_size(src)
    ew, eh, en = probe_size(exp)
    assert (sw, sh) == (ew, eh), f"size mismatch {sw}x{sh} vs {ew}x{eh}"
    print(f"source {sw}x{sh} {sn} frames; export {en} frames")
    failures = 0
    for row in csv.DictReader(open(csv_path)):
        idx = int(row["frame"])
        x, y = int(row["x"]), int(row["y"])
        w, h = int(row["w"]), int(row["h"])
        label = row.get("label", f"frame{idx}")
        s = frame_rgb(src, idx, sw, sh)
        e = frame_rgb(exp, idx, sw, sh)
        target_diff = mean_abs_diff(s, e, x, y, w, h, sw)
        if row.get("control") == "left":
            cx = max(int(x - sw * 0.4), 0)
        else:
            cx = min(int(x + sw * 0.4), sw - w - 1)
        ctrl_diff = mean_abs_diff(s, e, cx, y, w, h, sw)
        ok_target = target_diff > 8.0  # visibly redacted
        ok_ctrl = ctrl_diff < 3.0     # untouched (codec noise only)
        status = "PASS" if (ok_target and ok_ctrl) else "FAIL"
        if status == "FAIL":
            failures += 1
        print(f"{status} {label} f{idx} box=({x},{y},{w},{h}) "
              f"target_diff={target_diff:.1f} control_diff={ctrl_diff:.1f}")
    if failures:
        sys.exit(1)
    print("all pixel checks passed")


if __name__ == "__main__":
    main()
