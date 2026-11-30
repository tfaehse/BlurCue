#!/usr/bin/env python3
"""Capture a targeted screenshot of the BlurCue desktop window.

Usage: window_shot.py <output.png> [--wait-secs N]

Resolves the front blurcue-desktop window's bounds via AppleScript (System
Events) and captures that region with `screencapture -R` (no full-screen
flash, no pyobjc dependency).
"""
import subprocess
import sys
import time


def window_bounds():
    script = (
        'tell application "System Events" to tell (first application process '
        'whose name is "blurcue-desktop") to get {position, size} of front window'
    )
    out = subprocess.run(
        ["osascript", "-e", script], capture_output=True, text=True
    )
    if out.returncode != 0:
        return None
    parts = out.stdout.strip().split(", ")
    if len(parts) != 4:
        return None
    return tuple(int(float(p)) for p in parts)


def main():
    out = sys.argv[1]
    wait = 0.0
    if "--wait-secs" in sys.argv:
        wait = float(sys.argv[sys.argv.index("--wait-secs") + 1])
    if wait:
        time.sleep(wait)
    bounds = window_bounds()
    if bounds is None:
        print("ERROR: no blurcue-desktop window found", file=sys.stderr)
        sys.exit(2)
    x, y, w, h = bounds
    subprocess.run(["screencapture", "-x", "-o", f"-R{x},{y},{w},{h}", out], check=True)
    print(f"captured window at {x},{y} {w}x{h} -> {out}")


if __name__ == "__main__":
    main()
