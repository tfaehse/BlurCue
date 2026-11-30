#!/usr/bin/env python3
"""Coverage/identity metrics for one .blurcue project against the reference set.

Usage: python3 -I tools/measure/coverage_metrics.py <project.blurcue> <reference.json> [--json OUT]

Reports:
  - observed IDs / singletons / same-class IoU>=0.5 frames (baseline diagnostics)
  - per reference object: covering tracks, first/last covered frame, gaps,
    duplicate owners in the visible window
  - clear-zone violations (plate boxes inside sign regions)
  - crossing-window ownership (both plates present, one owner each)
"""
import json
import sqlite3
import sys


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0 else 0.0


def match(obox, refbox):
    """Sample matching for tiny boxes: IoU >= 0.3, or centers within 0.75x
    the smaller box's max side (a tight face box vs a loose reference)."""
    if iou(obox, refbox) >= 0.3:
        return True
    acx, acy = obox[0] + obox[2] / 2, obox[1] + obox[3] / 2
    bcx, bcy = refbox[0] + refbox[2] / 2, refbox[1] + refbox[3] / 2
    dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    scale = max(min(obox[2], obox[3]), min(refbox[2], refbox[3]), 1e-4)
    return dist <= 0.75 * scale


def load_project(path):
    db = sqlite3.connect(path)
    obs = {}
    for tid, cls, f, x, y, w, h, origin, score in db.execute(
        "SELECT o.track_id, t.class_id, o.frame_index, o.x, o.y, o.w, o.h, o.origin, o.score "
        "FROM observations o JOIN tracks t ON t.track_id=o.track_id"
    ):
        obs.setdefault(f, []).append(
            {"track": tid, "class": cls, "box": (x, y, w, h), "origin": origin, "score": score}
        )
    tracks = {}
    for tid, cls, status, end_reason in db.execute(
        "SELECT track_id, class_id, status, end_reason FROM tracks"
    ):
        tracks[tid] = {"class": cls, "status": status, "end_reason": end_reason}
    return obs, tracks


def main():
    proj, ref_path = sys.argv[1], sys.argv[2]
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]
    ref = json.load(open(ref_path))
    obs, tracks = load_project(proj)

    result = {"project": proj}

    # Baseline diagnostics.
    singletons = sum(
        1 for t in tracks if sum(1 for f in obs.values() for o in f if o["track"] == t) == 1
    )
    total_obs = sum(len(v) for v in obs.values())
    iou_frames = set()
    for f, boxes in obs.items():
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i]["class"] == boxes[j]["class"] and iou(boxes[i]["box"], boxes[j]["box"]) >= 0.5:
                    iou_frames.add(f)
    result["diagnostics"] = {
        "observed_ids": len(tracks),
        "observations": total_obs,
        "singletons": singletons,
        "frames_same_class_iou_ge_0p5": len(iou_frames),
        "iou_frame_list": sorted(iou_frames),
    }

    # Reference objects: which tracks cover the sample boxes, coverage windows.
    class_map = {"plate": 3, "face": 1}
    objects = {}
    for obj in ref["objects"]:
        cls = class_map[obj["class"]]
        # Find the track owning most sample boxes (IoU >= 0.3 at sample frames).
        owners = {}
        for sample in obj.get("samples", []):
            f, box = sample["frame"], tuple(sample["box"])
            for o in obs.get(f, []):
                if o["class"] == cls and match(o["box"], box):
                    owners[o["track"]] = owners.get(o["track"], 0) + 1
        # Coverage frames of those owners within the visible window.
        vis = obj.get("visible")
        covered = sorted(
            f
            for f, boxes in obs.items()
            for o in boxes
            if o["class"] == cls and o["track"] in owners
            and (vis is None or vis[0] <= f <= vis[1])
        )
        per_frame_owners = {
            f: sorted({o["track"] for o in boxes if o["class"] == cls and o["track"] in owners})
            for f, boxes in obs.items()
            if any(o["class"] == cls and o["track"] in owners for o in boxes)
        }
        dup_frames = sorted(f for f, ts in per_frame_owners.items() if len(ts) > 1)
        objects[obj["id"]] = {
            "owner_candidates": owners,
            "n_owner_tracks": len(owners),
            "covered_frames": covered,
            "first_covered": covered[0] if covered else None,
            "last_covered": covered[-1] if covered else None,
            "visible": vis,
            "duplicate_owner_frames": dup_frames,
        }
    result["objects"] = objects

    # Clear zones: no plate boxes inside the region at the named frames.
    zones = []
    for zone in ref.get("clear_zones", []):
        zx, zy, zw, zh = zone["region"]
        violations = []
        for f in zone["frames"]:
            for o in obs.get(f, []):
                if o["class"] != 3:
                    continue
                x, y, w, h = o["box"]
                cx, cy = x + w / 2, y + h / 2
                if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                    violations.append({"frame": f, "track": o["track"], "origin": o["origin"], "box": o["box"]})
        zones.append({"id": zone["id"], "violations": violations})
    result["clear_zones"] = zones

    # Crossing window: both plates present with one owner each per frame.
    crossing = ref.get("crossing_test", {})
    if crossing:
        w0, w1 = crossing["window"]
        frames = {}
        for f in range(w0, w1 + 1):
            entry = {}
            for oid in crossing.get("require_both_per_frame", []):
                obj = objects.get(oid, {})
                owners_f = {
                    o["track"]
                    for o in obs.get(f, [])
                    if o["class"] == 3 and o["track"] in obj.get("owner_candidates", {})
                }
                entry[oid] = sorted(owners_f)
            frames[f] = entry
        both = sum(
            1 for e in frames.values() if all(len(v) == 1 for v in e.values()) and e
        )
        result["crossing_test"] = {
            "window": [w0, w1],
            "frames_with_both_singly_owned": both,
            "window_frames": w1 - w0 + 1,
            "detail": frames,
        }

    print(json.dumps(result, indent=2))
    if out_json:
        json.dump(result, open(out_json, "w"), indent=2)


if __name__ == "__main__":
    main()
