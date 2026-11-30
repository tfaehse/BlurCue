#!/usr/bin/env python3
"""Summarize ONNX Runtime execution profiles into provider-partition
evidence (macos-model-delivery §4).

Reads the profile JSON files written under BLURCUE_ORT_PROFILE_DIR and
reports, per session run:
  * which node types executed on the CPU EP (explicit per-node events);
  * which nodes were FENCED to a delegated partition (CoreML/CUDA compile
    units execute as a fused unit, not per-node — the profile shows a
    `fence`/delegated compile event instead of individual nodes);
  * total CPU-op count vs delegated-op count per run.

The honest limitation is part of the report: ORT's JSON profile attributes
DELEGATED nodes to the partition boundary (fence events), not per original
node with a provider tag. Placement of the partition INSIDE the EP (GPU vs
ANE for CoreML) is NOT in the profile — it is corroborated via the
CoreML EP's compute-plan profiling and the provider library residency
(onnxruntime_providers_coreml loaded in-process), not claimed from
registration alone.

Usage:
    python3 tools/ci/summarize_ort_profile.py PROFILE_DIR [--out SUMMARY.json]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Event names/categories ORT uses for delegated-partition boundaries.
DELEGATE_MARKERS = ("fence", "Fence", "Compile", "coreml", "CoreML", "CUDA")


def summarize_profile(path: Path) -> dict:
    with open(path) as f:
        events = json.load(f)
    if isinstance(events, dict):
        events = events.get("traceEvents", [])

    cat_counts = Counter()
    node_ops = Counter()
    delegate_events = Counter()
    total_dur_us = 0.0
    for e in events:
        name = e.get("name", "")
        cat = e.get("cat", "")
        cat_counts[cat or "(none)"] += 1
        dur = e.get("dur", 0) or 0
        total_dur_us += dur
        # Delegated-partition events FIRST (they carry cat "Node" too: the
        # EP executes a fused compiled unit, not per original node).
        if any(m in name for m in DELEGATE_MARKERS):
            delegate_events[name.split("_ker")[0][:70]] += 1
        elif cat == "Node":
            # Op type: strip the graph namespace prefix, keep the op tag
            # (the token before the trailing _kernel_time / ordinal).
            tag = name.rsplit("/", 1)[-1]
            tag = tag.removesuffix("_kernel_time")
            op = tag.split("_", 1)[0] if tag[:1].isalpha() is False else tag
            node_ops[op] += 1

    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "events": len(events),
        "categories": dict(cat_counts.most_common(8)),
        "cpu_node_ops": dict(node_ops.most_common(12)),
        "cpu_node_op_total": sum(node_ops.values()),
        "delegate_events": dict(delegate_events.most_common(8)),
        "delegate_event_total": sum(delegate_events.values()),
        "total_ms": round(total_dur_us / 1000.0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    files = sorted(args.profile_dir.glob("*.json"))
    if not files:
        print(f"no profiles under {args.profile_dir}", file=sys.stderr)
        return 1
    summaries = [summarize_profile(p) for p in files]
    summary = {
        "profile_count": len(summaries),
        "runs": summaries,
    }
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    # Console digest: one line per profile.
    for s in summaries:
        print(
            f"{s['file']}: {s['events']} events, {s['cpu_node_op_total']} CPU "
            f"nodes, {s['delegate_event_total']} delegate/partition events, "
            f"{s['total_ms']} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
