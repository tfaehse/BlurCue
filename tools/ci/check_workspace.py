#!/usr/bin/env python3
"""Workspace architecture checks (G1).

Validates from `cargo metadata --locked --format-version 1`:
  1. Every workspace package sets publish = false.
  2. Internal dependency edges match the section-4 workspace graph exactly:
       blurcue-domain      -> (none)
       blurcue-media       -> blurcue-domain
       blurcue-project     -> blurcue-domain
       blurcue-inference   -> blurcue-domain
       blurcue-engine      -> domain, media, project, inference
       blurcue-desktop     -> blurcue-engine, blurcue-domain
       blurcue-cli         -> blurcue-engine, blurcue-domain
     Target-specific edges are included in the check.
  3. No workspace-internal dependency outside this graph (the graph IS the
     dependency direction rule).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ALLOWED_EDGES: dict[str, set[str]] = {
    "blurcue-domain": set(),
    "blurcue-media": {"blurcue-domain"},
    "blurcue-project": {"blurcue-domain"},
    "blurcue-inference": {"blurcue-domain"},
    "blurcue-engine": {
        "blurcue-domain",
        "blurcue-media",
        "blurcue-project",
        "blurcue-inference",
    },
    "blurcue-desktop": {"blurcue-engine", "blurcue-domain"},
    "blurcue-cli": {"blurcue-engine", "blurcue-domain"},
}

REQUIRED_MEMBERS = set(ALLOWED_EDGES)


def run_metadata(repo_root: Path) -> dict:
    out = subprocess.run(
        [
            "cargo",
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--no-deps",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    meta = run_metadata(repo_root)
    packages = {p["name"]: p for p in meta["packages"]}
    failures: list[str] = []

    missing = REQUIRED_MEMBERS - set(packages)
    if missing:
        failures.append(f"missing workspace members: {sorted(missing)}")
    extra = set(packages) - REQUIRED_MEMBERS
    if extra:
        failures.append(f"unexpected workspace members: {sorted(extra)}")

    for name, pkg in packages.items():
        publish = pkg.get("publish")
        # cargo metadata renders `publish = false` as an empty registry list.
        if publish not in (False, []):
            failures.append(f"{name}: publish is {publish!r}, must be false")

        actual: set[str] = set()
        for dep in pkg.get("dependencies", []):
            dep_name = dep["name"]
            if dep_name in REQUIRED_MEMBERS:
                actual.add(dep_name)
        allowed = ALLOWED_EDGES.get(name, set())
        for dep in sorted(actual - allowed):
            failures.append(f"{name}: internal dependency '{dep}' outside declared graph")
        for dep in sorted(allowed - actual):
            failures.append(f"{name}: missing declared dependency '{dep}'")

    if failures:
        print("WORKSPACE ARCHITECTURE CHECK FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(
        "workspace architecture check passed: "
        f"{len(packages)} packages, edges match section-4 graph, publish=false everywhere"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
