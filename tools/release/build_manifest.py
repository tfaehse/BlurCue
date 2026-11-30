#!/usr/bin/env python3
"""Build the signed release manifest for BlurCue artifacts.

Development/release tooling (not the product inference path). The manifest is
the delivery contract for installers and optional packs:

    {
      "revision":  "<git sha>",
      "version":   "0.2.0",
      "created":   "<RFC 3339 UTC>",
      "artifacts": [
        {
          "name":     "BlurCue-0.2.0-gabc1234-windows-x64-setup.exe",
          "kind":     "installer|model-pack|ffmpeg-source",
          "platform": "windows-x64|linux-x86_64|macos-arm64",
          "sha256":   "...",
          "bytes":    123,
          "url":      "https://.../artifacts/<name>"   (immutable release URL)
        }, ...
      ]
    }

Signing: ed25519 over the SHA-256 of the canonical JSON (sorted keys, no
whitespace) of the manifest WITHOUT the "signature" field. The private key
never leaves release credentials; the desktop verifies with the pinned
public key before activating anything downloaded.

Usage:
    python tools/release/build_manifest.py --artifacts dist \\
        --url-base https://releases.example.com/blurcue/0.2.0 \\
        --out dist/manifest.json \\
        [--signing-key ed25519_seed_hex]      # release credentials; omit = unsigned draft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PLATFORM_BY_TOKEN = {
    "windows-x64": "windows-x64",
    "linux-x86_64": "linux-x86_64",
    "macos-arm64": "macos-arm64",
}


def classify(name: str) -> tuple[str, str]:
    """(kind, platform) from the artifact file name."""
    if name.endswith(".exe"):
        return "installer", "windows-x64"
    if name.endswith(".AppImage"):
        return "installer", "linux-x86_64"
    if name.endswith(".dmg"):
        return "installer", "macos-arm64"
    if name.endswith(".zip") or name.endswith(".tar.gz"):
        return "pack", "unknown"
    return "misc", "unknown"


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def canonical(body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--url-base", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--signing-key", default=os.environ.get("BLURCUE_SIGNING_KEY"))
    ap.add_argument("--version", default=None)
    args = ap.parse_args()

    artifacts = []
    for path in sorted(args.artifacts.iterdir()):
        if not path.is_file() or path.name == "manifest.json":
            continue
        kind, platform = classify(path.name)
        if kind == "misc":
            continue
        data = path.read_bytes()
        artifacts.append(
            {
                "name": path.name,
                "kind": kind,
                "platform": platform,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "url": f"{args.url_base.rstrip('/')}/{path.name}",
            }
        )
    if not artifacts:
        raise SystemExit("no artifacts found")

    version = args.version
    if version is None:
        try:
            version = (
                subprocess.check_output(
                    ["git", "describe", "--tags", "--abbrev=0"], text=True
                )
                .strip()
                .lstrip("v")
            )
        except Exception:
            version = "0.0.0"

    body = {
        "revision": git_revision(),
        "version": version,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifacts": artifacts,
    }

    if args.signing_key:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(args.signing_key))
        sig = key.sign(hashlib.sha256(canonical(body)).digest())
        body["signature"] = {
            "algorithm": "ed25519",
            "value": sig.hex(),
        }
        print("manifest SIGNED (ed25519)")
    else:
        print("manifest UNSIGNED (draft; release requires a signature)")

    args.out.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    total = sum(a["bytes"] for a in artifacts)
    print(f"wrote {args.out} ({len(artifacts)} artifacts, {total} bytes total)")


if __name__ == "__main__":
    main()
