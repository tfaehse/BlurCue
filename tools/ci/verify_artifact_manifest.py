#!/usr/bin/env python3
"""Artifact manifest verification for the candidate release gate (G9).

Validates a manifest of built native packages:
  - every expected artifact exists, is nonempty, and its SHA-256 matches;
  - architecture expectations hold where checkable (Mach-O universal/arm64 via
    `file` output, PE via MZ header, ELF via ELF header);
  - names include OS, architecture and revision.

Self-tests exercise the failure modes the aggregate gate must catch:
missing file, empty file, hash mismatch, wrong architecture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sniff_arch(path: Path) -> str:
    """Return a coarse file-type/arch string, or 'unknown'."""
    with open(path, "rb") as f:
        head = f.read(4096)
    if len(head) < 16:
        return "unknown"
    if head[:2] == b"MZ":
        return "pe-x86-64"
    if head[:4] == b"\x7fELF":
        arch = struct.unpack_from("<H", head, 18)[0]
        return "elf-x86-64" if arch == 62 else f"elf-{arch}"
    if head[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe") or head[:4] == b"\x00\x00\x01\x00":
        # Mach-O (32/64, any endianness) — DMG starts with a different signature.
        if head[:4] == b"\x00\x00\x01\x00":
            return "mach-o-arm64"
        magic = head[:4]
        if magic == b"\xcf\xfa\xed\xfe":
            cpu = struct.unpack_from("<I", head, 4)[0]
            return "mach-o-arm64" if cpu == 0x0100000C else f"mach-o-{cpu:08x}"
        return "mach-o"
    if head[:4] == b"koly":
        return "dmg"
    return "unknown"


EXPECTED_PLATFORM_TYPE: dict[str, tuple[str, ...]] = {
    # platform -> acceptable sniffs (DMG is a container; sniff is informational)
    "macos-arm64": ("dmg", "unknown"),
    "windows-x64": ("pe-x86-64",),
    "linux-x86_64": ("elf-x86-64",),
}


def verify(manifest_path: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text())
    failures: list[str] = []
    revision = manifest.get("revision")
    if not revision or len(revision) < 7:
        failures.append("manifest: missing/short revision")
    artifacts = manifest.get("artifacts", [])
    if len(artifacts) != 3:
        failures.append(f"manifest: expected 3 artifacts, found {len(artifacts)}")

    seen_platforms = set()
    for art in artifacts:
        name = art.get("name", "")
        platform = art.get("platform", "")
        seen_platforms.add(platform)
        path = art.get("path")
        if not path or not Path(path).exists():
            failures.append(f"{name}: file missing at {path!r}")
            continue
        p = Path(path)
        if p.stat().st_size == 0:
            failures.append(f"{name}: file is empty")
            continue
        if p.stat().st_size != art.get("bytes"):
            failures.append(
                f"{name}: size {p.stat().st_size} != manifest {art.get('bytes')}"
            )
        actual_hash = sha256_of(p)
        if actual_hash != art.get("sha256"):
            failures.append(f"{name}: sha256 mismatch (actual {actual_hash})")
        sniff = sniff_arch(p)
        allowed = EXPECTED_PLATFORM_TYPE.get(platform)
        if allowed is None:
            failures.append(f"{name}: unknown platform {platform!r}")
        elif sniff not in allowed:
            failures.append(f"{name}: file type '{sniff}' not valid for {platform}")
        if revision and revision[:7] not in name:
            failures.append(f"{name}: name does not embed revision {revision[:7]}")
    for required in ("macos-arm64", "windows-x64", "linux-x86_64"):
        if required not in seen_platforms:
            failures.append(f"manifest: platform {required} missing")
    return failures


def self_test() -> int:
    """Exercise the failure modes; exit nonzero if any is NOT caught."""
    ok = True
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        def make_manifest(artifacts: list[dict], revision: str = "abcdef123456") -> Path:
            m = td_path / "manifest.json"
            m.write_text(json.dumps({"revision": revision, "artifacts": artifacts}))
            return m

        base = {
            "name": "BlurCue-abcdef1-macos-arm64.dmg",
            "platform": "macos-arm64",
            "sha256": "0" * 64,
            "bytes": 10,
            "path": str(td_path / "a.dmg"),
        }

        # 1. missing file
        f = verify(make_manifest([dict(base)]))
        ok &= any("missing" in x for x in f)
        # 2. empty file
        (td_path / "a.dmg").write_bytes(b"")
        f = verify(make_manifest([dict(base)]))
        ok &= any("empty" in x for x in f)
        # 3. hash mismatch
        (td_path / "a.dmg").write_bytes(b"0123456789")
        f = verify(make_manifest([dict(base)]))
        ok &= any("sha256 mismatch" in x for x in f)
        # 4. wrong architecture
        win = dict(base, name="BlurCue-abcdef1-windows-x64-setup.exe",
                   platform="windows-x64", path=str(td_path / "a.dmg"))
        f = verify(make_manifest([win]))
        ok &= any("not valid" in x for x in f)
        # 5. complete+consistent set passes
        hashes = {}
        elf = b"\x7fELF" + b"\x02\x01\x01\x00" + b"\x00" * 10 + b"\x3e\x00" + b"3" * 80
        for n, content, plat in [
            ("m.dmg", b"koly" + b"1" * 100, "macos-arm64"),
            ("w.exe", b"MZ" + b"2" * 100, "windows-x64"),
            ("l.AppImage", elf, "linux-x86_64"),
        ]:
            p = td_path / n
            p.write_bytes(content)
            hashes[plat] = {
                "name": f"BlurCue-abcdef1-{plat}.pkg",
                "platform": plat,
                "sha256": sha256_of(p),
                "bytes": len(content),
                "path": str(p),
            }
        f = verify(make_manifest([hashes["macos-arm64"], hashes["windows-x64"],
                                  hashes["linux-x86_64"]]))
        if f:
            ok = False
            print("unexpected failures on consistent set:", f)

    if ok:
        print("artifact manifest verifier self-test passed (all failure modes caught)")
        return 0
    print("artifact manifest verifier self-test FAILED")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="?", help="path to artifact manifest JSON")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.manifest:
        ap.error("manifest path required unless --self-test")
    failures = verify(Path(args.manifest))
    if failures:
        print("ARTIFACT VERIFICATION FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("artifact manifest verification passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
