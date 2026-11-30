#!/usr/bin/env python3
"""Build and sign the BlurCue model catalog from the pinned BlurCue sources.

Reproducible from a clean checkout: Python 3 standard library only (the
ed25519 implementation lives in `tools/release/ed25519.py`). The catalog
ships inside the application binary and is verified against the pinned
public key BEFORE any URL is trusted or file activated, so the signature
is mandatory for anything that ships; unsigned output is for local drafts
only and is rejected by the app.

Each pack's file list comes from `catalog_spec.json` and is the pack's
ACTUAL published content at the pinned revision (manifest, license,
notices and graphs). Digests are always computed from real bytes, never
transcribed.

Usage:
    # fetch anonymously from Hugging Face into a cache dir, then sign:
    python3 tools/release/build_catalog.py \
        --fetch --cache-dir /tmp/blurcue-catalog-cache \
        --seed-file ~/.config/blurcue-release/dev-candidate.seed \
        --out crates/blurcue-engine/catalog/models.json

    # reuse an existing checkout of the three repos:
    python3 tools/release/build_catalog.py \
        --source-root ~/Developer/blurcue-modelwork \
        --seed-file ... --out ...

    # verify an existing signed catalog against the pinned key:
    python3 tools/release/build_catalog.py --verify crates/blurcue-engine/catalog/models.json

Signing key handling:
    - the 32-byte seed NEVER enters Git, logs, or build products;
    - pass it as a file with --seed-file (or BLURCUE_SIGNING_KEY_FILE env);
    - a raw hex key via --signing-key / BLURCUE_SIGNING_KEY exists for the
      test round-trip only; never use it for release credentials.

The catalog canonicalization is byte-identical to the Rust verifier
(crates/blurcue-engine/src/delivery.rs): JSON with sorted keys, compact
separators, UTF-8, over the body WITHOUT the "signature" field, signed
with ed25519 over the SHA-256 of those canonical bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ed25519  # noqa: E402  (local module, clean-checkout reproducible)

SPEC_PATH = HERE / "catalog_spec.json"


def canonical(body: dict) -> bytes:
    """Byte-identical to the Rust verifier's canonicalization."""
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_tree(repo: str, revision: str) -> list[dict]:
    """Enumerate the repo tree via the anonymous HF API."""
    import urllib.request

    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def hf_download(url: str, dst: Path) -> None:
    """Anonymous streaming download with digest computed on receipt."""
    import urllib.request

    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(partial, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    partial.rename(dst)


def resolve_file(
    spec: dict,
    pack: dict,
    rel_path: str,
    source_root: Path | None,
    cache_dir: Path | None,
    check_hf: bool,
) -> dict:
    """Return {path, sha256, bytes, url} for one catalog entry, sourcing the
    bytes from `source_root` (existing checkout) or `--fetch` cache."""
    repo = pack["repo"]
    revision = pack["revision"]
    url = spec["url_pattern"].format(repo=repo, revision=revision, path=rel_path)

    local: Path | None = None
    if source_root is not None:
        cand = source_root / repo.split("/")[-1] / rel_path
        if cand.is_file():
            local = cand
    if local is None and cache_dir is not None:
        cand = cache_dir / repo.split("/")[-1] / rel_path
        if not cand.is_file():
            print(f"  fetching {url}")
            hf_download(url, cand)
        local = cand
    if local is None:
        raise SystemExit(
            f"{pack['id']}/{rel_path}: not under --source-root and no --fetch cache given"
        )

    size = local.stat().st_size
    if check_hf:
        tree = hf_tree(repo, revision)
        entries = {e["path"]: e for e in tree}
        if rel_path not in entries:
            raise SystemExit(f"{rel_path} is not published in {repo}@{revision}")
        ent = entries[rel_path]
        hf_size = ent.get("lfs", {}).get("size", ent.get("size"))
        if hf_size != size:
            raise SystemExit(
                f"{rel_path}: size {size} differs from HF {hf_size} — refusing"
            )
        lfs_oid = ent.get("lfs", {}).get("oid")
        digest = sha256_file(local)
        if lfs_oid and lfs_oid != digest:
            raise SystemExit(f"{rel_path}: digest differs from HF LFS oid — refusing")
    else:
        digest = sha256_file(local)
    return {"path": rel_path, "sha256": digest, "bytes": size, "url": url}


def build_body(spec: dict, created: str, source_root, cache_dir, check_hf: bool) -> dict:
    packs_out = []
    for pack in spec["packs"]:
        print(f"pack {pack['id']}: {pack['repo']}@{pack['revision'][:12]}")
        files = [
            resolve_file(spec, pack, rel, source_root, cache_dir, check_hf)
            for rel in pack["files"]
        ]
        names = [f["path"] for f in files]
        if len(set(names)) != len(names):
            raise SystemExit(f"pack {pack['id']}: duplicate file paths in spec")
        total = sum(f["bytes"] for f in files)
        packs_out.append(
            {
                "id": pack["id"],
                "title": pack["title"],
                "format": pack["format"],
                "repo": pack["repo"],
                "revision": pack["revision"],
                "install_subdir": pack["install_subdir"],
                "manifest_file": pack["manifest_file"],
                "install_strip_prefix": pack["install_strip_prefix"],
                "publisher": spec["publisher"],
                "license": pack["license"],
                "license_file": pack.get("license_file", ""),
                "notice_file": pack.get("notice_file", ""),
                "min_app_version": pack.get("min_app_version", spec["min_app_version"]),
                "total_bytes": total,
                "files": files,
            }
        )
    return {
        "catalog_version": spec["catalog_version"],
        "created": created,
        "min_app_version": spec["min_app_version"],
        "publisher": spec["publisher"],
        "packs": packs_out,
    }


def load_key(args) -> tuple[bytes, bytes, str]:
    """(seed, public_key, how) — never prints or logs the seed."""
    seed_hex = None
    seed_file = args.seed_file
    if not seed_file:
        env_file = os.environ.get("BLURCUE_SIGNING_KEY_FILE")
        if env_file:
            seed_file = env_file
    if args.signing_key:
        seed_hex = args.signing_key
    env_hex = os.environ.get("BLURCUE_SIGNING_KEY")
    if seed_hex is None and env_hex:
        seed_hex = env_hex
    if seed_hex is not None:
        seed = bytes.fromhex(seed_hex)
        how = "hex argument/env (TEST ONLY)"
    elif seed_file:
        with open(os.open(seed_file, os.O_RDONLY), "rb") as f:
            raw = f.read().strip()
        try:
            seed = bytes.fromhex(raw.decode())
        except ValueError:
            seed = raw
        how = seed_file
    else:
        raise SystemExit("no signing key: pass --seed-file (release) or --signing-key (tests)")
    if len(seed) != 32:
        raise SystemExit("signing seed must be 32 bytes")
    return seed, ed25519.public_key(seed), how


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build + sign the BlurCue model catalog")
    ap.add_argument("--spec", type=Path, default=SPEC_PATH)
    ap.add_argument("--source-root", type=Path, default=None,
                    help="directory containing one subdir per repo (fetched checkouts)")
    ap.add_argument("--fetch", action="store_true",
                    help="download missing files anonymously from Hugging Face")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--no-hf-check", action="store_true",
                    help="skip cross-checking sizes/digests against the HF tree API")
    ap.add_argument("--created", default=None,
                    help="RFC 3339 created timestamp (default: now UTC)")
    ap.add_argument("--seed-file", default=None)
    ap.add_argument("--signing-key", default=None, help="TEST ONLY (see docstring)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", type=Path, default=None,
                    help="verify an existing signed catalog and exit")
    args = ap.parse_args(argv)

    if args.verify:
        with open(args.verify, "rb") as f:
            doc = json.load(f)
        sig = doc.pop("signature", None)
        if not sig:
            print("VERIFY: FAILED (unsigned)")
            return 1
        pk = bytes.fromhex(os.environ["BLURCUE_VERIFY_PUBKEY"])
        ok = ed25519.verify(pk, hashlib.sha256(canonical(doc)).digest(),
                            bytes.fromhex(sig["value"]))
        print("VERIFY: OK" if ok else "VERIFY: FAILED (signature mismatch)")
        return 0 if ok else 1

    cache_dir = args.cache_dir
    if args.fetch and cache_dir is None:
        ap.error("--fetch requires --cache-dir")
    with open(args.spec, "rb") as f:
        spec = json.load(f)

    created = args.created or datetime.now(timezone.utc).isoformat(timespec="seconds")
    body = build_body(
        spec, created, args.source_root,
        cache_dir if args.fetch else None,
        not args.no_hf_check,
    )

    seed, pub, how = load_key(args)
    sig = ed25519.sign(seed, hashlib.sha256(canonical(body)).digest())
    doc = dict(body)
    doc["signature"] = {"algorithm": "ed25519", "value": sig.hex()}

    # Self-check before writing: this tool must never emit a catalog its own
    # verifier would reject.
    if not ed25519.verify(pub, hashlib.sha256(canonical(body)).digest(), sig):
        raise SystemExit("internal error: signature failed self-verification")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    total = sum(p["total_bytes"] for p in body["packs"])
    print(
        f"wrote {args.out} ({len(body['packs'])} packs, {total} bytes total, "
        f"signed ed25519, public key {pub.hex()[:16]}…, key from {how})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
