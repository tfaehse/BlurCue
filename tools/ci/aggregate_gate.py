#!/usr/bin/env python3
"""Aggregate candidate gate (G9).

Joins, for the SAME revision:
  - three native packages (macos-arm64 DMG, windows-x64 setup EXE,
    linux-x86_64 AppImage) with verified names/hashes/arch;
  - clean-install smoke receipts from jobs that consumed those exact bytes;
  - FINAL real-device hardware receipts from a dedicated directory
    (--evidence-dir; the candidate workflow downloads the
    hardware-evidence-* artifacts there).

Final hardware receipts (schema v2) must
be pinned to the exact candidate revision — evidence collected on an ancestor
revision is REJECTED. Each receipt must carry detector-run execution proof
(node assignment or profiler events demonstrating CUDA/CoreML execution, not
just a provider string), per-operation SAM results, a measured device profile
with peak VRAM, fixture digest matches against the candidate checkout, the
installer SHA-256 it exercised, and a GUI evidence reference. Diagnostic or
auxiliary JSON (--diagnostics-dir, hardware-diagnostics-* artifacts) is never
accepted as a final result.

Missing evidence of ANY kind turns the gate red with explicit reasons — a
skipped dependency never makes the required check green.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PLATFORMS = ("macos-arm64", "windows-x64", "linux-x86_64")

# v2 final-receipt schema version required of hardware evidence.
EVIDENCE_SCHEMA_VERSION = 2

# G4: every target must prove these operations on real hardware. The
# tracking rows (UETrack-S) and segmentation rows (EfficientViT-SAM-L0)
# replace the retired SAM 3.1 rows; absence of an optional pack on a target
# is recorded honestly as blocked, not passed.
REQUIRED_TRACKING_OPERATIONS = (
    "dropout-recovery",
    "forward-propagation",
    "reverse-propagation",
    "rejected-step-keeps-box",
    "recovery-window-expiry",
)

REQUIRED_SEGMENTATION_OPERATIONS = (
    "box-prompt-mask",
    "repeated-prompt-cached-embedding",
    "edge-touching-frame",
    "empty-mask-keeps-box",
)

ACCELERATOR_MARKERS = ("cuda", "coreml")


def fail_list(reasons: list[str]) -> int:
    print("GATE: FAILED")
    for r in reasons:
        print(f"  [red] {r}")
    return 1


def _is_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fixture_digests(fixtures_dir: Path) -> dict[str, str]:
    """sha256 of the candidate checkout's fixture clips, keyed by filename."""
    import hashlib

    digests: dict[str, str] = {}
    if fixtures_dir.exists():
        for f in sorted(fixtures_dir.rglob("*")):
            if f.is_file():
                digests[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return digests


def _detector_shows_accelerator(execution_proof: object) -> bool:
    """True when node-assignment/profiler entries actually demonstrate
    accelerator execution of detector graphs (not a bare provider string)."""
    if not isinstance(execution_proof, dict):
        return False
    entries = execution_proof.get("entries")
    if not isinstance(entries, list) or not entries:
        return False
    for e in entries:
        if not isinstance(e, dict):
            continue
        text = " ".join(
            str(e.get(k, "")) for k in ("provider", "graph", "device", "node", "note")
        ).lower()
        if any(m in text for m in ACCELERATOR_MARKERS):
            return True
    return False


def validate_final_receipt(
    d: object,
    *,
    platform: str,
    candidate_revision: str,
    package_sha256: str | None,
    package_name: str | None,
    fixture_digests: dict[str, str],
    smoke_model_sha256: str | None,
) -> list[str]:
    """Validate one v2 FINAL hardware receipt. Returns a list of reasons
    (empty = this receipt is acceptable for `platform`)."""
    reasons: list[str] = []
    add = reasons.append
    if not isinstance(d, dict):
        return [f"hardware: {platform} receipt is not a JSON object"]

    if d.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
        add(
            f"hardware: {platform} schema_version={d.get('schema_version')!r} "
            f"!= {EVIDENCE_SCHEMA_VERSION} (not a final receipt, or stale format)"
        )
    if d.get("platform") != platform:
        add(f"hardware: {platform} receipt names platform {d.get('platform')!r}")

    rev = d.get("revision")
    # Exact, full-SHA pinning: ancestor evidence is never accepted.
    if not _is_str(rev):
        add(f"hardware: {platform} missing revision")
    elif rev.strip().lower() != candidate_revision.strip().lower():
        add(
            f"hardware: {platform} evidence revision {rev} is not the exact "
            f"candidate revision {candidate_revision} (ancestor or stale "
            "evidence is not accepted)"
        )

    if d.get("status") != "pass":
        add(
            f"hardware: {platform} status={d.get('status')!r}"
            + (f" ({d.get('reason')})" if d.get("reason") else "")
        )

    # Installer binding: the receipt must name the exact package bytes tested.
    pkg = d.get("package")
    if package_sha256 is None:
        add(f"hardware: {platform} cannot verify installer (candidate package invalid)")
    elif not isinstance(pkg, dict) or pkg.get("sha256") != package_sha256:
        add(
            f"hardware: {platform} receipt does not carry the candidate "
            f"installer sha256 {package_sha256} (wrong or missing installer binding)"
        )
    if (
        package_name
        and isinstance(pkg, dict)
        and pkg.get("name")
        and pkg["name"] != package_name
    ):
        add(f"hardware: {platform} receipt names package {pkg.get('name')!r}, expected {package_name!r}")

    # Detector evidence: run records + execution proof + digest matches.
    det = d.get("detector")
    if not isinstance(det, dict):
        add(f"hardware: {platform} missing detector evidence")
    else:
        if not _is_str(det.get("provider")):
            add(f"hardware: {platform} detector missing provider")
        if not _is_str(det.get("model_sha256")):
            add(f"hardware: {platform} detector missing model_sha256")
        elif (
            smoke_model_sha256
            and det["model_sha256"] != smoke_model_sha256
        ):
            add(
                f"hardware: {platform} detector model_sha256 {det['model_sha256']} "
                f"!= candidate detector model exercised by the smoke receipt (bundled or imported): "
                f"({smoke_model_sha256})"
            )
        runs = det.get("runs")
        if not isinstance(runs, list) or not runs or not all(isinstance(r, dict) for r in runs):
            add(f"hardware: {platform} detector runs missing or empty (no detector run evidence)")
        fixture = det.get("fixture")
        if not isinstance(fixture, dict) or not fixture.get("name") or not fixture.get("sha256"):
            add(f"hardware: {platform} detector fixture name/sha256 missing")
        else:
            expected = fixture_digests.get(fixture["name"])
            if expected is None:
                add(
                    f"hardware: {platform} fixture {fixture['name']!r} not present "
                    "in the candidate checkout's tests/fixtures"
                )
            elif expected != fixture["sha256"]:
                add(
                    f"hardware: {platform} fixture {fixture['name']!r} digest "
                    f"{fixture['sha256']} != candidate checkout digest {expected}"
                )
        proof = det.get("execution_proof")
        if not _detector_shows_accelerator(proof):
            add(
                f"hardware: {platform} detector execution_proof missing or does not "
                "demonstrate CUDA/CoreML node/profiler execution (a provider "
                "string alone is not device evidence; CPU-only execution is rejected)"
            )

    # Optional-pack per-operation results: tracking (UETrack-S) and
    # segmentation (EfficientViT-SAM-L0). A row may be explicitly "blocked"
    # with a reason (pack not yet shipped/proven); anything else short of a
    # full pass keeps the gate red.
    for section, required, label in (
        ("tracking", REQUIRED_TRACKING_OPERATIONS, "tracking"),
        ("segmentation", REQUIRED_SEGMENTATION_OPERATIONS, "segmentation"),
    ):
        row = d.get(section)
        if not isinstance(row, dict):
            add(f"hardware: {platform} missing {label} evidence")
            continue
        status = row.get("status")
        if status == "blocked":
            if not _is_str(row.get("reason")):
                add(f"hardware: {platform} {label} blocked without a reason")
            continue
        if status != "pass":
            add(
                f"hardware: {platform} {label} status={status!r}"
                + (f" ({row.get('reason')})" if row.get("reason") else "")
            )
            continue
        if not _is_str(row.get("pack_sha256")):
            add(f"hardware: {platform} {label} pack_sha256 missing")
        ops = row.get("operations")
        if not isinstance(ops, dict):
            add(f"hardware: {platform} {label} per-operation results missing")
        else:
            for op in required:
                if ops.get(op) != "pass":
                    add(
                        f"hardware: {platform} {label} operation {op!r} not passed "
                        f"(got {ops.get(op)!r})"
                    )

    # Measured device profile.
    prof = d.get("device_profile")
    if not isinstance(prof, dict):
        add(f"hardware: {platform} device_profile missing (no measured device profile)")
    else:
        if not _is_str(prof.get("gpu")):
            add(f"hardware: {platform} device_profile.gpu missing")
        peak = prof.get("peak_vram_mib")
        if not isinstance(peak, (int, float)) or isinstance(peak, bool) or peak <= 0:
            add(
                f"hardware: {platform} device_profile.peak_vram_mib missing or not a "
                "measured positive number"
            )
        rts = prof.get("runtime_versions")
        if not isinstance(rts, dict) or not rts:
            add(f"hardware: {platform} device_profile.runtime_versions missing")

    # GUI evidence reference.
    gui = d.get("gui_evidence")
    if not isinstance(gui, dict) or gui.get("captured") is not True or not _is_str(
        gui.get("artifact")
    ):
        add(
            f"hardware: {platform} gui_evidence missing, not captured, or has no "
            "artifact reference (skipped GUI is rejected)"
        )

    return reasons


def self_test() -> int:
    """Simulate the failure modes the gate must catch: missing file, empty
    artifact, hash mismatch, failing smoke, missing hardware evidence, a bare
    or ancestor receipt, missing fields, CPU-only execution, skipped GUI, a
    wrong installer, stale/duplicate receipts, auxiliary reports mistaken as
    final — plus a consistent fully-populated passing set. Exit 0 iff every
    failure is caught and the positive path passes."""
    import hashlib
    import tempfile

    ok = True

    def run_gate(packages: dict, smokes: dict, evidence: dict, diagnostics: dict | None = None) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pkg_dir = td_path / "packages"
            smoke_dir = td_path / "smokes"
            ev_dir = td_path / "hardware-evidence"
            diag_dir = td_path / "hardware-diagnostics"
            fixtures_dir = td_path / "fixtures"
            pkg_dir.mkdir()
            smoke_dir.mkdir()
            ev_dir.mkdir()
            diag_dir.mkdir()
            fixtures_dir.mkdir()
            for name, content in packages.items():
                (pkg_dir / name).write_bytes(content)
            for name, content in smokes.items():
                (smoke_dir / name).write_text(content)
            for name, content in evidence.items():
                (ev_dir / name).write_text(content)
            for name, content in (diagnostics or {}).items():
                (diag_dir / name).write_text(content)
            (fixtures_dir / "cfr30_silent.mp4").write_bytes(b"fixture-bytes")
            import io
            from contextlib import redirect_stdout

            sys_argv = sys.argv
            sys.argv = [
                "gate",
                "--revision",
                REVISION,
                "--packages-dir",
                str(pkg_dir),
                "--smokes-dir",
                str(smoke_dir),
                "--evidence-dir",
                str(ev_dir),
                "--diagnostics-dir",
                str(diag_dir),
                "--fixtures-dir",
                str(fixtures_dir),
                "--summary-out",
                str(td_path / "gate-summary.json"),
            ]
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main()
            sys.argv = sys_argv
            return code, buf.getvalue()

    REVISION = "a" * 40
    ANCESTOR = "1" * 40  # plausible ancestor SHA; must now be rejected
    STALE = "d" * 40

    FIXTURE_SHA = hashlib.sha256(b"fixture-bytes").hexdigest()
    DETECTOR_SHA = "b" * 64

    def entry_for(name: str, content: bytes) -> dict:
        platform = next(p for p in PLATFORMS if p.split("-")[0] in name)
        return {
            "name": name,
            "platform": platform,
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
            "path": name,
        }

    def make_good_set() -> dict:
        blobs = {
            f"BlurCue-{REVISION[:7]}-macos-arm64.dmg": b"koly" + b"1" * 100,
            f"BlurCue-{REVISION[:7]}-windows-x64-setup.exe": b"MZ" + b"2" * 100,
            f"BlurCue-{REVISION[:7]}-linux-x86_64.AppImage": b"\x7fELF" + b"3" * 100,
        }
        entries = {}
        for n, c in blobs.items():
            e = entry_for(n, c)
            e["path"] = "dist/" + n  # CI staging path; gate resolves by name
            entries[e["platform"] + "-entry.json"] = json.dumps(e).encode()
        return blobs | entries

    def package_hashes(pkgs: dict) -> dict[str, str]:
        out = {}
        for plat in PLATFORMS:
            fname = next(n for n in pkgs if n.endswith((".dmg", ".exe", ".AppImage")) and plat.split("-")[0] in n)
            out[plat] = hashlib.sha256(pkgs[fname]).hexdigest()
        return out

    def smoke_receipt(platform: str, revision: str = REVISION, selfcheck: str = "pass") -> str:
        return json.dumps(
            {
                "platform": platform,
                "selfcheck": selfcheck,
                "revision": revision,
                "provider": "CPUExecutionProvider",
                "model_sha256": DETECTOR_SHA,
                "app_version": "0.2.0",
            }
        )

    GOOD_SMOKES = {
        "receipt-macos-arm64.json": smoke_receipt("macos-arm64"),
        "receipt-windows-x64.json": smoke_receipt("windows-x64"),
        "receipt-linux-x86_64.json": smoke_receipt("linux-x86_64"),
    }

    def receipt(platform: str, **overrides) -> dict:
        """A fully-populated, valid v2 receipt for `platform`."""
        base = {
            "schema_version": 2,
            "platform": platform,
            "accelerator": "cuda" if platform != "macos-arm64" else "coreml",
            "revision": REVISION,
            "status": "pass",
            "package": {"name": None, "sha256": None},  # filled per-set below
            "detector": {
                "provider": "CUDAExecutionProvider" if platform != "macos-arm64" else "CoreMLExecutionProvider",
                "model_sha256": DETECTOR_SHA,
                "fixture": {"name": "cfr30_silent.mp4", "sha256": FIXTURE_SHA},
                "runs": [{"what": "batch-one full-frame call", "latency_ms": 4.2}],
                "execution_proof": {
                    "method": "node-assignment",
                    "entries": [
                        {"graph": "rfdetr-nano", "node": "Conv_1", "provider": "CUDAExecutionProvider"}
                    ],
                },
            },
            "tracking": {
                "status": "pass",
                "pack_sha256": "c" * 64,
                "operations": {op: "pass" for op in REQUIRED_TRACKING_OPERATIONS},
            },
            "segmentation": {
                "status": "pass",
                "pack_sha256": "d" * 64,
                "operations": {op: "pass" for op in REQUIRED_SEGMENTATION_OPERATIONS},
            },
            "device_profile": {
                "gpu": "NVIDIA GeForce RTX 3060" if platform != "macos-arm64" else "Apple M1 Max",
                "peak_vram_mib": 3214.0,
                "runtime_versions": {"onnxruntime": "1.31.0", "cuda": "13.5.37", "cudnn": "9.28.1.4"},
            },
            "gui_evidence": {"artifact": "smoke/gui-evidence.png", "captured": True},
        }
        base.update(overrides)
        return base

    def good_evidence(pkgs: dict, per_platform: dict | None = None) -> dict:
        hashes = package_hashes(pkgs)
        out = {}
        for plat in PLATFORMS:
            r = receipt(plat, **((per_platform or {}).get(plat, {})))
            r["package"] = {"name": PKG_NAMES[plat], "sha256": hashes[plat]}
            out[f"{plat}.json"] = json.dumps(r)
        return out

    PKG_NAMES = {
        "macos-arm64": f"BlurCue-{REVISION[:7]}-macos-arm64.dmg",
        "windows-x64": f"BlurCue-{REVISION[:7]}-windows-x64-setup.exe",
        "linux-x86_64": f"BlurCue-{REVISION[:7]}-linux-x86_64.AppImage",
    }

    def expect_fail(label: str, text: str, needle: str) -> bool:
        nonlocal ok
        caught = needle in text
        if not caught:
            print(f"  [self-test] {label}: did not catch ({needle!r} not reported)")
        return caught

    # 1. missing file: entry references a file that does not exist
    pkgs = make_good_set()
    bad = entry_for(f"BlurCue-{REVISION[:7]}-macos-arm64.dmg", b"x")
    bad["path"] = "dist/nope.dmg"
    pkgs["macos-arm64-entry.json"] = json.dumps(bad).encode()
    code, text = run_gate(pkgs, GOOD_SMOKES, good_evidence(pkgs))
    ok &= expect_fail("missing file", text, "missing or empty")

    # 2. empty artifact
    pkgs = make_good_set()
    pkgs[f"BlurCue-{REVISION[:7]}-windows-x64-setup.exe"] = b""
    code, text = run_gate(pkgs, GOOD_SMOKES, good_evidence(pkgs))
    ok &= expect_fail("empty artifact", text, "missing or empty")

    # 3. hash mismatch
    pkgs = make_good_set()
    bad = entry_for(f"BlurCue-{REVISION[:7]}-linux-x86_64.AppImage", b"different")
    bad["path"] = f"dist/BlurCue-{REVISION[:7]}-linux-x86_64.AppImage"
    pkgs["linux-x86_64-entry.json"] = json.dumps(bad).encode()
    code, text = run_gate(pkgs, GOOD_SMOKES, good_evidence(pkgs))
    ok &= expect_fail("hash mismatch", text, "sha256 mismatch")

    # 4. failing smoke receipt
    pkgs = make_good_set()
    smokes = dict(GOOD_SMOKES)
    smokes["receipt-macos-arm64.json"] = smoke_receipt("macos-arm64", selfcheck="fail")
    code, text = run_gate(pkgs, smokes, good_evidence(pkgs))
    ok &= expect_fail("failing smoke", text, "selfcheck")

    # 5. missing hardware evidence entirely
    pkgs = make_good_set()
    code, text = run_gate(pkgs, GOOD_SMOKES, {})
    ok &= expect_fail("missing hardware evidence", text, "no real-device report")

    # 6. consistent passing set with all three final receipts
    pkgs = make_good_set()
    code, text = run_gate(pkgs, GOOD_SMOKES, good_evidence(pkgs))
    if code != 0:
        print("  [self-test] passing set rejected:")
        for line in text.splitlines():
            print("    ", line)
        ok = False

    # 7. ancestor-evidence rejection: a fully valid receipt pinned to an
    #    ancestor revision must NOT qualify the candidate.
    pkgs = make_good_set()
    ev = good_evidence(pkgs)
    for plat in PLATFORMS:
        d = json.loads(ev[f"{plat}.json"])
        d["revision"] = ANCESTOR
        ev[f"{plat}.json"] = json.dumps(d)
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("ancestor evidence", text, "not the exact candidate revision")

    # 8. missing-field rejection: drop device_profile from one receipt
    pkgs = make_good_set()
    ev = good_evidence(pkgs)
    d = json.loads(ev["windows-x64.json"])
    del d["device_profile"]
    ev["windows-x64.json"] = json.dumps(d)
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("missing device_profile", text, "device_profile missing")

    # 9. CPU-only execution rejection: execution_proof entries name CPU only
    pkgs = make_good_set()
    cpu_detector = {
        "provider": "CPUExecutionProvider",
        "model_sha256": DETECTOR_SHA,
        "fixture": {"name": "cfr30_silent.mp4", "sha256": FIXTURE_SHA},
        "runs": [{"what": "batch-one full-frame call", "latency_ms": 41.0}],
        "execution_proof": {
            "method": "node-assignment",
            "entries": [{"graph": "rfdetr-nano", "node": "Conv_1", "provider": "CPUExecutionProvider"}],
        },
    }
    ev = good_evidence(pkgs, per_platform={p: {"detector": cpu_detector} for p in PLATFORMS})
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("CPU-only execution", text, "CPU-only execution is rejected")

    # 10. skipped GUI rejection
    pkgs = make_good_set()
    ev = good_evidence(pkgs)
    d = json.loads(ev["linux-x86_64.json"])
    d["gui_evidence"] = {"artifact": "", "captured": False, "note": "skipped: no display"}
    ev["linux-x86_64.json"] = json.dumps(d)
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("skipped GUI", text, "skipped GUI is rejected")

    # 11. wrong-installer rejection: receipt binds a different package hash
    pkgs = make_good_set()
    ev = good_evidence(pkgs)
    d = json.loads(ev["windows-x64.json"])
    d["package"]["sha256"] = "e" * 64
    ev["windows-x64.json"] = json.dumps(d)
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("wrong installer", text, "wrong or missing installer binding")

    # 12. stale receipt rejection: revision that is neither candidate nor ancestor
    pkgs = make_good_set()
    ev = good_evidence(pkgs)
    d = json.loads(ev["macos-arm64.json"])
    d["revision"] = STALE
    ev["macos-arm64.json"] = json.dumps(d)
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("stale receipt", text, "not the exact candidate revision")

    # 13. duplicate receipt rejection: two receipts for the same platform
    pkgs = make_good_set()
    ev = good_evidence(pkgs)
    ev["windows-x64.duplicate.json"] = ev["windows-x64.json"]
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("duplicate receipt", text, "duplicate")

    # 14. auxiliary/diagnostic report mistaken as final: a bare
    #     platform/revision/pass record (the old, weak shape) placed in the
    #     final-evidence directory must be rejected…
    pkgs = make_good_set()
    ev = {f"{p}.json": json.dumps({"platform": p, "revision": REVISION, "status": "pass"}) for p in PLATFORMS}
    code, text = run_gate(pkgs, GOOD_SMOKES, ev)
    ok &= expect_fail("bare record as final", text, "schema_version")

    # 15. …and a diagnostic report parked in the diagnostics directory must
    #     never satisfy the gate either.
    pkgs = make_good_set()
    diagnostics = {f"{p}.json": json.dumps({"platform": p, "revision": REVISION, "status": "pass", "kind": "diagnostic"}) for p in PLATFORMS}
    code, text = run_gate(pkgs, GOOD_SMOKES, {}, diagnostics=diagnostics)
    ok &= expect_fail("diagnostics dir ignored", text, "no real-device report")

    # 16. smoke receipts without the resolved detector model digest are rejected
    pkgs = make_good_set()
    smokes = dict(GOOD_SMOKES)
    r = json.loads(smokes["receipt-windows-x64.json"])
    del r["model_sha256"]
    smokes["receipt-windows-x64.json"] = json.dumps(r)
    code, text = run_gate(pkgs, smokes, good_evidence(pkgs))
    ok &= expect_fail("smoke without model digest", text, "model_sha256")

    if ok:
        print("aggregate gate self-test passed (all failure modes caught, positive set accepted)")
        return 0
    print("aggregate gate self-test FAILED")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", help="candidate revision (full SHA)")
    ap.add_argument("--packages-dir", default="packages")
    ap.add_argument("--smokes-dir", default="smokes")
    ap.add_argument(
        "--evidence-dir",
        default="hardware-evidence",
        help="directory holding FINAL hardware receipts (schema v2)",
    )
    ap.add_argument(
        "--diagnostics-dir",
        default="hardware-diagnostics",
        help="directory holding diagnostic/auxiliary JSON; never accepted as final",
    )
    ap.add_argument("--fixtures-dir", default="tests/fixtures", help="candidate checkout fixtures root")
    ap.add_argument("--summary-out", default="gate/validation-summary.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.revision:
        ap.error("--revision is required unless --self-test")

    reasons: list[str] = []
    summary: dict = {
        "revision": args.revision,
        "packages": {},
        "smokes": {},
        "hardware": {},
        "gate": "unknown",
    }

    pkg_dir = Path(args.packages_dir)
    smoke_dir = Path(args.smokes_dir)

    # ---- packages ------------------------------------------------------
    entries = {}
    package_name_by_platform: dict[str, str] = {}
    package_hash_by_platform: dict[str, str] = {}
    for entry_file in pkg_dir.glob("*-entry.json"):
        try:
            e = json.loads(entry_file.read_text())
        except json.JSONDecodeError as err:
            reasons.append(f"package manifest {entry_file.name}: invalid JSON ({err})")
            continue
        entries[e["platform"]] = e
    for plat in PLATFORMS:
        e = entries.get(plat)
        if not e:
            reasons.append(f"packages: no manifest entry for {plat}")
            summary["packages"][plat] = "missing"
            continue
        # Resolve by NAME under the packages dir: CI download paths differ
        # from the staging paths recorded at build time.
        p = pkg_dir / Path(e.get("path", e.get("name", ""))).name
        if not p.exists() or p.stat().st_size == 0:
            reasons.append(f"packages: {e.get('name')} missing or empty")
            summary["packages"][plat] = "missing-or-empty"
            continue
        if e.get("name") and e["name"] != p.name:
            reasons.append(f"packages: manifest name {e['name']} != file {p.name}")
        # hash re-verification against the manifest entry
        import hashlib

        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != e.get("sha256"):
            reasons.append(f"packages: {p.name} sha256 mismatch")
            summary["packages"][plat] = "hash-mismatch"
            continue
        if args.revision[:7] not in p.name:
            reasons.append(f"packages: {p.name} does not embed candidate revision")
        summary["packages"][plat] = {"name": p.name, "sha256": h, "bytes": p.stat().st_size}
        package_name_by_platform[plat] = p.name
        package_hash_by_platform[plat] = h
        print(f"  [ok] package {p.name} ({p.stat().st_size} bytes)")

    # ---- smokes --------------------------------------------------------
    smoke_model_sha: dict[str, str | None] = {}
    for plat in PLATFORMS:
        # receipts all land in smokes/ (merge-multiple); identify platform by content
        candidates = list(smoke_dir.glob("receipt*.json"))
        matched = None
        for c in candidates:
            try:
                data = json.loads(c.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if data.get("platform") == plat:
                matched = data
                break
        if not matched:
            reasons.append(f"smokes: no receipt for {plat}")
            summary["smokes"][plat] = "missing"
            continue
        if matched.get("selfcheck") != "pass":
            reasons.append(f"smokes: {plat} selfcheck={matched.get('selfcheck')!r} != 'pass'")
            summary["smokes"][plat] = matched.get("selfcheck")
            continue
        model_sha = matched.get("model_sha256")
        if not isinstance(model_sha, str) or not model_sha:
            reasons.append(f"smokes: {plat} receipt missing model_sha256 (resolved detector model digest)")
            summary["smokes"][plat] = "missing-model-digest"
            continue
        smoke_model_sha[plat] = model_sha
        if not matched.get("revision"):
            reasons.append(f"smokes: {plat} receipt missing revision")
            summary["smokes"][plat] = "missing-revision"
            continue
        if matched["revision"][:7] != args.revision[:7]:
            reasons.append(f"smokes: {plat} receipt revision {matched['revision']} != candidate")
        if plat == "linux-x86_64" and matched.get("launch_mode") == "extract-fallback":
            reasons.append(
                "smokes: linux AppImage ran via extract-fallback; the normal FUSE mount "
                "path was not exercised (needs a FUSE-capable host)"
            )
            summary["smokes"][plat] = "extract-fallback"
            continue
        summary["smokes"][plat] = "pass"
        print(f"  [ok] smoke receipt {plat}: pass")

    # ---- FINAL hardware receipts ---------------------------------------
    # Only files in the dedicated evidence dir are candidates for final
    # results; anything in the diagnostics dir is ignored by construction
    # (see --diagnostics-dir). Each final receipt must fully validate (v2
    # schema) and be pinned to the exact candidate revision.
    ev_dir = Path(args.evidence_dir)
    receipts: dict[str, list] = {}
    fixture_digests = _fixture_digests(Path(args.fixtures_dir))
    if ev_dir.exists():
        for f in sorted(ev_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text())
            except json.JSONDecodeError as err:
                reasons.append(f"hardware: {f.name} invalid JSON ({err})")
                continue
            plat = d.get("platform") if isinstance(d, dict) else None
            if plat not in PLATFORMS:
                reasons.append(
                    f"hardware: {f.name} names unknown/missing platform {plat!r} "
                    f"(expected one of {', '.join(PLATFORMS)})"
                )
                summary["hardware"][f.stem] = "unknown-platform"
                continue
            receipts.setdefault(plat, []).append((f.name, d))
    for plat in PLATFORMS:
        group = receipts.get(plat, [])
        if not group:
            reasons.append(f"hardware: no real-device report for {plat} — candidate unqualified")
            summary["hardware"][plat] = "missing"
            continue
        if len(group) > 1:
            names = ", ".join(n for n, _ in group)
            reasons.append(
                f"hardware: {plat} has {len(group)} receipts ({names}); exactly one "
                "final receipt per platform is required (stale duplicates rejected)"
            )
            summary["hardware"][plat] = "duplicate"
            continue
        fname, d = group[0]
        sub = validate_final_receipt(
            d,
            platform=plat,
            candidate_revision=args.revision,
            package_sha256=package_hash_by_platform.get(plat),
            package_name=package_name_by_platform.get(plat),
            fixture_digests=fixture_digests,
            smoke_model_sha256=smoke_model_sha.get(plat),
        )
        if sub:
            reasons.extend(sub)
            summary["hardware"][plat] = "invalid"
        else:
            summary["hardware"][plat] = "pass"
            print(f"  [ok] final hardware receipt {plat} ({fname})")

    # ---- verdict --------------------------------------------------------
    out = Path(args.summary_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if reasons:
        summary["gate"] = "failed"
        out.write_text(json.dumps(summary, indent=2))
        return fail_list(reasons)
    summary["gate"] = "pass"
    out.write_text(json.dumps(summary, indent=2))
    print("GATE: PASSED — same revision: packages verified, smokes passed, final hardware receipts joined")
    return 0


if __name__ == "__main__":
    sys.exit(main())
