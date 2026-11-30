#!/usr/bin/env python3
"""License & GPL compliance audit for staged BlurCue packages.

Runs on macOS (.app bundle), Windows (stage-windows + GPU dirs), and Linux
(AppDir / extracted AppImage) to enforce:
  1. Zero GPL FFmpeg artifacts (no x264, x265, or *gpl* files).
  2. Compiled-in binary inspection of every bundled FFmpeg shared library
     (libavcodec / libavformat / libavutil / libswscale / libswresample):
     - must NOT contain `--enable-gpl`, `--enable-nonfree`, or non-LGPL
       `GPL version 2`/`GPL version 3` license strings;
     - libavcodec MUST exist and contain an `LGPL version` license string.
  3. Required license & notice files are present and non-empty (Apache-2.0
     LICENSE, FFmpeg LGPLv2.1 license, IBM Plex OFL-1.1, OpenH264 BSD-2-Clause,
     and NOTICE.txt).
  4. When a GPU runtime license directory is checked, every bundled NVIDIA
     wheel subdirectory contains at least one non-empty license file.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tempfile

FORBIDDEN_NAME_RE = re.compile(r"(x264|x265|(?<!l)gpl)", re.IGNORECASE)
FFMPEG_LIB_RE = re.compile(
    r"^(?:lib)?(avcodec|avformat|avutil|swscale|swresample)([-.\d]*)\.(dylib|so(\.\d+)*|dll)$",
    re.IGNORECASE,
)
NON_LGPL_RE = re.compile(rb"(?<!L)GPL version [23]")
LGPL_RE = re.compile(rb"LGPL version (?:2\.1|3)")


def iter_files(roots: list[pathlib.Path]) -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"audit root missing: {root}")
        for path in root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                files.append(path)
    return files


def audit_bundle(
    scan_roots: list[pathlib.Path],
    license_dir: pathlib.Path | None = None,
    require_files: list[str] | None = None,
    gpu_licenses_dir: pathlib.Path | None = None,
) -> list[str]:
    errors: list[str] = []
    files = iter_files(scan_roots)

    # 1. Forbidden GPL filenames.
    for f in files:
        if FORBIDDEN_NAME_RE.search(f.name):
            errors.append(f"forbidden GPL artifact filename: {f}")

    # 2. Binary inspection of bundled FFmpeg shared libraries.
    ffmpeg_libs = [f for f in files if FFMPEG_LIB_RE.match(f.name)]
    found_avcodec = False
    for lib in ffmpeg_libs:
        data = lib.read_bytes()
        if b"--enable-gpl" in data:
            errors.append(f"FFmpeg library compiled with --enable-gpl: {lib}")
        if b"--enable-nonfree" in data:
            errors.append(f"FFmpeg library compiled with --enable-nonfree: {lib}")
        if NON_LGPL_RE.search(data):
            errors.append(f"FFmpeg library carries non-LGPL GPL license string: {lib}")
        if "avcodec" in lib.name.lower():
            found_avcodec = True
            if not LGPL_RE.search(data):
                errors.append(
                    f"libavcodec missing expected LGPL version string: {lib}"
                )

    if not found_avcodec:
        errors.append(
            "no bundled libavcodec shared library found under scan roots "
            f"({', '.join(str(r) for r in scan_roots)})"
        )

    # 3. Required license & notice files.
    if license_dir is not None:
        if not license_dir.is_dir():
            errors.append(f"license directory missing: {license_dir}")
        else:
            for rel in require_files or []:
                target = license_dir / rel
                if not target.is_file() or target.stat().st_size == 0:
                    errors.append(f"required license/notice file missing or empty: {target}")

    # 4. NVIDIA CUDA/cuDNN wheel license check.
    if gpu_licenses_dir is not None:
        if not gpu_licenses_dir.is_dir():
            errors.append(f"GPU licenses directory missing: {gpu_licenses_dir}")
        else:
            wheel_dirs = [d for d in gpu_licenses_dir.iterdir() if d.is_dir()]
            if not wheel_dirs:
                errors.append(f"no per-wheel license directories found in {gpu_licenses_dir}")
            for wd in wheel_dirs:
                lic_files = [
                    p
                    for p in wd.rglob("*")
                    if p.is_file() and p.stat().st_size > 0
                ]
                if not lic_files:
                    errors.append(f"GPU wheel license directory is empty: {wd}")

    return errors


def self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)

        # Case 1: clean LGPL bundle passes.
        clean = root / "clean"
        (clean / "lib").mkdir(parents=True)
        (clean / "licenses").mkdir(parents=True)
        (clean / "lib" / "libavcodec.61.dylib").write_bytes(
            b"\x00--disable-gpl\x00libavcodec license: LGPL version 2.1 or later\x00"
        )
        for name in ("LICENSE", "COPYING.LGPLv2.1", "NOTICE.txt"):
            (clean / "licenses" / name).write_text("ok\n")
        errs = audit_bundle(
            [clean],
            license_dir=clean / "licenses",
            require_files=["LICENSE", "COPYING.LGPLv2.1", "NOTICE.txt"],
        )
        assert not errs, f"expected clean pass, got: {errs}"

        # Case 2: GPL-compiled libavcodec without x264 filename still fails.
        gpl = root / "gpl"
        (gpl / "lib").mkdir(parents=True)
        (gpl / "lib" / "libavcodec.62.dylib").write_bytes(
            b"\x00--enable-gpl\x00libavcodec license: GPL version 3 or later\x00"
        )
        errs = audit_bundle([gpl])
        assert any("--enable-gpl" in e for e in errs), errs
        assert any("non-LGPL GPL" in e for e in errs), errs

        # Case 3: x264 filename fails.
        x264 = root / "x264"
        x264.mkdir()
        (x264 / "libavcodec.61.so").write_bytes(b"LGPL version 2.1 or later")
        (x264 / "libx264.165.dylib").write_bytes(b"stub")
        errs = audit_bundle([x264])
        assert any("forbidden GPL artifact" in e for e in errs), errs

        # Case 4: empty GPU wheel license dir fails.
        gpu = root / "gpu"
        (gpu / "nvidia_cublas.dist-info").mkdir(parents=True)
        errs = audit_bundle([clean], gpu_licenses_dir=gpu)
        assert any("wheel license directory is empty" in e for e in errs), errs

    print("audit_bundle_licenses self-test OK")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run built-in unit checks and exit",
    )
    parser.add_argument(
        "--scan",
        action="append",
        default=[],
        help="directory to scan for GPL artifacts and FFmpeg libraries (repeatable)",
    )
    parser.add_argument(
        "--license-dir",
        type=pathlib.Path,
        default=None,
        help="directory containing required license/notice files",
    )
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        help="relative filename required under --license-dir (repeatable)",
    )
    parser.add_argument(
        "--gpu-licenses-dir",
        type=pathlib.Path,
        default=None,
        help="directory containing per-wheel GPU license subdirectories",
    )
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if not args.scan:
        parser.error("at least one --scan directory is required")

    errors = audit_bundle(
        [pathlib.Path(s) for s in args.scan],
        license_dir=args.license_dir,
        require_files=args.require,
        gpu_licenses_dir=args.gpu_licenses_dir,
    )
    if errors:
        print("LICENSE AUDIT FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"License audit clean ({len(args.scan)} root(s), "
        f"LGPL FFmpeg verified, required notices present)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
