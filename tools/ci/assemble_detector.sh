#!/usr/bin/env bash
# Reassemble the pinned RF-DETR Nano detector from committed chunks and
# verify its SHA-256 digest. The assembled file is not tracked by git; this
# script is run locally before model-dependent tests and by CI.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/../.."

expected="b724d1bff02165258e7e875ff4fbbec2761541662fcf69b37e95318e4693fc77"
out="models/detection/rfdetr-nano.onnx"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

if [ -f "$out" ]; then
  actual="$(sha256 "$out")"
  if [ "$actual" = "$expected" ]; then
    echo "detector already assembled and verified: $out"
    exit 0
  fi
  echo "existing $out has wrong digest ($actual); reassembling" >&2
  rm -f "$out"
fi

parts=(models/detection/rfdetr-nano.onnx.part*)
if [ "${#parts[@]}" -lt 2 ]; then
  echo "FATAL: committed model chunks missing" >&2
  exit 1
fi

cat "${parts[@]}" > "$out"
actual="$(sha256 "$out")"
if [ "$actual" != "$expected" ]; then
  echo "FATAL: reassembled detector digest mismatch: $actual (expected $expected)" >&2
  rm -f "$out"
  exit 1
fi
echo "assembled $out (sha256 $actual)"
