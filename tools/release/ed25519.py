#!/usr/bin/env python3
"""Pure-Python ed25519 (RFC 8032) for BlurCue release signing.

The release signer must run on a CLEAN checkout with no pip installs, so
this module implements ed25519 directly from RFC 8032 using only the
standard library. It signs the model catalog and release manifests; the
Rust desktop verifies with `ed25519_dalek` (cross-verified by
`crates/blurcue-engine/tests/signing_roundtrip.rs`).

Speed note: pure-Python scalar multiplication is intentionally slow
(~1 s per signature) and irrelevant here — the signed documents are a few
kilobytes and signing happens once per release, offline.

CLI:
    python3 tools/release/ed25519.py keygen --seed-out FILE --pub-out FILE
    python3 tools/release/ed25519.py pubkey --seed-file FILE            [--pub-out FILE]
    python3 tools/release/ed25519.py sign   --seed-file FILE --msg-file FILE [--sig-out FILE]
    python3 tools/release/ed25519.py verify --pub-file FILE --msg-file FILE --sig-file FILE
    python3 tools/release/ed25519.py selftest

`keygen` creates the seed with `secrets` (OS CSPRNG). The seed file is the
PRIVATE credential: keep it outside the repository, mode 0600. Only the
public key is ever committed or shipped.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import sys

# --- RFC 8032 parameters -----------------------------------------------------

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = (-121665 * pow(121666, P - 2, P)) % P

def recover_x(y: int, sign: int) -> int:
    """x = sign(x) * sqrt((y^2 - 1) / (d*y^2 + 1)) mod p."""
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        if sign == 0:
            return 0
        return None
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = x * pow(2, (P - 1) // 4, P) % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign:
        x = P - x
    return x


G_Y = (4 * pow(5, P - 2, P)) % P
G_X = recover_x(G_Y, 0)


def point_add(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    x3 = (x1 * y2 + y1 * x2) * pow(1 + D * x1 * x2 * y1 * y2, P - 2, P) % P
    y3 = (y1 * y2 + x1 * x2) * pow(1 - D * x1 * x2 * y1 * y2, P - 2, P) % P
    return (x3, y3)


def point_mul(s, p):
    q = (0, 1)
    while s > 0:
        if s & 1:
            q = point_add(q, p)
        p = point_add(p, p)
        s >>= 1
    return q


def point_equal(p1, p2):
    return (p1[0] * p2[1] - p2[0] * p1[1]) % P == 0


def point_compress(p):
    x, y = p
    return ((y | ((x & 1) << 255))).to_bytes(32, "little")


def point_decompress(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = recover_x(y, sign)
    if x is None:
        return None
    return (x, y)


def sha512_int(data: bytes) -> int:
    return int.from_bytes(hashlib.sha512(data).digest(), "little")


def secret_expand(seed: bytes) -> tuple[bytes, int]:
    if len(seed) != 32:
        raise ValueError("ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return h[32:], a


def secret_prefix(seed: bytes) -> bytes:
    return secret_expand(seed)[0]


def public_key(seed: bytes) -> bytes:
    _, a = secret_expand(seed)
    return point_compress(point_mul(a, (G_X, G_Y)))


def sign(seed: bytes, msg: bytes) -> bytes:
    prefix, a = secret_expand(seed)
    pk = point_compress(point_mul(a, (G_X, G_Y)))
    r = sha512_int(prefix + msg)
    r_encoded = point_compress(point_mul(r % L, (G_X, G_Y)))
    h = sha512_int(r_encoded + pk + msg)
    k = h % L
    s = (r + k * a) % L
    return r_encoded + s.to_bytes(32, "little")


def verify(pk: bytes, msg: bytes, signature: bytes) -> bool:
    if len(signature) != 64 or len(pk) != 32:
        return False
    a = point_decompress(pk)
    if a is None:
        return False
    r = point_decompress(signature[:32])
    if r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    h = sha512_int(signature[:32] + pk + msg)
    k = h % L
    left = point_mul(s, (G_X, G_Y))
    right = point_add(r, point_mul(k, a))
    return point_equal(left, right)


# --- CLI ---------------------------------------------------------------------


def _read_seed(path: str) -> bytes:
    with open(path, "rb") as f:
        raw = f.read().strip()
    try:
        seed = bytes.fromhex(raw.decode())
    except ValueError:
        seed = raw
    if len(seed) != 32:
        raise SystemExit(f"{path}: seed must be 32 bytes (hex or raw)")
    return seed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BlurCue ed25519 signing tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    kg = sub.add_parser("keygen", help="generate a seed + public key")
    kg.add_argument("--seed-out", required=True)
    kg.add_argument("--pub-out", required=True)

    pk = sub.add_parser("pubkey", help="derive the public key from a seed")
    pk.add_argument("--seed-file", required=True)
    pk.add_argument("--pub-out")

    sg = sub.add_parser("sign", help="sign a message file (64-byte signature)")
    sg.add_argument("--seed-file", required=True)
    sg.add_argument("--msg-file", required=True)
    sg.add_argument("--sig-out")

    vf = sub.add_parser("verify", help="verify a message file against a signature")
    vf.add_argument("--pub-file", required=True)
    vf.add_argument("--msg-file", required=True)
    vf.add_argument("--sig-file", required=True)

    sub.add_parser("selftest", help="run RFC 8032 test vectors")

    args = ap.parse_args(argv)

    if args.cmd == "keygen":
        seed = secrets.token_bytes(32)
        with open(os.open(args.seed_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(seed.hex().encode() + b"\n")
        pub = public_key(seed)
        with open(args.pub_out, "wb") as f:
            f.write(pub.hex().encode() + b"\n")
        print(f"seed written to {args.seed_out} (0600)")
        print(f"public key: {pub.hex()}")
        return 0

    if args.cmd == "pubkey":
        pub = public_key(_read_seed(args.seed_file))
        if args.pub_out:
            with open(args.pub_out, "wb") as f:
                f.write(pub.hex().encode() + b"\n")
        else:
            print(pub.hex())
        return 0

    if args.cmd == "sign":
        with open(args.msg_file, "rb") as f:
            msg = f.read()
        sig = sign(_read_seed(args.seed_file), msg)
        if args.sig_out:
            with open(args.sig_out, "wb") as f:
                f.write(sig.hex().encode() + b"\n")
        else:
            print(sig.hex())
        return 0

    if args.cmd == "verify":
        with open(args.msg_file, "rb") as f:
            msg = f.read()
        with open(args.pub_file, "rb") as f:
            pub = bytes.fromhex(f.read().strip().decode())
        with open(args.sig_file, "rb") as f:
            sig = bytes.fromhex(f.read().strip().decode())
        ok = verify(pub, msg, sig)
        print("verify: OK" if ok else "verify: FAILED")
        return 0 if ok else 1

    if args.cmd == "selftest":
        return selftest()

    ap.error("unknown command")
    return 2


def selftest() -> int:
    # RFC 8032 §7.1 TEST 1 (empty message).
    seed1 = bytes.fromhex(
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
    )
    pub1 = bytes.fromhex(
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    )
    sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert public_key(seed1) == pub1, "TEST 1 public key mismatch"
    got = sign(seed1, b"")
    assert got == sig1, f"TEST 1 signature mismatch: {got.hex()}"
    assert verify(pub1, b"", sig1), "TEST 1 verify failed"
    assert not verify(pub1, b"x", sig1), "TEST 1 tampered message verified (BUG)"

    # RFC 8032 §7.1 TEST 2 (1 byte 0x72).
    seed2 = bytes.fromhex(
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"
    )
    pub2 = bytes.fromhex(
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
    )
    msg2 = bytes([0x72])
    sig2 = bytes.fromhex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    )
    assert public_key(seed2) == pub2, "TEST 2 public key mismatch"
    assert sign(seed2, msg2) == sig2, "TEST 2 signature mismatch"
    assert verify(pub2, msg2, sig2), "TEST 2 verify failed"
    bad = bytearray(sig2)
    bad[0] ^= 1
    assert not verify(pub2, msg2, bytes(bad)), "TEST 2 tampered signature verified (BUG)"
    print("ed25519 selftest: RFC 8032 vectors OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
