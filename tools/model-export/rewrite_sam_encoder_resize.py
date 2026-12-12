#!/usr/bin/env python3
"""Rewrite the EfficientViT-SAM-L0 encoder's bicubic neck upsamples for CoreML.

Development-only tool (never the product inference path). Input is the
publisher's encoder, pinned byte-exact:

- Source: https://huggingface.co/mit-han-lab/efficientvit-sam @ b6151036baca14445eeec84fe854ff862a1a407c
  (onnx/l0_encoder.onnx, sha256
   7a37ebd16e65c31253416e33897e7e6b07699127765d538e99ecbfaa3ad1e727)

Why: the neck upsamples three feature maps to the 64x64 embedding grid with
`Resize(mode=cubic, coordinate_transformation_mode=half_pixel,
cubic_coeff_a=-0.75, exclude_outside=0)` and data-dependent output sizes.
The CoreML EP has no bicubic resize, so those nodes fall back to the CPU EP
and split the graph: ~110 of ~115 ms per encode on Apple silicon.

The rewrite is exact, not an approximation. For an integer factor `s` with
half_pixel coordinates every output phase uses the same four Keys taps at
fixed offsets, and the edge clamp equals replicate padding. Each resize
becomes:

    Reshape [-1, 1, h, w]
    -> replicate-pad 2 px on H and W (Slice + Concat)
    -> Conv with a fixed [s*s, 1, 5, 5] kernel (one output channel per phase)
    -> DepthToSpace(blocksize=s, mode=DCR)
    -> Reshape [-1, C, h*s, w*s]

A scale-1 resize (64 -> 64) is an identity and is removed. The now-dead
size-computing subgraphs are pruned. The graph interface (`input_image`
[1,3,512,512] -> `image_embeddings` [1,256,64,64]) is unchanged.

The script refuses inputs whose digest differs from the pinned one, checks
the rewritten graph against the original on CPU (fails above 1e-4 max abs
difference), and prints the output's size and SHA-256 for `pack.toml`.

Usage (needs `onnx` and `onnxruntime`):

    python3 tools/model-export/rewrite_sam_encoder_resize.py \
        upstream/l0_encoder.onnx out/l0_encoder.onnx
"""

import argparse
import hashlib
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

UPSTREAM_SHA256 = "7a37ebd16e65c31253416e33897e7e6b07699127765d538e99ecbfaa3ad1e727"
EMBED_GRID = 64
CUBIC_A = -0.75
PARITY_TOL = 1e-4
NOTICE = (
    "Modified by BlurCue from mit-han-lab/efficientvit-sam "
    "(b6151036baca14445eeec84fe854ff862a1a407c, onnx/l0_encoder.onnx): the "
    "neck's bicubic Resize nodes are replaced by an exact replicate-pad + "
    "fixed Conv + DepthToSpace equivalent; the identity resize is removed. "
    "Weights are unchanged. Licensed under Apache-2.0."
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keys_weights(t):
    """Keys cubic weights for the taps at floor-1, floor, floor+1, floor+2."""

    def k(x):
        x = abs(x)
        if x <= 1:
            return (CUBIC_A + 2) * x**3 - (CUBIC_A + 3) * x**2 + 1
        if x < 2:
            return CUBIC_A * x**3 - 5 * CUBIC_A * x**2 + 8 * CUBIC_A * x - 4 * CUBIC_A
        return 0.0

    return [k(t + 1), k(t), k(1 - t), k(2 - t)]


def phase_kernel_1d(s):
    """[phase, tap] weights over source offsets -2..2 for factor `s`."""
    w = np.zeros((s, 5), np.float32)
    for p in range(s):
        d = (p + 0.5) / s - 0.5  # half_pixel source coordinate minus the anchor
        f = int(np.floor(d))
        t = d - f
        for j, c in enumerate(keys_weights(t)):
            w[p, (f - 1 + j) + 2] = c
    return w


def is_target_resize(node):
    if node.op_type != "Resize":
        return False
    # ONNX Resize defaults for attributes the exporter left implicit.
    attrs = {"coordinate_transformation_mode": b"half_pixel", "cubic_coeff_a": -0.75, "exclude_outside": 0}
    attrs.update({a.name: helper.get_attribute_value(a) for a in node.attribute})
    if attrs.get("mode") != b"cubic":
        return False
    expected = {
        "coordinate_transformation_mode": b"half_pixel",
        "cubic_coeff_a": CUBIC_A,
        "exclude_outside": 0,
    }
    for key, want in expected.items():
        got = attrs.get(key)
        if isinstance(want, float):
            ok = got is not None and abs(got - want) < 1e-6
        else:
            ok = got == want
        if not ok:
            raise SystemExit(f"{node.name}: unsupported {key}={got!r} (want {want!r})")
    return True


def rewrite(model):
    g = model.graph
    inferred = shape_inference.infer_shapes(model)
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in inferred.graph.value_info
    }
    new_nodes, rename, rewritten, dropped = [], {}, 0, 0
    for n in g.node:
        if not is_target_resize(n):
            new_nodes.append(n)
            continue
        x, out = n.input[0], n.output[0]
        _, ch, h, w = shapes[x]
        if h != w or EMBED_GRID % h:
            raise SystemExit(f"{n.name}: unsupported input {h}x{w}")
        s = EMBED_GRID // h
        if s == 1:
            rename[out] = x
            dropped += 1
            continue
        prefix = n.name.replace("/", "_")

        def nm(t, prefix=prefix):
            return f"{prefix}_{t}"

        k1 = phase_kernel_1d(s)
        k2 = np.einsum("ai,bj->abij", k1, k1).reshape(s * s, 1, 5, 5).astype(np.float32)
        consts = {
            "w": k2,
            "shp_in": np.array([-1, 1, h, w], np.int64),
            "shp_out": np.array([-1, ch, h * s, w * s], np.int64),
            "s0": np.array([0], np.int64),
            "s1": np.array([1], np.int64),
            "sm1": np.array([-1], np.int64),
            "big": np.array([1 << 30], np.int64),
            "ax2": np.array([2], np.int64),
            "ax3": np.array([3], np.int64),
        }
        g.initializer.extend(numpy_helper.from_array(v, nm(k)) for k, v in consts.items())
        new_nodes.append(helper.make_node("Reshape", [x, nm("shp_in")], [nm("r")]))
        cur = nm("r")
        for ax in ("ax2", "ax3"):
            first, last, padded = nm(f"{ax}_first"), nm(f"{ax}_last"), nm(f"{ax}_pad")
            new_nodes.append(helper.make_node("Slice", [cur, nm("s0"), nm("s1"), nm(ax)], [first]))
            new_nodes.append(helper.make_node("Slice", [cur, nm("sm1"), nm("big"), nm(ax)], [last]))
            new_nodes.append(
                helper.make_node("Concat", [first, first, cur, last, last], [padded], axis=int(ax[-1]))
            )
            cur = padded
        # Explicit pads/strides/dilations/group: the CoreML EP rejects a Conv
        # that leaves them implicit.
        new_nodes.append(
            helper.make_node(
                "Conv", [cur, nm("w")], [nm("conv")],
                kernel_shape=[5, 5], pads=[0, 0, 0, 0], strides=[1, 1], dilations=[1, 1], group=1,
            )
        )
        new_nodes.append(helper.make_node("DepthToSpace", [nm("conv")], [nm("d2s")], blocksize=s, mode="DCR"))
        new_nodes.append(helper.make_node("Reshape", [nm("d2s"), nm("shp_out")], [out]))
        rewritten += 1

    for n in new_nodes:
        for i, v in enumerate(n.input):
            if v in rename:
                n.input[i] = rename[v]
    del g.node[:]
    g.node.extend(new_nodes)

    # Prune the old size-computing subgraphs and their constants.
    while True:
        used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        keep = [n for n in g.node if any(o in used for o in n.output)]
        if len(keep) == len(g.node):
            break
        del g.node[:]
        g.node.extend(keep)
    used = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)

    if rewritten != 2 or dropped != 1:
        raise SystemExit(f"expected 2 rewritten + 1 identity resize, got {rewritten} + {dropped}")
    helper.set_model_props(model, {"blurcue_modification": NOTICE})
    return rewritten, dropped


def check_parity(src, dst):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    a = ort.InferenceSession(src, opts, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        x = rng.standard_normal((1, 3, 512, 512)).astype(np.float32)
        ya = a.run(None, {"input_image": x})[0]
        yb = b.run(None, {"input_image": x})[0]
        worst = max(worst, float(np.abs(ya - yb).max()))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="upstream l0_encoder.onnx (pinned digest)")
    ap.add_argument("dst", help="output path")
    args = ap.parse_args(argv)

    got = sha256(args.src)
    if got != UPSTREAM_SHA256:
        raise SystemExit(f"{args.src}: sha256 {got} is not the pinned upstream {UPSTREAM_SHA256}")
    model = onnx.load(args.src)
    before = len(model.graph.node)
    rewritten, dropped = rewrite(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.dst)

    worst = check_parity(args.src, args.dst)
    if worst > PARITY_TOL:
        raise SystemExit(f"parity FAILED: max |diff| {worst:.3e} > {PARITY_TOL}")
    with open(args.dst, "rb") as f:
        size = len(f.read())
    print(f"rewrote {rewritten} cubic resizes, dropped {dropped} identity resize")
    print(f"nodes {before} -> {len(model.graph.node)}; parity max |diff| {worst:.3e}")
    print(f"bytes = {size}")
    print(f"sha256 = {sha256(args.dst)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
