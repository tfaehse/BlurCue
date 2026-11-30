#!/usr/bin/env python3
"""Export UETrack-S or UETrack-B (RGB-only) to ONNX for BlurCue Desktop.

Development-only tool (never the product inference path). Runs against the
pinned upstream reference source and the pinned checkpoint:

- Reference source: https://github.com/kangben258/UETrack @ fd13b0eaf16d51536008295f3b27807c69eaad50
- Checkpoint: https://huggingface.co/kangben258/UETrack @ a3fd3ff67b8974fff725fb3ac2c40751db215860
  (uetrack/checkpoints/uetrack_small.tar, sha256
   95ab5b37e4d89dfec985b5e1144a61ade27636702d37995f90a2af8c8208e473; the tar
   contains the serialized module directory SULIGHT_ep0498; re-tar/zip that
   directory as SULIGHT_ep0498/* for torch.load, or pass the directory and the
   script builds the zip itself)

The exported graph captures exactly one tracker step:

    inputs:
      template      float32 [1, 3, 112, 112]  RGB 0..1, ImageNet-normalized
      search        float32 [1, 3, 224, 224]  RGB 0..1, ImageNet-normalized
      template_anno float32 [1, 4]            xywh of the target inside the
                                              template crop, normalized [0,1]
    outputs:
      pred_box      float32 [1, 4]  cxcywh inside the search crop, [0,1]
      conf_score    float32 [1, 1]  center-head score at the chosen cell
                                    (after the Hann window)
      score_map     float32 [1, 1, 14, 14]  windowed center score map

Everything outside the graph stays in Rust: square-crop extraction with
constant border padding (upstream `sample_target`), the /255 + ImageNet
normalization, and the inverse geometry mapping pred_box back to frame
coordinates (upstream `map_box_back` / `clip_box`).

Modifications vs upstream inference:
  1. RGB-only input. The released config duplicates the RGB image into a
     6-channel input (`MULTI_MODAL_VISION`). Merging the patch-embed conv
     weights to `w[:, 0:3] + w[:, 3:6]` and feeding the image once is
     mathematically exact for that duplication, not an approximation.
  2. The text prompt is fixed: with `USE_NLP=False` upstream always runs the
     CLIP text encoder on zero tokens and feeds the projected result as a
     constant token. We precompute that token once and bake it into the graph
     as an initializer (`text_src`).
  3. `task_index` is the constant 0 (upstream's index for general RGB
     tracking tasks: LaSoT/GOT-10k/TrackingNet/...).
  4. The Hann window and center-head decode (`cal_bbox`) run inside the
     graph; upstream applies the same window before the same decode.

Usage (uv venv with torch/timm/einops/easydict/onnx/onnxruntime/opencv/
tensorboard):
    python tools/model-export/export_uetrack_onnx.py \
        --uetrack-src ~/Developer/uetrack-src \
        --checkpoint ~/Downloads/uetrack-hf/extracted/SULIGHT_ep0498 \
        --out-dir ~/Downloads/uetrack-export-out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Upstream environment shims. Installed BEFORE importing/loading anything so
# no code path reaches the network, CUDA, or the generated local settings
# module the training checkpoint pickled.
# ---------------------------------------------------------------------------

class ClipTextShell(nn.Module):
    """Minimal OpenAI CLIP ViT-L/14 text-encoder shell.

    Parameter names and forward semantics match OpenAI CLIP so the pinned
    checkpoint's embedded `text_encoder.clip.*` weights load into it
    (strict=False covers the unused visual tower). The checkpoint carries the
    full text tower, so nothing is downloaded.
    """

    WIDTH, LAYERS, HEADS, VOCAB, CTX, EMBED = 768, 12, 12, 49408, 77, 768

    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(self.VOCAB, self.WIDTH)
        self.positional_embedding = nn.Parameter(torch.empty(self.CTX, self.WIDTH))

        def make_block() -> nn.ModuleDict:
            block = nn.ModuleDict(
                {
                    "attn": nn.MultiheadAttention(self.WIDTH, self.HEADS),
                    "ln_1": nn.LayerNorm(self.WIDTH),
                    "mlp": nn.ModuleDict(
                        {
                            "c_fc": nn.Linear(self.WIDTH, self.WIDTH * 4),
                            "c_proj": nn.Linear(self.WIDTH * 4, self.WIDTH),
                        }
                    ),
                    "ln_2": nn.LayerNorm(self.WIDTH),
                }
            )
            block.forward = types.MethodType(  # type: ignore[method-assign]
                _resblock_forward, block
            )
            return block

        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(
            [make_block() for _ in range(self.LAYERS)]
        )
        self.transformer.forward = types.MethodType(  # type: ignore[method-assign]
            _transformer_forward, self.transformer
        )
        self.ln_final = nn.LayerNorm(self.WIDTH)
        self.text_projection = nn.Parameter(torch.empty(self.WIDTH, self.EMBED))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    @property
    def dtype(self) -> torch.dtype:  # matches upstream TextEncoder usage
        return torch.float32

    def build_attention_mask(self) -> torch.Tensor:
        # Causal mask, as in OpenAI CLIP.
        mask = torch.empty(self.CTX, self.CTX)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(text)
        x = x + self.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.transformer(x, attn_mask=self.build_attention_mask().to(x.dtype))
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


def _resblock_forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    # OpenAI ResidualAttentionBlock forward.
    h = self.ln_1(x)
    x = x + self.attn(h, h, h, need_weights=False, attn_mask=attn_mask)[0]
    activate = getattr(self.mlp, "activation", torch.nn.functional.gelu)
    x = x + self.mlp.c_proj(activate(self.mlp.c_fc(self.ln_2(x))))
    return x


def _transformer_forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    for block in self.resblocks:
        x = block(x, attn_mask)
    return x


class _EnvironmentSettings:
    """Pickle stub for the generated local settings module."""


class _Settings:
    """Pickle stub for lib.train.admin.settings.Settings."""


class _StatValue:
    """Pickle stub for lib.train.admin.stats.StatValue."""


class _AverageMeter:
    """Pickle stub for lib.train.admin.stats.AverageMeter."""


def install_shims() -> None:
    """Install network-free shims for `clip`, distributed init, and the
    machine-generated `lib.train.admin.local` module baked into the
    checkpoint pickle."""
    clip_stub = types.ModuleType("clip")
    clip_stub.load = lambda *a, **k: (ClipTextShell(), None)  # type: ignore[attr-defined]
    clip_stub.tokenize = lambda s: torch.zeros(1, 77, dtype=torch.long)  # type: ignore[attr-defined]
    sys.modules.setdefault("clip", clip_stub)

    import lib.utils.misc as uetrack_misc

    uetrack_misc.is_main_process = lambda: False  # no pretrained backbones fetched

    local = types.ModuleType("lib.train.admin.local")
    local.EnvironmentSettings = _EnvironmentSettings  # type: ignore[attr-defined]
    sys.modules["lib.train.admin.local"] = local
    settings_mod = types.ModuleType("lib.train.admin.settings")
    settings_mod.Settings = _Settings  # type: ignore[attr-defined]
    sys.modules["lib.train.admin.settings"] = settings_mod
    stats_mod = types.ModuleType("lib.train.admin.stats")
    stats_mod.StatValue = _StatValue  # type: ignore[attr-defined]
    stats_mod.AverageMeter = _AverageMeter  # type: ignore[attr-defined]
    sys.modules["lib.train.admin.stats"] = stats_mod


# ---------------------------------------------------------------------------
# Upstream model construction
# ---------------------------------------------------------------------------

def build_upstream_model(src: Path, variant: str) -> tuple[nn.Module, object]:
    sys.path.insert(0, str(src))
    install_shims()
    from lib.config.uetrack.config import cfg, update_config_from_file
    from lib.models.uetrack.uetrack import build_uetrack_inference

    update_config_from_file(str(src / "experiments" / "uetrack" / f"uetrack_{variant}.yaml"))
    cfg.TRAIN.TEACHER_PATH = ""
    cfg.TRAIN.ENCODER_OPEN = []
    model = build_uetrack_inference(cfg)
    model.eval()
    return model, cfg


def torch_checkpoint_path(checkpoint: Path, tmp_dir: Path) -> Path:
    """torch.load needs a zip file; accept a directory and zip it."""
    if checkpoint.is_file():
        return checkpoint
    out = tmp_dir / f"{checkpoint.name}.pt"
    if not out.exists():
        print(f"[ckpt] zipping {checkpoint.name} -> {out.name}")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
            for path in sorted(checkpoint.rglob("*")):
                if path.is_dir():
                    continue
                info = zipfile.ZipInfo(
                    str(path.relative_to(checkpoint.parent)), date_time=(2026, 1, 1, 0, 0, 0)
                )
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o644 << 16
                zf.writestr(info, path.read_bytes())
    return out


def load_checkpoint(model: nn.Module, checkpoint: Path, tmp_dir: Path) -> None:
    path = torch_checkpoint_path(checkpoint, tmp_dir)
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    state = payload["net"] if isinstance(payload, dict) and "net" in payload else payload
    if not isinstance(state, dict) or not state:
        state = state.state_dict()

    checksum_before = sum(p.detach().float().abs().sum().item() for p in model.parameters())
    missing, unexpected = model.load_state_dict(state, strict=False)
    checksum_after = sum(p.detach().float().abs().sum().item() for p in model.parameters())
    print(f"[ckpt] |W|_1: {checksum_before:.4e} -> {checksum_after:.4e}")
    if abs(checksum_after - checksum_before) < 1e-3:
        raise RuntimeError("checkpoint load changed no weights")
    print(f"[ckpt] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    for k in list(missing)[:10]:
        print(f"[ckpt]   missing: {k}")
    for k in list(unexpected)[:10]:
        print(f"[ckpt]   unexpected: {k}")
    critical_missing = [
        k
        for k in missing
        if not k.startswith(("text_encoder.clip.", "interface_text_proj"))
    ]
    if critical_missing:
        raise RuntimeError(
            f"checkpoint did not cover required weights: {critical_missing[:10]}"
        )


def to_rgb_only(model: nn.Module) -> None:
    """Convert the 6-channel patch embed to an exact 3-channel form.

    Upstream duplicates the RGB image across both halves of the input, so
    conv6(cat(v, v)) == conv3(w[:, :3] + w[:, 3:])(v) exactly.
    """
    patch_embed = model.encoder.body.patch_embed
    weight = patch_embed.proj.weight
    if weight.shape[1] == 3:
        print("[rgb] patch embed already 3-channel")
        return
    assert weight.shape[1] == 6, f"unexpected patch embed in-channels {weight.shape[1]}"
    merged = weight[:, 0:3] + weight[:, 3:6]
    patch_embed.proj = torch.nn.Conv2d(
        3,
        weight.shape[0],
        kernel_size=patch_embed.proj.kernel_size,
        stride=patch_embed.proj.stride,
        padding=patch_embed.proj.padding,
        bias=patch_embed.proj.bias is not None,
    )
    with torch.no_grad():
        patch_embed.proj.weight.copy_(merged)
    print(f"[rgb] merged 6-channel patch embed -> 3-channel {tuple(merged.shape)}")


# ---------------------------------------------------------------------------
# Export wrapper: one tracker step, Hann window + center decode in-graph
# ---------------------------------------------------------------------------

def hann_window(size: int) -> torch.Tensor:
    """Upstream hann2d(centered=True) for a square window."""
    w = 0.5 * (1 - torch.cos((2 * math.pi / (size + 1)) * torch.arange(1, size + 1).float()))
    return w.reshape(1, 1, -1, 1) * w.reshape(1, 1, 1, -1)


class TrackerStep(nn.Module):
    """One UETrack-S tracker step with fixed template/search sizes."""

    def __init__(self, net: nn.Module, template_size: int, search_size: int,
                 stride: int, window: bool, text_src: torch.Tensor) -> None:
        super().__init__()
        self.net = net
        self.fx = search_size // stride
        if window:
            self.register_buffer("hann", hann_window(self.fx))
        else:
            self.register_buffer("hann", torch.ones(1, 1, self.fx, self.fx))
        # Constant prompt token (upstream: CLIP(empty) -> interface proj).
        self.register_buffer("text_src", text_src.detach().clone())
        self.task_index = torch.zeros(1, dtype=torch.long)

    def forward(
        self,
        template: torch.Tensor,  # (1,3,Tz,Tz) normalized RGB
        search: torch.Tensor,    # (1,3,Tx,Tx) normalized RGB
        template_anno: torch.Tensor,  # (1,4) xywh normalized in template crop
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_opt, _feature_list, _aligned = self.net.forward_encoder(
            [template], [search], [template_anno],
            self.text_src, self.task_index,
        )
        out = self.net.forward_decoder(feature=enc_opt)
        score_map = out["score_map"] * self.hann
        bbox, conf = self.net.decoder.cal_bbox(
            score_map, out["size_map"], out["offset_map"], return_score=True
        )
        # Constant output shapes (reshape to literals; the scores' batch dim
        # would otherwise stay symbolic in the exported graph).
        return (
            bbox.reshape(1, 4),
            conf.reshape(1, 1),
            score_map.reshape(1, 1, self.fx, self.fx),
        )


# ---------------------------------------------------------------------------
# Parity + fixtures + graph audit
# ---------------------------------------------------------------------------

def imagenet_norm(rgb01: np.ndarray) -> torch.Tensor:
    """HWC RGB [0,1] -> normalized NCHW tensor, matching upstream Preprocessor."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    out = (rgb01 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(out.astype(np.float32))).permute(2, 0, 1).unsqueeze(0)


def sample_target(image: np.ndarray, box: list[float], factor: float,
                  out_sz: int) -> tuple[np.ndarray, float]:
    """Upstream lib/test/tracker/utils.py sample_target (constant padding)."""
    x, y, w, h = box
    crop_sz = math.ceil(math.sqrt(w * h) * factor)
    x1 = round(x + 0.5 * w - crop_sz * 0.5)
    y1 = round(y + 0.5 * h - crop_sz * 0.5)
    x2, y2 = x1 + crop_sz, y1 + crop_sz
    x1_pad, y1_pad = max(0, -x1), max(0, -y1)
    x2_pad = max(x2 - image.shape[1] + 1, 0)
    y2_pad = max(y2 - image.shape[0] + 1, 0)
    crop = image[y1 + y1_pad:y2 - y2_pad, x1 + x1_pad:x2 - x2_pad, :]
    padded = np.pad(
        crop, ((y1_pad, y2_pad), (x1_pad, x2_pad), (0, 0)), mode="constant"
    ).astype(np.float32) / 255.0
    resize_factor = out_sz / crop_sz
    if padded.shape[0] != out_sz or padded.shape[1] != out_sz:
        import cv2

        padded = cv2.resize(padded, (out_sz, out_sz))
    return padded, resize_factor


def transform_image_to_crop(box: np.ndarray, crop_box: np.ndarray,
                            resize_factor: float, crop_sz: int) -> np.ndarray:
    """Upstream transform_image_to_crop with normalize=True (xywh)."""
    extract_center = crop_box[0:2] + 0.5 * crop_box[2:4]
    box_center = box[0:2] + 0.5 * box[2:4]
    out_center = (crop_sz - 1) / 2 + (box_center - extract_center) * resize_factor
    out_wh = box[2:4] * resize_factor
    out = np.concatenate([out_center - 0.5 * out_wh, out_wh])
    return out / (crop_sz - 1)


def parity_check(step: TrackerStep, out_dir: Path, graph_path: Path) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(graph_path),
                                providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261109)
    results = []

    # Synthetic cases: a textured background with a distinct moving target,
    # including edge-touching and tiny targets.
    base = rng.random((480, 640, 3), dtype=np.float32) * 0.4
    target = np.zeros((120, 120, 3), dtype=np.float32) + 0.9
    target[:, 0:10] = 0.1
    target[0:10, :] = 0.1
    cases = [
        ((200.0, 150.0, 64.0, 48.0), (18.0, -12.0)),   # centered
        ((560.0, 20.0, 60.0, 40.0), (-14.0, 6.0)),     # touching right/top edge
        ((4.0, 300.0, 24.0, 20.0), (4.0, 5.0)),        # tiny, near left edge
        ((300.0, 260.0, 120.0, 90.0), (-25.0, 18.0)),  # large
    ]
    for i, (box, (dx, dy)) in enumerate(cases):
        frame = base.copy()
        x, y, w, h = [int(v) for v in box]
        frame[y:y + h, x:x + w] = target[:h, :w]
        tmpl, rf_t = sample_target(frame, list(box), 2.0, 112)
        anno = transform_image_to_crop(
            np.array(box, dtype=np.float32),
            np.array(box, dtype=np.float32), rf_t, 112,
        )
        anno_t = torch.from_numpy(anno.astype(np.float32).reshape(1, 4))
        tmpl_t = imagenet_norm(tmpl)

        nx, ny = x + int(dx), y + int(dy)
        frame2 = base.copy()
        frame2[ny:ny + h, nx:nx + w] = target[:h, :w]
        # search crop extracted around the PREVIOUS state (upstream semantics)
        srch, rf_s = sample_target(frame2, list(box), 4.0, 224)
        srch_t = imagenet_norm(srch)

        with torch.no_grad():
            bbox_t, conf_t, smap_t = step(tmpl_t, srch_t, anno_t)
        bbox_t = bbox_t.numpy()

        feeds = {
            "template": tmpl_t.numpy(),
            "search": srch_t.numpy(),
            "template_anno": anno_t.numpy(),
        }
        outs = sess.run(None, feeds)
        bbox_o, conf_o, smap_o = outs[0], outs[1], outs[2]

        box_err = float(np.abs(bbox_t - bbox_o).max())
        conf_err = float(np.abs(conf_t.numpy() - conf_o).max())
        smap_err = float(np.abs(smap_t.numpy() - smap_o).max())
        results.append(
            {"case": i, "box_err": box_err, "conf_err": conf_err, "smap_err": smap_err}
        )
        print(
            f"[parity] case {i}: box_err={box_err:.2e} conf_err={conf_err:.2e} "
            f"smap_err={smap_err:.2e}"
        )

        # Reference tensors for the Rust golden tests.
        np.savez_compressed(
            out_dir / f"reference_case{i}.npz",
            template=feeds["template"],
            search=feeds["search"],
            template_anno=feeds["template_anno"],
            pred_box=bbox_t,
            conf_score=conf_t.numpy(),
            score_map=smap_t.numpy(),
            frame_shape=np.array(frame2.shape, dtype=np.int64),
            search_box=np.array(box, dtype=np.float64),
            resize_factor=np.float64(rf_s),
        )

    tol_ok = all(
        r["box_err"] < 5e-4 and r["conf_err"] < 5e-4 and r["smap_err"] < 5e-4
        for r in results
    )
    print(f"[parity] overall: {'PASS' if tol_ok else 'FAIL'}")
    return {"cases": results,
            "tolerances": {"box": 5e-4, "conf": 5e-4, "score_map": 5e-4},
            "pass": tol_ok}


def graph_audit(out_dir: Path, graph_path: Path) -> dict:
    import onnx

    model = onnx.load(str(graph_path))
    g = model.graph
    domains = {d.domain or "ai.onnx": d.version for d in model.opset_import}
    op_types: dict[str, int] = {}
    nonstandard: list[str] = []
    for node in g.node:
        op_types[node.op_type] = op_types.get(node.op_type, 0) + 1
        if node.domain not in ("", "ai.onnx"):
            nonstandard.append(f"{node.op_type}({node.domain})")

    string_blobs = [
        s.decode("utf-8", "replace")
        for init in g.initializer
        if init.data_type == onnx.TensorProto.STRING
        for s in init.string_data
    ]

    def shape_of(t) -> dict:
        tt = t.type.tensor_type
        dims = [
            d.dim_value if d.HasField("dim_value") else d.dim_param
            for d in tt.shape.dim
        ] if tt.HasField("shape") else []
        return {"dtype": onnx.TensorProto.DataType.Name(tt.elem_type), "shape": dims}

    report = {
        "ir_version": model.ir_version,
        "producer": model.producer_name,
        "producer_version": model.producer_version,
        "opsets": domains,
        "node_count": len(g.node),
        "op_types": dict(sorted(op_types.items(), key=lambda kv: -kv[1])),
        "nonstandard_nodes": nonstandard,
        "local_functions": len(model.functions),
        "metadata_props": [p.key for p in model.metadata_props],
        "string_initializers": string_blobs,
        "inputs": {t.name: shape_of(t) for t in g.input},
        "outputs": {t.name: shape_of(t) for t in g.output},
    }
    path = graph_path
    report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["bytes"] = path.stat().st_size
    (out_dir / "graph_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[audit] nodes={report['node_count']} opsets={report['opsets']} "
          f"functions={report['local_functions']} sha256={report['sha256'][:16]}…")
    if nonstandard or model.functions or string_blobs:
        print(f"[audit] FLAG nonstandard={nonstandard[:5]} strings={string_blobs[:5]}")
    else:
        print("[audit] clean: standard-domain nodes only, no local functions, "
              "no string payloads")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Export UETrack-S RGB-only ONNX")
    ap.add_argument("--uetrack-src", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True,
                    help="extracted SULIGHT_ep0498 module directory or .pt zip")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--variant", choices=("small", "base"), default="small")
    args = ap.parse_args()
    base_variant = args.variant == "base"
    digest = ("1d34778a41c553e3a5e17829d33df4a644f7c948b054a64f46e02fa99558b901"
              if base_variant else "95ab5b37e4d89dfec985b5e1144a61ade27636702d37995f90a2af8c8208e473")
    if base_variant:
        with args.checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Expected the pinned upstream Base checkpoint archive")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)

    model, cfg = build_upstream_model(args.uetrack_src, args.variant)
    load_checkpoint(model, args.checkpoint, args.out_dir)
    if base_variant:
        # OpenAI CLIP uses QuickGELU. Keep the historical Small export reproducible.
        for block in model.text_encoder.clip.transformer.resblocks:
            block.mlp.activation = QuickGELU()
    to_rgb_only(model)

    # Constant prompt token: upstream USE_NLP=False -> CLIP(zeros) -> proj.
    with torch.no_grad():
        zero_tokens = torch.zeros(1, 77, dtype=torch.long)
        text_src = model.forward_textencoder_inference(text_data=zero_tokens)
    print(f"[text] baked prompt token shape {tuple(text_src.shape)} "
          f"norm={text_src.norm().item():.4f}")

    step = TrackerStep(
        model,
        template_size=cfg.DATA.TEMPLATE.SIZE,
        search_size=cfg.DATA.SEARCH.SIZE,
        stride=cfg.MODEL.ENCODER.STRIDE,
        window=cfg.TEST.WINDOW,
        text_src=text_src,
    )
    step.eval()

    template = torch.randn(1, 3, cfg.DATA.TEMPLATE.SIZE, cfg.DATA.TEMPLATE.SIZE)
    search = torch.randn(1, 3, cfg.DATA.SEARCH.SIZE, cfg.DATA.SEARCH.SIZE)
    anno = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    with torch.no_grad():
        bbox, conf, smap = step(template, search, anno)
    print(f"[export] warm forward ok: bbox={bbox.tolist()} "
          f"conf={conf.item():.4f} score_map={tuple(smap.shape)}")

    onnx_path = args.out_dir / ("uetrack_b.onnx" if base_variant else "uetrack_s.onnx")
    torch.onnx.export(
        step,
        (template, search, anno),
        str(onnx_path),
        input_names=["template", "search", "template_anno"],
        output_names=["pred_box", "conf_score", "score_map"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[export] wrote {onnx_path}")

    parity = parity_check(step, args.out_dir, onnx_path)
    audit = graph_audit(args.out_dir, onnx_path)

    if not parity["pass"] or audit["nonstandard_nodes"] or audit["local_functions"]:
        raise RuntimeError("Graph validation failed")
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "source_revision": "fd13b0eaf16d51536008295f3b27807c69eaad50",
        "config": f"experiments/uetrack/uetrack_{args.variant}.yaml",
        "opset": args.opset,
        "rgb_only_patch_embed": "w[:, 0:3] + w[:, 3:6] (exact for upstream RGB duplication)",
        "text_src": "constant CLIP(zeros) token baked as initializer",
        "task_index": 0,
        "parity": parity,
        "graph": audit,
    }
    (args.out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] summary -> {args.out_dir / 'export_summary.json'}")


if __name__ == "__main__":
    main()
