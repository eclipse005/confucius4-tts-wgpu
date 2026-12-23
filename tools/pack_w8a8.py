"""Pack the dense linear weights of the FP32 bundle into grouped W8A8.

Two checkpoints are rewritten into `dst`:

* `t2s_model.safetensors`: the 96 T2S GPT2 block linear matrices
  (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj` per layer).
* `s2a_model.safetensors` (from the torch `.pt` checkpoint): the 13 DiT
  block dense matrices (`attention.wqkv`, `attention.wo`, `feed_forward.w1`,
  `feed_forward.w3`, `feed_forward.w2`, `skip_in_linear`) plus the global
  dense projections (`input_embed.mu_projection`, `input_embed.proj`,
  `skip_linear`, `conv1`, `res_projection`, `final_layer.linear`,
  `encoder_proj`, `length_regulator.content_in_proj`).

Embeddings, biases, norms, modulation/time linears, WaveNet / length-regulator
convolutions and every config/tokenizer file stay byte-for-byte FP32.

Layout (matches the WGSL kernels):
  codes  [tiles, ng, 16, 16, 4]  int8   (n/16 tiles, ceil(k/64) groups;
                                          j=0..15 k-quads, c=0..15 columns in
                                          tile, t=0..3 k in quad)
  scales [tiles, ng, 16]         f32    one scale per output column and group
Symmetric quantization: scale = max_abs / 127, codes round ties away from
zero. k is zero-padded up to a multiple of 64 when needed.

Run from the Rust project root:
    python tools/pack_w8a8.py [src_dir] [dst_dir]     # models/fp32 -> models/w8a8
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

GROUP = 64
TILE = 16
QUAD = 4
PREFIX = "__c4_w8a8"
MANIFEST = f"{PREFIX}.manifest"
LAYOUT = "n16-k64-j16-c16-i8le"
VERSION = 1
# S2A bumped to 2 when the WaveNet convolutions joined the packed set.
S2A_VERSION = 2

GPT_SUFFIXES = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)

S2A_DIT_BLOCKS = 13
S2A_BLOCK_SUFFIXES = (
    "attention.wqkv.weight",
    "attention.wo.weight",
    "feed_forward.w1.weight",
    "feed_forward.w3.weight",
    "feed_forward.w2.weight",
    "skip_in_linear.weight",
)
S2A_GLOBAL_NAMES = (
    "decoder.estimator.input_embed.mu_projection.weight",
    "decoder.estimator.input_embed.proj.weight",
    "decoder.estimator.skip_linear.weight",
    "decoder.estimator.conv1.weight",
    "decoder.estimator.res_projection.weight",
    "decoder.estimator.final_layer.linear.weight",
    "encoder_proj.weight",
    "length_regulator.content_in_proj.weight",
)
# WaveNet weight-normed convolutions packed as time-major [tap, cin, cout] int8
# codes with per-(tap, tile, group, column) scales. `cond_layer` runs at m=1
# and stays FP32.
S2A_WN_LAYERS = 8
S2A_WN_HIDDEN = 512
S2A_WN_KERNEL = 5


def s2a_conv_names(layers: int = S2A_WN_LAYERS) -> list[str]:
    names = [f"decoder.estimator.wavenet.in_layers.{i}.conv" for i in range(layers)]
    names += [f"decoder.estimator.wavenet.res_skip_layers.{i}.conv" for i in range(layers)]
    return names


def gpt_names(layers: int = 24) -> list[str]:
    return [f"transformer.h.{i}.{s}" for i in range(layers) for s in GPT_SUFFIXES]


def s2a_names(blocks: int = S2A_DIT_BLOCKS) -> list[str]:
    names = [
        f"decoder.estimator.transformer_blocks.{i}.{s}"
        for i in range(blocks)
        for s in S2A_BLOCK_SUFFIXES
    ]
    return names + list(S2A_GLOBAL_NAMES)


def quantize(w: torch.Tensor, name: str):
    """Quantize a `[k, n]` weight matrix (rows = input channels, cols = output)."""
    assert w.dim() == 2, name
    k, n = w.shape
    assert n % TILE == 0, (name, k, n)
    ng = (k + GROUP - 1) // GROUP
    kpad = ng * GROUP
    if kpad != k:
        w = torch.cat([w, torch.zeros(kpad - k, n, dtype=w.dtype)], dim=0)
    arr = w.float().reshape(ng, GROUP, n)
    max_abs = arr.abs().amax(dim=1)  # [ng, n]
    scale = torch.where(
        max_abs == 0,
        torch.ones_like(max_abs),
        (max_abs / 127.0).clamp_min(torch.finfo(torch.float32).tiny),
    )
    y = arr / scale[:, None, :]
    q = torch.sign(y) * torch.floor(torch.abs(y) + 0.5)
    q = q.clamp(-127.0, 127.0).to(torch.int8)
    deq = q.float() * scale[:, None, :]
    err = (arr - deq).abs()
    stats = {
        "name": name,
        "shape": [k, n],
        "max_abs": float(arr.abs().max()),
        "max_err": float(err.max()),
        "rmse": float(err.pow(2).mean().sqrt()),
        "rel_l2": float((err.pow(2).sum() / arr.pow(2).sum().clamp_min(1e-30)).sqrt()),
    }
    # [ng, j, t, tiles, c] -> [tiles, ng, j, c, t]
    tiles = n // TILE
    codes = (
        q.reshape(ng, GROUP // QUAD, QUAD, tiles, TILE)
        .permute(3, 0, 1, 4, 2)
        .contiguous()
    )
    scales = scale.reshape(ng, tiles, TILE).permute(1, 0, 2).contiguous()
    return codes, scales, stats


def quantize_conv(w: torch.Tensor, name: str):
    """Quantize a time-major conv weight `[ks, cin, cout]` (rows = input groups)."""
    assert w.dim() == 3, name
    ks, cin, cout = w.shape
    assert cout % TILE == 0, (name, ks, cin, cout)
    ng = (cin + GROUP - 1) // GROUP
    cpad = ng * GROUP
    if cpad != cin:
        w = torch.cat([w, torch.zeros(ks, cpad - cin, cout, dtype=w.dtype)], dim=1)
    arr = w.float().reshape(ks, ng, GROUP, cout)
    max_abs = arr.abs().amax(dim=2)  # [ks, ng, cout]
    scale = torch.where(
        max_abs == 0,
        torch.ones_like(max_abs),
        (max_abs / 127.0).clamp_min(torch.finfo(torch.float32).tiny),
    )
    y = arr / scale[:, :, None, :]
    q = torch.sign(y) * torch.floor(torch.abs(y) + 0.5)
    q = q.clamp(-127.0, 127.0).to(torch.int8)
    deq = q.float() * scale[:, :, None, :]
    err = (arr - deq).abs()
    stats = {
        "name": name,
        "shape": [ks, cin, cout],
        "max_abs": float(arr.abs().max()),
        "max_err": float(err.max()),
        "rmse": float(err.pow(2).mean().sqrt()),
        "rel_l2": float((err.pow(2).sum() / arr.pow(2).sum().clamp_min(1e-30)).sqrt()),
    }
    tiles = cout // TILE
    # [ks, ng, j, t, tiles, c] -> [ks, tiles, ng, j, c, t]
    codes = (
        q.reshape(ks, ng, GROUP // QUAD, QUAD, tiles, TILE)
        .permute(0, 4, 1, 2, 5, 3)
        .contiguous()
    )
    scales = scale.reshape(ks, ng, tiles, TILE).permute(0, 2, 1, 3).contiguous()
    return codes, scales, stats


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Fold torch `weight_norm` (dim=0): `w = g * v / ||v||` per output channel."""
    out = v.shape[0]
    flat = v.reshape(out, -1).float()
    norm = flat.pow(2).sum(dim=1).sqrt()
    scale = g.reshape(out).float() / norm
    return (v.float() * scale.reshape(out, *([1] * (v.dim() - 1)))).contiguous()


def manifest_bytes(
    fmt: str,
    names: list[str],
    policy: str,
    version: int,
    convs: list[str] | None = None,
) -> torch.Tensor:
    manifest = json.dumps(
        {
            "format": fmt,
            "version": version,
            "layout": LAYOUT,
            "matrices": len(names),
            "group": GROUP,
            "tile": TILE,
            "quad": QUAD,
            "policy": policy,
            "weights": names,
            "convs": convs or [],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return torch.tensor(list(manifest), dtype=torch.uint8)


def pack_t2s(src: Path, dst: Path) -> list[dict]:
    tensors = load_file(str(src / "t2s_model.safetensors"), device="cpu")
    names = gpt_names()
    out = {}
    report = []
    for name in names:
        assert name in tensors, f"missing GPT weight {name}"
    for name, tensor in tensors.items():
        if name in names:
            codes, scales, stats = quantize(tensor, name)
            out[f"{PREFIX}.{name}.codes"] = codes
            out[f"{PREFIX}.{name}.scales"] = scales
            report.append(stats)
        else:
            out[name] = tensor.contiguous()
    out[MANIFEST] = manifest_bytes(
        "confucius4-t2s-w8a8",
        names,
        "t2s-gpt-linear weight-only int8; activations dynamic per-row/group; everything else f32",
        VERSION,
    )
    save_file(out, str(dst / "t2s_model.safetensors"), metadata={"format": "pt"})
    return report


def pack_s2a(src: Path, dst: Path) -> list[dict]:
    state = torch.load(str(src / "s2a_model.pt"), map_location="cpu", weights_only=True)
    names = s2a_names()
    convs = s2a_conv_names()
    out = {}
    report = []
    for name in names:
        assert name in state, f"missing S2A weight {name}"
    for name in convs:
        for suffix in ("weight_g", "weight_v"):
            assert f"{name}.{suffix}" in state, f"missing S2A conv weight {name}.{suffix}"
    consumed = set()
    # Dense linears: checkpoint layout [n, k] (or [n, k, 1]) -> kernel [k, n].
    for name in names:
        w = state[name]
        if w.dim() == 3:
            assert w.shape[2] == 1, (name, tuple(w.shape))
            w = w[:, :, 0]
        codes, scales, stats = quantize(w.t().contiguous(), name)
        out[f"{PREFIX}.{name}.codes"] = codes
        out[f"{PREFIX}.{name}.scales"] = scales
        report.append(stats)
    # WaveNet convs: fold weight_norm to [cout, cin, ks] -> kernel [ks, cin, cout].
    for name in convs:
        g = state[f"{name}.weight_g"]
        v = state[f"{name}.weight_v"]
        folded = fold_weight_norm(g, v)  # [cout, cin, ks]
        w = folded.permute(2, 1, 0).contiguous()  # [ks, cin, cout]
        codes, scales, stats = quantize_conv(w, name)
        out[f"{PREFIX}.{name}.weight.codes"] = codes
        out[f"{PREFIX}.{name}.weight.scales"] = scales
        report.append(stats)
        consumed.add(f"{name}.weight_g")
        consumed.add(f"{name}.weight_v")
    for name, tensor in state.items():
        if name in names or name in consumed:
            continue
        out[name] = tensor.contiguous()
    out[MANIFEST] = manifest_bytes(
        "confucius4-s2a-w8a8",
        names,
        "s2a-dit dense linear and wavenet conv weight-only int8; activations dynamic per-row/group; everything else f32",
        S2A_VERSION,
        convs,
    )
    save_file(out, str(dst / "s2a_model.safetensors"), metadata={"format": "pt"})
    return report


def summarize(report: list[dict]) -> dict:
    return {
        "matrices": len(report),
        "max_abs": max(r["max_abs"] for r in report),
        "max_abs_error": max(r["max_err"] for r in report),
        "max_rel_l2": max(r["rel_l2"] for r in report),
        "weights": report,
    }


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models/fp32")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("models/w8a8")
    if src.resolve() == dst.resolve():
        raise SystemExit("src and dst must differ; packing overwrites the checkpoint files")
    dst.mkdir(parents=True, exist_ok=True)

    t2s = summarize(pack_t2s(src, dst))
    s2a = summarize(pack_s2a(src, dst))

    for item in sorted(src.iterdir()):
        if item.is_dir() or item.name in ("t2s_model.safetensors", "s2a_model.pt"):
            continue
        target = dst / item.name
        if not target.exists() or target.stat().st_size != item.stat().st_size:
            shutil.copy2(item, target)

    summary = {
        "src": str(src),
        "dst": str(dst),
        "format": "confucius4-w8a8-bundle",
        "version": VERSION,
        "s2a_version": S2A_VERSION,
        "layout": LAYOUT,
        "t2s": t2s,
        "s2a": s2a,
    }
    (dst / "w8a8_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"packed {t2s['matrices']} T2S GPT matrices (max_rel_l2={t2s['max_rel_l2']:.4g}) and "
        f"{s2a['matrices']} S2A dense+conv matrices (max_rel_l2={s2a['max_rel_l2']:.4g}) in {dst}"
    )
    print(f"report: {dst / 'w8a8_report.json'}")


if __name__ == "__main__":
    main()
