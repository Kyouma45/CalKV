"""December item 2, optimized re-measurement (user-confirmed 2026-12-01): decode-time helpers for the real compressed-KV
path (amtr/decode.py).

FusedCalKV: CalKV's readout (NoStateComp.readout, the same math) as one module per layer, compiled with torch.compile
(CUDA-graph "reduce-overhead" mode where available, plain Inductor fusion otherwise). The per-head networks are already
batched across heads (einsums over the head axis); the gain comes from fusing ~25 small kernels per layer and removing
the per-step launch overhead. Branches on data (n == 0 heads) are precomputed at compression time.

LoRA at decode time (M3a): DecodeLoRA is applied at every decode step (all new tokens are decode positions) and never
during the prompt prefill; or MERGED: W' = W + B A for q / k / v / o, held as a second weight copy and swapped in for
decode steps only (the prompt prefill stays exact; the extra copy is reported as memory).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FusedCalKV(nn.Module):
    def __init__(self, bank, scale: float):
        super().__init__()
        self.bank, self.scale = bank, float(scale)

    def forward(self, q_dec, q_r_dec, o_X, lse_X, empty, nn_, kbar, vbar):
        b = self.bank
        B, Hq, Tq, d = q_dec.shape
        Hkv = kbar.shape[1]
        G = Hq // Hkv
        q_hat = F.normalize(q_dec.float(), dim=-1)
        kq = kbar[:, :, None, None].expand(B, Hkv, G, Tq, d)
        vq = vbar[:, :, None, None].expand(B, Hkv, G, Tq, d)
        rv = vq * torch.rsqrt(vq.square().mean(-1, keepdim=True) + 1e-6)
        rk = kq * torch.rsqrt(kq.square().mean(-1, keepdim=True) + 1e-6)
        x = torch.cat([q_hat.view(B, Hkv, G, Tq, d), rv, rk], -1)
        h = F.silu(torch.einsum("hid,bhgtd->bhgti", b.w1, x) + b.b1[None, :, None, None])
        corr = torch.einsum("hdi,bhgti->bhgtd", b.w2, h) + b.b2[None, :, None, None]
        oE = (vq + corr).reshape(B, Hq, Tq, d)
        sbar = self.scale * torch.einsum("bhgtd,bhd->bhgt", q_r_dec.float().view(B, Hkv, G, Tq, d), kbar).reshape(B, Hq, Tq)
        logn = torch.log(nn_).repeat_interleave(G)[None, :, None].expand(B, Hq, Tq)
        zf = torch.cat([q_hat, logn[..., None], sbar[..., None]], -1)
        hz = F.silu(torch.einsum("hid,bhtd->bhti", b.z_w1, zf) + b.z_b1[None, :, None])
        zeta = logn + sbar + torch.einsum("hi,bhti->bht", b.z_w2, hz) + b.z_b2[None, :, None]
        lam = torch.sigmoid(lse_X.float() - zeta)
        lam = torch.where(empty, torch.ones_like(lam), lam)
        return lam[..., None] * o_X.float() + (1 - lam[..., None]) * oE


def compile_module(m: nn.Module, mode: str):
    """mode: 'reduce-overhead' (CUDA graphs), 'default' (Inductor fusion only) or 'none'."""
    if mode == "none":
        return m
    # One compiled forward serves every layer; registration 5 §5's skip-protected readout gives the layers different
    # head-subset sizes and the batch sweep adds batch / token shapes, so the same code is specialised many times
    # (dozens of shapes). Torch's default limit (8 per function) would hard-fail with fullgraph=True; recompiling is
    # only extra compile time, never a change in the math.
    import torch._dynamo as dy
    for name, need in (("recompile_limit", 1024), ("cache_size_limit", 1024), ("accumulated_recompile_limit", 16384),
                       ("accumulated_cache_size_limit", 16384)):
        if hasattr(dy.config, name) and getattr(dy.config, name) < need:
            setattr(dy.config, name, need)
    return torch.compile(m, mode=None if mode == "default" else mode, dynamic=False, fullgraph=True)


class MergedLoRA:
    """W' = W + B A (q / k / v / o of every layer), swapped in for decode steps only."""

    def __init__(self, model, loras: dict):
        self.pairs = []  # (linear, original weight, merged weight)
        for l, lm in loras.items():
            attn = model.model.layers[l].self_attn
            for n in "qkvo":
                lin = getattr(attn, f"{n}_proj")
                A, Bm = getattr(lm, f"A_{n}"), getattr(lm, f"B_{n}")
                merged = (lin.weight.float() + (Bm.float() @ A.float())).to(lin.weight.dtype)
                self.pairs.append((lin, lin.weight.data, merged))

    def extra_bytes(self) -> int:
        return sum(m.nbytes for _, _, m in self.pairs)

    def on(self):
        for lin, _, m in self.pairs:
            lin.weight.data = m

    def off(self):
        for lin, w, _ in self.pairs:
            lin.weight.data = w
