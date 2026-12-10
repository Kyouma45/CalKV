"""No-state control for Razor + bank (PLAN, pre-registered 2026-11-27; VALIDATION only).

A capacity-matched, jointly calibrated correction of Razor's compensation token WITHOUT any recurrent state:
    ô_E = v̄_E + MLP_h([q̂; RMS(v̄_E); RMS(k̄_E)])          (per KV head, shared by its query group)
    ζ̂   = log n + s̄ + f([q̂; log n; s̄]),  λ̂ = σ(LSE_X − ζ̂)    (the bank's LSE-aware gate f, same shapes)
    o   = λ̂·o_X + (1 − λ̂)·ô_E
Only per-head statistics of the evicted set are stored: n, k̄ (post-RoPE), v̄ (≈ 1 token-equivalent, like Razor's
compensation token). At init (zero output layers) this equals Razor's compensation token exactly.
Drop-in for FoldBank in SelectBank / v2_step2_joint (same prefill_readout_masked signature).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoStateComp(nn.Module):
    def __init__(self, n_q: int, n_kv: int, d: int, hidden: int = 233, gate_hidden: int = 32):
        super().__init__()
        self.n_q, self.n_kv, self.d = n_q, n_kv, d
        self.w1 = nn.Parameter(torch.randn(n_kv, hidden, 3 * d) / math.sqrt(3 * d))
        self.b1 = nn.Parameter(torch.zeros(n_kv, hidden))
        self.w2 = nn.Parameter(torch.zeros(n_kv, d, hidden))  # zero: ô_E = v̄_E at init
        self.b2 = nn.Parameter(torch.zeros(n_kv, d))
        self.z_w1 = nn.Parameter(torch.randn(n_q, gate_hidden, d + 2) / math.sqrt(d + 2))
        self.z_b1 = nn.Parameter(torch.zeros(n_q, gate_hidden))
        self.z_w2 = nn.Parameter(torch.zeros(n_q, gate_hidden))  # zero: ζ̂ = log n + s̄ at init
        self.z_b2 = nn.Parameter(torch.zeros(n_q))

    def stats(self, k_r_prompt, v_prompt, evict: torch.Tensor):
        """Evicted-set statistics, computed once at compression: (n, n clamped >= 1, k̄ post-RoPE, v̄) per KV head.
        k_r_prompt / v_prompt: (B, Hkv, P, d); evict: bool (Hkv, P)."""
        ev = evict.to(k_r_prompt.device).float()  # (Hkv, P)
        n_h = ev.sum(1)
        nn_ = n_h.clamp_min(1.0)
        kbar = torch.einsum("hp,bhpd->bhd", ev, k_r_prompt.float()) / nn_[None, :, None]  # post-RoPE
        vbar = torch.einsum("hp,bhpd->bhd", ev, v_prompt.float()) / nn_[None, :, None]
        return n_h, nn_, kbar, vbar

    def readout(self, q_dec, q_r_dec, o_X, lse_X, scale: float, st, return_parts: bool = False):
        """Correction for query positions q_dec (pre-RoPE) / q_r_dec (post-RoPE), (B, Hq, Tq, d), given the attention
        result over the kept set (o_X, lse_X) and the evicted-set statistics `st` from stats()."""
        n_h, nn_, kbar, vbar = st
        if float(n_h.max()) == 0:
            return o_X.float()
        B, Hq, Tq, d = q_dec.shape
        Hkv = kbar.shape[1]
        G = Hq // Hkv
        q_pre = q_dec.float()
        q_hat = F.normalize(q_pre, dim=-1)
        rms = lambda x: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)  # noqa: E731
        kq = kbar[:, :, None, None].expand(B, Hkv, G, Tq, d)
        vq = vbar[:, :, None, None].expand(B, Hkv, G, Tq, d)
        x = torch.cat([q_hat.view(B, Hkv, G, Tq, d), rms(vq), rms(kq)], -1)  # (B, Hkv, G, Tq, 3d)
        h = F.silu(torch.einsum("hid,bhgtd->bhgti", self.w1, x) + self.b1[None, :, None, None])
        corr = torch.einsum("hdi,bhgti->bhgtd", self.w2, h) + self.b2[None, :, None, None]
        oE = (vq + corr).reshape(B, Hq, Tq, d)
        sbar = scale * torch.einsum("bhgtd,bhd->bhgt", q_r_dec.float().view(B, Hkv, G, Tq, d), kbar).reshape(B, Hq, Tq)
        logn = torch.log(nn_).repeat_interleave(G)[None, :, None].expand(B, Hq, Tq)
        zf = torch.cat([q_hat, logn[..., None], sbar[..., None]], -1)
        hz = F.silu(torch.einsum("hid,bhtd->bhti", self.z_w1, zf) + self.z_b1[None, :, None])
        zeta = logn + sbar + torch.einsum("hi,bhti->bht", self.z_w2, hz) + self.z_b2[None, :, None]
        lam = torch.sigmoid(lse_X.float() - zeta)
        empty = (n_h == 0).repeat_interleave(G)[None, :, None]
        lam = torch.where(empty, torch.ones_like(lam), lam)
        o = lam[..., None] * o_X.float() + (1 - lam[..., None]) * oE
        return (o, lam, oE) if return_parts else o

    def prefill_readout_masked(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float, P: int, evict: torch.Tensor,
                               state_dtype=None, return_parts: bool = False):
        """Simulation path (training / eval): statistics over the evicted prompt set + the correction for the decode
        positions [P, N). Identical operations to stats() + readout() (the real decode path, amtr/decode.py)."""
        st = self.stats(k_r[:, :, :P], v[:, :, :P], evict.to(q.device))
        cap = getattr(self, "stats_capture", None)  # shuffled-statistics control (scripts/stats_control.py): record
        if cap is not None:
            cap.append(tuple(x.detach().cpu() for x in st))
        ovr = getattr(self, "stats_override", None)  # ... or replace this document's statistics (None: unchanged)
        if ovr is not None:
            st = tuple(x.to(q.device) for x in ovr)
        return self.readout(q[:, :, P:], q_r[:, :, P:], o_X, lse_X, scale, st, return_parts=return_parts)
