"""Registration-2 mechanism controls (OSF b5ewd; PLAN "Registration 2", idea 1): variants of NoStateComp (CalKV) that
remove the discarded document's information. Same training recipe and evaluation path (SelectBank / v2_step2_joint).

    M2b LearnedConstComp: the evicted-set statistics (n, k̄, v̄) are replaced by LEARNED per-KV-head constants
        (initialised from training-book means); the share net (gate) and the contribution net (value) see them instead
        of this document's statistics. Which heads evict anything still follows the real eviction mask.
    M3b StatFreeComp: the contribution net sees the query only (ô_E = net(q̂), no v̄ base) and the share uses a learned
        per-query-head constant (λ = σ(LSE_X − c_h)); no statistics at all.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nostate import NoStateComp


class LearnedConstComp(NoStateComp):
    def __init__(self, n_q: int, n_kv: int, d: int, hidden: int = 233, gate_hidden: int = 32):
        super().__init__(n_q, n_kv, d, hidden=hidden, gate_hidden=gate_hidden)
        self.c_logn = nn.Parameter(torch.zeros(n_kv))
        self.c_kbar = nn.Parameter(torch.zeros(n_kv, d))
        self.c_vbar = nn.Parameter(torch.zeros(n_kv, d))

    @torch.no_grad()
    def init_constants(self, n_mean: torch.Tensor, kbar_mean: torch.Tensor, vbar_mean: torch.Tensor):
        """From training-book means (M2a): n (Hkv,), k̄ / v̄ (Hkv, d)."""
        self.c_logn.copy_(torch.log(n_mean.clamp_min(1.0)))
        self.c_kbar.copy_(kbar_mean)
        self.c_vbar.copy_(vbar_mean)

    def stats(self, k_r_prompt, v_prompt, evict: torch.Tensor):
        n_h = evict.to(k_r_prompt.device).float().sum(1)  # only for the empty-head mask (which heads evict anything)
        B = k_r_prompt.shape[0]
        nn_ = torch.exp(self.c_logn).clamp_min(1.0)
        return n_h, nn_, self.c_kbar[None].expand(B, -1, -1), self.c_vbar[None].expand(B, -1, -1)


class StatFreeComp(nn.Module):
    def __init__(self, n_q: int, n_kv: int, d: int, hidden: int = 233):
        super().__init__()
        self.n_q, self.n_kv, self.d = n_q, n_kv, d
        self.w1 = nn.Parameter(torch.randn(n_kv, hidden, d) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(n_kv, hidden))
        self.w2 = nn.Parameter(torch.zeros(n_kv, d, hidden))  # zero: ô_E = 0 at init
        self.b2 = nn.Parameter(torch.zeros(n_kv, d))
        self.c = nn.Parameter(torch.zeros(n_q))  # share constant per query head: λ = σ(LSE_X − c)

    @torch.no_grad()
    def init_constants(self, logn_mean: torch.Tensor):
        """c_h from the training-book mean log n of the head's KV group (so the share starts near CalKV's mean field)."""
        G = self.n_q // self.n_kv
        self.c.copy_(logn_mean.repeat_interleave(G))

    def stats(self, k_r_prompt, v_prompt, evict: torch.Tensor):
        n_h = evict.to(k_r_prompt.device).float().sum(1)
        return (n_h,)

    def readout(self, q_dec, q_r_dec, o_X, lse_X, scale: float, st, return_parts: bool = False):
        (n_h,) = st
        if float(n_h.max()) == 0:
            return o_X.float()
        B, Hq, Tq, d = q_dec.shape
        Hkv, G = self.n_kv, Hq // self.n_kv
        q_hat = F.normalize(q_dec.float(), dim=-1).view(B, Hkv, G, Tq, d)
        h = F.silu(torch.einsum("hid,bhgtd->bhgti", self.w1, q_hat) + self.b1[None, :, None, None])
        oE = (torch.einsum("hdi,bhgti->bhgtd", self.w2, h) + self.b2[None, :, None, None]).reshape(B, Hq, Tq, d)
        lam = torch.sigmoid(lse_X.float() - self.c[None, :, None])
        empty = (n_h == 0).repeat_interleave(G)[None, :, None]
        lam = torch.where(empty, torch.ones_like(lam), lam)
        o = lam[..., None] * o_X.float() + (1 - lam[..., None]) * oE
        return (o, lam, oE) if return_parts else o

    def prefill_readout_masked(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float, P: int, evict: torch.Tensor,
                               state_dtype=None, return_parts: bool = False):
        st = self.stats(k_r[:, :, :P], v[:, :, :P], evict.to(q.device))
        return self.readout(q[:, :, P:], q_r[:, :, P:], o_X, lse_X, scale, st, return_parts=return_parts)
