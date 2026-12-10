"""LESS (Dong et al., 2024, "Get More with LESS: Synthesizing Recurrence with KV Cache Compression"), OUR REIMPLEMENTATION
from the paper (registration 2, OSF b5ewd, Idea 2). The public repository has no license and is not used.

From the paper (Eqs. 1-6, Sec. 4): learned kernels
    φ(q) = | σ(σ(q W_φ1) W_φ2) |            W_φ1: D x R', W_φ2: R' x R
    ψ(k) = | σ(σ(k W_ψ1) W_ψ2) W_ψ3 |       + W_ψ3: R x R
σ = GELU, R' = 512, R = 8, dropout 0.3 inside the kernels, learnable scalars between ψ's layers initialised at 1e-4 (the
sparse policy is the warm start). The evicted set D is folded into a constant-size state
    H = Σ_D ψ(k)ᵀ v  (R x D),   z = Σ_D ψ(k)  (1 x R)
and attention over the kept set K' is
    â = [φ(q) H + Σ_K' exp(q kᵀ/√D) v] / [φ(q) zᵀ + Σ_K' exp(q kᵀ/√D)].
Memory: H = R x D = 4 bf16 KV tokens per KV head at R = 8 (z ignored, as in the paper).

Choices where the paper is silent (fixed before any LESS number; PLAN registration-2 execution):
  - φ is per query head, ψ (and the state) per KV head (Qwen3 uses GQA; the paper's models are MHA / MQA);
  - the kernels take the post-RoPE query / key (the cached keys that are evicted are post-RoPE);
  - two scalars per ψ, one in each gap: ψ(k) = | s2 · σ(s1 · drop(σ(k W_ψ1)) W_ψ2) W_ψ3 | (dropout after each GELU);
  - no biases (the paper's formulas have none); nn.Linear's default init for the matrices.
Same prefill_readout_masked signature as FoldBank / NoStateComp (drop-in for SelectBank and v2_step2_joint). The
readout below is algebraically the paper's formula: r = φzᵀ / Σ_K' exp(s), o_E = φH / φzᵀ, â = (o_X + r o_E) / (1 + r).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _lin(n, i, o):
    w = torch.empty(n, i, o)
    b = 1 / math.sqrt(i)
    return nn.Parameter(w.uniform_(-b, b))  # = nn.Linear's default (kaiming_uniform with a = sqrt(5)) bound


class LESSState(nn.Module):
    def __init__(self, n_q: int, n_kv: int, d: int, R: int = 8, R_hidden: int = 512, p_drop: float = 0.3,
                 scalar_init: float = 1e-4):
        super().__init__()
        self.n_q, self.n_kv, self.d, self.R = n_q, n_kv, d, R
        self.phi_w1, self.phi_w2 = _lin(n_q, d, R_hidden), _lin(n_q, R_hidden, R)
        self.psi_w1, self.psi_w2, self.psi_w3 = _lin(n_kv, d, R_hidden), _lin(n_kv, R_hidden, R), _lin(n_kv, R, R)
        self.psi_s1 = nn.Parameter(torch.full((n_kv,), scalar_init))
        self.psi_s2 = nn.Parameter(torch.full((n_kv,), scalar_init))
        self.drop = nn.Dropout(p_drop)

    def phi(self, q):  # (B, Hq, T, d) -> (B, Hq, T, R)
        h = self.drop(F.gelu(torch.einsum("bhtd,hdi->bhti", q.float(), self.phi_w1)))
        return F.gelu(torch.einsum("bhti,hir->bhtr", h, self.phi_w2)).abs()

    def psi(self, k):  # (B, Hkv, P, d) -> (B, Hkv, P, R)
        h = self.drop(F.gelu(torch.einsum("bhpd,hdi->bhpi", k.float(), self.psi_w1)))
        h = self.drop(F.gelu(self.psi_s1[None, :, None, None] * torch.einsum("bhpi,hir->bhpr", h, self.psi_w2)))
        return (self.psi_s2[None, :, None, None] * torch.einsum("bhpr,hrs->bhps", h, self.psi_w3)).abs()

    def stats(self, k_r_prompt, v_prompt, evict: torch.Tensor):
        """Fold the evicted prompt set: (n, H, z) per KV head. evict: bool (Hkv, P)."""
        ev = evict.to(k_r_prompt.device).float()
        ps = self.psi(k_r_prompt) * ev[None, :, :, None]
        return ev.sum(1), torch.einsum("bhpr,bhpd->bhrd", ps, v_prompt.float()), ps.sum(2)

    def readout(self, q_dec, q_r_dec, o_X, lse_X, scale: float, st, state_dtype=None, return_parts: bool = False):
        n_h, Hs, z = st
        if float(n_h.max()) == 0:
            return o_X.float()
        if state_dtype is not None:  # the stored state (equal bytes: bf16)
            Hs = Hs.to(state_dtype).float()
        B, Hq, T, d = q_r_dec.shape
        G = Hq // self.n_kv
        ph = self.phi(q_r_dec).view(B, self.n_kv, G, T, self.R)
        num = torch.einsum("bhgtr,bhrd->bhgtd", ph, Hs).reshape(B, Hq, T, d)
        den = torch.einsum("bhgtr,bhr->bhgt", ph, z).reshape(B, Hq, T)
        tiny = 1e-30
        # r = φzᵀ / Σ_K' exp(s): the evicted share is r / (1 + r), computed directly (NOT as 1 − σ(·), which rounds to
        # 0 in fp32 at the paper's 1e-4 scalar init and would zero every gradient)
        r = torch.exp(torch.log(den + tiny) - lse_X.float())
        oE = num / (den[..., None] + tiny)
        empty = (n_h == 0).repeat_interleave(G)[None, :, None]
        r = torch.where(empty, torch.zeros_like(r), r)
        o = (o_X.float() + r[..., None] * oE) / (1 + r[..., None])
        return (o, 1 / (1 + r), oE) if return_parts else o

    def prefill_readout_masked(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float, P: int, evict: torch.Tensor,
                               state_dtype=None, return_parts: bool = False):
        st = self.stats(k_r[:, :, :P], v[:, :, :P], evict.to(q.device))
        return self.readout(q[:, :, P:], q_r[:, :, P:], o_X, lse_X, scale, st, state_dtype=state_dtype,
                            return_parts=return_parts)
