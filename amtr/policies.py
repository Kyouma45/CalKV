"""KV policies for the unified eval harness: prompt compression at the prefill boundary P.

Protocol (shared by every method, SnapKV / RazorAttention-style evaluation):
  * prompt positions < P use exact attention (prefill);
  * at P each (layer, KV head) keeps a compressed form of the prompt KV [0, P): a token subset, optionally plus
    a compensation term or a folded state;
  * decode positions ≥ P attend to that compressed prompt plus all decode tokens [P, t] (kept exactly; identical
    for all methods, so they are excluded from the byte budget).
Budget accounting counts retained prompt KV per (layer, KV head) in bf16 token-equivalents; states count at
their stored precision (fp32 or bf16).

Modes per (layer, KV head): EXACT (all prompt KV), DROP (sinks + last W_drop prompt tokens), FOLD (sinks + last W
prompt tokens + a state bank over the evicted prompt tokens).
"""
from __future__ import annotations

import math

import torch

from .bank import FoldBank
from .patching import AttentionPatcher, AttnContext

EXACT, DROP, FOLD = 0, 1, 2


def masked_attention(q_tail, k, v, keep: torch.Tensor, P: int, scale: float, q_chunk: int | None = None,
                     return_max: bool = False):
    """q_tail: (B, Hq, Tq, d) post-RoPE queries for positions P..P+Tq−1; k, v: (B, Hkv, N, d);
    keep: bool (Hkv, P) prompt keys kept per KV head. Decode keys [P, t] are always visible (causal).
    Returns o (B, Hq, Tq, d) fp32 and lse (B, Hq, Tq)."""
    B, Hq, Tq, d = q_tail.shape
    Hkv, N = k.shape[1], k.shape[2]
    G = Hq // Hkv
    if q_chunk is None:  # keep one fp32 (heads x chunk x N) score block around 250 MB at any N
        from .attention_math import auto_q_chunk
        q_chunk = min(256, auto_q_chunk(Hq, N))
    qf = q_tail.float().view(B, Hkv, G, Tq, d)
    kf, vf = k.float(), v.float()
    o = torch.empty(B, Hkv, G, Tq, v.shape[-1], device=q_tail.device)
    lse = torch.empty(B, Hkv, G, Tq, device=q_tail.device)
    smax = torch.empty(B, Hkv, G, Tq, device=q_tail.device) if return_max else None
    j = torch.arange(N, device=q_tail.device)
    for a in range(0, Tq, q_chunk):
        b = min(Tq, a + q_chunk)
        t = torch.arange(P + a, P + b, device=q_tail.device)
        dec = (j[None, :] >= P) & (j[None, :] <= t[:, None])  # (Tq', N)
        mask = dec[None] | torch.cat([keep, torch.zeros(Hkv, N - P, dtype=torch.bool, device=keep.device)], 1)[:, None]
        s = torch.einsum("bhgqd,bhkd->bhgqk", qf[:, :, :, a:b], kf) * scale
        s = s.masked_fill(~mask[None, :, None], float("-inf"))
        l = torch.logsumexp(s, -1)
        o[..., a:b, :] = torch.exp(s - l[..., None]) @ vf[:, :, None]
        lse[..., a:b] = l
        if return_max:
            smax[..., a:b] = s.amax(-1)
    if return_max:
        return o.reshape(B, Hq, Tq, -1), lse.reshape(B, Hq, Tq), smax.reshape(B, Hq, Tq)
    return o.reshape(B, Hq, Tq, -1), lse.reshape(B, Hq, Tq)


class Allocation:
    """Per-(layer, KV head) mode allocation; installs hooks on an AttentionPatcher. Set `.P` before each forward."""

    def __init__(self, patcher: AttentionPatcher, modes: torch.Tensor, W: int, n_sink: int = 4,
                 W_drop: int | None = None, banks: dict[int, FoldBank] | None = None, bank_bytes: int = 4):
        self.p, self.modes = patcher, modes.clone()  # (L, Hkv) int
        self.W, self.n_sink, self.W_drop = W, n_sink, W_drop if W_drop is not None else W
        self.banks, self.bank_bytes = banks or {}, bank_bytes
        self.P = None
        missing = [l for l in range(modes.shape[0]) if (modes[l] == FOLD).any() and l not in self.banks]
        assert not missing, f"FOLD layers without a trained bank: {missing}"
        self.install()

    def install(self):
        """(Re-)install this allocation's hooks on the patcher (e.g. after another helper replaced them)."""
        patcher, modes = self.p, self.modes
        for l in range(modes.shape[0]):
            if (modes[l] != EXACT).any():
                patcher.hooks[l] = self._hook(l)
            else:
                patcher.hooks.pop(l, None)

    def keep_mask(self, mode: int, P: int, device) -> torch.Tensor:
        j = torch.arange(P, device=device)
        if mode == EXACT:
            return torch.ones(P, dtype=torch.bool, device=device)
        w = self.W_drop if mode == DROP else self.W
        return (j < self.n_sink) | (j >= P - w)

    def _hook(self, l: int):
        def hook(ctx: AttnContext):
            P = self.P
            out = ctx.full_attention()
            if P is None or P >= out.shape[2]:
                return out
            modes = self.modes[l].tolist()
            keep = torch.stack([self.keep_mask(m, P, out.device) for m in modes])  # (Hkv, P)
            o_t, lse_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
            G = out.shape[1] // len(modes)
            if any(m == FOLD for m in modes):
                bank = self.banks[l]
                o_fold = bank.prefill_readout(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_t, lse_t, ctx.scale, P,
                                              E_end=P - self.W,
                                              state_dtype=torch.bfloat16 if self.bank_bytes == 2 else None)
            for h, m in enumerate(modes):
                if m == EXACT:
                    continue
                sl = slice(h * G, (h + 1) * G)
                out[:, sl, P:] = (o_fold[:, sl] if m == FOLD else o_t[:, sl]).to(out.dtype)
            return out
        return hook

    def kv_tokens(self, P: int, d: int) -> dict:
        """Retained prompt-KV token-equivalents (bf16 KV) per mode and in total; fraction of full."""
        L, H = self.modes.shape
        per = {EXACT: P, DROP: self.n_sink + self.W_drop, FOLD: self.n_sink + self.W}
        tot = 0.0
        for l in range(L):
            for h in range(H):
                m = int(self.modes[l, h])
                tot += min(per[m], P)
                if m == FOLD:
                    tot += self.banks[l].cfg.bank_tokens_per_kv_head(d, self.bank_bytes)
        return {"tokens": tot, "full": L * H * P, "fraction": tot / (L * H * P)}
