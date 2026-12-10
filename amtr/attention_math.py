"""Exact decomposition of causal softmax attention into an exact set and an evicted set.

For query t the visible keys split into
    X_t = sinks [0, n_sink) ∪ window [t−W+1, t]        (kept exactly)
    E_t = [n_sink, t−W]                                (evicted; empty when t < n_sink + W)
and softmax attention satisfies exactly
    o_full = λ·o_X + (1−λ)·o_E,   λ = σ(LSE_X − LSE_E).
See docs/ANALYSIS.md §1. Everything here is computed in query chunks so that the N×N score
matrix is never materialized for all heads at once.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

NEG_INF = float("-inf")


def auto_q_chunk(Hq: int, N: int, budget_bytes: float = 2.5e8) -> int:
    """Query-chunk size so one fp32 (Hq, chunk, N) score tensor stays under ~budget (never N×N at long context)."""
    return int(max(32, min(1024, budget_bytes // (4 * Hq * N))))


def region_masks(q_pos: torch.Tensor, N: int, W: int, n_sink: int):
    """Boolean masks (Q, N) for the exact set X and the evicted set E, for absolute query positions q_pos."""
    t = q_pos[:, None]
    j = torch.arange(N, device=q_pos.device)[None, :]
    causal = j <= t
    exact = causal & ((j < n_sink) | (j > t - W))
    evicted = causal & ~exact
    return exact, evicted


def _masked_lse_and_out(scores: torch.Tensor, mask: torch.Tensor, v: torch.Tensor):
    """scores (..., Q, N), mask broadcastable bool, v (..., N, d) -> lse (..., Q), out (..., Q, d), probs."""
    s = scores.masked_fill(~mask, NEG_INF)
    lse = torch.logsumexp(s, dim=-1)
    safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    p = torch.exp(s - safe_lse[..., None])  # exp(-inf)=0 for masked entries
    out = p @ v
    return lse, out, p


@dataclass
class Decomposition:
    o_full: torch.Tensor  # (B, Hq, N, d)
    o_X: torch.Tensor
    o_E: torch.Tensor
    lse_full: torch.Tensor  # (B, Hq, N)
    lse_X: torch.Tensor
    lse_E: torch.Tensor  # -inf where E is empty
    stats: dict[str, torch.Tensor] | None = None  # per-query statistics, each (B, Hq, N)

    @property
    def lam(self) -> torch.Tensor:
        """Mass on the exact set; 1 where nothing is evicted."""
        return torch.sigmoid(self.lse_X - self.lse_E)


def decomposed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    W: int,
    n_sink: int,
    scale: float | None = None,
    q_chunk: int | None = None,
    with_stats: bool = False,
    keep_outputs: bool = True,
) -> Decomposition:
    """q: (B, Hq, N, d) post-RoPE; k, v: (B, Hkv, N, d) post-RoPE. GQA handled via grouping
    (query head h uses KV head h // G, matching HF repeat_kv). Computation in float32."""
    B, Hq, N, d = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    q_chunk = q_chunk or auto_q_chunk(Hq, N)
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    qf = q.float().view(B, Hkv, G, N, d)
    kf, vf = k.float(), v.float()
    dv = v.shape[-1]

    def alloc(*shape, fill=0.0):
        return torch.full(shape, fill, device=q.device, dtype=torch.float32)

    outs = {n: alloc(B, Hkv, G, N, dv) for n in ("o_full", "o_X", "o_E")} if keep_outputs else {}
    lses = {n: alloc(B, Hkv, G, N) for n in ("lse_full", "lse_X", "lse_E")}
    stat_names = ("ent_full", "ent_E", "maxp_E", "sink_mass", "headroom", "rel_headroom")
    stats = {n: alloc(B, Hkv, G, N) for n in stat_names} if with_stats else None

    for s0 in range(0, N, q_chunk):
        s1 = min(N, s0 + q_chunk)
        q_pos = torch.arange(s0, s1, device=q.device)
        exact, evicted = region_masks(q_pos, s1, W, n_sink)  # keys beyond s1-1 are never visible
        scores = torch.einsum("bhgqd,bhkd->bhgqk", qf[:, :, :, s0:s1], kf[:, :, :s1]) * scale
        vv = vf[:, :, None, :s1]
        lse_f, o_f, p_f = _masked_lse_and_out(scores, exact | evicted, vv)
        lse_x, o_x, _ = _masked_lse_and_out(scores, exact, vv)
        lse_e, o_e, p_e = _masked_lse_and_out(scores, evicted, vv)
        for n, val in (("lse_full", lse_f), ("lse_X", lse_x), ("lse_E", lse_e)):
            lses[n][..., s0:s1] = val
        if keep_outputs:
            for n, val in (("o_full", o_f), ("o_X", o_x), ("o_E", o_e)):
                outs[n][..., s0:s1, :] = val
        if with_stats:
            lam = torch.sigmoid(lse_x - lse_e)
            stats["ent_full"][..., s0:s1] = -torch.special.xlogy(p_f, p_f).sum(-1)
            stats["ent_E"][..., s0:s1] = -torch.special.xlogy(p_e, p_e).sum(-1)
            stats["maxp_E"][..., s0:s1] = p_e.amax(-1)
            stats["sink_mass"][..., s0:s1] = p_f[..., :n_sink].sum(-1)
            gap = (o_x - o_e).norm(dim=-1)
            stats["headroom"][..., s0:s1] = (1 - lam) * gap
            stats["rel_headroom"][..., s0:s1] = (1 - lam) * gap / o_f.norm(dim=-1).clamp_min(1e-6)
        del scores, p_f, p_e

    def flat(x):
        return x.reshape(B, Hq, N)

    def flat_o(x):
        return x.reshape(B, Hq, N, dv)

    return Decomposition(
        o_full=flat_o(outs["o_full"]) if keep_outputs else None,
        o_X=flat_o(outs["o_X"]) if keep_outputs else None,
        o_E=flat_o(outs["o_E"]) if keep_outputs else None,
        lse_full=flat(lses["lse_full"]),
        lse_X=flat(lses["lse_X"]),
        lse_E=flat(lses["lse_E"]),
        stats={n: flat(x) for n, x in stats.items()} if with_stats else None,
    )


def windowed_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: int, n_sink: int) -> torch.Tensor:
    """Fast sink+window attention via SDPA with a boolean mask. q (B,Hq,N,d), k/v (B,Hkv,N,d)."""
    N = q.shape[2]
    G = q.shape[1] // k.shape[1]
    exact, _ = region_masks(torch.arange(N, device=q.device), N, W, n_sink)
    kk = k.repeat_interleave(G, dim=1) if G > 1 else k
    vv = v.repeat_interleave(G, dim=1) if G > 1 else v
    return torch.nn.functional.scaled_dot_product_attention(q, kk, vv, attn_mask=exact)


def exact_set_attention(q, k, v, W: int, n_sink: int, scale: float | None = None, q_chunk: int | None = None):
    """Only o_X and LSE_X (sinks + window), chunked; ~3x cheaper than decomposed_attention. Returns
    o_X (B,Hq,N,d) fp32 and lse_X (B,Hq,N)."""
    B, Hq, N, d = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    q_chunk = q_chunk or auto_q_chunk(Hq, min(N, W + 1024))
    qf, kf, vf = q.float().view(B, Hkv, G, N, d), k.float(), v.float()
    o = torch.empty(B, Hkv, G, N, v.shape[-1], device=q.device)
    lse = torch.empty(B, Hkv, G, N, device=q.device)
    for s0 in range(0, N, q_chunk):
        s1 = min(N, s0 + q_chunk)
        lo = max(0, s0 - W + 1)  # keys older than lo are outside every window in this chunk (except sinks)
        cols = torch.cat([torch.arange(min(n_sink, lo), device=q.device), torch.arange(lo, s1, device=q.device)])
        exact, _ = region_masks(torch.arange(s0, s1, device=q.device), s1, W, n_sink)
        scores = torch.einsum("bhgqd,bhkd->bhgqk", qf[:, :, :, s0:s1], kf[:, :, cols]) * scale
        l_, o_, _ = _masked_lse_and_out(scores, exact[:, cols], vf[:, :, None, cols])
        o[..., s0:s1, :], lse[..., s0:s1] = o_, l_
    return o.reshape(B, Hq, N, -1), lse.reshape(B, Hq, N)


def _causal_chunk(q, k, v, s0: int, scale: float):
    """q: (B, Hkv, G, qc, d) for query positions s0..s0+qc−1; k, v: (B, Hkv, s1, d)."""
    qc, s1 = q.shape[3], k.shape[2]
    s = torch.einsum("bhgqd,bhkd->bhgqk", q.float(), k.float()) * scale
    t = torch.arange(s0, s0 + qc, device=q.device)[:, None]
    j = torch.arange(s1, device=q.device)[None, :]
    s = s.masked_fill(j > t, float("-inf"))
    return torch.softmax(s, -1) @ v.float()[:, :, None]


def causal_attention_chunked(q, k, v, scale: float, chunk: int = 1024):
    """Exact causal softmax attention with per-query-chunk checkpointing: the backward pass rebuilds one
    (heads × chunk × N) score block at a time instead of the full N×N matrix (which MPS's SDPA backward
    materializes). q: (B, Hq, N, d); k, v: (B, Hkv, N, d) (GQA by grouping). Returns fp32 (B, Hq, N, d)."""
    from torch.utils.checkpoint import checkpoint
    B, Hq, N, d = q.shape
    Hkv = k.shape[1]
    qg = q.view(B, Hkv, Hq // Hkv, N, d)
    outs = []
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        outs.append(checkpoint(_causal_chunk, qg[:, :, :, s0:s1], k[:, :, :s1], v[:, :, :s1], s0, scale,
                               use_reentrant=False))
    return torch.cat(outs, 3).reshape(B, Hq, N, -1)
