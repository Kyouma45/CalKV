"""Phase 1: per-head attention statistics and ground-truth eviction sensitivity."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .attention_math import decomposed_attention
from .patching import AttentionPatcher

STATS = ("m_out_mean", "m_out_p99", "ent_full_mean", "ent_E_w", "maxp_E_w",
         "relhead_mean", "relhead_p99", "head_mean", "sink_mass_mean")


def _aggregate(dec, lo: int, hi: int) -> dict[str, torch.Tensor]:
    """Aggregate per-query statistics over query positions [lo, hi) -> per-q-head tensors (Hq,)."""
    s = {k: v[0, :, lo:hi] for k, v in dec.stats.items()}
    m_out = torch.sigmoid(dec.lse_E - dec.lse_X)[0, :, lo:hi]
    w = m_out / m_out.sum(-1, keepdim=True).clamp_min(1e-12)
    return {
        "m_out_mean": m_out.mean(-1),
        "m_out_p99": torch.quantile(m_out, 0.99, dim=-1),
        "ent_full_mean": s["ent_full"].mean(-1),
        "ent_E_w": (w * s["ent_E"]).sum(-1),
        "maxp_E_w": (w * s["maxp_E"]).sum(-1),
        "relhead_mean": s["rel_headroom"].mean(-1),
        "relhead_p99": torch.quantile(s["rel_headroom"], 0.99, dim=-1),
        "head_mean": s["headroom"].mean(-1),
        "sink_mass_mean": s["sink_mass"].mean(-1),
    }


@torch.no_grad()
def profile_heads(model, inputs: list[torch.Tensor], Ws: list[int], n_sink: int,
                  query_spans: list[tuple[int, int] | None] | None = None) -> dict:
    """Run each input once with stat-collecting hooks on every layer.
    query_spans[i] = (lo, hi) restricts aggregation to those query positions (e.g. the NIAH question);
    None -> all positions where something is evicted (t >= n_sink + W).
    Returns {W: {stat: tensor (n_inputs, n_layers, Hq)}}."""
    p = AttentionPatcher(model)
    out = {W: {s: [] for s in STATS} for W in Ws}
    cur: dict = {}

    def make_hook(layer):
        def hook(ctx):
            for W in Ws:
                dec = decomposed_attention(ctx.q_r, ctx.k_r, ctx.v, W, n_sink, scale=ctx.scale,
                                           with_stats=True, keep_outputs=False)
                N = ctx.q_r.shape[2]
                lo, hi = cur["span"] if cur["span"] is not None else (n_sink + W, N)
                lo = max(lo, n_sink + W)
                if lo >= hi:  # nothing is ever evicted at this window size
                    for s in STATS:
                        cur[W][s][layer] = torch.full((ctx.q_r.shape[1],), float("nan"))
                    continue
                for s, val in _aggregate(dec, lo, hi).items():
                    cur[W][s][layer] = val.cpu()
            return None
        return hook

    try:
        for layer in range(p.n_layers):
            p.hooks[layer] = make_hook(layer)
        for i, ids in enumerate(inputs):
            cur.clear()
            cur["span"] = query_spans[i] if query_spans else None
            for W in Ws:
                cur[W] = {s: [None] * p.n_layers for s in STATS}
            model(ids[None].to(model.device), use_cache=False, logits_to_keep=1)
            for W in Ws:
                for s in STATS:
                    out[W][s].append(torch.stack(cur[W][s]))
    finally:
        p.remove()
    return {W: {s: torch.stack(v) for s, v in d.items()} for W, d in out.items()}


class PrefixRunner:
    """Caches each decoder layer's input for a sequence so that an intervention at layer l only
    recomputes layers l..L-1."""

    def __init__(self, model, store: str | None = None):
        """store: device for the cached layer inputs (None = model device; "cpu" = host RAM, for small-VRAM GPUs)."""
        self.model = model
        self.inner = model.model
        self.store = store

    @torch.no_grad()
    def prefix(self, ids: torch.Tensor):
        ids = ids[None].to(self.model.device)
        h = self.inner.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)[None]
        pe = self.inner.rotary_emb(h, pos)
        cache = []
        for layer in self.inner.layers:
            cache.append(h if self.store is None else h.to(self.store))
            h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe, use_cache=False)
        return {"ids": ids, "inputs": cache, "pe": pe, "pos": pos}

    @torch.no_grad()
    def final_hidden(self, pref, start_layer: int) -> torch.Tensor:
        h = pref["inputs"][start_layer].to(self.model.device)
        for layer in self.inner.layers[start_layer:]:
            h = layer(h, attention_mask=None, position_ids=pref["pos"], position_embeddings=pref["pe"], use_cache=False)
        return self.inner.norm(h)

    @torch.no_grad()
    def nll(self, pref, start_layer: int, pos_start: int, chunk: int = 1024) -> float:
        """Mean next-token NLL over target positions pos_start+1 .. N-1."""
        h = self.final_hidden(pref, start_layer)[0]
        ids = pref["ids"][0]
        tot, cnt = 0.0, 0
        for a in range(pos_start, ids.shape[0] - 1, chunk):
            b = min(a + chunk, ids.shape[0] - 1)
            logits = self.model.lm_head(h[a:b]).float()
            tot += F.cross_entropy(logits, ids[a + 1 : b + 1], reduction="sum").item()
            cnt += b - a
        return tot / cnt

    @torch.no_grad()
    def answer_score(self, pref, start_layer: int, ans_start: int, ans_len: int) -> tuple[bool, float]:
        h = self.final_hidden(pref, start_layer)[0]
        logits = self.model.lm_head(h[ans_start - 1 : ans_start - 1 + ans_len]).float()
        target = pref["ids"][0, ans_start : ans_start + ans_len]
        hit = bool((logits.argmax(-1) == target).all())
        return hit, torch.log_softmax(logits, -1).gather(-1, target[:, None]).mean().item()
