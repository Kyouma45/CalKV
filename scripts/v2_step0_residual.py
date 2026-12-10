"""v2 exploration, STEP 0 (VALIDATION only, exploratory; amtr-07 / user 2026-11-26): residual headroom after token selection.

Under the prompt-compression protocol (prefill exact; at P each KV head keeps a prompt subset; decode tokens kept), for each
layer and KV head the exact decomposition is computed at the decode queries t in [P, N) with retained set
X = kept prompt tokens ∪ decode tokens [P, t], evicted set E = prompt tokens not kept:
    o_full = λ·o_X + (1 − λ)·o_E,  λ = σ(LSE_X − LSE_E),  h = (1 − λ)·‖o_X − o_E‖ / ‖o_full‖ (relative headroom).
Retained sets: window-only (sinks + last W = 256 prompt tokens: v1's DROP floor), and tuned CAKE (τ1 2, τ2 1.5) / tuned
SnapKV (obs 32, kernel 7) selections at 15% and 35% (per-example budget). Concentration of the residual: entropy, n_eff = exp(H)
and max-prob of the attention restricted to E. The forward stays the full model (as in the Phase 1 profile).

Pre-stated reading (amtr-07, before any number): I1 is "promising" iff at 15% the residual headroom after selection is on
average >= 30% of the window-only headroom AND the residual is diffuse (n_eff >= 32) in a majority of heads.
Writes results/v2/step0_residual.json (per selector, budget: per-(layer, KV head) means + summary).

    AMTR_DEVICE=cpu python3 scripts/v2_step0_residual.py --n 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.competitors import CAKE, SelectAllocation, SnapKV  # noqa: E402
from amtr.data import load_model  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402

W, N_SINK, L_CTX = 256, 4, 8192


def decompose(q, k, v, keep, P, scale, chunk=256):
    """q (Hq, T, d) decode queries at P..P+T-1; k, v (Hkv, N, d); keep bool (Hkv, P). Per-(KV head) sums over queries
    and the query group: h, lambda, entropy_E, n_eff_E, maxp_E (+ counts of queries with a non-empty E)."""
    Hq, T, d = q.shape
    Hkv, N, _ = k.shape
    G = Hq // Hkv
    acc = {key: torch.zeros(Hkv, dtype=torch.float64) for key in ("h", "lam", "ent", "neff", "maxp", "n", "nE")}
    j = torch.arange(N)
    prompt_keep = torch.cat([keep, torch.ones(Hkv, N - P, dtype=torch.bool)], 1)  # decode tokens always retained
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        t = torch.arange(P + a, P + b)
        causal = j[None] <= t[:, None]  # (Tc, N)
        X = prompt_keep[:, None] & causal[None]  # (Hkv, Tc, N)
        E = (~prompt_keep)[:, None] & causal[None]
        s = torch.einsum("hgqd,hkd->hgqk", q[:, a:b].reshape(Hkv, G, b - a, d).float(), k.float()) * scale
        def lse_out(mask):
            sm = s.masked_fill(~mask[:, None], float("-inf"))
            l = torch.logsumexp(sm, -1)
            p = torch.exp(sm - torch.where(torch.isfinite(l), l, torch.zeros_like(l))[..., None])
            return l, p @ v.float()[:, None], p
        lX, oX, _ = lse_out(X)
        lE, oE, pE = lse_out(E)
        lam = torch.sigmoid(lX - lE)  # lE = -inf -> lam = 1
        o_full = lam[..., None] * oX + (1 - lam[..., None]) * oE
        h = (1 - lam) * (oX - oE).norm(dim=-1) / o_full.norm(dim=-1).clamp_min(1e-12)
        nonempty = torch.isfinite(lE)
        ent = -(pE.clamp_min(1e-30).log() * pE).sum(-1)
        for key, val in (("h", h), ("lam", lam)):
            acc[key] += val.sum((1, 2)).double()
        for key, val in (("ent", ent), ("neff", ent.exp()), ("maxp", pE.amax(-1))):
            acc[key] += torch.where(nonempty, val, torch.zeros_like(val)).sum((1, 2)).double()
        acc["n"] += G * (b - a)
        acc["nE"] += nonempty.sum((1, 2)).double()
    return acc


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2", "step0_residual.json"))
    args = ap.parse_args()
    model, tok = load_model()
    p = AttentionPatcher(model)
    L, H = p.n_layers, p.n_kv
    sels = {f"{n}_f{round(100 * f)}": pol for f in (0.15, 0.35) for n, pol in
            (("cake", CAKE(obs=32, tau1=2.0, tau2=1.5, frac=f)), ("snapkv", SnapKV(obs=32, kernel=7, frac=f)))}
    names = ["window"] + list(sels)
    tot = {nm: {key: torch.zeros(L, H, dtype=torch.float64) for key in ("h", "lam", "ent", "neff", "maxp", "n", "nE")}
           for nm in names}
    kept = {nm: torch.zeros(L, H, dtype=torch.float64) for nm in names}
    for i in range(args.n):
        ex = SUITE["pg19_val"](tok, L_CTX, i)
        P = ex.prefill_end
        for pol in sels.values():  # per-example budget; CAKE also fits its layer budgets from an exact prompt pass
            SelectAllocation(p, pol).prepare(model, ex.input_ids, P)
        p.hooks.clear()
        jw = torch.arange(P)
        win = ((jw < N_SINK) | (jw >= P - W))[None].repeat(H, 1)

        def hook(ctx, l=None):
            for nm in names:
                if nm == "window":
                    keep = win
                else:
                    kp, _ = sels[nm].select(ctx.layer_idx, ctx, P)
                    keep = torch.ones(H, P, dtype=torch.bool) if kp is None else kp.cpu()
                acc = decompose(ctx.q_r[0, :, P:].cpu(), ctx.k_r[0].cpu(), ctx.v[0].cpu(), keep, P, ctx.scale)
                for key, val in acc.items():
                    tot[nm][key][ctx.layer_idx] += val
                kept[nm][ctx.layer_idx] += keep.sum(1).double()
            return None
        for l in range(L):
            p.hooks[l] = hook
        model(ex.input_ids[None].to(model.device), use_cache=False, logits_to_keep=1)
        p.hooks.clear()
        print(f"doc {i} done", flush=True)
    res = {"spec": {"split": "pg19_val (validation books)", "n_docs": args.n, "L": L_CTX, "W": W, "n_sink": N_SINK,
                    "queries": "decode positions [P, N)", "cake": {"tau1": 2.0, "tau2": 1.5, "obs": 32},
                    "snapkv": {"obs": 32, "kernel": 7}},
           "reading": "I1 promising iff at 15% mean residual h after selection >= 30% of window-only h AND n_eff >= 32 "
                      "in a majority of heads (pre-stated by amtr-07)", "sets": {}}
    hw = tot["window"]["h"] / tot["window"]["n"]
    for nm in names:
        t = tot[nm]
        h = t["h"] / t["n"]
        neff = t["neff"] / t["nE"].clamp_min(1)
        entry = {"h": h.tolist(), "lambda": (t["lam"] / t["n"]).tolist(), "entropy_E": (t["ent"] / t["nE"].clamp_min(1)).tolist(),
                 "n_eff_E": neff.tolist(), "maxp_E": (t["maxp"] / t["nE"].clamp_min(1)).tolist(),
                 "frac_queries_with_E": (t["nE"] / t["n"]).tolist(), "kept_tokens_mean": (kept[nm] / args.n).tolist()}
        if nm != "window":
            ratio = h / hw.clamp_min(1e-12)
            entry["summary"] = {"mean_h_sel": float(h.mean()), "mean_h_window": float(hw.mean()),
                                "ratio_of_means": float(h.mean() / hw.mean()), "mean_of_ratios": float(ratio.mean()),
                                "median_ratio": float(ratio.median()),
                                "share_heads_neff_ge_32": float(((neff >= 32) & (t["nE"] > 0)).double().mean())}
        res["sets"][nm] = entry
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    for nm in names[1:]:
        print(nm, res["sets"][nm]["summary"])


if __name__ == "__main__":
    main()
