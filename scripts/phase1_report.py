"""Summarize Phase 1 results into docs/RESULTS_phase1.md (tables only; numbers come from results/phase1)."""
from __future__ import annotations

import json
import os
import sys

import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1")
L_CTX, W = 4096, 512
G = 2  # query heads per KV head (Qwen3-0.6B: 16 / 8)


def kv(x: torch.Tensor, how: str = "max") -> torch.Tensor:
    """(L, Hq) -> (L, Hkv) aggregated over the query heads of each KV head."""
    x = x.view(x.shape[0], -1, G)
    return x.amax(-1) if how == "max" else x.amin(-1)


def rho(a, b) -> float:
    return float(spearmanr(a.flatten().numpy(), b.flatten().numpy()).statistic)


def fmt_grid(x: torch.Tensor, fmt="{:5.2f}") -> str:
    lines = ["| layer | " + " | ".join(f"kv{h}" for h in range(x.shape[1])) + " |",
             "|---|" + "---|" * x.shape[1]]
    for l in range(x.shape[0]):
        lines.append(f"| {l} | " + " | ".join(fmt.format(v) for v in x[l].tolist()) + " |")
    return "\n".join(lines)


def main():
    out = []
    prof = torch.load(f"{R}/profile_L{L_CTX}.pt")
    pd, pq = prof["docs"], prof["niah_query"]

    # ---- 1. global statistics per window ------------------------------------------------------------
    out.append("## 1. How much attention leaves the window? (WikiText docs, 4K tokens, 4 sinks)\n")
    out.append("| W | mean m_out | heads with mean m_out > 0.1 | mean rel. headroom | p99 rel. headroom (median head) | sink mass |")
    out.append("|---|---|---|---|---|---|")
    for w in sorted(pd):
        s = {k: v.mean(0) for k, v in pd[w].items()}
        out.append(f"| {w} | {s['m_out_mean'].mean():.3f} | {(s['m_out_mean'] > 0.1).float().mean():.0%} | "
                   f"{s['relhead_mean'].mean():.3f} | {s['relhead_p99'].median():.3f} | {s['sink_mass_mean'].mean():.3f} |")

    s = {k: v.mean(0) for k, v in pd[W].items()}
    sq = {k: v.mean(0) for k, v in pq[W].items()}
    out.append(f"\n### Relative eviction headroom per KV head (W={W}; max over its query heads; docs)\n")
    out.append(fmt_grid(kv(s["relhead_mean"])))
    out.append(f"\n### Out-of-window mass at the NIAH question/answer queries (W={W}; max over query heads)\n")
    out.append(fmt_grid(kv(sq["m_out_mean"])))

    # ---- 2. proxies vs ground truth ------------------------------------------------------------------
    sens_path = f"{R}/sens_head_L{L_CTX}_W{W}.pt"
    proxies = {
        "attention entropy (proposal; low = keep)": -kv(s["ent_full_mean"], "min"),
        "m_out mean": kv(s["m_out_mean"]),
        "m_out p99": kv(s["m_out_p99"]),
        "rel. headroom mean": kv(s["relhead_mean"]),
        "rel. headroom p99": kv(s["relhead_p99"]),
        "abs. headroom mean": kv(s["head_mean"]),
        "max prob within E (concentration)": kv(s["maxp_E_w"]),
        "NIAH-query m_out": kv(sq["m_out_mean"]),
        "NIAH-query rel. headroom": kv(sq["relhead_mean"]),
    }
    if os.path.exists(sens_path):
        sens = torch.load(sens_path)
        out.append(f"\n## 2. Which proxy predicts eviction damage? (Spearman ρ over 224 KV heads, W={W})\n")
        out.append(f"Ground truth: evict one KV head (sinks + window), measure ΔNLL on 4 held-out docs (positions ≥ 1024) "
                   f"and Δ answer log-prob on 4 held-out NIAH prompts. Base NLL {sens['base'][0]:.4f}.\n")
        out.append("| proxy (higher = more dangerous to evict) | ρ vs ΔNLL | ρ vs −Δlogp (NIAH) |")
        out.append("|---|---|---|")
        for name, x in proxies.items():
            out.append(f"| {name} | {rho(x, sens['d_nll']):+.3f} | {rho(x, -sens['d_logp']):+.3f} |")
        out.append(f"\nρ(ΔNLL, −Δlogp) = {rho(sens['d_nll'], -sens['d_logp']):+.3f}\n")
        dn = sens["d_nll"]
        top = dn.flatten().argsort(descending=True)[:10]
        out.append("Most damaging single-head evictions (ΔNLL): " + ", ".join(
            f"L{int(i) // 8}.kv{int(i) % 8} ({dn.flatten()[i]:+.4f})" for i in top))
        tl = (-sens["d_logp"]).flatten().argsort(descending=True)[:10]
        out.append("\nMost damaging for NIAH (Δlogp): " + ", ".join(
            f"L{int(i) // 8}.kv{int(i) % 8} ({sens['d_logp'].flatten()[i]:+.3f})" for i in tl))
        out.append(f"\nShare of total single-head ΔNLL in the top 10% of heads: "
                   f"{dn.clamp_min(0).flatten().sort(descending=True).values[:22].sum() / dn.clamp_min(0).sum():.0%}")

        # 2b. taxonomy: headroom tercile x concentration split, with the damage in each cell
        out.append("\n### Where the damage lives: headroom × concentration (KV heads; sum of single-head ΔNLL)\n")
        hr = proxies["rel. headroom mean"].flatten()
        conc = proxies["max prob within E (concentration)"].flatten()
        q1, q2 = hr.quantile(1 / 3), hr.quantile(2 / 3)
        cm = conc.median()
        out.append("| headroom tercile | diffuse (# heads, ΣΔNLL, ΣΔlogp) | concentrated (# heads, ΣΔNLL, ΣΔlogp) |")
        out.append("|---|---|---|")
        for name, m in (("low", hr <= q1), ("mid", (hr > q1) & (hr <= q2)), ("high", hr > q2)):
            cells = []
            for cmask in (conc <= cm, conc > cm):
                mm = m & cmask
                cells.append(f"{int(mm.sum())}, {dn.flatten()[mm].sum():+.4f}, {sens['d_logp'].flatten()[mm].sum():+.3f}")
            out.append(f"| {name} | " + " | ".join(cells) + " |")

    lay_path = f"{R}/sens_layer_L{L_CTX}_W{W}.pt"
    if os.path.exists(lay_path):
        sl = torch.load(lay_path)
        out.append(f"\n## 3. Whole-layer eviction (W={W})\n")
        out.append("| layer | ΔNLL | NIAH acc | Δlogp | layer mean rel. headroom | layer mean entropy |")
        out.append("|---|---|---|---|---|---|")
        for l in range(sl["d_nll"].shape[0]):
            out.append(f"| {l} | {sl['d_nll'][l]:+.4f} | {sl['niah_acc'][l]:.2f} | {sl['d_logp'][l]:+.3f} | "
                       f"{s['relhead_mean'][l].mean():.3f} | {s['ent_full_mean'][l].mean():.2f} |")
        out.append(f"\nρ(layer entropy → keep, ΔNLL) = {rho(-s['ent_full_mean'].mean(-1), sl['d_nll']):+.3f}; "
                   f"ρ(layer headroom, ΔNLL) = {rho(s['relhead_mean'].mean(-1), sl['d_nll']):+.3f}")

    # ---- 3. stability ----------------------------------------------------------------------------------
    out.append(f"\n## 4. Are head roles stable across inputs? (Spearman ρ of per-KV-head rel. headroom, W={W})\n")
    rh = pd[W]["relhead_mean"]  # (n_inputs, L, Hq)
    a, b = kv(rh[:4].mean(0)), kv(rh[4:].mean(0))
    out.append(f"* docs 0–3 vs docs 4–7: ρ = {rho(a, b):+.3f}")
    out.append(f"* docs vs NIAH question queries: ρ = {rho(kv(rh.mean(0)), kv(pq[W]['relhead_mean'].mean(0))):+.3f}")
    per_doc = [kv(rh[i]) for i in range(rh.shape[0])]
    pair = [rho(per_doc[i], per_doc[j]) for i in range(len(per_doc)) for j in range(i + 1, len(per_doc))]
    out.append(f"* single doc vs single doc: median ρ = {torch.tensor(pair).median():+.3f} (min {min(pair):+.3f})")
    w2 = {w: kv(pd[w]["relhead_mean"].mean(0)) for w in pd}
    ws = sorted(w2)
    out.append(f"* across window sizes: ρ(W={ws[0]}, W={ws[-1]}) = {rho(w2[ws[0]], w2[ws[-1]]):+.3f}")

    # ---- 4. curves ---------------------------------------------------------------------------------------
    cpath = f"{R}/curves_L{L_CTX}_W{W}.json"
    if os.path.exists(cpath):
        c = json.load(open(cpath))
        out.append(f"\n## 5. Evict the k% least-dangerous KV heads by each ranking (W={W}, held-out docs + 12 NIAH)\n")
        out.append(f"Base: NLL {c['base']['nll']:.4f}, NIAH acc {c['base']['acc']:.2f}.\n")
        fr = [p["frac"] for p in next(iter(c["curves"].values()))]
        out.append("| ranking | " + " | ".join(f"ΔNLL / acc @ {f:.0%}" for f in fr) + " |")
        out.append("|---|" + "---|" * len(fr))
        for name, pts in c["curves"].items():
            out.append(f"| {name} | " + " | ".join(f"{p['d_nll']:+.4f} / {p['acc']:.2f}" for p in pts) + " |")

    path = os.path.join(ROOT, "docs", "RESULTS_phase1.md")
    with open(path, "w") as f:
        f.write("# Phase 1 Results: Head Profiling (Qwen3-0.6B-Base, 4K context)\n\n"
                "Generated by `scripts/phase1_report.py` from `results/phase1/`. "
                "m_out = attention mass on evicted tokens; rel. headroom = (1−λ)‖o_X − o_E‖ / ‖o_full‖ "
                "(the error pure eviction causes, which is the most any fold can remove).\n\n")
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
