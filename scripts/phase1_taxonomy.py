"""Phase 1 decision gate (idea.md Fix 2): two-axis taxonomy per KV head and per layer.

Axis (a) "is there anything to recover?"   : relative eviction headroom h (mean over prose queries)
Axis (b) "can a state recover it?"         : concentration of evicted attention. Retrieval spikes are rare in time,
         so concentration is taken at NIAH question/answer queries (max prob within E) as well as on prose
         (effective support exp(H_E)).
Types: A = low h -> DROP;  B = high h & diffuse -> FOLD;  C = high h & concentrated -> EXACT.
Writes results/phase1/taxonomy_W512.json (counts for a grid of thresholds + per-layer/per-head labels at defaults).
"""
import argparse
import json
import os

import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1")
ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=4096)
ap.add_argument("--W", type=int, default=512)
ap.add_argument("--profile", default="", help="profile file suffix, e.g. _pg19validation (Phase 2b F3)")
ap.add_argument("--top_k", type=int, default=6, help="report the top-k type-B/B* layers by headroom (F3 selection)")
args = ap.parse_args()
L_CTX, W = args.L, args.W
prof = torch.load(f"{R}/profile_L{L_CTX}{args.profile}.pt")
pd = {k: v.mean(0) for k, v in prof["docs"][W].items()}  # (L, Hq)
pq = {k: v.mean(0) for k, v in prof["niah_query"][W].items()}
NL, HQ = pd["relhead_mean"].shape
G = 2 if HQ == 16 else HQ // 8  # query heads per KV head (Qwen3: 8 KV heads)
sl_path = f"{R}/sens_layer_L{L_CTX}_W{W}.pt"
sl = torch.load(sl_path)["d_nll"] if os.path.exists(sl_path) else torch.full((NL,), float("nan"))


def kv(x, how="max"):
    x = x.view(x.shape[0], -1, G)
    return x.amax(-1) if how == "max" else x.amin(-1)


h = kv(pd["relhead_mean"])  # (28, 8): worst query head decides
h99 = kv(pd["relhead_p99"])
conc_niah = kv(pq["maxp_E_w"])  # concentration at retrieval time
neff = kv(pd["ent_E_w"].exp(), "min")  # effective evicted support on prose (smallest over the group)


def classify(t_h, t_conc, t_neff):
    high = h >= t_h
    conc = (conc_niah >= t_conc) | (neff <= t_neff)
    lab = torch.full(h.shape, "A", dtype=object) if False else None
    A = ~high
    C = high & conc
    B = high & ~conc
    return A, B, C


res = {"grid": [], "defaults": {"t_h": 0.10, "t_conc": 0.30, "t_neff": 32}}
print(f"L={L_CTX} W={W}: KV-head taxonomy ({NL * 8} heads): fractions A(drop) / B(fold) / C(exact)")
for t_h in (0.05, 0.10, 0.20):
    for t_conc in (0.2, 0.3, 0.5):
        A, B, C = classify(t_h, t_conc, 32)
        row = {"t_h": t_h, "t_conc": t_conc, "A": int(A.sum()), "B": int(B.sum()), "C": int(C.sum())}
        res["grid"].append(row)
        print(f"  h≥{t_h:.2f}, conc≥{t_conc:.1f}: A={row['A']:3d} B={row['B']:3d} C={row['C']:3d}  "
              f"(B = {row['B'] / (NL * 8):.0%})")

A, B, C = classify(0.10, 0.30, 32)
lab = torch.where(A, 0, torch.where(B, 1, 2))
names = "ABC"
res["kv_labels"] = [[names[int(x)] for x in row] for row in lab]
# layer level: type by mean headroom; a layer needs EXACT if any high-h head is concentrated
lh = h.mean(-1)
layer_types = []
for l in range(NL):
    if lh[l] < 0.10:
        t = "A"
    elif C[l].any():
        t = "C" if C[l].sum() >= 2 else "B*"  # B* = mostly foldable, 1 concentrated head
    else:
        t = "B"
    layer_types.append(t)
res["layers"] = [{"layer": l, "type": layer_types[l], "h_mean": round(float(lh[l]), 3),
                  "n_A": int(A[l].sum()), "n_B": int(B[l].sum()), "n_C": int(C[l].sum()),
                  "gt_dNLL": round(float(sl[l]), 5)} for l in range(NL)]
print("\nPer layer (defaults h≥0.10, conc≥0.3): type, mean h, #A/#B/#C KV heads, ground-truth ΔNLL of evicting the layer")
for r in res["layers"]:
    print(f"  L{r['layer']:2d} {r['type']:2s} h={r['h_mean']:.3f} A/B/C={r['n_A']}/{r['n_B']}/{r['n_C']} ΔNLL={r['gt_dNLL']:+.4f}")
for t in ("A", "B", "B*", "C"):
    ls = [r for r in res["layers"] if r["type"] == t]
    print(f"type {t:2s}: {len(ls):2d} layers, ΣΔNLL={sum(r['gt_dNLL'] for r in ls):+.4f}")
# threshold-robust summaries (layer level, ground-truth ΔNLL of whole-layer eviction)
conc_l = conc_niah.amax(-1)
dn = sl.clamp_min(0)
tot = float(dn.sum())
res["robust"] = {
    "dnll_share_above_median_headroom": float(dn[lh > lh.median()].sum() / tot),
    "dnll_share_above_median_concentration": float(dn[conc_l > conc_l.median()].sum() / tot),
    "dnll_share_high_h_and_diffuse": float(dn[(lh > lh.median()) & (conc_l <= conc_l.median())].sum() / tot),
    "rho_headroom_dnll": float(spearmanr(lh.numpy(), sl.numpy()).statistic),
    "rho_concentration_dnll": float(spearmanr(conc_l.numpy(), sl.numpy()).statistic),
    "B_share_kv_heads_grid": [r["B"] / (NL * 8) for r in res["grid"]],
}
print("\nthreshold-robust:", {k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in res["robust"].items()})
res["config"] = {"L": L_CTX, "W": W, "profile": f"profile_L{L_CTX}{args.profile}.pt"}
ranked = sorted([r for r in res["layers"] if r["type"] in ("B", "B*")], key=lambda r: -r["h_mean"])
res["top_typeB_by_headroom"] = [r["layer"] for r in ranked[: args.top_k]]
print(f"top-{args.top_k} type-B/B* layers by headroom: {res['top_typeB_by_headroom']}")
json.dump(res, open(f"{R}/taxonomy_L{L_CTX}_W{W}{args.profile}.json", "w"), indent=1)
