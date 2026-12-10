"""Registration 5 §2 (filed zcb89; reported, with registration 2's reading): M1 (shuffled) / M2a (constant) statistics on
the 8B TEST set. Share of CalKV's key-token NLL gain over the base that each variant keeps (paired bootstrap over
documents, 10k, seed 0, ratio of means); CalKV (own) vs M1; EM per task. Parity of the own pass with the original TEST
rows is checked first and recorded.

    python3 scripts/reg5_m1m2a_report.py --config razor25_8b    # base 8b_razor_f25, CalKV 8b_calkv_f25
    python3 scripts/reg5_m1m2a_report.py --config cake10_8b     # base 8b_cake_f10,  CalKV 8b_cakecalkv_f10
"""
import argparse
import json

import numpy as np

E = None  # set after parsing (model prefix)
SYN = ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "cwe", "multiturn"]
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["razor25_8b", "cake10_8b", "razor25_14b"])
ap.add_argument("--model", default="Qwen3-8B-Base")
args = ap.parse_args()
E = f"results/eval/{args.model}_"
base, calkv = {"razor25_8b": ("8b_razor_f25", "8b_calkv_f25"), "cake10_8b": ("8b_cake_f10", "8b_cakecalkv_f10"),
               "razor25_14b": ("14b_razor_f25", None)}[args.config]  # 14B: the own pass IS CalKV's TEST arm


def arm(a, t):
    return json.load(open(f"{E}statsctl_{args.config}_{a}_{t}_test.json"))["tasks"][t]


R = json.load(open(E + base + ".json"))["tasks"]
own = arm("own", "pg19")["rows"]
if calkv is None:  # registration 6 §6 (14B): no separate CalKV TEST run; the own pass is CalKV's TEST arm
    parity = "n/a (the own pass is CalKV's TEST arm)"
else:
    C = json.load(open(E + calkv + ".json"))["tasks"]
    parity = {"max_abs_dkey": max(abs(a["nll_key"] - b["nll_key"]) for a, b in zip(own, C["pg19"]["rows"])
                                  if a["nll_key"] is not None and b["nll_key"] is not None),
              "n_key_identical": all(a["n_key"] == b["n_key"] for a, b in zip(own, C["pg19"]["rows"])),
              "em_rows_identical": {t: [x["em"] for x in arm("own", t)["rows"]] == [x["em"] for x in C[t]["rows"]] for t in SYN}}
rows = {a: arm(a, "pg19")["rows"] for a in ("own", "shuffle", "const")}
rb = R["pg19"]["rows"]
keep = [i for i in range(len(rb)) if all(x[i]["nll_key"] is not None for x in [rb] + list(rows.values()))]
B = np.array([rb[i]["nll_key"] for i in keep])
V = {a: np.array([rows[a][i]["nll_key"] for i in keep]) for a in rows}
rng = np.random.default_rng(0)
idx = rng.integers(0, len(keep), (10000, len(keep)))
gc = B - V["own"]
out = {"status": f"REPORTED (registration 5 §2, filed zcb89; {args.config}, TEST)", "base": base, "calkv": calkv,
       "parity_own_vs_original": parity, "n_docs": len(keep),
       "key_nll": {"base": float(B.mean()), **{a: float(V[a].mean()) for a in V}},
       "calkv_gain": [float(gc.mean()), *np.percentile(gc[idx].mean(1), [2.5, 97.5]).tolist()], "variants": {}}
for a, lab in (("shuffle", "M1_shuffled"), ("const", "M2a_constant")):
    gv = B - V[a]
    share = float(gv.mean() / gc.mean())
    sb = gv[idx].mean(1) / gc[idx].mean(1)
    d = V[a] - V["own"]
    out["variants"][lab] = {"share_of_calkv_gain": [share, *np.percentile(sb, [2.5, 97.5]).tolist()],
                            "variant_minus_own": [float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist()],
                            "reading": ("B (distribution-shift repair)" if share >= 0.75 else
                                        "A (discarded content matters)" if share <= 0.25 else "mixed")}
out["em"] = {t: {"base": R[t]["mean"]["em"], **{a: arm(a, t)["mean"]["em"] for a in ("own", "shuffle", "const")}} for t in SYN}
if args.config == "razor25_14b":  # registration 6 §6: content share and the pre-stated size-trend reading
    sh = out["variants"]["M1_shuffled"]["share_of_calkv_gain"]
    out["status"] = "REPORTED (registration 6 §6, OSF w6q72; Qwen3-14B-Base, Razor 25%, TEST)"
    out["content_share"] = [1 - sh[0], 1 - sh[2], 1 - sh[1]]  # 1 - shuffled share (interval flips)
    out["trend_bound_8b"] = 0.271  # 1 - 0.729, the 8B TEST Razor-25% shuffled-share lower bound (registration 5 §2)
    out["trend_reading"] = ("not growing beyond 8B" if out["content_share"][0] <= out["trend_bound_8b"] else
                            "growing with size")
    path = "results/v2/reg6_statsctl_Qwen3-14B-Base_test_razor25.json"
else:
    path = f"results/v2/reg5_m1m2a_8b_test_{args.config.split('_')[0]}.json"
json.dump(out, open(path, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("parity_own_vs_original", "n_docs", "key_nll", "calkv_gain")}, indent=1))
for lab, v in out["variants"].items():
    print(lab, "share %.3f [%.3f, %.3f]" % tuple(v["share_of_calkv_gain"]), "| variant − own %+.4f [%.4f, %.4f]" % tuple(v["variant_minus_own"]), "|", v["reading"])
print("EM:", {t: {k: round(x, 3) for k, x in v.items()} for t, v in out["em"].items()})
print("wrote", path)
