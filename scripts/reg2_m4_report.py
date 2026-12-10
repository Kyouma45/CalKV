"""Registration 2 M4 (OSF b5ewd; reported, no pre-stated reading): training budget. The recurrent-state variant (bank,
v2s2b_razor15) and CalKV (v2nostate_razor15), continued from their 200-step checkpoints to a fixed 600 steps (Adam restarts
at the resume). Qwen3-0.6B-Base, Razor 15%, VALIDATION (pg19_val key-token NLL, 20 docs; synthetic seed 1 EM).
Paired bootstrap over documents (10k, seed 0): each arm's gain over Razor at 200 and 600 steps, 600 − 200 per arm, and
bank − CalKV at 200 and at 600 steps.

    python3 scripts/reg2_m4_report.py
"""
import json

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_"
NAMES = {"razor": "tune_razor_razor_frac0.1_pg19val", "calkv200": "v2nostate_razor_f15_pg19_val",
         "calkv600": "v2nostate600_razor_f15_pg19_val", "bank200": "v2s2b_razor_bank_f15_pg19_val",
         "bank600": "v2s2b600_razor_bank_f15_pg19_val"}
SYN = {"calkv200": "v2nostate_razor_f15_syn", "calkv600": "v2nostate600_razor_f15_syn",
       "bank200": "v2s2b_razor_bank_f15_syn", "bank600": "v2s2b600_razor_bank_f15_syn"}
rows = {k: json.load(open(E + v + ".json"))["tasks"]["pg19_val"]["rows"] for k, v in NAMES.items()}
keep = [i for i in range(len(rows["razor"])) if all(rows[k][i]["nll_key"] is not None for k in rows)]
V = {k: np.array([rows[k][i]["nll_key"] for i in keep]) for k in rows}
idx = np.random.default_rng(0).integers(0, len(keep), (10000, len(keep)))


def ci(x):
    return [float(x.mean()), *np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist()]


out = {"status": "REPORTED (registration 2 M4, OSF b5ewd; no pre-stated reading)", "n_docs": len(keep), "files": NAMES,
       "key_nll": {k: float(v.mean()) for k, v in V.items()},
       "gain_over_razor": {k: ci(V["razor"] - V[k]) for k in ("calkv200", "calkv600", "bank200", "bank600")},
       "600_minus_200": {"calkv": ci(V["calkv600"] - V["calkv200"]), "bank": ci(V["bank600"] - V["bank200"])},
       "bank_minus_calkv": {"200": ci(V["bank200"] - V["calkv200"]), "600": ci(V["bank600"] - V["calkv600"])},
       "note": "differences in key-token NLL: negative = lower (better) NLL for the first arm"}
syn = {k: json.load(open(E + v + ".json"))["tasks"] for k, v in SYN.items()}
out["em_syn_seed1"] = {t: {k: syn[k][t]["mean"]["em"] for k in syn} for t in syn["calkv200"]}
json.dump(out, open("results/v2/reg2_m4_report.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_docs", "key_nll", "gain_over_razor", "600_minus_200", "bank_minus_calkv")}, indent=1))
print("wrote results/v2/reg2_m4_report.json")
