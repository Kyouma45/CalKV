"""Registration 2 Section 4 (OSF b5ewd; reported): sequential layer-local fitting in the six-layer setting (layers 8, 12,
14, 24, 25, 26; B3 bank, bf16; each layer fitted on inputs from the already-compressed earlier layers), against plain
layer-local fitting and joint calibration in the same setting. Qwen3-0.6B-Base, VALIDATION: pg19_val key-token NLL (paired
bootstrap over documents, 10k, seed 0) and synthetic EM (seed 1).

    python3 scripts/reg2_seq_report.py
"""
import json

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_"
ARMS = {"local": "v2r2_six_local_B3bf16", "sequential": "v2r2_six_seq_B3bf16", "joint": "v2r2_six_joint_B3bf16"}
rows = {k: json.load(open(E + v + "_pg19_val.json"))["tasks"]["pg19_val"]["rows"] for k, v in ARMS.items()}
keep = [i for i in range(len(rows["local"])) if all(rows[k][i]["nll_key"] is not None for k in rows)]
V = {k: np.array([rows[k][i]["nll_key"] for i in keep]) for k in rows}
idx = np.random.default_rng(0).integers(0, len(keep), (10000, len(keep)))


def ci(x):
    return [float(x.mean()), *np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist()]


syn = {k: json.load(open(E + v + "_syn.json"))["tasks"] for k, v in ARMS.items()}
out = {"status": "REPORTED (registration 2 Section 4, OSF b5ewd; six-layer setting, VALIDATION)", "files": ARMS,
       "n_docs": len(keep), "key_nll": {k: float(v.mean()) for k, v in V.items()},
       "sequential_minus_local": ci(V["sequential"] - V["local"]),
       "sequential_minus_joint": ci(V["sequential"] - V["joint"]),
       "joint_minus_local": ci(V["joint"] - V["local"]),
       "note": "differences in key-token NLL: negative = lower (better) NLL for the first arm",
       "em_syn_seed1": {t: {k: syn[k][t]["mean"]["em"] for k in ARMS} for t in syn["local"]}}
json.dump(out, open("results/v2/reg2_seq_report.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_docs", "key_nll", "sequential_minus_local", "sequential_minus_joint", "joint_minus_local")}, indent=1))
print("wrote results/v2/reg2_seq_report.json")
