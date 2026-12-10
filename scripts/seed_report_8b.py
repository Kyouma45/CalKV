"""8B seed replicates at 25% (PLAN; reported, not re-deciding): per seed, the key-NLL and deciding-task EM gain of
Razor + CalKV over RazorAttention (8b_razor_f25) with paired-bootstrap 95% CIs (same procedure as v2_test_decide.py;
deciding tasks fixed by the pilot decision), plus the mean +- spread over seeds. Writes results/v2/seedrep_8b_f25.json."""
import json
import sys

import numpy as np

E = "results/eval/Qwen3-8B-Base_{}.json"
DEC = json.load(open("results/v2/decision_8b_pilot_f25.json"))
TASKS = [t for t in DEC["deciding_tasks"] if t != "pg19_key_nll"]
rng = np.random.default_rng(0)


def boot(x):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load(n):
    return json.load(open(E.format(n)))["tasks"]


ref = load("8b_razor_f25")
names = sys.argv[1:] or ["8b_calkv_f25", "8b_calkv_s2_f25"]
out = {"status": "REPORTED (seed replicates; not re-deciding)", "ref": "8b_razor_f25", "deciding_tasks": TASKS, "seeds": {}}
for n in names:
    o = load(n)
    pairs = np.array([(a["nll_key"], b["nll_key"]) for a, b in zip(ref["pg19"]["rows"], o["pg19"]["rows"])])
    kp, kci = boot(pairs[:, 0] - pairs[:, 1])
    d = np.mean([np.array([r["em"] for r in o[t]["rows"]]) - np.array([r["em"] for r in ref[t]["rows"]]) for t in TASKS], 0)
    ep, eci = boot(d)
    out["seeds"][n] = {"key_nll": float(o["pg19"]["mean"]["nll_key"]), "key_nll_gain": kp, "key_ci95": kci, "em_gain": ep, "em_ci95": eci,
                       "per_task_em": {t: float(o[t]["mean"]["em"]) for t in o if t != "pg19"}}
g = np.array([v["key_nll_gain"] for v in out["seeds"].values()])
out["key_nll_gain_mean"], out["key_nll_gain_spread"] = float(g.mean()), [float(g.min()), float(g.max())]
out["key_nll_gain_sd"] = float(g.std(ddof=1)) if len(g) > 1 else None
json.dump(out, open("results/v2/seedrep_8b_f25.json", "w"), indent=1)
for n, v in out["seeds"].items():
    print(f"{n:18s} key {v['key_nll']:.3f} gain {v['key_nll_gain']:+.3f} CI [{v['key_ci95'][0]:+.3f}, {v['key_ci95'][1]:+.3f}]  EM {v['em_gain']:+.4f} CI {[round(x, 4) for x in v['em_ci95']]}")
print(f"mean gain {out['key_nll_gain_mean']:+.3f}  range {[round(x, 3) for x in out['key_nll_gain_spread']]}  sd {out['key_nll_gain_sd']}")
