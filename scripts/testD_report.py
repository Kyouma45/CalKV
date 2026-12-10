"""D on the TEST set (PLAN, pre-registered 2026-11-30 ~16:10; reported, not deciding): per-turn / overall EM for every
method, and the primary contrasts with paired bootstrap CIs over examples (10k, seed 0, one stream per contrast):
Razor + CalKV vs Razor, and Razor + CalKV vs KVzip, on mtq_agnostic and mtq overall EM (+ multiturn, reported).
Writes results/v2/testD_report.json."""
import json
import os

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_testD_{}_f15.json"
METHODS = ["full", "razornostate", "razorbank", "razor", "cakenostate", "cakebank", "cake", "snapkv", "streaming", "lighttransfer", "kvzip"]
TASKS = ["mtq_agnostic", "mtq", "multiturn"]


def load(m):
    p = E.format(m)
    return json.load(open(p))["tasks"] if os.path.exists(p) else None


def boot(x, seed):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    mm = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


res = {"status": "REPORTED (pre-registered 2026-11-30 ~16:10; not deciding)", "budget": 0.15, "seed": 0, "n": 20,
       "methods": {}, "contrasts": {}, "missing": []}
data = {m: load(m) for m in METHODS}
for m, t in data.items():
    if t is None:
        res["missing"].append(m)
        continue
    res["methods"][m] = {k: {kk: v for kk, v in t[k]["mean"].items() if kk.startswith("em")} for k in TASKS}
seed = 0
for ours, ref in (("razornostate", "razor"), ("razornostate", "kvzip"), ("razornostate", "razorbank")):
    if data[ours] is None or data[ref] is None:
        continue
    for k in TASKS:
        a = np.array([r["em"] for r in data[ours][k]["rows"]]); b = np.array([r["em"] for r in data[ref][k]["rows"]])
        g, ci = boot(a - b, seed); seed += 1
        res["contrasts"][f"{ours}_vs_{ref}_{k}"] = {"ours": float(a.mean()), "ref": float(b.mean()), "gain": g, "ci95": ci, "n": len(a)}
json.dump(res, open("results/v2/testD_report.json", "w"), indent=1)
for name, c in res["contrasts"].items():
    print(f"{name:42s} {c['ours']:.3f} vs {c['ref']:.3f}  gain {c['gain']:+.3f} CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
print("missing:", res["missing"])
