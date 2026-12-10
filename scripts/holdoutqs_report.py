"""Fresh holdout, query shift (PLAN, fresh-holdout specification fixed 2026-12-01 ~11:09 IST; reported, not deciding):
Qwen3-0.6B-Base, budget 15%, seed 9, n = 100. Contrasts Razor + CalKV vs Razor and Razor + CalKV vs KVzip, on mtq_agnostic
(main), mtq and multiturn overall EM, with paired bootstrap CIs over examples (10k, seed 0, one stream per contrast), plus
per-turn EM for every arm. mtq / mtq_agnostic come from `holdoutqs_<arm>_f15`, multiturn from `holdout_<arm>_f15_syn`.
Same computation as scripts/testD_report.py. Arms whose files are missing are listed, not skipped silently.
Writes results/v2/holdoutqs_report.json."""
import json
import os

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_"
METHODS = ["razornostate", "razor", "kvzip"]
TASKS = ["mtq_agnostic", "mtq", "multiturn"]


def load(m):
    qs, syn = f"{E}holdoutqs_{m}_f15.json", f"{E}holdout_{m}_f15_syn.json"
    if not os.path.exists(qs):
        return None
    t = json.load(open(qs))["tasks"]
    if os.path.exists(syn):  # multiturn comes from the main synthetic file, which may land later
        t["multiturn"] = json.load(open(syn))["tasks"]["multiturn"]
    assert all(len(t[k]["rows"]) == 100 for k in TASKS if k in t), m
    return t


def boot(x, seed):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    mm = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


res = {"status": "REPORTED (fresh-holdout specification, 2026-12-01 ~11:09 IST; not deciding)", "budget": 0.15, "seed": 9,
       "n": 100, "methods": {}, "contrasts": {}, "missing": []}
data = {m: load(m) for m in METHODS}
for m, t in data.items():
    if t is None:
        res["missing"].append(m)
        continue
    res["methods"][m] = {k: {kk: v for kk, v in t[k]["mean"].items() if kk.startswith("em")} for k in TASKS if k in t}
    res["missing"] += [f"{m}:{k}" for k in TASKS if k not in t]
seed = 0
for ours, ref in (("razornostate", "razor"), ("razornostate", "kvzip")):
    if data[ours] is None or data[ref] is None:
        seed += len(TASKS)  # keep each contrast's bootstrap stream fixed whatever lands first
        continue
    for k in TASKS:
        if k not in data[ours] or k not in data[ref]:
            seed += 1
            continue
        a = np.array([r["em"] for r in data[ours][k]["rows"]]); b = np.array([r["em"] for r in data[ref][k]["rows"]])
        g, ci = boot(a - b, seed); seed += 1
        res["contrasts"][f"{ours}_vs_{ref}_{k}"] = {"ours": float(a.mean()), "ref": float(b.mean()), "gain": g, "ci95": ci, "n": len(a)}
json.dump(res, open("results/v2/holdoutqs_report.json", "w"), indent=1)
for name, c in res["contrasts"].items():
    print(f"{name:42s} {c['ours']:.3f} vs {c['ref']:.3f}  gain {c['gain']:+.3f} CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
for m, v in res["methods"].items():
    print(m, {k: {kk: round(x, 3) for kk, x in v[k].items()} for k in v})
print("missing:", res["missing"])
