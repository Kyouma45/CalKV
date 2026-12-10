"""RULER @16K decision (PLAN December item 1; rule confirmed by the user 2026-11-30 ~12:50 IST, before any CalKV RULER
number): CalKV vs its base. Everything is computed from the per-example rows (never from a stored 'avg'):
task score = 100 * mean of per-example scores; RULER average = mean of the 13 task scores. Paired bootstrap over
examples within each task (the same resampled indices for both arms; 10k resamples, seed 0) of the difference in
RULER average (ours - base). Non-inferior iff the lower 95% bound > -2 points; superior iff it is > 0. Per-task
differences reported. Writes a DRAFT decision JSON (the user confirms).

    python3 scripts/ruler_decide.py --ours ruler16k_n100_razor_calkv --ref ruler16k_n100_razor --out results/v2/decision_ruler16k_razor25.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ours", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen3-8B-Base")
ap.add_argument("--margin", type=float, default=2.0)
args = ap.parse_args()


def rows(name):
    d = json.load(open(f"results/ruler/{args.model}_{name}.json"))
    return {t: v["rows"] for t, v in d["tasks"].items()}


o, r = rows(args.ours), rows(args.ref)
tasks = sorted(o)
assert set(tasks) == set(r) and len(tasks) == 13, (sorted(o), sorted(r))
for t in tasks:  # pair by example index
    assert [x["index"] for x in o[t]] == [x["index"] for x in r[t]], t
so = {t: np.array([x["score"] for x in o[t]], float) for t in tasks}
sr = {t: np.array([x["score"] for x in r[t]], float) for t in tasks}
avg_o = float(np.mean([100 * so[t].mean() for t in tasks]))
avg_r = float(np.mean([100 * sr[t].mean() for t in tasks]))
rng = np.random.default_rng(0)
B = 10000
diff = np.zeros(B)
for t in tasks:
    n = len(so[t])
    idx = rng.integers(0, n, (B, n))
    diff += 100 * (so[t][idx].mean(1) - sr[t][idx].mean(1))
diff /= len(tasks)
lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
out = {"status": "DRAFT (needs the user's direct confirmation)",
       "rule": f"RULER average difference (ours - ref) over the 13 tasks; paired bootstrap over examples within tasks (10k, seed 0). "
               f"Non-inferior iff the lower 95% bound > -{args.margin} points; superior iff > 0 (PLAN item 1, user-confirmed).",
       "ours": args.ours, "ref": args.ref, "ruler_avg_ours": avg_o, "ruler_avg_ref": avg_r, "diff": avg_o - avg_r,
       "ci95": [lo, hi], "non_inferior": lo > -args.margin, "superior": lo > 0,
       "per_task": {t: {"ours": 100 * so[t].mean(), "ref": 100 * sr[t].mean(), "diff": 100 * (so[t].mean() - sr[t].mean()),
                        "n": len(so[t])} for t in tasks}}
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("ruler_avg_ours", "ruler_avg_ref", "diff", "ci95", "non_inferior", "superior")}, indent=1))
