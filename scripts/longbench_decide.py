"""Registration 6 §5 (OSF w6q72) = registration 2 §7's LongBench rule, unchanged: on the average of the six dataset scores
(F1 x 100), the difference ours − comparator, with a paired bootstrap over examples within each dataset (10,000 resamples,
seed 0; each resample draws every dataset's examples independently, then averages the six dataset means):
  - non-inferior if the lower 95% bound of the difference is above −2 points;
  - superior if it is above 0.
Full attention is reported as the reference. DRAFT until the user confirms the decision directly.

    python3 scripts/longbench_decide.py --model Qwen3-8B --ours q8i_lb_razor_calkv_f25 --ref q8i_lb_razor_f25 \
        --full q8i_lb_full --out results/v2/decision_lb_razor25.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ours", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--full", default="")
ap.add_argument("--out", required=True)
args = ap.parse_args()
DATASETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]


def load(name):
    """Per-example F1 x 100, NaN where the configuration was infeasible (N/A, never squeezed)."""
    d = json.load(open(f"results/longbench/{args.model}_{name}.json"))["datasets"]
    assert set(DATASETS) <= set(d), f"{name}: missing datasets {set(DATASETS) - set(d)}"
    return {ds: np.array([np.nan if r["score"] is None else 100.0 * r["score"] for r in d[ds]["rows"]]) for ds in DATASETS}


O0, R0 = load(args.ours), load(args.ref)
keep = {}  # user decision 2026-12-03: an example infeasible in either arm is excluded from BOTH (paired)
for ds in DATASETS:
    assert len(O0[ds]) == len(R0[ds]), ds
    keep[ds] = ~(np.isnan(O0[ds]) | np.isnan(R0[ds]))
O = {ds: O0[ds][keep[ds]] for ds in DATASETS}
R = {ds: R0[ds][keep[ds]] for ds in DATASETS}
diff = {ds: O[ds] - R[ds] for ds in DATASETS}
point = float(np.mean([diff[ds].mean() for ds in DATASETS]))
rng = np.random.default_rng(0)
boot = np.zeros(10000)
for ds in DATASETS:
    n = len(diff[ds])
    boot += diff[ds][rng.integers(0, n, (10000, n))].mean(1)
boot /= len(DATASETS)
lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
out = {"status": "DRAFT (needs the user's direct confirmation)",
       "rule": "registration 2 §7 / registration 6 §5: six-dataset average of F1 x 100, ours - comparator, paired bootstrap "
               "over examples within each dataset (10k, seed 0); non-inferior if lower 95% bound > -2; superior if > 0",
       "ours": args.ours, "ref": args.ref,
       "avg": {"ours": float(np.mean([O[ds].mean() for ds in DATASETS])), "ref": float(np.mean([R[ds].mean() for ds in DATASETS]))},
       "per_dataset": {ds: {"ours": float(O[ds].mean()), "ref": float(R[ds].mean()), "diff": float(diff[ds].mean()),
                            "n": int(len(diff[ds]))} for ds in DATASETS},
       "diff": point, "ci95": [lo, hi], "non_inferior": lo > -2.0, "superior": lo > 0.0,
       "excluded_infeasible": {ds: int((~keep[ds]).sum()) for ds in DATASETS},
       "avg_all_rows": {"ours": float(np.mean([np.nanmean(O0[ds]) for ds in DATASETS])),
                        "ref": float(np.mean([np.nanmean(R0[ds]) for ds in DATASETS]))}}
ex = {ds: n for ds, n in out["excluded_infeasible"].items() if n}
out["notes"] = [
    ("Infeasible examples (N/A, never squeezed; user decision 2026-12-03 ~02:00 IST, before any comparator ran): "
     + (", ".join(f"{n} in {ds}" for ds, n in ex.items()) + f" ({sum(ex.values())} of {sum(len(R0[ds]) for ds in DATASETS)} rows)"
        if ex else "none") + ". Razor + CalKV at 25%: Razor's window would fall under 64 tokens on these very short prompts; "
     "excluded from BOTH arms of the pair; the rule runs on the common feasible set (avg_all_rows reported)."),
    ("Blinding disclosure (hand-off #3): while diagnosing the stop on 2026-12-03 ~01:36 IST, the laptop agent read the "
     "run log's tail, which contained score lines of OUR arms (RULER, LongBench Razor + CalKV) only; no comparator had run. "
     "Disclosed in handoff/vast_h3/RUN_FAILURE_longbench_infeasible.md; not used.")]
if args.full:
    F = load(args.full)
    out["avg"]["full"] = float(np.mean([np.nanmean(F[ds][keep[ds]]) for ds in DATASETS]))
    out["avg_all_rows"]["full"] = float(np.mean([np.nanmean(F[ds]) for ds in DATASETS]))
    for ds in DATASETS:
        out["per_dataset"][ds]["full"] = float(np.nanmean(F[ds][keep[ds]]))
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("avg", "diff", "ci95", "non_inferior", "superior", "excluded_infeasible")}, indent=1))
print("wrote", args.out)
