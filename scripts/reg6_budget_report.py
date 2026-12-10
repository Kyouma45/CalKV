"""Registration 6 §3 (OSF w6q72; reported): one calibration evaluated unchanged at other budgets (TEST).
Per target budget: the transfer arm (the calibration made for another budget), RazorAttention at the target budget, and the
calibration made for the target budget (existing results). Reported, with paired bootstrap intervals (10,000 resamples,
seed 0; key-token NLL over documents, documents without key tokens skipped; EM over the examples of the budget's deciding
tasks, as v2_test_decide / xfer_report):
  - the gain over RazorAttention at the target budget;
  - the share of the gain of the calibration made for that budget (ratio of means, bootstrapped with the same resamples).

    python3 scripts/reg6_budget_report.py --model Qwen3-0.6B-Base --out results/v2/reg6_budget_Qwen3-0.6B-Base.json \
        --pair 25:reg6_xfer15_calkv_f25:sweep_razor_f25:sweep_v2razornostate_f25:results/v2/decision_v2ctl_test_f25.json ...
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--pair", action="append", required=True, help="budget:xfer:ref:cal:decision_json")
ap.add_argument("--out", required=True)
ap.add_argument("--transfer_from", default="", help="label of the calibration being transferred (e.g. razor15)")
args = ap.parse_args()


def tasks(name):
    return json.load(open(f"results/eval/{args.model}_{name}.json"))["tasks"]


def boot_idx(n, seed):
    return np.random.default_rng(seed).integers(0, n, (10000, n))


out = {"status": "REPORTED (registration 6 §3, OSF w6q72)", "model": args.model, "transfer_from": args.transfer_from,
       "budgets": {}}
for k, spec in enumerate(args.pair):
    budget, xf, ref, cal, dec = spec.split(":")
    X, R, C = tasks(xf), tasks(ref), tasks(cal)
    pg = "pg19"
    rows = [(r["nll_key"], x["nll_key"], c["nll_key"]) for r, x, c in zip(R[pg]["rows"], X[pg]["rows"], C[pg]["rows"])
            if None not in (r["nll_key"], x["nll_key"], c["nll_key"])]
    r_, x_, c_ = (np.array(v) for v in zip(*rows))
    gx, gc = r_ - x_, r_ - c_  # gains over Razor (positive = better)
    idx = boot_idx(len(rows), 2 * k)
    share_b = gx[idx].mean(1) / gc[idx].mean(1)
    em_tasks = [t for t in json.load(open(dec))["deciding_tasks"] if t != "pg19_key_nll"]
    dx = np.mean([np.array([q["em"] for q in X[t]["rows"]]) - np.array([q["em"] for q in R[t]["rows"]]) for t in em_tasks], 0)
    dc = np.mean([np.array([q["em"] for q in C[t]["rows"]]) - np.array([q["em"] for q in R[t]["rows"]]) for t in em_tasks], 0)
    jdx = boot_idx(len(dx), 2 * k + 1)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    out["budgets"][budget] = {
        "xfer": xf, "ref": ref, "cal": cal, "deciding_tasks": em_tasks, "n_docs": len(rows),
        "key_nll": {"ref": float(r_.mean()), "xfer": float(x_.mean()), "cal": float(c_.mean())},
        "key_gain_xfer": [float(gx.mean()), *ci(gx[idx].mean(1))],
        "key_gain_cal": [float(gc.mean()), *ci(gc[idx].mean(1))],
        "key_share_of_cal_gain": [float(gx.mean() / gc.mean()), *ci(share_b)],
        "em_gain_xfer": [float(dx.mean()), *ci(dx[jdx].mean(1))],
        "em_gain_cal": [float(dc.mean()), *ci(dc[jdx].mean(1))], "n_em": int(len(dx))}
    b = out["budgets"][budget]
    print(f"{budget}%: key gain transfer {b['key_gain_xfer'][0]:+.4f} [{b['key_gain_xfer'][1]:+.4f}, {b['key_gain_xfer'][2]:+.4f}] "
          f"| own calibration {b['key_gain_cal'][0]:+.4f} | share {b['key_share_of_cal_gain'][0]:.3f} "
          f"[{b['key_share_of_cal_gain'][1]:.3f}, {b['key_share_of_cal_gain'][2]:.3f}] | EM {b['em_gain_xfer'][0]:+.4f}")
json.dump(out, open(args.out, "w"), indent=1)
print("wrote", args.out)
