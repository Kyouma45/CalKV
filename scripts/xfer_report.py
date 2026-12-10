"""Length-transfer report (PLAN LC32 / LC16; reported, not deciding): the 8K calibration evaluated unchanged at the test
length vs (a) the training-free baseline and (b) the calibration done at the test length. Paired document bootstrap on
PG-19 key-NLL and per-example bootstrap on the deciding-task EM (deciding tasks from that budget's decision JSON); same
procedure as v2_test_decide.py (10k resamples, rng seed 0, a separate stream per comparison).

    python3 scripts/xfer_report.py --xfer lc16_xfer8k_calkv_f25 --ref lc16_razor_f25 --cal lc16_calkv_f25 \
        --decision results/v2/decision_lc16_f25.json --out results/v2/xfer_lc16_f25.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--xfer", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--cal", required=True)
ap.add_argument("--decision", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen3-8B-Base")
args = ap.parse_args()
E = "results/eval/{}_{}.json"


def load(n):
    return json.load(open(E.format(args.model, n)))["tasks"]


def boot(x, seed):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


tasks = [t for t in json.load(open(args.decision))["deciding_tasks"] if t != "pg19_key_nll"]
x = load(args.xfer)
out = {"status": "REPORTED (length transfer; not deciding)", "xfer": args.xfer, "deciding_tasks_from": args.decision,
       "key_nll": {args.xfer: x["pg19"]["mean"]["nll_key"]}, "per_task_em": {args.xfer: {k: v["mean"]["em"] for k, v in x.items() if k != "pg19"}},
       "comparisons": {}}
for i, (lab, n) in enumerate((("vs_baseline", args.ref), ("vs_calibrated_at_test_length", args.cal))):
    r = load(n)
    out["key_nll"][n] = r["pg19"]["mean"]["nll_key"]
    out["per_task_em"][n] = {k: v["mean"]["em"] for k, v in r.items() if k != "pg19"}
    pairs = [(a["nll_key"], b["nll_key"]) for a, b in zip(r["pg19"]["rows"], x["pg19"]["rows"])
             if a["nll_key"] is not None and b["nll_key"] is not None]  # docs with no key token (32K) are skipped, as v2_test_decide
    kg, kci = boot([a - b for a, b in pairs], seed=2 * i)
    d = np.mean([np.array([q["em"] for q in x[t]["rows"]]) - np.array([q["em"] for q in r[t]["rows"]]) for t in tasks], 0)
    eg, eci = boot(d, seed=2 * i + 1)
    out["comparisons"][lab] = {"ref": n, "key_nll_gain": kg, "key_ci95": kci, "n_docs": len(pairs),
                               "em_gain": eg, "em_ci95": eci, "n_em": len(d)}
cal_gain = out["comparisons"]["vs_baseline"]["key_nll_gain"] - out["comparisons"]["vs_calibrated_at_test_length"]["key_nll_gain"]
out["retained_share_of_calibrated_gain"] = out["comparisons"]["vs_baseline"]["key_nll_gain"] / cal_gain
json.dump(out, open(args.out, "w"), indent=1)
for lab, c in out["comparisons"].items():
    print(f"{lab:30s} {c['ref']:22s} key {c['key_nll_gain']:+.4f} CI [{c['key_ci95'][0]:+.3f}, {c['key_ci95'][1]:+.3f}]  EM {c['em_gain']:+.4f} CI {[round(v, 4) for v in c['em_ci95']]}")
print(f"retained share {out['retained_share_of_calibrated_gain']:.3f}")
