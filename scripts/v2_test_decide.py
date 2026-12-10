"""Pre-registered decision for the first v2 TEST evaluation (PLAN, user decision 2026-11-27): CAKE + jointly calibrated
bank at 15% (sweep_v2cakebank_f15) vs tuned CAKE (sweep_cake_f15), fixed sweep spec. Deciding tasks by the ceiling / floor
rule: full-attention test EM >= 0.8 (gate_full_L8192, same examples) and the plain-drop floor at this budget (StreamingLLM
15%, sweep_streaming_f15) below full with a bootstrap lower bound > 0. PG-19 key-NLL always decides.
Pass iff (key-NLL gain lower 95% bound > 0 AND deciding EM gain point >= −0.05) OR (EM gain lower bound > 0 AND key-NLL
gain point >= −0.01). Paired bootstrap over documents / examples, 10k resamples. Reported (not deciding): the same numbers vs
CAKE + ResKV, CAKE + mean token and RazorAttention, plus per-task EM. Writes results/v2/decision_v2_test_f15.json (DRAFT).
"""
import json

import numpy as np

E = "results/eval/{}_{}.json"
TASKS = ["niah_single", "niah_multikey", "niah_multivalue", "multiturn"]
rng = np.random.default_rng(0)


def boot(x):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load(n):
    """n may join result files with '+' (e.g. the holdout's separate synthetic and PG-19 runs); tasks are merged."""
    out = {}
    for part in n.split("+"):
        out.update(json.load(open(E.format(args.model, part)))["tasks"])
    return out


def em(t, task):
    return np.array([r["em"] for r in t[task]["rows"]], float)


def key(t):
    return [r["nll_key"] for r in t[args.pg19_task]["rows"]]


import argparse  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--ours", default="sweep_v2cakebank_f15")
ap.add_argument("--ref", default="sweep_cake_f15")
ap.add_argument("--reported", default="cake_reskv:sweep_v2cakereskv_f15,cake_mean_token:sweep_v2cakemean_f15,razor:sweep_razor_f15")
ap.add_argument("--out", default="results/v2/decision_v2_test_f15.json")
ap.add_argument("--floor", default="sweep_streaming_f15", help="plain-drop floor at the SAME budget")
ap.add_argument("--full", default="gate_full_L8192", help="full-attention ceiling run (same examples)")
ap.add_argument("--model", default="Qwen3-0.6B-Base", help="result-file prefix (results/eval/<model>_<name>.json)")
ap.add_argument("--pg19_task", default="pg19", help="the PG-19 key-NLL task (fresh holdout: pg19_holdout)")
ap.add_argument("--tasks", default=",".join(TASKS), help="candidate deciding EM tasks for the ceiling / floor rule")
args = ap.parse_args()
TASKS = args.tasks.split(",")
full, floor = load(args.full), load(args.floor)
deciding = [k for k in TASKS if em(full, k).mean() >= 0.8 and boot(em(full, k) - em(floor, k))[1][0] > 0]
ours = load(args.ours)


def compare(ref_name):
    ref = load(ref_name)
    pairs = np.array([(a, b) for a, b in zip(key(ref), key(ours)) if a is not None and b is not None])
    kp, kci = boot(pairs[:, 0] - pairs[:, 1])  # positive = ours better
    if deciding:
        d = np.mean([em(ours, k) - em(ref, k) for k in deciding], 0)  # per-example mean over deciding tasks
        ep, eci = boot(d)
    else:
        ep, eci = None, None
    passed = (kci[0] > 0 and (ep is None or ep >= -0.05)) or (eci is not None and eci[0] > 0 and kp >= -0.01)
    return {"key_nll_gain": kp, "key_ci95": kci, "n_docs": len(pairs), "em_gain": ep, "em_ci95": eci,
            "pass": bool(passed),
            "per_task_em": {k: {"ours": float(em(ours, k).mean()), "ref": float(em(ref, k).mean())} for k in ref
                            if k != args.pg19_task and "em" in ref[k]["mean"]}}


RULE = (f"Pre-registered TEST decision: {args.ours} vs {args.ref}, fixed sweep spec. Deciding tasks by the ceiling / floor "
        f"rule (full-attention test EM >= 0.8 on {args.full}; floor {args.floor} (StreamingLLM, same budget) below full with "
        "bootstrap lower bound > 0); "
        "PG-19 key-NLL always decides. Pass iff (key-NLL gain lower 95% bound > 0 AND deciding EM gain >= -0.05) OR (EM gain "
        "lower bound > 0 AND key-NLL gain >= -0.01). Paired bootstrap over documents / examples, 10k resamples.")
out = {"status": "DRAFT (needs the user's direct confirmation)", "rule": RULE, "ours": args.ours, "ref": args.ref,
       "deciding_tasks": deciding + ["pg19_key_nll"], "deciding": compare(args.ref)}
out["decision"] = "pass" if out["deciding"]["pass"] else "fail"
out.update({k: out["deciding"][k] for k in ("key_nll_gain", "key_ci95", "em_gain", "em_ci95")})
out["reported_not_deciding"] = {n: compare(f) for n, f in (x.split(":") for x in args.reported.split(",") if x)}
json.dump(out, open(args.out, "w"), indent=1)
d = out["deciding"]
print(json.dumps({"decision": out["decision"], "deciding_tasks": out["deciding_tasks"], "key_gain": d["key_nll_gain"],
                  "key_ci": d["key_ci95"], "em_gain": d["em_gain"], "em_ci": d["em_ci95"]}, indent=1))
