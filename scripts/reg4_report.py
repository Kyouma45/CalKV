"""Registration 4 (OSF xkef2; reported, no pass / fail): KVzip + CalKV @15% (`v2nostate_kvzip15`, eval-only) on the
query-shift tasks, Qwen3-0.6B-Base. Contrasts vs KVzip and vs Razor + CalKV, paired bootstrap over examples (10k, seed 0,
one stream per contrast and set): overall EM and per-turn EM on mtq_agnostic (main), mtq and multiturn.
  test set:      testD_<arm>_f15 (seed 0, n 20)
  fresh holdout: holdoutqs_<arm>_f15 (mtq, mtq_agnostic) + holdout_<arm>_f15_syn (multiturn); our arm's file carries all
                 three tasks (seed 9, n 100)
A set whose files are missing is listed, not skipped silently. Writes results/v2/reg4_report.json."""
import json
import os

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_"
TASKS = ["mtq_agnostic", "mtq", "multiturn"]
ARMS = ["kvzipnostate", "kvzip", "razornostate"]


def load(s, m):
    if s == "test":
        p = f"{E}testD_{m}_f15.json"
        return json.load(open(p))["tasks"] if os.path.exists(p) else None
    qs, syn = f"{E}holdoutqs_{m}_f15.json", f"{E}holdout_{m}_f15_syn.json"
    if not os.path.exists(qs):
        return None
    t = json.load(open(qs))["tasks"]
    if "multiturn" not in t and os.path.exists(syn):  # the main synthetic file may land later
        t["multiturn"] = json.load(open(syn))["tasks"]["multiturn"]
    return t


def boot(x, seed):
    x = np.asarray(x, float)
    mm = x[np.random.default_rng(seed).integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


res = {"status": "REPORTED (registration 4, OSF xkef2; no pass / fail)", "budget": 0.15, "sets": {}, "missing": []}
seed = 0
for s, n in (("test", 20), ("holdout", 100)):
    data = {m: load(s, m) for m in ARMS}
    out = {"n": n, "methods": {}, "contrasts": {}}
    for m, t in data.items():
        if t is None:
            res["missing"].append(f"{s}:{m}")
            continue
        assert all(len(t[k]["rows"]) == n for k in TASKS if k in t), (s, m)
        out["methods"][m] = {k: {kk: v for kk, v in t[k]["mean"].items() if kk.startswith("em")} for k in TASKS if k in t}
        res["missing"] += [f"{s}:{m}:{k}" for k in TASKS if k not in t]
    for ref in ("kvzip", "razornostate"):
        for k in TASKS:
            if data["kvzipnostate"] is None or data[ref] is None or k not in data["kvzipnostate"] or k not in data[ref]:
                seed += 5  # fixed stream per contrast whatever lands first
                continue
            a = np.array([r["span_em"] for r in data["kvzipnostate"][k]["rows"]], float)
            b = np.array([r["span_em"] for r in data[ref][k]["rows"]], float)
            c = {"ours": float(a.mean()), "ref": float(b.mean())}
            c["gain"], c["ci95"] = boot(a.mean(1) - b.mean(1), seed); seed += 1
            for j in range(4):
                g, ci = boot(a[:, j] - b[:, j], seed); seed += 1
                c[f"turn{j + 1}"] = {"ours": float(a[:, j].mean()), "ref": float(b[:, j].mean()), "gain": g, "ci95": ci}
            out["contrasts"][f"kvzipnostate_vs_{ref}_{k}"] = c
    res["sets"][s] = out
json.dump(res, open("results/v2/reg4_report.json", "w"), indent=1)
for s, out in res["sets"].items():
    for name, c in out["contrasts"].items():
        turns = " ".join(f"t{j}{c[f'turn{j}']['gain']:+.2f}" for j in range(1, 5))
        print(f"{s:7s} {name:36s} {c['ours']:.3f} vs {c['ref']:.3f}  gain {c['gain']:+.3f} "
              f"CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  per-turn {turns}")
print("missing:", res["missing"])
