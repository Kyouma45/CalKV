"""Fresh holdout, KVzip at the deciding budgets (PLAN, fresh-holdout specification: "Reported: KVzip at the same budgets";
no contrast is registered, so this writes per-arm means only). Qwen3-0.6B-Base, CPU fp32; synthetic seed 9, n = 100 per
task; PG-19 holdout 50 books (key-token NLL over the books that have key tokens, as stored in each file's mean).
At each budget the row set is: KVzip, our arm (+ CalKV), its base, the same-budget StreamingLLM floor; full is the ceiling.
Missing files are listed, not skipped silently. Writes results/v2/holdout_kvzip_report.json."""
import json
import os

E = "results/eval/Qwen3-0.6B-Base_holdout_"
TASKS = ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "cwe", "multiturn"]
BUDGETS = {"f5": ("cakenostate", "cake"), "f10": ("cakenostate", "cake"),
           "f15": ("razornostate", "razor"), "f25": ("razornostate", "razor")}


def row(name):
    out, miss = {}, []
    s, p = f"{E}{name}_syn.json", f"{E}{name}_pg19.json"
    if os.path.exists(s):
        t = json.load(open(s))["tasks"]
        assert all(len(t[k]["rows"]) == 100 for k in TASKS), name
        out["em"] = {k: t[k]["mean"]["em"] for k in TASKS}
        out["em_mean6"] = sum(out["em"].values()) / len(TASKS)
    else:
        miss.append(f"{name}_syn")
    if os.path.exists(p):
        m = json.load(open(p))["tasks"]["pg19_holdout"]["mean"]
        out["pg19"] = {k: m[k] for k in ("nll", "nll_key", "nll_far")}
    else:
        miss.append(f"{name}_pg19")
    return out, miss


res = {"status": "REPORTED (fresh-holdout specification; KVzip at the deciding budgets; means only, no contrast registered)",
       "budgets": {}, "missing": []}
full, m = row("full")
res["full"], res["missing"] = full, res["missing"] + m
for b, (ours, base) in BUDGETS.items():
    rows = {}
    for arm in ("kvzip", ours, base, "streaming"):
        r, m = row(f"{arm}_{b}")
        rows[arm] = r
        res["missing"] += m
    res["budgets"][b] = rows
json.dump(res, open("results/v2/holdout_kvzip_report.json", "w"), indent=1)

print(f"{'budget':6s} {'arm':13s} " + " ".join(f"{k[:9]:>9s}" for k in TASKS) + f" {'EM6':>6s} {'keyNLL':>7s}")
for b, rows in [("—", {"full": full})] + list(res["budgets"].items()):
    for arm, r in rows.items():
        em = " ".join(f"{r['em'][k]:9.3f}" for k in TASKS) if "em" in r else " " * 59
        e6 = f"{r['em_mean6']:6.3f}" if "em" in r else "     -"
        kn = f"{r['pg19']['nll_key']:7.3f}" if "pg19" in r else "      -"
        print(f"{b:6s} {arm:13s} {em} {e6} {kn}")
print("missing:", res["missing"])
