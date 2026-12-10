"""Competitor tuning on VALIDATION data at the 15% budget (PLAN.md §3 fairness rule). CPU.

For each method and each configuration in its pre-registered grid:
  * PG-19 validation key-token NLL (pg19_val, 20 books, seed 0; key tokens at W = 256 as everywhere in the regime);
  * deciding-task EM on validation seeds (the regime's deciding synthetic tasks from results/decision_F1.json,
    eval seed 1 = examples 1000-1019, disjoint from the test seeds 0-19).
Selection: lowest validation key-NLL; configurations within 0.005 nats of the best count as tied and are broken by the
higher deciding EM, then by grid order. The choice is then fixed for the whole test sweep.
Writes results/tuning/<method>.json with every configuration and its scores.

    python3 scripts/tune_competitors.py --methods snapkv,cake,razor,lighttransfer
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
MODEL = os.environ.get("AMTR_MODEL", "Qwen/Qwen3-0.6B-Base").split("/")[-1]
FRAC, TIE = 0.15, 0.005
GRIDS = {
    "cake": [{"tau1": a, "tau2": b} for a, b in itertools.product((0.2, 1, 2), (0.4, 1.5, 3))],
    "snapkv": [{"obs": o, "kernel": k} for o, k in itertools.product((16, 32, 64), (5, 7))],
    "razor": [{"razor_frac": f} for f in (0.10, 0.15, 0.20)],
    "lighttransfer": [{"obs": w} for w in (32, 64)],
}


LOCK = "/tmp/amtr_heavy.lock"


def heavy_lock():
    """Same protocol as scripts/heavy_lock.sh (directory + owner PID; a dead owner's lock is reclaimed)."""
    while True:
        try:
            os.mkdir(LOCK)
            open(os.path.join(LOCK, "pid"), "w").write(str(os.getpid()))
            return
        except FileExistsError:
            try:
                os.kill(int(open(os.path.join(LOCK, "pid")).read()), 0)
            except (ProcessLookupError, ValueError, FileNotFoundError):
                subprocess.run(["rm", "-rf", LOCK])
                continue
            time.sleep(30)


def heavy_unlock():
    subprocess.run(["rm", "-rf", LOCK])


def run_eval(method, cfg, tasks, seed, name, threads):
    flags = sum([[f"--{k}", str(v)] for k, v in cfg.items()], [])
    cmd = [sys.executable, "-c", f"import torch; torch.set_num_threads({threads}); import runpy, sys; "
           "sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')",
           "--method", method, "--frac", str(FRAC), "--L", "8192", "--W", "256", "--tasks", tasks, "--n", "20",
           "--n_docs", "20", "--seed", str(seed), "--name", name, *flags]
    heavy_lock()  # one heavy job at a time on this machine (scripts/heavy_lock.sh: joint training or a CPU eval)
    try:
        subprocess.run(cmd, check=True, cwd=ROOT, env={**os.environ, "AMTR_DEVICE": "cpu"})
    finally:
        heavy_unlock()
    return json.load(open(os.path.join(RES, "eval", f"{MODEL}_{name}.json")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="snapkv,cake,razor,lighttransfer")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    deciding = [t for t in json.load(open(os.path.join(RES, "decision_F1.json")))["deciding_tasks"] if t != "pg19_key_nll"]
    os.makedirs(os.path.join(RES, "tuning"), exist_ok=True)
    for method in args.methods.split(","):
        out_path = os.path.join(RES, "tuning", f"{method}.json")
        out = json.load(open(out_path)) if os.path.exists(out_path) else {"configs": []}
        out.update({"rule": "PLAN.md §3: VAL only, budget 15%; min val key-NLL, ties (< 0.005 nats) by deciding EM, "
                            "then grid order", "budget_frac": FRAC, "deciding_tasks": deciding,
                    "val_data": {"key_nll": "pg19_val, 20 books, seed 0", "em": "validation seeds 1000-1019"}})
        done = {json.dumps(c["config"], sort_keys=True) for c in out["configs"]}
        for cfg in GRIDS[method]:
            if json.dumps(cfg, sort_keys=True) in done:
                continue
            tag = "_".join(f"{k}{v}" for k, v in cfg.items())
            r1 = run_eval(method, cfg, "pg19_val", 0, f"tune_{method}_{tag}_pg19val", args.threads)
            row = {"config": cfg}
            if "infeasible" in r1:
                row["infeasible"] = r1["infeasible"]
            else:
                r2 = run_eval(method, cfg, ",".join(deciding), 1, f"tune_{method}_{tag}_emval", args.threads)
                row.update({"val_key_nll": r1["tasks"]["pg19_val"]["mean"]["nll_key"],
                            "val_nll": r1["tasks"]["pg19_val"]["mean"]["nll"],
                            "val_em": sum(r2["tasks"][t]["mean"]["em"] for t in deciding) / max(len(deciding), 1),
                            "measured_frac": r1["kv"]["fraction"]})
            out["configs"].append(row)
            json.dump(out, open(out_path, "w"), indent=1)
            print(method, row, flush=True)
        ok = [c for c in out["configs"] if "infeasible" not in c]
        if ok:
            best = min(c["val_key_nll"] for c in ok)
            tied = [c for c in ok if c["val_key_nll"] <= best + TIE]
            order = [json.dumps(c, sort_keys=True) for c in GRIDS[method]]
            sel = sorted(tied, key=lambda c: (-c["val_em"], order.index(json.dumps(c["config"], sort_keys=True))))[0]
            out["selected"] = sel["config"]
        else:
            out["selected"] = None
            out["note"] = "every configuration infeasible at the tuning budget"
        json.dump(out, open(out_path, "w"), indent=1)
        print(method, "selected", out["selected"], flush=True)


if __name__ == "__main__":
    main()
