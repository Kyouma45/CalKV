"""Blinded competitor / baseline TEST sweep (PLAN.md §4, user decision 2026-11-25): runs before the knapsack val check.

Spec (fixed for all methods): Qwen3-0.6B-Base fp32 on CPU, L = 8192, W = 256, n_sink = 4, key_W = 256, frac grid
{0.05, 0.10, 0.15, 0.25, 0.35, 0.50}, tasks niah_single, niah_multikey, niah_multivalue, vartrack, cwe, multiturn, pg19,
n = 20 per task, test seed 0. Methods: StreamingLLM, two-mode knapsack (h only), SnapKV / CAKE / LightTransfer (tuned),
RazorAttention (published at the tuned fraction where feasible, else budget-adapted).

Blinding: eval_suite's stdout (metric lines) goes to /dev/null; this runner logs only completion and wall time
(results/sweep_blind.log) and commits each JSON as soon as it exists ("sweep-blind: <name>"). One eval at a time, each
with the last-resort memory watchdog. A crash gives an N/A JSON; nothing is re-tuned.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "results", "eval")
MODEL = "Qwen3-0.6B-Base"
GRID = [0.15, 0.05, 0.10, 0.25, 0.35, 0.50]
TASKS = "niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19"
COMMON = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "20", "--seed", "0", "--tasks", TASKS]
LOG = os.path.join(ROOT, "results", "sweep_blind.log")


def tuned(method):
    return json.load(open(os.path.join(ROOT, "results", "tuning", f"{method}.json")))["selected"]


def flags(method, f):
    pct = round(100 * f)
    if method == "streaming":
        return ["--method", "streaming", "--frac", str(f)]
    if method == "twomode":
        return ["--method", "drop", "--extra", "0", "--heads",
                os.path.join("results", "eval", f"knapsack_modes_lc8k_twomode_f{pct}.json")]
    if method == "snapkv":
        t = tuned("snapkv")
        return ["--method", "snapkv", "--frac", str(f), "--obs", str(t["obs"]), "--kernel", str(t["kernel"])]
    if method == "cake":
        t = tuned("cake")
        return ["--method", "cake", "--frac", str(f), "--tau1", str(t["tau1"]), "--tau2", str(t["tau2"])]
    if method in ("razor", "razor_adapted"):
        return ["--method", method, "--frac", str(f), "--razor_frac", str(tuned("razor")["razor_frac"])]
    if method == "lighttransfer":
        return ["--method", "lighttransfer", "--frac", str(f), "--obs", str(tuned("lighttransfer")["obs"])]
    raise ValueError(method)


def log(msg):
    with open(LOG, "a") as fh:
        fh.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def commit(path, name):
    for _ in range(20):
        r = subprocess.run(["git", "add", path], cwd=ROOT, capture_output=True)
        r = subprocess.run(["git", "commit", "-q", "-m", f"sweep-blind: {name}", "--", path], cwd=ROOT,
                           capture_output=True)
        if r.returncode == 0:
            return True
        time.sleep(15)  # index.lock held by another commit
    log(f"COMMIT FAILED {name}")
    return False


LOCK = "/tmp/amtr_heavy.lock"
PRIORITY = "/tmp/amtr_priority"


def heavy_lock():
    """One CPU eval at a time across queues (same protocol as scripts/heavy_lock.sh)."""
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


def run(method, f, attempt=0):
    name = f"sweep_{method}_f{round(100 * f)}"
    path = os.path.join(EVAL, f"{MODEL}_{name}.json")
    if os.path.exists(path) and "placeholder" in json.load(open(path)):
        return path  # claimed by a parallel worker, which commits it
    if os.path.exists(path):
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", os.path.relpath(path, ROOT)], cwd=ROOT,
                                 capture_output=True).returncode == 0
        if not tracked:  # finished by a previous runner instance that was restarted before committing
            log(f"done {name} (previous runner)")
            commit(os.path.relpath(path, ROOT), name)
        return path
    cmd = [sys.executable, "-c", "import torch; torch.set_num_threads(" + str(OPTS["threads"]) + "); import runpy, sys; sys.argv=['eval_suite.py'] + "
           "sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')", *flags(method, f), *COMMON,
           "--name", name]
    while os.path.exists(PRIORITY):  # the knapsack val check / our sweep / seed eval go first (master queue)
        time.sleep(30)
    if OPTS["claim"]:
        if attempt == 0 and claim_state(path, name) in ("live", "done"):
            return path
        # claim (never committed, never a result: "status": "claimed" is excluded by every loader)
        json.dump({"status": "claimed", "placeholder": True, "claimed_by": OPTS["worker"], "pid": os.getpid(),
                   "start": time.strftime("%Y-%m-%d %H:%M:%S")}, open(path, "w"))
    if OPTS["use_lock"]:
        heavy_lock()
    t0 = time.time()
    with open(os.path.join(ROOT, "results", "sweep_blind_err.log"), "a") as err:
        p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "AMTR_DEVICE": "cpu"}, stdout=subprocess.DEVNULL,
                             stderr=err)
        wd = subprocess.Popen([os.path.join(ROOT, "scripts", "mem_watchdog_tree.sh"), str(p.pid)], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rc = p.wait()
        wd.kill()
    if OPTS["use_lock"]:
        heavy_unlock()
    if rc < 0 and attempt < 2:  # killed by a signal (memory watchdog / operator): not a method failure -> retry
        log(f"interrupted {name} (signal {-rc}): retry")
        return run(method, f, attempt + 1)
    if not os.path.exists(path) or "placeholder" in json.load(open(path)):  # crash: N/A per PLAN §3, never re-tuned
        json.dump({"config": {"method": method, "frac": f, "name": name}, "na": f"crashed (rc={rc})"}, open(path, "w"))
    log(f"done {name} rc={rc} wall={time.time() - t0:.0f}s {OPTS['worker']}".strip())
    commit(os.path.relpath(path, ROOT), name)
    return path


OPTS = {"threads": 8, "worker": "", "use_lock": True, "claim": False}


def claim_state(path, name):
    """'none' (no file), 'done' (real or N/A JSON), 'live' (placeholder whose owner or eval is alive), 'stale'."""
    running = subprocess.run(["pgrep", "-f", "--", f"--name {name}$"], capture_output=True).returncode == 0
    if not os.path.exists(path):
        return "live" if running else "none"  # an eval left by a restarted runner has no claim file
    try:
        d = json.load(open(path))
    except json.JSONDecodeError:
        return "live"  # being written right now
    if d.get("status") != "claimed" and "placeholder" not in d:
        return "done"
    owner = d.get("pid")
    alive = False
    if owner:
        try:
            os.kill(int(owner), 0)
            alive = True
        except ProcessLookupError:
            pass
    return "live" if (alive or running) else "stale"


def final_pass(grid):
    """Wait until no claim is live, rerun stale claims (a dead worker's), commit finished but uncommitted JSONs."""
    names = [(m, f) for f in grid for m in ("streaming", "twomode", "snapkv", "cake", "razor", "razor_adapted",
                                             "lighttransfer")]
    for m, f in names:
        name = f"sweep_{m}_f{round(100 * f)}"
        path = os.path.join(EVAL, f"{MODEL}_{name}.json")
        while claim_state(path, name) == "live" and json.load(open(path)).get("pid") != os.getpid():
            time.sleep(60)
        st = claim_state(path, name)
        if st == "stale":
            log(f"stale claim {name}: rerun")
            os.remove(path)
            run(m, f)
        elif st == "done":
            rel = os.path.relpath(path, ROOT)
            if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
                log(f"done {name} (uncommitted, final pass)")
                commit(rel, name)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="", help="comma list of fracs (default: the whole grid in GRID order)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--worker", default="", help="label for a parallel worker (user decision 2026-11-26)")
    args = ap.parse_args()
    grid = [float(x) for x in args.budgets.split(",")] if args.budgets else GRID
    if args.worker:  # a parallel worker: claims each run with a placeholder JSON (the first runner skips existing
        OPTS.update(threads=args.threads, worker=args.worker, use_lock=False, claim=True)  # files), no shared lock
    else:
        while subprocess.run(["pgrep", "-f", "scripts/eval_suite.py"], capture_output=True).returncode == 0:
            time.sleep(30)  # let an eval left by a previous runner instance finish first (never run two)
    log(f"SWEEP-BLIND START {args.worker}".strip())
    for f in grid:
        for m in ("streaming", "twomode", "snapkv", "cake", "razor", "lighttransfer"):
            path = run(m, f)
            if m == "razor" and "infeasible" in json.load(open(path)):  # rule: adapted variant only where infeasible
                run("razor_adapted", f)
    if args.worker:
        final_pass(GRID)
    log(f"SWEEP-BLIND DONE {args.worker}".strip())


if __name__ == "__main__":
    main()
