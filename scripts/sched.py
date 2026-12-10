"""Single scheduler (replaces the ad-hoc queue scripts): one GPU slot, one CPU slot, explicit dependencies.

Tasks live in results/sched/tasks.json (ordered list of {"id", "slot": "gpu"|"cpu", "cmd": [...], "after": [ids],
"log": path}). Tasks can be APPENDED while the scheduler runs (it re-reads the file every poll); existing tasks are never
edited. State (status per task) is in results/sched/state.json. A slot runs its next task whose dependencies are all "done",
in file order. A failed task stops its slot and every task depending on it ("blocked"); the other slot continues.
External GPU jobs (not started here) are respected: the GPU slot waits while any training process is running.

    nohup python3 -u scripts/sched.py >> results/sched/sched.log 2>&1 &
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, os.environ.get("AMTR_SCHED_DIR", os.path.join("results", "sched")))
TASKS, STATE = os.path.join(D, "tasks.json"), os.path.join(D, "state.json")
GPU_PATTERN = "scripts/phase2_joint|scripts/phase2_layer|scripts/v2_step2_joint|scripts/g1_reskv_train"


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)
    with open(os.path.join(ROOT, "results", "queue.log"), "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} SCHED {msg}\n")


def load(path, default):
    try:
        return json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def external_gpu_busy(running):
    if running.get("gpu"):
        return False
    return subprocess.run(["pgrep", "-f", GPU_PATTERN], capture_output=True).returncode == 0


def main():
    os.makedirs(D, exist_ok=True)
    state = load(STATE, {})
    running: dict[str, tuple] = {}  # slot -> (task id, Popen)
    for tid, st in list(state.items()):
        if st == "running":  # scheduler restarted: a task it was running is unknown -> rerun (tasks must be resumable)
            state[tid] = "pending"
    log("scheduler start")
    while True:
        tasks = load(TASKS, [])
        for t in tasks:
            state.setdefault(t["id"], "pending")
        # reap
        for slot, (tid, proc) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                state[tid] = "done" if rc == 0 else "failed"
                log(f"{tid} {'done' if rc == 0 else f'FAILED rc={rc}'}")
                del running[slot]
        # block dependents of failed / blocked tasks
        changed = True
        while changed:
            changed = False
            for t in tasks:
                if state[t["id"]] == "pending" and any(state.get(a) in ("failed", "blocked") for a in t.get("after", [])):
                    state[t["id"]] = "blocked"
                    log(f"{t['id']} blocked (dependency failed)")
                    changed = True
        # launch
        for slot in ("gpu", "cpu"):
            if slot in running:
                continue
            if slot == "gpu" and external_gpu_busy(running):
                continue
            nxt = next((t for t in tasks if t["slot"] == slot and state[t["id"]] == "pending"
                        and all(state.get(a) == "done" for a in t.get("after", []))), None)
            if nxt is None:
                continue
            lg = open(os.path.join(ROOT, nxt.get("log", f"results/sched/{nxt['id']}.log")), "a")
            env = {**os.environ, **nxt.get("env", {})}
            proc = subprocess.Popen(nxt["cmd"], cwd=ROOT, stdout=lg, stderr=subprocess.STDOUT, env=env)
            running[slot] = (nxt["id"], proc)
            state[nxt["id"]] = "running"
            log(f"{nxt['id']} started on {slot}")
        json.dump(state, open(STATE, "w"), indent=1)
        if not running and all(state[t["id"]] in ("done", "failed", "blocked") for t in tasks) and os.path.exists(
                os.path.join(D, "STOP_WHEN_IDLE")):
            log("idle and STOP_WHEN_IDLE set: exit")
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
