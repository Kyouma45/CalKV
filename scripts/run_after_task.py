"""Wait until a task of the MAIN scheduler (results/sched/state.json) is "done", then run a command (argv list, no
shell). Lets a task in another scheduler instance (e.g. results/sched_blind) depend on a main-scheduler task.
Exits 1 without running if the dependency failed or was blocked.

    python3 scripts/run_after_task.py kvzctl_train -- python3 -c "..." --method kvzip ...
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dep, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
while True:
    try:
        st = json.load(open(os.path.join(ROOT, "results", "sched", "state.json"))).get(dep)
    except (OSError, json.JSONDecodeError):
        st = None
    if st == "done":
        break
    if st in ("failed", "blocked"):
        print(f"dependency {dep} is {st}: not running", flush=True)
        sys.exit(1)
    time.sleep(60)
sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)
