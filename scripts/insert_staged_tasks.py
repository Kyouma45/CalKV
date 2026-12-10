"""Insert staged scheduler tasks into results/sched/tasks.json BEFORE a given pending task (file order = run order),
atomically. Refuses if any id already exists or the anchor is not pending.
    python3 scripts/insert_staged_tasks.py results/sched/staged_r8_tasks.json h_kvzip_f15_pg19
"""
import json, os, sys
staged, anchor = json.load(open(sys.argv[1])), sys.argv[2]
p = "results/sched/tasks.json"
T, st = json.load(open(p)), json.load(open("results/sched/state.json"))
ids = {t["id"] for t in T}
assert not ids & {t["id"] for t in staged}, "already present"
assert st.get(anchor) == "pending", f"anchor {anchor} is {st.get(anchor)}"
i = next(k for k, t in enumerate(T) if t["id"] == anchor)
json.dump(T[:i] + staged + T[i:], open(p + ".tmp", "w"), indent=1)
os.replace(p + ".tmp", p)
print("inserted", [t["id"] for t in staged], "before", anchor)
