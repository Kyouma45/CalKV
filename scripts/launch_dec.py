"""Launch the December Modal runs (PLAN December items; execution split of 2026-11-30 ~18:20 IST) after the credit reset.
Refuses to launch on an account whose billing summary is not for December (metered < $1).

    python3 scripts/launch_dec.py A        # account A (YOUR_MODAL_PROFILE_A): RULER arms, KVzip 8B, 32K competitor evals
    python3 scripts/launch_dec.py B        # account B (YOUR_MODAL_PROFILE_B): model download, 32K pipelines, transfer arms
    python3 scripts/launch_dec.py A kvzcal8b   # extra group (conditional KVzip + CalKV at 8B), only if the 0.6B test passed
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
acct, extra = sys.argv[1], sys.argv[2:]
prof = {"A": "YOUR_MODAL_PROFILE_A", "B": "YOUR_MODAL_PROFILE_B"}[acct]
os.environ["MODAL_PROFILE"] = prof
bs = subprocess.run(["modal", "billing", "summary"], capture_output=True, text=True).stdout
metered = next((float(l.split()[-1]) for l in bs.splitlines() if "Metered Cost" in l), None)
print(bs)
if metered is None or metered >= 1.0:
    sys.exit(f"account {acct}: metered ${metered}: not a fresh December cycle; refusing to launch")
import modal  # noqa: E402

fn = lambda name: modal.Function.from_name("amtr-dec", name)  # noqa: E731
calls_p = os.path.join(ROOT, "results", "lc32", f"calls_dec_{acct}.json")
calls = json.load(open(calls_p)) if os.path.exists(calls_p) else {}
if extra:
    for g in extra:
        calls[g] = fn("pipeline").spawn(g, 3 * 3600, 1.0 * 3600).object_id
elif acct == "A":
    for arm in ("razor", "razor_calkv", "cake", "cake_calkv"):
        calls[f"ruler_{arm}"] = fn("ruler").spawn(arm, 100, 1.6 * 3600).object_id
    calls["kvzip8b"] = fn("evals").spawn("kvzip8b", 1.0 * 3600).object_id
    calls["comp32_a"] = fn("evals").spawn("comp32_a", 3.0 * 3600).object_id
else:
    print("downloading the model into amtr-dec ...", flush=True)
    print(fn("download").remote())
    for g in ("r25_32k",):  # cake10_32k DEFERRED for budget (PLAN, user decision 2026-11-30 ~23:15, before any result)
        calls[g] = fn("pipeline").spawn(g, 10 * 3600, 3 * 3600).object_id
    calls["xfer32b"] = fn("evals").spawn("xfer32b", 2.0 * 3600).object_id
json.dump(calls, open(calls_p, "w"), indent=1)
print(json.dumps(calls, indent=1))
