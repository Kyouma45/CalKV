"""Registration 3 (Gu et al.; PLAN 3a6ef29 / 90f55c6): score their harness's predictions.
  - Primary: the official RULER metric of registration 2 §7 (scripts/ruler_eval.py: strip, control characters -> newline,
    strip; string_match_all, string_match_part for qa; per-task mean x 100; 13-task average).
  - Also stored: their harness's own score (KVPress calculate_metrics, metrics.json).
  - --gate (the full-attention run only): THEIR score's 13-task average must lie within 93.86 +- 1.5 (their published
    Full-KV for the same model and harness), else exit 5 and nothing further runs. The full-attention row is shown only
    as their model's reference row, labelled as the sanity-gate run.
Writes results/eval/gu_ruler8k_<mode>.json.

    python3 scripts/gu/score_gu.py --mode full --gu_out results/gu --data ~/gu_data --gate
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["full", "indexmem"])
ap.add_argument("--gu_out", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--gate", action="store_true")
ap.add_argument("--results", default="results/eval")
ap.add_argument("--manifest", default="", help="conversion manifest (default: <data>/manifest.json)")
args = ap.parse_args()
GATE_REF, GATE_TOL = 93.86, 1.5


def postprocess_pred(s: str) -> str:  # RULER scripts/eval/evaluate.py, as scripts/ruler_eval.py
    s = s.strip()
    return re.sub(r"[\x00-\x1f]", "\n", s).strip()


def score_all(pred, ref):
    return sum(1.0 if r.lower() in pred.lower() else 0.0 for r in ref) / len(ref)


def score_part(pred, ref):
    return max(1.0 if r.lower() in pred.lower() else 0.0 for r in ref)


d = os.path.join(os.path.expanduser(args.gu_out), args.mode)
df = pd.read_parquet(os.path.join(d, "predictions.parquet"))
info = json.load(open(os.path.join(d, "run_info.json")))
man = json.load(open(args.manifest or os.path.join(os.path.expanduser(args.data), "manifest.json")))
# RAW answers: their scorer (KVPress calculate_metrics) strips control characters from df["predicted_answer"] IN PLACE
# before run_gu.py saves the frame, so the parquet holds their cleaned text. The progress file their runner writes
# while generating ({"i": row, "a": answer}) holds the raw answers; the official RULER metric is applied to those.
src = "predictions.parquet (their cleaned text)"
for prog in ("run/progress_shard0.jsonl", "run/progress.jsonl"):
    if os.path.exists(os.path.join(d, prog)):
        raw = {int(json.loads(x)["i"]): json.loads(x)["a"] for x in open(os.path.join(d, prog)) if x.strip()}
        assert set(raw) == set(int(i) for i in df.index), f"{prog}: rows differ from the predictions frame"
        df["predicted_answer"] = [raw[int(i)] for i in df.index]
        src = f"{prog} (raw answers)"
        break
our_idx = {m["row"]: m["our_index"] for m in man["mapping"]}
rows, per = [], {}
for i, r in df.iterrows():
    refs = [str(x) for x in r["answer"]]
    pred = postprocess_pred(str(r["predicted_answer"]))
    fn = score_part if r["task"].split("_")[0] == "qa" else score_all
    rows.append({"row": int(i), "task": r["task"], "our_index": our_idx.get(int(i)), "pred": pred, "refs": refs,
                 "score": fn(pred, refs)})
    per.setdefault(r["task"], []).append(rows[-1]["score"])
tasks = {t: {"score": 100 * sum(v) / len(v), "n": len(v)} for t, v in sorted(per.items())}
avg = sum(v["score"] for v in tasks.values()) / len(tasks)
theirs = info.get("their_metrics") or {}
their_tasks = {t: v.get("string_match") for t, v in theirs.items()} if theirs else {}
their_avg = sum(their_tasks.values()) / len(their_tasks) if their_tasks else None
out = {"status": ("SANITY-GATE RUN (registration 3; shown only as their model's reference row)" if args.mode == "full"
                  else "REPORTED (registration 3, Gu et al., their protocol on our RULER 8K data)"),
       "mode": args.mode, "predictions_source": src, "n": len(rows), "n_tasks": len(tasks), "avg_official_ruler": avg, "tasks_official_ruler": tasks,
       "avg_their_scorer": their_avg, "tasks_their_scorer": their_tasks, "run_info": info, "rows": rows}
if args.mode == "full":
    ok = their_avg is not None and abs(their_avg - GATE_REF) <= GATE_TOL and len(rows) == 1300
    out["sanity_gate"] = {"reference": GATE_REF, "tolerance": GATE_TOL, "their_avg": their_avg, "pass": ok}
os.makedirs(args.results, exist_ok=True)
path = os.path.join(args.results, f"gu_ruler8k_{args.mode}.json")
json.dump(out, open(path, "w"), indent=1)
print(f"{args.mode}: {len(rows)} predictions, 13-task avg official RULER {avg:.2f} | their scorer "
      f"{their_avg if their_avg is None else round(their_avg, 2)} -> {path}")
if args.mode == "full" and args.gate:
    if out["sanity_gate"]["pass"]:
        print(f"GU SANITY GATE OK: their-scorer avg {their_avg:.2f} within {GATE_REF} +- {GATE_TOL}")
    else:
        print(f"GU SANITY GATE FAILED: their-scorer avg {their_avg} not within {GATE_REF} +- {GATE_TOL} (or n != 1300): "
              "STOP, the IndexMem run does not start")
        sys.exit(5)
