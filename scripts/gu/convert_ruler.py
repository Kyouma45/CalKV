"""Registration 3 (Gu et al.; PLAN 3a6ef29 / 90f55c6): convert OUR RULER 8K data (official generators, seed 42, 13 tasks x
100; data/ruler8k_n100/<task>/test.jsonl) to the columns their harness reads (KVPress RULER: context, question,
answer_prefix, answer, task, max_new_tokens), using THEIR converter unmodified
(evaluation/benchmarks/ruler/create_huggingface_dataset.py::get_dataframe).

Our files come from a newer RULER commit that stores the answer prefix in its own field; their converter expects it at
the end of `input` (older RULER layout), so input + answer_prefix is rebuilt first. Nothing else is changed.

Spot-check (PLAN 90f55c6), read back through the same call their harness makes
(load_dataset(<dir>, data_dir="8192", split="test")):
  - EVERY row: context + question + answer_prefix == our input + answer_prefix, answer == our outputs, max_new_tokens ==
    RULER's per-task value, 100 rows per task, each of our examples exactly once;
  - 3 examples per task printed side by side (our prompt tokens vs their context / question tokens, answer).
Exit code 4 on any mismatch (the run stops).

    python3 scripts/gu/convert_ruler.py --repo ~/IndexMem --ours data/ruler8k_n100 --out ~/gu_data
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--ours", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
args = ap.parse_args()
TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}  # RULER scripts/data/synthetic/constants.py

src = os.path.join(args.out, "_src", "8192")
shutil.rmtree(os.path.join(args.out, "_src"), ignore_errors=True)
ours = {}
for task in sorted(os.listdir(args.ours)):
    f = os.path.join(args.ours, task, "test.jsonl")
    if not os.path.isfile(f):
        continue
    rows = [json.loads(x) for x in open(f)]
    ours[task] = rows
    os.makedirs(os.path.join(src, task), exist_ok=True)
    with open(os.path.join(src, task, "test.jsonl"), "w") as g:
        for r in rows:
            g.write(json.dumps({**r, "input": r["input"] + r["answer_prefix"]}) + "\n")
assert len(ours) == 13 and all(len(v) == 100 for v in ours.values()), {k: len(v) for k, v in ours.items()}

spec = importlib.util.spec_from_file_location(
    "their_ruler_converter", os.path.join(args.repo, "evaluation", "benchmarks", "ruler", "create_huggingface_dataset.py"))
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
df = conv.get_dataframe(src)  # THEIR converter, unmodified
os.makedirs(os.path.join(args.out, "8192"), exist_ok=True)
df.to_parquet(os.path.join(args.out, "8192", "test.parquet"), index=False)
shutil.rmtree(os.path.join(args.out, "_src"))

from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

back = load_dataset(args.out, data_dir="8192", split="test").to_pandas()  # the call their harness makes
tok = AutoTokenizer.from_pretrained(args.tokenizer)
errors, mapping, seen = [], [], set()
index = {t: {r["input"] + r["answer_prefix"]: r for r in rows} for t, rows in ours.items()}
for i, row in back.iterrows():
    t = row["task"]
    text = row["context"] + row["question"] + row["answer_prefix"]
    r = index.get(t, {}).get(text)
    if r is None:
        errors.append(f"row {i} ({t}): context + question + answer_prefix matches none of our examples")
        continue
    if (t, r["index"]) in seen:
        errors.append(f"row {i} ({t}): our example {r['index']} appears twice")
    seen.add((t, r["index"]))
    if [str(x) for x in row["answer"]] != [str(x) for x in r["outputs"]]:
        errors.append(f"row {i} ({t}): answer {list(row['answer'])} != ours {r['outputs']}")
    if int(row["max_new_tokens"]) != TOKENS[t.split("_")[0]]:
        errors.append(f"row {i} ({t}): max_new_tokens {row['max_new_tokens']}")
    mapping.append({"row": int(i), "task": t, "our_index": r["index"]})
counts = back["task"].value_counts().to_dict()
if set(counts) != set(ours) or any(v != 100 for v in counts.values()):
    errors.append(f"rows per task {counts}")

print(f"{'task':16s} {'idx':>4s} {'ours tok':>8s} {'ctx tok':>8s} {'q tok':>6s} {'prefix tok':>10s}  answer")
for t in sorted(ours):
    for m in [x for x in mapping if x["task"] == t][:3]:
        row, r = back.loc[m["row"]], index[t][back.loc[m["row"], "context"] + back.loc[m["row"], "question"]
                                             + back.loc[m["row"], "answer_prefix"]]
        n_ours = len(tok(r["input"] + r["answer_prefix"], add_special_tokens=False).input_ids)
        n_c, n_q, n_p = (len(tok(row[k], add_special_tokens=False).input_ids) for k in ("context", "question", "answer_prefix"))
        print(f"{t:16s} {r['index']:4d} {n_ours:8d} {n_c:8d} {n_q:6d} {n_p:10d}  {list(row['answer'])} (ours {r['outputs']})")
man = {"rows": len(back), "rows_per_task": counts, "errors": errors, "mapping": mapping,
       "note": "input + answer_prefix rebuilt (older RULER layout) before THEIR get_dataframe; read back via "
               "load_dataset(<dir>, data_dir='8192', split='test')"}
json.dump(man, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
if errors:
    print("CONVERSION CHECK FAILED:", *errors[:20], sep="\n  ")
    sys.exit(4)
print(f"CONVERSION CHECK OK: {len(back)} rows, 13 tasks x 100, every row equals our example (text, answer, max_new_tokens)")
