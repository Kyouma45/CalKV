"""Hand-off #3 smoke inputs (operational, not a result; PLAN 11fc22f): synthetic rows built from PG-19 VALIDATION books, so
the new RULER (registration-3 token sequence) and LongBench paths can be exercised before any test row is used.
  data/smoke/gu/8192/test.parquet + manifest.json: 2 needle rows in registration 3's converted-set columns;
  data/smoke/lb/narrativeqa.jsonl + config/: 2 rows whose contexts exceed 16,384 tokens (exercises the truncation).
"""
import json
import os
import shutil
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import MODEL_ID, pg19_books  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=os.environ.get("AMTR_MODEL_REVISION") or None)
books = pg19_books("validation")[:2]


def cut(text, n):
    return tok.decode(tok(text, add_special_tokens=False).input_ids[:n])


rows = []
for i, b in enumerate(books):
    body = cut(b, 7000)
    mid = len(body) // 2
    key, val = f"smoke-key-{i}", str(1234567 + i)
    ctx = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. I will quiz you "
           "about the numbers afterwards.\n" + body[:mid] + f" One of the special magic numbers for {key} is: {val}. "
           + body[mid:] + "\n")
    rows.append({"context": ctx, "question": f"What is the special magic number for {key} mentioned in the provided text? ",
                 "answer_prefix": f"The special magic number for {key} mentioned in the provided text is",
                 "answer": [val], "task": "niah_single_1", "max_new_tokens": 128})
os.makedirs(os.path.join(ROOT, "data/smoke/gu/8192"), exist_ok=True)
pd.DataFrame(rows).to_parquet(os.path.join(ROOT, "data/smoke/gu/8192/test.parquet"), index=False)
json.dump({"mapping": [{"row": i, "task": "niah_single_1", "our_index": i} for i in range(len(rows))], "errors": [],
           "note": "SMOKE rows from PG-19 validation books (not RULER data)"},
          open(os.path.join(ROOT, "data/smoke/gu/manifest.json"), "w"), indent=1)

lb = os.path.join(ROOT, "data/smoke/lb")
os.makedirs(os.path.join(lb, "config"), exist_ok=True)
for f in ("dataset2prompt.json", "dataset2maxlen.json"):
    shutil.copy(os.path.join(ROOT, "data/longbench/config", f), os.path.join(lb, "config", f))
with open(os.path.join(lb, "narrativeqa.jsonl"), "w") as g:
    for i, b in enumerate(books):
        g.write(json.dumps({"context": cut(b * 3, 20000), "input": "Who is the narrator?", "answers": ["the narrator"],
                            "_id": f"smoke{i}"}) + "\n")
json.dump({"note": "SMOKE rows from PG-19 validation books (not LongBench data)"}, open(os.path.join(lb, "manifest.json"), "w"))
print(f"smoke data: {len(rows)} needle rows, 2 long LongBench-style rows (model tokenizer {MODEL_ID})")
