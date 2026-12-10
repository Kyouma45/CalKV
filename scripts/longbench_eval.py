"""Registration 6 §5 (OSF w6q72; LongBench as registered in registration 2 §7): the six English QA datasets of LongBench
(narrativeqa, qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique), the first 100 rows of each (data/longbench/, from
THUDM/LongBench data.zip at Hub revision 5e628be4..., sha256 in data/longbench/manifest.json).
As LongBench's pred.py (THUDM/LongBench @ 2e00731f): the dataset's prompt template (config/dataset2prompt.json) is filled
with the row; the templated prompt is truncated in the middle to --max_length tokens (first half + last half, decoded);
it is then wrapped in the model's chat template (thinking off); greedy decoding of up to dataset2maxlen tokens; score =
max over the gold answers of qa_f1_score (metrics.py, below, verbatim), x 100, averaged per dataset.
Protocol (ours, registration 2 §7): the whole prompt is prefilled exactly, compressed once, and the answer is decoded from
the compressed cache (amtr/decode.py), with the same policies as ruler_eval.py / eval_suite.py.

    AMTR_MODEL=Qwen/Qwen3-8B AMTR_MODEL_REVISION=b968826d... python3 scripts/longbench_eval.py --method razor_calkv \
        --frac 0.25 --calkv_tag q8i_calkv25 --name q8i_lb_razor_calkv_f25
"""
from __future__ import annotations

import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.competitors import CAKE, Infeasible, RazorAttention, RazorWindow, SelectBank  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode import CompressedKV  # noqa: E402
from amtr.decode_batch import gpu_info  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402

DATASETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]


# ---- LongBench metrics.py (THUDM/LongBench @ 2e00731f, MIT License, Copyright (c) 2023 THU-KEG & Zhipu AI), verbatim ----
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)
# ---- end of LongBench code -------------------------------------------------------------------------------------------


ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=["full", "razor", "razor_calkv", "cake", "cake_calkv"])
ap.add_argument("--frac", type=float, default=0.25)
ap.add_argument("--calkv_tag", default="")
ap.add_argument("--razor_heads", default="")
ap.add_argument("--datasets", default=",".join(DATASETS))
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--max_length", type=int, default=16384)
ap.add_argument("--data_dir", default=os.path.join(ROOT, "data", "longbench"))
ap.add_argument("--name", required=True)
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
OUT = os.path.join(RES, "longbench")
os.makedirs(OUT, exist_ok=True)

model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
MID = MODEL_ID.split("/")[-1]
heads = args.razor_heads or os.path.join(RES, "eval", f"razor_heads_{MID}_ind9.json")
prompts = json.load(open(os.path.join(args.data_dir, "config", "dataset2prompt.json")))
maxlen = json.load(open(os.path.join(args.data_dir, "config", "dataset2maxlen.json")))
bk = None
if args.method.endswith("_calkv"):
    bk = {}
    for l in range(L):
        m = NoStateComp(p.n_q, H, d)
        m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.calkv_tag}_L{l}_B3.pt"), map_location="cpu"))
        bk[l] = m.to(model.device).eval()


def policy():  # as ruler_eval.py / eval_suite.py (fresh per example)
    f = args.frac
    if args.method == "full":
        return None
    if args.method.startswith("razor"):
        prot = torch.tensor(json.load(open(heads))["protected"]).bool()
        if args.method == "razor":
            return RazorAttention(prot, 256, n_sink=4, frac=f)
        return SelectBank(RazorWindow(prot, f, shrink=1, n_sink=4), bk, f, 1.0, reduce_frac=False)
    base = CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=f)
    return base if args.method == "cake" else SelectBank(base, bk, f, 1.0)


def build(ds, row):
    """LongBench pred.py: template, middle truncation to max_length tokens, then the chat template (thinking off)."""
    prompt = prompts[ds].format(**row)
    t = tok(prompt, truncation=False).input_ids
    truncated = len(t) > args.max_length
    if truncated:
        half = int(args.max_length / 2)
        prompt = tok.decode(t[:half], skip_special_tokens=True) + tok.decode(t[-half:], skip_special_tokens=True)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False,
                                   enable_thinking=False)
    return torch.tensor(tok(text, add_special_tokens=False).input_ids), truncated


eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
ge = model.generation_config.eos_token_id
eos |= set(ge if isinstance(ge, list) else [ge] if ge is not None else [])
path = os.path.join(OUT, f"{MID}_{args.name}.json")
res = {"config": {**vars(args), "model": MODEL_ID, "revision": os.environ.get("AMTR_MODEL_REVISION"),
                  "device": str(model.device), "dtype": str(next(model.parameters()).dtype), **gpu_info(),
                  "data_manifest": json.load(open(os.path.join(args.data_dir, "manifest.json")))}, "datasets": {}}
if os.path.exists(path):  # resume: keep finished datasets
    res["datasets"] = json.load(open(path)).get("datasets", {})
t0 = time.time()
for ds in args.datasets.split(","):
    if ds in res["datasets"] and res["datasets"][ds]["n"] >= args.n:
        continue
    rows_in = [json.loads(x) for x in open(os.path.join(args.data_dir, f"{ds}.jsonl"))][: args.n]
    rows, kvf = [], []
    for i, row in enumerate(rows_in):
        ids, truncated = build(ds, row)
        eng = CompressedKV(model, p, policy())
        try:
            gen = eng.generate(ids, maxlen[ds], stop_ids=eos)
        except Infeasible as e:  # user decision 2026-12-03: per-example N/A (never squeezed), excluded pairwise
            p.hooks.clear()
            rows.append({"i": i, "_id": row.get("_id"), "n_in": len(ids), "truncated": truncated, "pred": None,
                         "answers": row["answers"], "score": None, "infeasible": str(e)})
            print(f"{time.strftime('%H:%M:%S')} {ds} row {i}: INFEASIBLE ({e}); N/A", flush=True)
            continue
        pred = tok.decode(gen, skip_special_tokens=True)
        score = max(qa_f1_score(pred, gt) for gt in row["answers"])
        rows.append({"i": i, "_id": row.get("_id"), "n_in": len(ids), "truncated": truncated, "pred": pred,
                     "answers": row["answers"], "score": score})
        kvf.append(eng.kv_tokens()["fraction"])
    ok = [r for r in rows if r["score"] is not None]
    res["datasets"][ds] = {"score": 100 * sum(r["score"] for r in ok) / len(ok) if ok else None, "n": len(rows),
                           "n_infeasible": len(rows) - len(ok), "kv_fraction": sum(kvf) / len(kvf) if kvf else None,
                           "rows": rows}
    sc = [v["score"] for v in res["datasets"].values() if v["score"] is not None]
    res["avg"] = sum(sc) / len(sc) if sc else None
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(path, "w"), indent=1)
    print(f"{time.strftime('%H:%M:%S')} {ds:16s} F1 {res['datasets'][ds]['score']}  n {len(rows)}  "
          f"N/A {len(rows) - len(ok)}  kv {res['datasets'][ds]['kv_fraction']}", flush=True)
print(f"LongBench avg {res['avg']} over {len(res['datasets'])} datasets -> {path}")
