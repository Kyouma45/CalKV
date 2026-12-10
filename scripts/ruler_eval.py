"""RULER (v1, official generators and metrics, NVIDIA/RULER @ 92663ff) with real compressed-KV greedy generation
(amtr/decode.py). Data from scripts/ruler_prepare.sh (base template, seed 42). Per task: RULER's tokens_to_generate,
greedy decoding (stop at EOS), RULER's postprocessing (strip; non-printables -> newline) and metric (string_match_all;
string_match_part for qa). Per-example scores are kept for paired bootstraps. PLAN December item 1 (spec pending).

    python3 scripts/ruler_eval.py --data_dir data/ruler16k --method razor_calkv --frac 0.25 --calkv_tag lc16_calkv25 \
        --n 50 --name ruler16k_razor_calkv_f25
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.competitors import CAKE, KVzip, RazorAttention, RazorWindow, SelectBank, razor_retrieval_heads  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode import CompressedKV  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402

TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}  # RULER scripts/data/synthetic/constants.py


def family(t):
    return t.split("_")[0]


def postprocess_pred(s: str) -> str:  # RULER scripts/eval/evaluate.py
    s = s.strip()
    return re.sub(r"[\x00-\x1f]", "\n", s).strip()


def score_all(pred, ref):  # RULER string_match_all, per example (0..1)
    return sum(1.0 if r.lower() in pred.lower() else 0.0 for r in ref) / len(ref)


def score_part(pred, ref):  # RULER string_match_part, per example (0..1)
    return max(1.0 if r.lower() in pred.lower() else 0.0 for r in ref)


ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--tasks", default=",".join(TASKS))
ap.add_argument("--method", required=True, choices=["full", "razor", "razor_calkv", "cake", "cake_calkv", "kvzip", "kvzip_calkv"])
ap.add_argument("--prompt_format", default="raw", choices=["raw", "gu"], help="raw: RULER input + answer prefix (base model); gu: registration 6 §4, the exact token sequence of Gu et al.'s harness in registration 3 (chat template, thinking off; context and question parts tokenized separately)")
ap.add_argument("--gu_data", default="data/gu_ruler8k/8192/test.parquet", help="registration 3's converted set")
ap.add_argument("--gu_manifest", default="data/gu_ruler8k/manifest.json", help="row -> (task, our index) of --gu_data")
ap.add_argument("--frac", type=float, default=0.25)
ap.add_argument("--calkv_tag", default="")
ap.add_argument("--razor_heads", default="")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--name", required=True)
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
OUT = os.path.join(RES, "ruler")
os.makedirs(OUT, exist_ok=True)

model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
heads = args.razor_heads or os.path.join(RES, "eval", f"razor_heads_{MODEL_ID.split('/')[-1]}_ind9.json")


def banks():
    out = {}
    for l in range(L):
        m = NoStateComp(p.n_q, H, d)
        m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.calkv_tag}_L{l}_B3.pt"), map_location="cpu"))
        out[l] = m.to(model.device).eval()
    return out


bk = banks() if args.method.endswith("_calkv") else None
if args.method.startswith("razor") and not os.path.exists(heads):  # a new model: the fixed 10% rule, as eval_suite
    prot_, sc_ = razor_retrieval_heads(model, p, len(tok), frac_induction=0.09, frac_echo=0.01, return_scores=True)
    json.dump({"protected": prot_.int().tolist(), "frac_induction": 0.09, "frac_echo": 0.01, "R": 2500, "copies": 4,
               "induction": sc_["induction"].tolist(), "echo": sc_["echo"].tolist(),
               "by_induction": sc_["by_induction"].int().tolist()}, open(heads, "w"))


def gu_examples(task):
    """Registration 6 §4: the rows of registration 3's converted set for this task, in our example order, with the token
    sequence KVPressTextGenerationPipeline.preprocess builds (chat template, enable_thinking=False, split at its separator;
    context part and question + suffix + answer prefix tokenized separately, then concatenated)."""
    import pandas as pd
    df = pd.read_parquet(args.gu_data)
    order = {m["row"]: m["our_index"] for m in json.load(open(args.gu_manifest))["mapping"]}
    rows = sorted(((order[int(i)], r) for i, r in df[df["task"] == task].iterrows()), key=lambda x: x[0])
    out = []
    for idx, r in rows[: args.n]:
        sep = "#" * (len(r["context"]) + 10)
        text = tok.apply_chat_template([{"role": "user", "content": r["context"] + sep}], add_generation_prompt=True,
                                       tokenize=False, enable_thinking=False)
        ctx, suffix = text.split(sep)
        ids = tok.encode(ctx, add_special_tokens=False) + tok.encode(r["question"] + suffix + r["answer_prefix"],
                                                                     add_special_tokens=False)
        out.append({"index": idx, "ids": ids, "outputs": [str(x) for x in r["answer"]]})
    return out




def policy():  # as in scripts/eval_suite.py (fresh per example)
    f = args.frac
    if args.method == "full":
        return None
    if args.method in ("razor", "razor_calkv"):
        prot = torch.tensor(json.load(open(heads))["protected"]).bool()
        if args.method == "razor":
            return RazorAttention(prot, 256, n_sink=4, frac=f)
        return SelectBank(RazorWindow(prot, f, shrink=1, n_sink=4), bk, f, 1.0, reduce_frac=False)
    if args.method in ("kvzip", "kvzip_calkv"):  # as decode_parity.py / eval_suite (registration 4)
        return KVzip(tok, f) if args.method == "kvzip" else SelectBank(KVzip(tok, f), bk, f, 1.0)
    base = CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=f)
    return base if args.method == "cake" else SelectBank(base, bk, f, 1.0)


res = {"config": {**vars(args), "model": MODEL_ID, "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
                  "ruler_commit": "92663ff5f2edaad00ea9b92f46668de7afb20b6a"}, "tasks": {}}
path = os.path.join(OUT, f"{MODEL_ID.split('/')[-1]}_{args.name}.json")
if os.path.exists(path):  # resume: keep finished tasks
    res["tasks"] = json.load(open(path)).get("tasks", {})
t0 = time.time()
eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
if args.prompt_format == "gu":  # the chat model also stops at its generation-config end tokens (as their pipeline)
    ge = model.generation_config.eos_token_id
    eos |= set(ge if isinstance(ge, list) else [ge] if ge is not None else [])
for task in args.tasks.split(","):
    if task in res["tasks"] and res["tasks"][task]["n"] >= args.n:
        continue
    if args.prompt_format == "gu":
        lines = gu_examples(task)
    else:
        lines = [json.loads(x) for x in open(os.path.join(args.data_dir, task, "test.jsonl"))][: args.n]
    fn = score_part if family(task) == "qa" else score_all
    rows, kvf = [], []
    for ex in lines:
        if args.prompt_format == "gu":
            ids = torch.tensor(ex["ids"])
        else:
            ids = torch.tensor(tok(ex["input"] + ex.get("answer_prefix", ""), add_special_tokens=False).input_ids)  # as RULER call_api.py
        eng = CompressedKV(model, p, policy())
        gen = eng.generate(ids, TOKENS[family(task)], stop_ids=eos)
        pred = postprocess_pred(tok.decode(gen, skip_special_tokens=True))
        rows.append({"index": ex.get("index"), "n_in": len(ids), "pred": pred, "refs": ex["outputs"], "score": fn(pred, ex["outputs"])})
        kvf.append(eng.kv_tokens()["fraction"])
    res["tasks"][task] = {"score": 100 * sum(r["score"] for r in rows) / len(rows), "n": len(rows), "kv_fraction": sum(kvf) / len(kvf),
                          "rows": rows}
    res["avg"] = sum(v["score"] for v in res["tasks"].values()) / len(res["tasks"])
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(path, "w"), indent=1)
    print(f"{time.strftime('%H:%M:%S')} {task:16s} score {res['tasks'][task]['score']:6.2f}  n {len(rows)}  kv {res['tasks'][task]['kv_fraction']:.3f}", flush=True)
print(f"RULER avg {res['avg']:.2f} over {len(res['tasks'])} tasks -> {path}")
