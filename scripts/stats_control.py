"""Shuffled-statistics control (amtr-07 replan, Mac item 1; VALIDATION; spec pending the user's confirmation): does CalKV's
correction use the evicted CONTENT of this document, or does it mainly repair a distribution shift?

Config razor15 = Razor + CalKV @15% (v2nostate_razor15); cake10 = CAKE + CalKV @10% (v2nostate_cake10). Arms:
  own     : each document's own evicted-set statistics (n, k̄, v̄) per layer / KV head (= the existing VAL runs; parity);
  shuffle : document i uses the statistics of document pi(i), a fixed derangement within the task (same layer / head /
            budget), captured in the own pass;
  const   : per-layer / head mean statistics over PG-19 TRAIN books (n, k̄, v̄ averaged).
Metrics as eval_suite: pg19_val key-NLL (seed 0, 20 docs), synthetic EM (val seed 1, n 20 per task). Rows are written in
eval_suite's format (results/eval/<model>_statsctl_<config>_<arm>_<task>.json) for paired bootstraps.

    AMTR_DEVICE=cpu python3 scripts/stats_control.py --config razor15 --arms own,shuffle,const
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from amtr.competitors import CAKE, RazorWindow, SelectAllocation, SelectBank  # noqa: E402
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE, score  # noqa: E402
from eval_suite import key_tokens, tail_logits  # noqa: E402

SYN = ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "cwe", "multiturn"]
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["razor15", "cake10", "razor25_8b", "cake10_8b", "razor25_14b"],
                help="razor25_8b: registration-2 M1 at 8B (AMTR_MODEL=Qwen/Qwen3-8B-Base; Razor + CalKV @25%, 8b_calkv25)")
ap.add_argument("--arms", default="own,shuffle,const")
ap.add_argument("--tasks", default="pg19_val," + ",".join(SYN))
ap.add_argument("--test", action="store_true", help="registration 5 §2: TEST data (task pg19 = PG-19 test docs, synthetic "
                "seed 0, as T8K) instead of VALIDATION; file names get the suffix _test")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--n_train", type=int, default=16, help="PG-19 train books for the const arm's mean statistics")
ap.add_argument("--L", type=int, default=8192)
ap.add_argument("--perm_seed", type=int, default=0)
ap.add_argument("--tag", default="", help="name suffix (smoke runs; other calibrations)")
ap.add_argument("--params_tag", default="", help="calibration to evaluate (default: the config's CalKV), e.g. the "
                "registration-2 follow-up trained with shuffled statistics")
args = ap.parse_args()
torch.manual_seed(0)
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
OUT = os.path.join(RES, "eval")
MID = MODEL_ID.split("/")[-1]
model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
frac, tag = {"razor15": (0.15, "v2nostate_razor15"), "cake10": (0.10, "v2nostate_cake10"),
             "razor25_8b": (0.25, "8b_calkv25"), "cake10_8b": (0.10, "8b_cakecalkv10"),
             "razor25_14b": (0.25, "14b_calkv25")}[args.config]  # registration 6 §6 (AMTR_MODEL=Qwen/Qwen3-14B-Base)
assert args.config.endswith("_8b") == MID.endswith("8B-Base"), "*_8b configs need AMTR_MODEL=Qwen/Qwen3-8B-Base"
assert args.config.endswith("_14b") == MID.endswith("14B-Base"), "*_14b configs need AMTR_MODEL=Qwen/Qwen3-14B-Base"
if args.test:
    args.tasks = args.tasks.replace("pg19_val", "pg19")
    args.tag = args.tag + "_test"
tag = args.params_tag or tag
banks = {}
for l in range(L):
    m = NoStateComp(p.n_q, H, d)
    m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{tag}_L{l}_B3.pt"), map_location="cpu"))
    banks[l] = m.to(model.device).eval()
if args.config.startswith("razor"):  # as eval_suite: --method razor --razor_frac 0.1 --plugin nostate
    prot = torch.tensor(json.load(open(os.path.join(OUT, f"razor_heads_{MID}_ind9.json")))["protected"]).bool()
    pol = SelectBank(RazorWindow(prot, frac, shrink=1, n_sink=4), banks, frac, 1.0, reduce_frac=False)
else:  # --method cake --tau1 2 --tau2 1.5 --plugin nostate
    pol = SelectBank(CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=frac), banks, frac, 1.0)
alloc = SelectAllocation(p, pol)


def set_hooks(capture: bool, override):
    for l, b in banks.items():
        b.stats_capture = [] if capture else None
        b.stats_override = None if override is None else override[l]


def run_example(task, i, ex, override=None, capture=False):
    alloc.prepare(model, ex.input_ids, ex.prefill_end)
    set_hooks(capture, override)
    with torch.no_grad():
        sc = score(tail_logits(model, ex), ex)
    st = {l: b.stats_capture[0] for l, b in banks.items()} if capture else None
    set_hooks(False, None)
    if task.startswith("pg19"):
        saved = alloc.P
        km = key_tokens(model, p, ex, 256, 4, os.path.join(OUT, f"keytok_{MID}_{task}_L{args.L}_W256_doc{i}.pt"))
        alloc.install()
        alloc.P = saved
        lp = sc["tok_logp"]
        row = {"nll": float(-lp.mean()), "nll_key": float(-lp[km].mean()) if km.any() else None, "n_key": int(km.sum())}
    else:
        row = {"em": sum(s["em"] for s in sc["spans"]) / len(sc["spans"]), "all_em": all(s["em"] for s in sc["spans"]),
               "span_em": [bool(s["em"]) for s in sc["spans"]], "logp": sum(s["logp"] for s in sc["spans"]) / len(sc["spans"])}
    return row, st


def examples(task):
    seed = 0 if (task.startswith("pg19") or args.test) else 1
    return [(i, SUITE[task](tok, args.L, seed * 1000 + i)) for i in range(args.n)]


def save(arm, task, rows, extra):
    agg = {k: sum(r[k] for r in rows if r[k] is not None) / max(1, sum(r[k] is not None for r in rows))
           for k in rows[0] if not k.startswith("n_") and k != "span_em"}
    out = {"config": {**vars(args), "arm": arm, "model": MODEL_ID, "device": str(model.device), "frac": frac,
                      "params_tag": tag, **extra}, "tasks": {task: {"mean": agg, "rows": rows, "n": len(rows)}}}
    json.dump(out, open(os.path.join(OUT, f"{MID}_statsctl_{args.config}_{arm}_{task}{args.tag}.json"), "w"), indent=1)
    print(f"{time.strftime('%H:%M:%S')} {arm:8s} {task:16s} {json.dumps({k: round(v, 4) for k, v in agg.items()})}", flush=True)


arms = args.arms.split(",")
const = None
if "const" in arms:  # mean statistics over PG-19 TRAIN books (n, k̄, v̄ per layer / head)
    acc = None
    books = long_docs(tok, "train", length=args.L, n=args.n_train, source="pg19")
    for ids in books:
        P = args.L - 1024
        alloc.prepare(model, ids, P)
        set_hooks(True, None)
        with torch.no_grad():
            model(ids[None].to(model.device), use_cache=False, logits_to_keep=1)
        st = {l: b.stats_capture[0] for l, b in banks.items()}
        set_hooks(False, None)
        acc = st if acc is None else {l: tuple(a + b for a, b in zip(acc[l], st[l])) for l in st}
    const = {l: (acc[l][0] / len(books), (acc[l][0] / len(books)).clamp_min(1.0), acc[l][2] / len(books), acc[l][3] / len(books))
             for l in acc}
for task in args.tasks.split(","):
    exs = examples(task)
    n = len(exs)
    g = torch.Generator().manual_seed(args.perm_seed)
    shift = int(torch.randint(1, n, (1,), generator=g))  # cyclic shift: a derangement
    perm = [(j + shift) % n for j in range(n)]
    own_rows, captured = [], {}
    for i, ex in exs:
        r, st = run_example(task, i, ex, capture=True)
        own_rows.append(r)
        captured[i] = st
    if "own" in arms:
        save("own", task, own_rows, {})
    if "shuffle" in arms:
        save("shuffle", task, [run_example(task, i, ex, override=captured[perm[i]])[0] for i, ex in exs],
             {"perm": perm, "shift": shift})
    if "const" in arms:
        save("const", task, [run_example(task, i, ex, override=const)[0] for i, ex in exs], {"n_train": args.n_train})
