"""Phase 2 end-to-end check: compress the KV heads of selected layers with each fold variant (params from
phase2_layer.py) inside the full model; compare NLL / NIAH against full attention and against pure eviction
at EQUAL MEMORY (window enlarged by the state's size in KV-token equivalents, ANALYSIS Issue 7).

Held-out inputs: WikiText test docs 16-23 and NIAH seeds 400-415 (disjoint from Phase 1 and Phase 2 training).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.attention_math import decomposed_attention  # noqa: E402
from amtr.data import load_model, long_docs, make_niah  # noqa: E402
from amtr.fold import FoldLayer  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.profiling import PrefixRunner  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from phase2_layer import variants  # noqa: E402

OUT = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")


def fold_hook(fold: FoldLayer, W: int, n_sink: int):
    def hook(ctx):
        dec = decomposed_attention(ctx.q_r, ctx.k_r, ctx.v, W, n_sink, scale=ctx.scale)
        o, _ = fold(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, dec.o_X, dec.lse_X, ctx.scale)
        return o
    return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="8,14,21,25")
    ap.add_argument("--variants", default="B1m_moment,B3w_gdn1_3x,B4_gdn3_proposal,B5_gdn3_evictrel,A4_gdn3_evictrel_router")
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    model, tok = load_model()
    d = model.config.head_dim
    vs = variants(args.W, d)
    docs = long_docs(tok, "test", length=args.L)[16:24]
    niah = [make_niah(tok, args.L, n_keys=1 if s % 2 == 0 else 4, seed=s) for s in range(400, 416)]
    patcher, runner = AttentionPatcher(model), PrefixRunner(model)
    p_docs = [runner.prefix(x) for x in docs]
    p_niah = [runner.prefix(ex.input_ids) for ex in niah]
    start = min(layers)

    def measure():
        nll = sum(runner.nll(p, start, 1024) for p in p_docs) / len(p_docs)
        hits, lps = zip(*(runner.answer_score(p, start, ex.answer_start, ex.answer_len) for p, ex in zip(p_niah, niah)))
        return {"nll": nll, "acc": sum(hits) / len(hits), "logp": sum(lps) / len(lps)}

    res = {"layers": layers, "W": args.W, "rows": {}}
    base = measure()
    res["rows"]["full attention"] = {**base, "extra_tokens": None}
    print(f"{'full attention':40s} nll={base['nll']:.4f} acc={base['acc']:.2f} logp={base['logp']:.3f}", flush=True)
    mask = torch.zeros(patcher.n_layers, patcher.n_kv, dtype=torch.bool)
    mask[layers] = True

    def evict_row(name, W):
        patcher.set_eviction(mask, W, args.n_sink)
        r = measure()
        res["rows"][name] = {**r, "W_eff": W}
        print(f"{name:40s} nll={r['nll']:.4f} (Δ{r['nll'] - base['nll']:+.4f}) acc={r['acc']:.2f} logp={r['logp']:.3f}", flush=True)

    evict_row(f"B0 evict W={args.W}", args.W)
    for name in args.variants.split(","):
        cfg, trainable = vs[name]
        cfg.n_sink = args.n_sink
        extra = round(cfg.state_floats_per_kv_head(d) / (2 * d))  # KV-token equivalents per KV head
        evict_row(f"B0 evict W={args.W + extra} (= mem of {name})", args.W + extra)
        patcher.hooks.clear()
        for l in layers:
            fold = FoldLayer(cfg, patcher.n_q, patcher.n_kv, d).to(model.device)
            if trainable:
                fold.load_state_dict(torch.load(f"{OUT}/params/{args.tag}_L{l}_{name}.pt"))
            patcher.hooks[l] = fold_hook(fold.eval(), args.W, args.n_sink)
        with torch.no_grad():
            r = measure()
        res["rows"][name] = {**r, "extra_tokens": extra}
        print(f"{name:40s} nll={r['nll']:.4f} (Δ{r['nll'] - base['nll']:+.4f}) acc={r['acc']:.2f} logp={r['logp']:.3f} "
              f"[+{extra} tok/head]", flush=True)
    patcher.remove()
    json.dump(res, open(f"{OUT}/e2e_{args.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
