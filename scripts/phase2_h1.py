"""H1 gate (idea.md §3): fold vs. drop on the bottom-k layers by contribution, sweeping k, at equal bytes.

Layer order: ascending ground-truth ΔNLL from whole-layer eviction (results/phase1/sens_layer_*), or a proxy.
Held-out inputs: WikiText test docs 16-23 (NLL over positions >= 1024) and NIAH seeds 400-415.
Kill (idea.md H1): fold recovers < 25% of the drop-induced loss, or gives < 1.3x more cheap layers at equal accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from amtr.attention_math import exact_set_attention  # noqa: E402
from amtr.data import load_model, long_docs, make_niah, score_retrieval  # noqa: E402
from amtr.fold import FoldLayer  # noqa: E402
from amtr.bank import BankConfig, FoldBank  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from phase2_layer import variants  # noqa: E402

R1, R2 = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1"), os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")


def fold_hook(fold, W, n_sink):
    def hook(ctx):
        o_X, lse_X = exact_set_attention(ctx.q_r, ctx.k_r, ctx.v, W, n_sink, scale=ctx.scale)
        return fold(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_X, lse_X, ctx.scale)[0]
    return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="2,4,6,8,10,12,14,16")
    ap.add_argument("--methods", default="drop,drop_eq,B1m_moment,B5,B3w")
    ap.add_argument("--order", default="gt", help="gt (ground-truth ΔNLL) | headroom (Phase 1 proxy)")
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--ptag", default="h1", help="tag of trained params")
    ap.add_argument("--out", default="h1_sweep")
    args = ap.parse_args()
    W, ns = args.W, args.n_sink

    if args.order == "gt":
        score = torch.load(f"{R1}/sens_layer_L{args.L}_W{W}.pt")["d_nll"]
    else:
        score = torch.load(f"{R1}/profile_L{args.L}.pt")["docs"][W]["relhead_mean"].mean((0, 2))
    order = score.argsort().tolist()
    model, tok = load_model()
    d = model.config.head_dim
    vs = variants(W, d)
    docs = long_docs(tok, "test", length=args.L)[16:24]
    niah = [make_niah(tok, args.L, n_keys=1 if s % 2 == 0 else 4, seed=s) for s in range(400, 416)]
    patcher = AttentionPatcher(model)
    dev = model.device

    @torch.no_grad()
    def measure(start=None):
        """Plain forward passes (layer 0 is in every bottom-k set, so prefix caching would not help)."""
        tot = cnt = 0.0
        for ids in docs:
            ids = ids[None].to(dev)
            N = ids.shape[1]
            logits = model(ids, use_cache=False, logits_to_keep=N - 1024).logits[0, :-1].float()
            tot += torch.nn.functional.cross_entropy(logits, ids[0, 1025:], reduction="sum").item()
            cnt += logits.shape[0]
        r = score_retrieval(model, niah, dev)
        return {"nll": tot / cnt, "acc": r["acc"], "logp": r["logp"]}

    out_path = f"{R2}/{args.out}_{args.order}.json"
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    res.update({"order": order, "W": W, "base": measure()})
    res.setdefault("rows", {})
    base = res["base"]
    print(f"base nll={base['nll']:.4f} acc={base['acc']:.2f}; order={order}", flush=True)
    bank_tok = round(BankConfig(d_feat=d).bank_tokens_per_kv_head(d))
    with torch.no_grad():
        for k in [int(x) for x in args.ks.split(",")]:
            layers = order[:k]
            for m in args.methods.split(","):
                key = f"{m}@k{k}"
                if key in res["rows"]:
                    continue
                patcher.hooks.clear()
                mask = torch.zeros(patcher.n_layers, patcher.n_kv, dtype=torch.bool)
                mask[layers] = True
                extra = 0
                if m in ("drop", "drop_eq"):
                    extra = bank_tok if m == "drop_eq" else 0
                    patcher.set_eviction(mask, W + extra, ns)
                else:
                    cfg, trainable = vs[m]
                    cfg.n_sink = ns
                    paths = [f"{R2}/params/{args.ptag}_L{l}_{m}.pt" for l in layers]
                    if trainable and not all(os.path.exists(p) for p in paths):
                        print(f"  skip {key}: params missing", flush=True)
                        continue
                    for l, path in zip(layers, paths):
                        fold = (FoldBank if isinstance(cfg, BankConfig) else FoldLayer)(cfg, patcher.n_q, patcher.n_kv, d)
                        if trainable:
                            fold.load_state_dict(torch.load(path, map_location="cpu"))
                        patcher.hooks[l] = fold_hook(fold.to(model.device).eval(), W, ns)
                    extra = (cfg.bank_tokens_per_kv_head(d) if isinstance(cfg, BankConfig)
                             else cfg.state_floats_per_kv_head(d) * 4 / (4 * d))
                r = measure()
                r.update(k=k, method=m, extra_tokens=extra, d_nll=r["nll"] - base["nll"])
                res["rows"][key] = r
                print(f"  k={k:2d} {m:12s} ΔNLL={r['d_nll']:+.4f} acc={r['acc']:.2f} logp={r['logp']:+.3f} (+{extra:.0f} tok)", flush=True)
                json.dump(res, open(out_path, "w"), indent=1)
    patcher.remove()


if __name__ == "__main__":
    main()
