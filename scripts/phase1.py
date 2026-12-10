"""Phase 1: head profiling (proxies) + ground-truth eviction sensitivity + proxy-ranked eviction curves.

Stages are cached in results/phase1/*.pt; re-running skips finished stages.
Disjoint inputs per stage so that proxies must generalize to unseen documents:
  profile  : test docs 0-7,  NIAH seeds 100-107
  sens     : test docs 8-11, NIAH seeds 200-207
  curves   : test docs 12-15, NIAH seeds 300-311
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amtr.data import load_model, long_docs, make_niah  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.profiling import PrefixRunner, profile_heads  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1")
N_SINK = 4
NLL_START = 1024  # score only positions with long-range context


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def niah_set(tok, L, seeds):
    return [make_niah(tok, L, n_keys=1 if s % 2 == 0 else 4, seed=s) for s in seeds]


def stage_profile(model, tok, L, Ws, source="wikitext", split="test", n_docs=8):
    """source/split: "wikitext"/"test" (original Phase 1) or "pg19"/"validation" (Phase 2b F3: selection on
    validation books only). Non-default sources get their own file name."""
    tag = "" if (source, split) == ("wikitext", "test") else f"_{source}{split}"
    path = f"{OUT}/profile_L{L}{tag}.pt"
    if os.path.exists(path):
        prof = torch.load(path)
        if all(w in prof["docs"] for w in Ws):
            return prof
    docs = long_docs(tok, split, length=L, n=n_docs, source=source)
    niah = niah_set(tok, L, range(100, 108))
    t = time.time()
    res = {"docs": profile_heads(model, docs, Ws, N_SINK)}
    log(f"profile docs done ({time.time() - t:.0f}s)")
    spans = [(ex.answer_start - 30, ex.answer_start + ex.answer_len) for ex in niah]  # question + answer queries
    res["niah_query"] = profile_heads(model, [ex.input_ids for ex in niah], Ws, N_SINK, query_spans=spans)
    log(f"profile niah done ({time.time() - t:.0f}s)")
    torch.save(res, path)
    return res


def _measure(runner, prefs_doc, prefs_niah, niah, start_layer):
    nll = sum(runner.nll(p, start_layer, NLL_START) for p in prefs_doc) / len(prefs_doc)
    hits, lps = zip(*(runner.answer_score(p, start_layer, ex.answer_start, ex.answer_len) for p, ex in zip(prefs_niah, niah)))
    return nll, sum(hits) / len(hits), sum(lps) / len(lps)


def stage_sensitivity(model, tok, L, W, granularity):
    path = f"{OUT}/sens_{granularity}_L{L}_W{W}.pt"
    if os.path.exists(path):
        return torch.load(path)
    docs = long_docs(tok, "test", length=L)[8:12]
    niah = niah_set(tok, L, range(200, 208 if granularity == "layer" else 204))
    patcher = AttentionPatcher(model)
    runner = PrefixRunner(model, store=os.environ.get("AMTR_PREFIX_STORE"))  # "cpu" on small-VRAM GPUs
    prefs_doc = [runner.prefix(d) for d in docs]
    prefs_niah = [runner.prefix(ex.input_ids) for ex in niah]
    base = _measure(runner, prefs_doc, prefs_niah, niah, 0)
    log(f"sens {granularity} base nll={base[0]:.4f} niah_acc={base[1]:.2f} logp={base[2]:.4f}")
    Lyr, Hkv = patcher.n_layers, patcher.n_kv
    shape = (Lyr,) if granularity == "layer" else (Lyr, Hkv)
    d_nll, acc, d_logp = torch.zeros(shape), torch.zeros(shape), torch.zeros(shape)
    part = path + ".partial"
    done = 0
    if os.path.exists(part):  # resume after a crash
        ck = torch.load(part)
        d_nll, acc, d_logp, done = ck["d_nll"], ck["niah_acc"], ck["d_logp"], ck["done"]
        log(f"resuming {granularity} sensitivity at layer {done}")
    t = time.time()
    for layer in range(done, Lyr):
        heads = [None] if granularity == "layer" else range(Hkv)
        for h in heads:
            mask = torch.zeros(Lyr, Hkv, dtype=torch.bool)
            if h is None:
                mask[layer] = True
            else:
                mask[layer, h] = True
            patcher.set_eviction(mask, W, N_SINK)
            nll, a, lp = _measure(runner, prefs_doc, prefs_niah, niah, layer)
            idx = (layer,) if h is None else (layer, h)
            d_nll[idx], acc[idx], d_logp[idx] = nll - base[0], a, lp - base[2]
        log(f"  layer {layer}: dNLL={d_nll[layer].max().item():+.4f} (max) dlogp={d_logp[layer].min().item():+.3f} (min) [{time.time() - t:.0f}s]")
        torch.save({"d_nll": d_nll, "niah_acc": acc, "d_logp": d_logp, "done": layer + 1}, part)
    patcher.remove()
    res = {"base": base, "d_nll": d_nll, "niah_acc": acc, "d_logp": d_logp, "W": W}
    torch.save(res, path)
    if os.path.exists(part):
        os.remove(part)
    return res


def kv_danger(prof_W: dict, stat: str, sign: float) -> torch.Tensor:
    """Per-KV-head 'danger' score (higher = keep exact). A KV head is safe only if all its query heads are,
    so aggregate with max over the G query heads of sign*stat, averaged over inputs."""
    x = sign * prof_W[stat].mean(0)  # (L, Hq)
    L, Hq = x.shape
    return x.view(L, 8, Hq // 8).amax(-1)


def stage_curves(model, tok, L, W, prof, sens_head, fracs=(0.25, 0.5, 0.75)):
    path = f"{OUT}/curves_L{L}_W{W}.json"
    if os.path.exists(path):
        return json.load(open(path))
    pw = prof["docs"][W]
    pq = prof["niah_query"][W]
    rankings = {
        "entropy_full (proposal)": kv_danger(pw, "ent_full_mean", -1.0),
        "m_out_mean": kv_danger(pw, "m_out_mean", 1.0),
        "m_out_p99": kv_danger(pw, "m_out_p99", 1.0),
        "relhead_mean": kv_danger(pw, "relhead_mean", 1.0),
        "relhead_p99": kv_danger(pw, "relhead_p99", 1.0),
        "relhead_mean+niah": kv_danger(pw, "relhead_mean", 1.0) + kv_danger(pq, "relhead_mean", 1.0),
        "random": torch.rand(28, 8, generator=torch.Generator().manual_seed(0)),
    }
    if sens_head is not None:
        rankings["oracle dNLL (single-head)"] = sens_head["d_nll"]
        rankings["oracle dNLL+dlogp"] = sens_head["d_nll"] / sens_head["d_nll"].std() - sens_head["d_logp"] / sens_head["d_logp"].std()
    docs = long_docs(tok, "test", length=L)[12:16]
    niah = niah_set(tok, L, range(300, 312))
    patcher = AttentionPatcher(model)
    runner = PrefixRunner(model)
    prefs_doc = [runner.prefix(d) for d in docs]
    prefs_niah = [runner.prefix(ex.input_ids) for ex in niah]
    base = _measure(runner, prefs_doc, prefs_niah, niah, 0)
    res = {"base": {"nll": base[0], "acc": base[1], "logp": base[2]}, "W": W, "curves": {}}
    n_kv = 28 * 8
    for name, danger in rankings.items():
        res["curves"][name] = []
        order = danger.flatten().argsort()  # least dangerous first
        for f in fracs:
            mask = torch.zeros(n_kv, dtype=torch.bool)
            mask[order[: int(f * n_kv)]] = True
            patcher.set_eviction(mask.view(28, 8), W, N_SINK)
            nll, acc, lp = _measure(runner, prefs_doc, prefs_niah, niah, 0)
            res["curves"][name].append({"frac": f, "d_nll": nll - base[0], "acc": acc, "d_logp": lp - base[2]})
            log(f"  curve {name:28s} f={f:.2f} dNLL={nll - base[0]:+.4f} acc={acc:.2f}")
    patcher.remove()
    json.dump(res, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--stages", default="profile,sens_layer,sens_head,curves")
    ap.add_argument("--Ws", default="256,512,1024", help="windows profiled in the profile stage")
    ap.add_argument("--source", default="wikitext", help="wikitext | pg19 (profile stage)")
    ap.add_argument("--split", default="test", help="split for the profile stage (F3 uses pg19 validation)")
    ap.add_argument("--n_docs", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model, tok = load_model()
    stages = args.stages.split(",")
    prof = (stage_profile(model, tok, args.L, [int(w) for w in args.Ws.split(",")], args.source, args.split, args.n_docs)
            if "profile" in stages else None)
    if "sens_layer" in stages:
        stage_sensitivity(model, tok, args.L, args.W, "layer")
    sens_head = stage_sensitivity(model, tok, args.L, args.W, "head") if "sens_head" in stages else None
    if "curves" in stages:
        stage_curves(model, tok, args.L, args.W, prof, sens_head)
    log("done")
