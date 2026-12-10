"""December item 2, optimized re-measurement (reported; user-confirmed 2026-12-01). Same engine and protocol as
speed_mem.py (whose unfused numbers stay reported as an implementation upper bound), plus:
  - CalKV readout compiled per layer (amtr/fused.py; CUDA-graph mode, falling back to Inductor fusion if unsupported);
  - M3a's equal-parameter LoRA (rank 41, decode positions, q / k / v / o) as arms: unmerged hooks, and merged
    decode-time weights (the second weight copy is reported);
  - a full warm-up (prefill + 16 decode steps) per method before timing; prefill timed over --repeats fresh engines
    (median); decode = median ms/token over --gen greedy steps after --warm;
  - analytic per-token MACs: dense model, attention over the kept cache, CalKV readout, LoRA.
Packed layout, batch 1, bf16 weights, one PG-19 VALIDATION document.

    python3 scripts/speed_mem2.py --L 16384 --fused reduce-overhead --lora_tag 8b_lora25
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.competitors import CAKE, RazorAttention, RazorWindow, SelectBank  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode import CompressedKV  # noqa: E402
from amtr.lora import DecodeLoRA  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=16384)
ap.add_argument("--W", type=int, default=2048)
ap.add_argument("--razor_frac", type=float, default=0.25)
ap.add_argument("--cake_frac", type=float, default=0.10)
ap.add_argument("--razor_tag", default="lc16_calkv25")
ap.add_argument("--cake_tag", default="lc16_cakecalkv10")
ap.add_argument("--lora_tag", default="8b_lora25")
ap.add_argument("--lora_rank", type=int, default=41)
ap.add_argument("--fused", default="reduce-overhead", choices=["none", "default", "reduce-overhead"])
ap.add_argument("--methods", default="full,razor,razor_calkv,cake,cake_calkv,razor_lora,razor_lora_merged")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--gen", type=int, default=136)
ap.add_argument("--warm", type=int, default=8)
ap.add_argument("--doc", type=int, default=0)
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
cuda = torch.cuda.is_available()
sync = torch.cuda.synchronize if cuda else (lambda: None)

model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
MID = MODEL_ID.split("/")[-1]
prot = torch.tensor(json.load(open(os.path.join(RES, "eval", f"razor_heads_{MID}_ind9.json")))["protected"]).bool()
ex = SUITE["pg19_val"](tok, args.L, args.doc)
prompt = ex.input_ids[:ex.prefill_end]
_banks, _lora = {}, {}


def banks(tag):
    if tag not in _banks:
        out = {}
        for l in range(L):
            m = NoStateComp(p.n_q, H, d)
            m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{tag}_L{l}_B3.pt"), map_location="cpu"))
            out[l] = m.to(model.device).eval()
        _banks[tag] = out
    return _banks[tag]


def loras():
    if not _lora:
        for l in range(L):
            m = DecodeLoRA(model.model.layers[l].self_attn, args.lora_rank)
            m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.lora_tag}_L{l}_B3.pt"), map_location="cpu"))
            _lora[l] = m.to(model.device).eval()
    return _lora


def policy(name):
    if name == "full":
        return None
    if name == "razor":
        return RazorAttention(prot, args.W, n_sink=4, frac=args.razor_frac)
    if name == "razor_calkv":
        return SelectBank(RazorWindow(prot, args.razor_frac, shrink=1, n_sink=4), banks(args.razor_tag), args.razor_frac,
                          1.0, reduce_frac=False)
    if name == "cake":
        return CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=args.cake_frac)
    if name == "cake_calkv":
        return SelectBank(CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=args.cake_frac), banks(args.cake_tag),
                          args.cake_frac, 1.0)
    if name in ("razor_lora", "razor_lora_merged"):
        return RazorWindow(prot, args.razor_frac, shrink=1, n_sink=4)
    raise ValueError(name)


fused_mode = {"mode": args.fused}


def engine(name):
    kw = {}
    if name.endswith("_calkv"):
        kw["fused"] = fused_mode["mode"]
    if name.startswith("razor_lora"):
        kw = {"lora": loras(), "lora_merged": name.endswith("_merged")}
    return CompressedKV(model, p, policy(name), layout="packed", **kw)


def run_once(name, n_steps):
    eng = engine(name)
    logits = eng.prefill(prompt)
    lat, t = [], int(logits.argmax())
    for _ in range(n_steps):
        sync()
        t0 = time.time()
        logits = eng.step(torch.tensor([t]))[-1]
        sync()
        lat.append(time.time() - t0)
        t = int(logits.argmax())
    return eng, lat


def measure(name):
    try:  # warm-up: kernels, allocator, compilation (discarded)
        eng, _ = run_once(name, 16)
        eng.close()
    except Exception as e:  # noqa: BLE001  (CUDA-graph compile unsupported -> plain Inductor fusion)
        if name.endswith("_calkv") and fused_mode["mode"] == "reduce-overhead":
            print(f"{name}: reduce-overhead failed ({type(e).__name__}: {str(e)[:160]}); falling back to Inductor fusion", flush=True)
            fused_mode["mode"] = "default"
            eng, _ = run_once(name, 16)
            eng.close()
        else:
            raise
    pre, prep = [], []
    for _ in range(args.repeats):
        e = engine(name)
        e.prefill(prompt)
        pre.append(e.t_prepare + e.t_forward)
        prep.append(e.t_prepare)
        e.close()
        del e
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if cuda else 0
    eng, lat = run_once(name, args.gen)
    lw = lat[args.warm:]
    r = {"t_prefill_median": statistics.median(pre), "t_prefill_all": pre, "t_prepare_median": statistics.median(prep),
         "decode_ms_median": 1e3 * statistics.median(lw), "decode_ms_mean": 1e3 * statistics.mean(lw), "n_decode": len(lw),
         "cache_bytes": eng.cache_bytes(), "kv": eng.kv_tokens(),
         "peak_above_weights_gb": ((torch.cuda.max_memory_allocated() - base) / 2**30) if cuda else None,
         "fused_mode": fused_mode["mode"] if name.endswith("_calkv") else None}
    if eng.merged is not None:
        r["merged_extra_weight_gb"] = eng.merged.extra_bytes() / 2**30
    eng.close()
    return r


def macs():
    """Analytic multiply-accumulates per decoded token."""
    dense = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    b = next(iter(banks(args.razor_tag).values()))
    hid, gh = b.w1.shape[1], b.z_w1.shape[1]
    per_qhead = 3 * d * hid + hid * d + d + (d + 2) * gh + gh  # contribution net + s̄ + share net
    calkv = L * p.n_q * per_qhead
    lm = next(iter(loras().values()))
    lora = L * sum(getattr(lm, f"A_{n}").numel() + getattr(lm, f"B_{n}").numel() for n in "qkvo")
    return {"dense_model": dense, "calkv_readout": calkv, "calkv_vs_dense": calkv / dense, "lora_unmerged": lora,
            "lora_vs_dense": lora / dense, "lora_merged": 0,
            "attention_per_kept_token": 2 * L * p.n_q * d, "note": "attention MACs = attention_per_kept_token x kept tokens"}


out = {"model": MODEL_ID, "device": str(model.device), "dtype": str(next(model.parameters()).dtype), "L": args.L,
       "P": len(prompt), "layout": "packed", "batch": 1, "repeats": args.repeats, "gen": args.gen, "warm": args.warm,
       "weights_gb": (torch.cuda.memory_allocated() / 2**30) if cuda else None,
       "tags": {"razor_calkv": args.razor_tag, "cake_calkv": args.cake_tag, "lora": args.lora_tag, "lora_rank": args.lora_rank},
       "note": "timing does not depend on parameter values; the 16K CalKV calibrations and the 8K M3a LoRA are used at "
               "every length", "methods": {}}
with torch.no_grad():
    w = CompressedKV(model, p, None, layout="packed")
    w.prefill(prompt[:2048])
    for _ in range(4):
        w.step(torch.tensor([1]))
    del w
    for name in args.methods.split(","):
        r = measure(name)
        out["methods"][name] = r
        print(f"{name:18s} prefill {r['t_prefill_median']:.2f}s {[round(x, 2) for x in r['t_prefill_all']]} decode "
              f"{r['decode_ms_median']:.1f} ms/token cache {r['cache_bytes']['total'] / 2**30:.3f} GiB kv {r['kv']['fraction']:.4f} "
              f"peak+ {r['peak_above_weights_gb']} fused {r['fused_mode']}", flush=True)
    out["macs_per_token"] = macs()
full = out["methods"].get("full")
if full:
    for r in out["methods"].values():
        r["compression_overhead_s"] = r["t_prefill_median"] - full["t_prefill_median"]
        r["decode_speedup_vs_full"] = full["decode_ms_median"] / r["decode_ms_median"]
        r["cache_vs_full"] = r["cache_bytes"]["total"] / full["cache_bytes"]["total"]
os.makedirs(os.path.join(RES, "speed"), exist_ok=True)
path = os.path.join(RES, "speed", f"speed_mem2_{MID}_L{args.L}.json")
json.dump(out, open(path, "w"), indent=1)
print("wrote", path)
