"""December item 2 (reported; user-confirmed 2026-12-01): latency and memory of the real compressed-KV decode path
(amtr/decode.py) at batch 1, for full / Razor ± CalKV / CAKE ± CalKV. Per method, on one PG-19 VALIDATION document:
  - prefill: the selector's own extra passes (t_prepare: CAKE's layer statistics; 0 for Razor / full) and the exact
    prefill forward incl. selection + cache build (t_forward); compression overhead = t_prefill - full's t_prefill;
  - cache bytes actually held (prompt K/V as stored, generated K/V, compensation token / CalKV statistics);
  - per-token decode latency (greedy, --gen tokens; median and mean after --warm steps);
  - peak device memory above the model weights (torch.cuda.max_memory_allocated - weights).
A warm-up pass (full attention, short prompt) runs first. Policies are built exactly as in decode_parity.py / eval_suite.py.
Timing does not depend on the CalKV parameter values, so the 16K calibrations are used at every length (stated in the JSON).

    python3 scripts/speed_mem.py --L 16384 --layout packed --razor_tag lc16_calkv25 --cake_tag lc16_cakecalkv10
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
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=16384)
ap.add_argument("--W", type=int, default=256)
ap.add_argument("--razor_frac", type=float, default=0.25)
ap.add_argument("--cake_frac", type=float, default=0.10)
ap.add_argument("--razor_tag", default="lc16_calkv25")
ap.add_argument("--cake_tag", default="lc16_cakecalkv10")
ap.add_argument("--methods", default="full,razor,razor_calkv,cake,cake_calkv")
ap.add_argument("--layout", default="packed", choices=["padded", "packed"])
ap.add_argument("--gen", type=int, default=128)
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
_banks = {}


def banks(tag):
    if tag not in _banks:
        out = {}
        for l in range(L):
            m = NoStateComp(p.n_q, H, d)
            m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{tag}_L{l}_B3.pt"), map_location="cpu"))
            out[l] = m.to(model.device).eval()
        _banks[tag] = out
    return _banks[tag]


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
    raise ValueError(name)


def measure(name):
    pol = policy(name)
    eng = CompressedKV(model, p, pol, layout=args.layout)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if cuda else 0
    logits = eng.prefill(prompt)
    cache = eng.cache_bytes()
    lat = []
    t = int(logits.argmax())
    for _ in range(args.gen):
        sync()
        t0 = time.time()
        logits = eng.step(torch.tensor([t]))[-1]
        sync()
        lat.append(time.time() - t0)
        t = int(logits.argmax())
    lw = lat[args.warm:]
    r = {"t_prepare": eng.t_prepare, "t_forward": eng.t_forward, "t_prefill": eng.t_prepare + eng.t_forward,
         "decode_ms_median": 1e3 * statistics.median(lw), "decode_ms_mean": 1e3 * statistics.mean(lw),
         "cache_bytes": cache, "kv": eng.kv_tokens(),
         "peak_above_weights_gb": ((torch.cuda.max_memory_allocated() - base) / 2**30) if cuda else None}
    del eng
    return r


with torch.no_grad():  # warm-up (kernels, allocator)
    w = CompressedKV(model, p, None, layout=args.layout)
    w.prefill(prompt[:2048])
    for _ in range(4):
        w.step(torch.tensor([1]))
    del w
out = {"model": MODEL_ID, "device": str(model.device), "dtype": str(next(model.parameters()).dtype), "L": args.L,
       "P": len(prompt), "layout": args.layout, "batch": 1, "gen": args.gen, "warm": args.warm,
       "weights_gb": (torch.cuda.memory_allocated() / 2**30) if cuda else None,
       "calkv_tags": {"razor_calkv": args.razor_tag, "cake_calkv": args.cake_tag},
       "note": "timing does not depend on CalKV parameter values; the 16K calibrations are used at every length",
       "methods": {}}
for name in args.methods.split(","):
    with torch.no_grad():
        r = measure(name)
    out["methods"][name] = r
    print(f"{name:12s} prefill {r['t_prefill']:.2f}s (prepare {r['t_prepare']:.2f}) decode {r['decode_ms_median']:.1f} ms/token "
          f"cache {r['cache_bytes']['total'] / 2**30:.3f} GiB kv {r['kv']['fraction']:.4f} peak+ {r['peak_above_weights_gb']}",
          flush=True)
full = out["methods"].get("full")
if full:
    for r in out["methods"].values():
        r["compression_overhead_s"] = r["t_prefill"] - full["t_prefill"]
        r["cache_vs_full"] = r["cache_bytes"]["total"] / full["cache_bytes"]["total"]
        r["decode_speedup_vs_full"] = full["decode_ms_median"] / r["decode_ms_median"]
os.makedirs(os.path.join(RES, "speed"), exist_ok=True)
path = os.path.join(RES, "speed", f"speed_mem_{MID}_L{args.L}_{args.layout}.json")
json.dump(out, open(path, "w"), indent=1)
print("wrote", path)
