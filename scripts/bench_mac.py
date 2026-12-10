"""Benchmark for the M4 Pro (or any machine): bf16 forward throughput, peak memory, and a one-doc headroom pass.

    python3 scripts/bench_mac.py                                 # Qwen3-4B-Base and Qwen3-8B-Base, 8K and 32K
    python3 scripts/bench_mac.py --models Qwen/Qwen3-0.6B-Base --lengths 4096   # quick smoke test

Writes results/bench_<hostname>.json. Run with nothing else on the GPU (one MPS job at a time).
Weights are bf16; the headroom statistics run in fp32 inside the chunked decomposition (never N×N).
Downloads the model weights if they are not cached (8B ≈ 16 GB, 4B ≈ 8 GB).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import default_device, load_model, long_docs  # noqa: E402
from amtr.profiling import profile_heads  # noqa: E402


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def mem_gb(dev):
    if dev == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if dev == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen/Qwen3-4B-Base,Qwen/Qwen3-8B-Base")
    ap.add_argument("--lengths", default="8192,32768")
    ap.add_argument("--headroom_len", type=int, default=8192)
    ap.add_argument("--W", type=int, default=1024)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    dev = default_device()
    out = {"host": platform.node(), "machine": platform.machine(), "device": dev, "torch": torch.__version__, "runs": []}
    for mid in args.models.split(","):
        t = time.time()
        model, tok = load_model(dtype=getattr(torch, args.dtype), device=dev, model_id=mid)
        row = {"model": mid, "load_s": round(time.time() - t, 1), "weights_gb": round(mem_gb(dev), 2), "forward": []}
        print(f"{mid}: loaded in {row['load_s']}s, {row['weights_gb']} GB", flush=True)
        for n in [int(x) for x in args.lengths.split(",")]:
            ids = torch.randint(1000, 100000, (1, n), device=dev)
            try:
                with torch.no_grad():
                    model(ids[:, :256], use_cache=False, logits_to_keep=1)  # warm-up
                    sync(dev)
                    t = time.time()
                    model(ids, use_cache=False, logits_to_keep=1)
                    sync(dev)
                dt = time.time() - t
                r = {"len": n, "s": round(dt, 2), "tok_per_s": round(n / dt), "peak_gb": round(mem_gb(dev), 2)}
            except RuntimeError as e:  # out of memory etc.
                r = {"len": n, "error": str(e)[:200]}
            row["forward"].append(r)
            print(f"  forward {r}", flush=True)
            del ids
            gc.collect()
        try:
            doc = long_docs(tok, "test", length=args.headroom_len, n=1)[0]
            t = time.time()
            profile_heads(model, [doc], [args.W], 4)
            sync(dev)
            row["headroom_pass"] = {"len": args.headroom_len, "W": args.W, "s": round(time.time() - t, 1),
                                    "peak_gb": round(mem_gb(dev), 2)}
        except RuntimeError as e:
            row["headroom_pass"] = {"error": str(e)[:200]}
        print(f"  headroom pass {row['headroom_pass']}", flush=True)
        out["runs"].append(row)
        del model
        gc.collect()
        if dev == "mps":
            torch.mps.empty_cache()
    path = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), f"bench_{platform.node().split('.')[0]}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
