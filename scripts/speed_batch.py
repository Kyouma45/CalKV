"""Registration 5 §5 (filed zcb89; PLAN 3a6ef29; reported, no pass/fail): speed and memory at larger batch.
Qwen3-8B-Base bf16, one GPU, real decoding from a compressed cache (amtr/decode_batch.py). A batch is B different PG-19
VALIDATION documents of length L (docs 0 .. B-1); each prompt (L - 1024 tokens) is prefilled exactly and compressed
one at a time, its full cache released, then the B sequences decode together (greedy).
Arms: full, Razor 25% +- CalKV, CAKE 10% +- CalKV, Razor-window + LoRA r41 (unmerged / merged). Grid B in {1, 8, 32}.
Per configuration: a warm-up (compilation; short prompts, same B), then 3 separate runs with fresh engines; per run the
median decode time per step over 128 steps after 8 warm-up steps; reported: the median of the 3, throughput
(B / step time), peak memory above the weights (allocated before the run), cache held (incl. CAKE's padding).
A configuration that does not fit in GPU memory is reported as OOM.
Refuses to run unless scripts/batch_parity.py passed on this GPU (its JSON); uses the compile mode the gate used.

    python3 scripts/speed_batch.py --L 16384
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode_batch import ARMS, BatchedCompressedKV, arm_policy_fn, gpu_info  # noqa: E402
from amtr.lora import DecodeLoRA  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, required=True)
ap.add_argument("--batches", default="1,8,32")
ap.add_argument("--methods", default=",".join(ARMS))
ap.add_argument("--W", type=int, default=2048)
ap.add_argument("--razor_frac", type=float, default=0.25)
ap.add_argument("--cake_frac", type=float, default=0.10)
ap.add_argument("--razor_tag", default="lc16_calkv25")
ap.add_argument("--cake_tag", default="lc16_cakecalkv10")
ap.add_argument("--lora_tag", default="8b_lora25")
ap.add_argument("--lora_rank", type=int, default=41)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--gen", type=int, default=136)
ap.add_argument("--warm", type=int, default=8)
ap.add_argument("--parity", default="", help="batch_parity JSON (default: results/speed/batch_parity_<model>_L16384.json)")
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
MID = MODEL_ID.split("/")[-1]
par = json.load(open(args.parity or os.path.join(RES, "speed", f"batch_parity_{MID}_L16384.json")))
if not par.get("parity_ok"):
    sys.exit("batch parity gate has not passed on this GPU: no timing")
FUSED = par["fused_mode"]
info = gpu_info()
if par.get("gpu") != info["gpu"]:
    sys.exit(f"parity ran on {par.get('gpu')}, this is {info['gpu']}: re-run the gate here first")

model, tok = load_model()
CUDA = torch.cuda.is_available()
assert next(model.parameters()).dtype == torch.bfloat16 or not CUDA  # CPU: smoke test only
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
prot = torch.tensor(json.load(open(os.path.join(RES, "eval", f"razor_heads_{MID}_ind9.json")))["protected"]).bool()
sync = torch.cuda.synchronize if CUDA else (lambda: None)
mem = torch.cuda.memory_allocated if CUDA else (lambda: 0)
peak = torch.cuda.max_memory_allocated if CUDA else (lambda: 0)
WEIGHTS = mem()


def banks(tag):
    out = {}
    for l in range(L):
        m = NoStateComp(p.n_q, H, d)
        m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{tag}_L{l}_B3.pt"), map_location="cpu"))
        out[l] = m.to(model.device).eval()
    return out


def loras():
    out = {}
    for l in range(L):
        m = DecodeLoRA(model.model.layers[l].self_attn, args.lora_rank)
        m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.lora_tag}_L{l}_B3.pt"), map_location="cpu"))
        out[l] = m.to(model.device).eval()
    return out


BR, BC, LO = banks(args.razor_tag), banks(args.cake_tag), loras()
BMAX = max(int(b) for b in args.batches.split(","))
exs = [SUITE["pg19_val"](tok, args.L, i) for i in range(BMAX)]
P = exs[0].prefill_end
assert all(e.prefill_end == P for e in exs)
path = os.path.join(RES, "speed", f"speed_batch_{MID}_L{args.L}.json")
out = json.load(open(path)) if os.path.exists(path) else {
    "status": "REPORTED (registration 5 §5, filed zcb89; no pass/fail)", "model": MODEL_ID, "dtype": str(next(model.parameters()).dtype),
    "L": args.L, "P": P, "docs": "PG-19 validation docs 0..B-1", "repeats": args.repeats, "gen": args.gen,
    "warm": args.warm, "fused_mode": FUSED, "parity_file": os.path.basename(args.parity) if args.parity else
    f"batch_parity_{MID}_L16384.json", "weights_gb": WEIGHTS / 2**30, **info,
    "tags": {"razor_calkv": args.razor_tag, "cake_calkv": args.cake_tag, "lora": args.lora_tag, "lora_rank": args.lora_rank},
    "configs": {}}


def engine(name):
    kw = {"lora": LO, "lora_merged": name.endswith("_merged")} if name.startswith("razor_lora") else {}
    return BatchedCompressedKV(model, p, arm_policy_fn(name, prot, args.razor_frac, args.cake_frac, BR, BC, W=args.W),
                               fused=FUSED, **kw)


def cleanup(eng):
    p.hooks.clear()
    if eng is not None:
        eng.close()
        if eng.merged is not None:
            eng.merged.off()
        eng.cache.clear()
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


def run(name, B, prompts, n_steps):
    """One run: prefill + compress each prompt, then n_steps batched greedy decode steps. Returns (engine, per-step
    seconds, None), or (None, None, stage) if the configuration did not fit in GPU memory."""
    eng, stage, oom = None, "engine", None
    try:
        eng = engine(name)
        stage = "prefill"
        logits = eng.prefill(prompts)
        stage = "decode"
        lat, t = [], logits.argmax(-1)
        for _ in range(n_steps):
            sync()
            t0 = time.time()
            logits = eng.step(t[:, None])[:, -1]
            sync()
            lat.append(time.time() - t0)
            t = logits.argmax(-1)
        return eng, lat, None
    except torch.OutOfMemoryError:
        oom = stage
    cleanup(eng)  # outside the except block, so the traceback no longer pins the partial cache
    return None, None, oom


with torch.no_grad():
    for B in [int(b) for b in args.batches.split(",")]:
        for name in args.methods.split(","):
            key = f"{name}|B{B}"
            if key in out["configs"]:
                continue
            t_cfg = time.time()
            # warm-up (compilation for this batch size; short prompts of the same documents), discarded
            e, _, oom = run(name, B, [x.input_ids[:2048] for x in exs[:B]], 16)
            cleanup(e)
            runs, r_oom = [], None
            for rep in range(args.repeats):
                gc.collect()
                if CUDA:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                base = mem()
                eng, lat, r_oom = run(name, B, [x.input_ids[:P] for x in exs[:B]], args.gen)
                if r_oom is not None:
                    break
                lw = lat[args.warm:]
                runs.append({"step_ms_median": 1e3 * statistics.median(lw), "step_ms_mean": 1e3 * statistics.mean(lw),
                             "n_steps": len(lw), "prefill_s": eng.t_prefill, "prepare_s": eng.t_prepare,
                             "peak_above_weights_gb": (peak() - base) / 2**30,
                             "base_gb": base / 2**30, "cache_bytes": eng.cache_bytes(), "padding": eng.padding(),
                             "kv_fraction": eng.kv_fraction(),
                             "merged_extra_weight_gb": eng.merged.extra_bytes() / 2**30 if eng.merged is not None else None})
                cleanup(eng)
                del eng
            if r_oom is not None:
                res = {"method": name, "B": B, "oom": True, "oom_stage": r_oom, "runs_before_oom": runs}
                print(f"{key:24s} OOM ({r_oom})", flush=True)
            else:
                med = statistics.median(r["step_ms_median"] for r in runs)
                res = {"method": name, "B": B, "oom": False, "runs": runs, "step_ms": med,
                       "throughput_tok_s": B / (med / 1e3),
                       "peak_above_weights_gb": statistics.median(r["peak_above_weights_gb"] for r in runs),
                       "cache_gb": runs[0]["cache_bytes"]["total"] / 2**30,
                       "padding_fraction": runs[0]["padding"]["padded_fraction"],
                       "prefill_s_per_prompt_median": statistics.median(x for r in runs for x in r["prefill_s"])}
                print(f"{key:24s} step {med:7.1f} ms  {res['throughput_tok_s']:8.1f} tok/s  peak+ "
                      f"{res['peak_above_weights_gb']:6.2f} GB  cache {res['cache_gb']:6.2f} GB  pad "
                      f"{res['padding_fraction']:.3f}  prefill {res['prefill_s_per_prompt_median']:.2f} s/prompt", flush=True)
            res["seconds"] = round(time.time() - t_cfg, 1)
            out["configs"][key] = res
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump(out, open(path, "w"), indent=1)
print("wrote", path)
