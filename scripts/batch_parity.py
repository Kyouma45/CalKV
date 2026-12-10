"""Registration 5 §5 (filed zcb89; PLAN 3a6ef29): fp32 parity of the batched decode engine (amtr/decode_batch.py) with
the simulated evaluation, on the timing GPU, BEFORE any timing. Same thresholds as December item 2: per sequence
|dNLL| < 1e-4, argmax agreement >= 0.999, max |dlogit| < 0.05, kept fraction equal to the simulation's (< 1e-3).
  - KV release (B = 1) and the skip-protected CalKV readout (B = 1): every arm on PG-19 VALIDATION doc 0;
  - batched layout (B = 2): every arm on VALIDATION docs 0 and 1 decoded together, each vs its own simulation.
The CalKV readout is compiled as in the timing run (CUDA graphs; Inductor fusion if graphs fail); the mode used is
recorded and the timing script reuses it. Exit code 0 only if every gate passes (3 otherwise).

    AMTR_DTYPE=float32 python3 scripts/batch_parity.py --L 16384
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode_batch import ARMS, BatchedCompressedKV, arm_policy_fn, gpu_info, simulate_logits  # noqa: E402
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
ap.add_argument("--methods", default=",".join(ARMS))
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
MID = MODEL_ID.split("/")[-1]


model, tok = load_model()
assert next(model.parameters()).dtype == torch.float32, "run with AMTR_DTYPE=float32"
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
prot = torch.tensor(json.load(open(os.path.join(RES, "eval", f"razor_heads_{MID}_ind9.json")))["protected"]).bool()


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
exs = [SUITE["pg19_val"](tok, args.L, i) for i in (0, 1)]
P, N = exs[0].prefill_end, len(exs[0].input_ids)
assert all(e.prefill_end == P and len(e.input_ids) == N for e in exs)
mode = {"fused": args.fused}


def fn(name):
    return arm_policy_fn(name, prot, args.razor_frac, args.cake_frac, BR, BC, W=args.W)


def run_engine(name, docs):
    kw = {"lora": LO, "lora_merged": name.endswith("_merged")} if name.startswith("razor_lora") else {}
    eng = BatchedCompressedKV(model, p, fn(name), fused=mode["fused"], **kw)
    try:
        l0 = eng.prefill([e.input_ids[:P] for e in docs])
        l1 = eng.step(torch.stack([e.input_ids[P:N - 1] for e in docs]))
        return torch.cat([l0[:, None], l1], 1).float().cpu(), eng.kv_fraction(), eng.padding()
    finally:
        eng.close()


def metrics(dec, sim, kv_dec, kv_sim, tgt):
    nll = lambda lg: float(-torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).mean())  # noqa: E731
    r = {"nll_sim": nll(sim), "nll_dec": nll(dec), "max_abs_dlogit": float((sim - dec).abs().max()),
         "argmax_agree": float((sim.argmax(-1) == dec.argmax(-1)).float().mean()), "kv_sim": kv_sim, "kv_dec": kv_dec}
    r["dnll"] = r["nll_dec"] - r["nll_sim"]
    r["pass"] = (abs(r["dnll"]) < 1e-4 and r["argmax_agree"] >= 0.999 and r["max_abs_dlogit"] < 0.05
                 and abs(kv_sim - kv_dec) < 1e-3)
    return r


if mode["fused"] == "reduce-overhead":  # one probe fixes the compile mode for every arm (and for the timing run)
    try:
        with torch.no_grad():
            e_ = BatchedCompressedKV(model, p, fn("razor_calkv"), fused="reduce-overhead")
            e_.prefill([exs[0].input_ids[:4096]])
            for _ in range(3):
                e_.step(torch.tensor([[1]]))
    except Exception as err:  # noqa: BLE001  (CUDA graphs unsupported -> Inductor fusion, as speed_mem2.py)
        print(f"reduce-overhead failed ({type(err).__name__}: {str(err)[:160]}); using Inductor fusion", flush=True)
        mode["fused"] = "default"
    p.hooks.clear()
print("CalKV readout compile mode:", mode["fused"], flush=True)

out = {"status": "registration 5 §5 fp32 parity gate (before any timing)", "model": MODEL_ID,
       "dtype": str(next(model.parameters()).dtype), "L": args.L, "P": P, "docs": [0, 1], "args": vars(args),
       **gpu_info(), "thresholds": {"abs_dnll": 1e-4, "argmax_agree": 0.999, "max_abs_dlogit": 0.05, "kv_fraction": 1e-3},
       "methods": {}}
for name in args.methods.split(","):
    t0 = time.time()
    sims = []
    for e in exs:
        pol = fn(name)()
        sims.append(simulate_logits(model, p, e.input_ids, P, pol, LO if name.startswith("razor_lora") else None))
        sims[-1] = (sims[-1][0].cpu(), sims[-1][1])
    dec1, kv1, _ = run_engine(name, exs[:1])
    dec2, kv2, pad2 = run_engine(name, exs)
    tg = [e.input_ids[P:N] for e in exs]
    r = {"B1": metrics(dec1[0], sims[0][0], kv1[0], sims[0][1], tg[0]),
         "B2": [metrics(dec2[i], sims[i][0], kv2[i], sims[i][1], tg[i]) for i in range(2)],
         "B2_padding": pad2, "fused_mode": mode["fused"] if name.endswith("_calkv") else None,
         "seconds": round(time.time() - t0, 1)}
    out["methods"][name] = r
    print(f"{name:18s} B1 dNLL {r['B1']['dnll']:+.2e} max|dlogit| {r['B1']['max_abs_dlogit']:.2e} argmax "
          f"{r['B1']['argmax_agree']:.4f} kv {r['B1']['kv_dec']:.4f}/{r['B1']['kv_sim']:.4f} {'PASS' if r['B1']['pass'] else 'FAIL'}"
          f" | B2 " + " ; ".join(f"dNLL {m['dnll']:+.2e} max|dlogit| {m['max_abs_dlogit']:.2e} {'PASS' if m['pass'] else 'FAIL'}"
                                for m in r["B2"]) + f" | padded {pad2['padded_fraction']:.4f}", flush=True)
M = out["methods"]
out["gates"] = {
    "kv_release_B1": all(M[k]["B1"]["pass"] for k in M),
    "skip_protected_readout_B1": all(M[k]["B1"]["pass"] for k in M if k.endswith("_calkv")),
    "batched_layout_B2": all(m["pass"] for k in M for m in M[k]["B2"])}
out["fused_mode"] = mode["fused"]
out["parity_ok"] = all(out["gates"].values()) and set(M) == set(ARMS)
os.makedirs(os.path.join(RES, "speed"), exist_ok=True)
path = os.path.join(RES, "speed", f"batch_parity_{MID}_L{args.L}.json")
json.dump(out, open(path, "w"), indent=1)
print("gates:", out["gates"], "| fused mode:", out["fused_mode"])
print("BATCH PARITY OK" if out["parity_ok"] else "BATCH PARITY FAILED: STOP, no timing", flush=True)
print("wrote", path)
sys.exit(0 if out["parity_ok"] else 3)
