"""Parity of the real compressed-KV decode path (amtr/decode.py) vs the simulation path used for every v2 result
(SelectAllocation on the full sequence), on one PG-19 VALIDATION document: teacher-forced logits at the N - P decode
positions (P - 1 .. N - 2) for full, Razor, Razor + CalKV, CAKE, CAKE + CalKV (and optionally KVzip, KVzip + CalKV).
Policies are built exactly as in scripts/eval_suite.py. Writes <AMTR_RESULTS_DIR>/decode_parity_<model>_L<L>.json.

    AMTR_DEVICE=cpu python3 scripts/decode_parity.py --frac 0.15 --razor_tag v2nostate_razor15 --cake_tag v2nostate_cake15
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
from amtr.competitors import CAKE, KVzip, RazorAttention, RazorWindow, SelectAllocation, SelectBank  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode import CompressedKV  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=8192)
ap.add_argument("--W", type=int, default=256)
ap.add_argument("--frac", type=float, default=0.15)
ap.add_argument("--razor_frac_tag", default="ind9")
ap.add_argument("--razor_tag", default="", help="CalKV params (Razor-based) for razor_calkv")
ap.add_argument("--cake_tag", default="", help="CalKV params (CAKE-based) for cake_calkv")
ap.add_argument("--kvzip_tag", default="", help="CalKV params (KVzip-based) for kvzip_calkv")
ap.add_argument("--methods", default="full,razor,razor_calkv,cake,cake_calkv")
ap.add_argument("--doc", type=int, default=0)
ap.add_argument("--tag", default="", help="output-file suffix (several runs at one L)")
ap.add_argument("--layout", default="padded", choices=["padded", "packed"], help="CompressedKV cache layout")
ap.add_argument("--fused", default="none", choices=["none", "default", "reduce-overhead"],
                help="compiled CalKV readout for the *_calkv methods (amtr/fused.py)")
ap.add_argument("--lora_tag", default="", help="M3a LoRA params for razor_lora / razor_lora_merged (Razor window, no comp.)")
ap.add_argument("--lora_rank", type=int, default=41)
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))

model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
ex = SUITE["pg19_val"](tok, args.L, args.doc)
ids, P = ex.input_ids, ex.prefill_end
N = len(ids)
tgt = ids[P:N].to(model.device)
prot = torch.tensor(json.load(open(os.path.join(RES, "eval", f"razor_heads_{MODEL_ID.split('/')[-1]}_{args.razor_frac_tag}.json")))["protected"]).bool()


def banks(tag):
    out = {}
    for l in range(L):
        m = NoStateComp(p.n_q, H, d)
        m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{tag}_L{l}_B3.pt"), map_location="cpu"))
        out[l] = m.to(model.device).eval()
    return out


def policy(name):  # as in eval_suite.py (fresh instance per call)
    f = args.frac
    if name == "full":
        return None
    if name == "razor":
        return RazorAttention(prot, args.W, n_sink=4, frac=f)
    if name == "razor_calkv":
        return SelectBank(RazorWindow(prot, f, shrink=1, n_sink=4), banks(args.razor_tag), f, 1.0, reduce_frac=False)
    if name == "cake":
        return CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=f)
    if name == "cake_calkv":
        return SelectBank(CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=f), banks(args.cake_tag), f, 1.0)
    if name == "kvzip":
        return KVzip(tok, f)
    if name == "kvzip_calkv":
        return SelectBank(KVzip(tok, f), banks(args.kvzip_tag), f, 1.0)
    if name in ("razor_lora", "razor_lora_merged"):  # M3a: Razor's window (no compensation token) + decode-position LoRA
        return RazorWindow(prot, f, shrink=1, n_sink=4)
    raise ValueError(name)


_lora = {}


def loras():
    if not _lora:
        from amtr.lora import DecodeLoRA
        for l in range(L):
            m = DecodeLoRA(model.model.layers[l].self_attn, args.lora_rank)
            m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.lora_tag}_L{l}_B3.pt"), map_location="cpu"))
            _lora[l] = m.to(model.device).eval()
    return _lora


def nll(lg):
    return float(-torch.log_softmax(lg.float(), -1).gather(-1, tgt[:, None]).mean())


out = {"model": MODEL_ID, "device": str(model.device), "dtype": str(next(model.parameters()).dtype), "L": args.L, "P": P,
       "frac": args.frac, "doc": args.doc, "layout": args.layout, "fused": args.fused, "lora_tag": args.lora_tag,
       "methods": {}}
for name in args.methods.split(","):
    t0 = time.time()
    with torch.no_grad():  # simulation path (as eval_suite.tail_logits)
        pol = policy(name)
        alloc = None
        if pol is not None:
            alloc = SelectAllocation(p, pol)
            alloc.prepare(model, ids, P)
        if name.startswith("razor_lora"):  # as eval_suite --plugin lora (active at decode positions, alloc's hooks)
            for l, m in loras().items():
                m.attach(model.model.layers[l].self_attn, p, l, alloc)
        sim = model(ids[None].to(model.device), use_cache=False, logits_to_keep=N - P + 1).logits[0, :-1].float()
        if name.startswith("razor_lora"):
            for m in loras().values():
                m.detach()
        sim_kv = alloc.kv_tokens(P, d)["fraction"] if alloc is not None else 1.0
        p.hooks.clear()
    t1 = time.time()
    kw = {"fused": args.fused} if name.endswith("_calkv") else {}
    if name.startswith("razor_lora"):
        kw = {"lora": loras(), "lora_merged": name.endswith("_merged")}
    eng = CompressedKV(model, p, policy(name), layout=args.layout, **kw)  # real decode path
    l0 = eng.prefill(ids[:P])
    l1 = eng.step(ids[P:N - 1])
    dec = torch.cat([l0[None], l1]).float()
    eng.close()
    t2 = time.time()
    r = {"nll_sim": nll(sim), "nll_dec": nll(dec), "max_abs_dlogit": float((sim - dec).abs().max()),
         "argmax_agree": float((sim.argmax(-1) == dec.argmax(-1)).float().mean()), "kv_fraction_sim": sim_kv,
         "kv_dec": eng.kv_tokens(), "s_sim": round(t1 - t0, 1), "s_dec": round(t2 - t1, 1)}
    r["dnll"] = r["nll_dec"] - r["nll_sim"]
    out["methods"][name] = r
    print(f"{name:12s} NLL sim {r['nll_sim']:.6f} dec {r['nll_dec']:.6f} dNLL {r['dnll']:+.2e} max|dlogit| "
          f"{r['max_abs_dlogit']:.2e} argmax {r['argmax_agree']:.4f} kv sim {sim_kv:.4f} dec {r['kv_dec']['fraction']:.4f}",
          flush=True)
path = os.path.join(RES, f"decode_parity_{MODEL_ID.split('/')[-1]}_L{args.L}{'_' + args.tag if args.tag else ''}.json")
json.dump(out, open(path, "w"), indent=1)
print("wrote", path)
