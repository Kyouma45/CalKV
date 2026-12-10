"""Knapsack tooling for the full method (PLAN.md §4 "Knapsack adapters"). Regime: 8K PG-19, W = 256, B3 bf16 bank.

    config  build the allocation-agnostic sampler config from the W = 256 validation taxonomy (h, candidates) and the
            layer-local validation r_own (bf16 bank), plus the grid's unperturbed assignments as (L, Hkv) mode files
            for eval_suite --heads:
              python3 scripts/knapsack_tools.py config --tag lc8k
    rl      re-estimate r_l ONCE on validation books with given adapters inside the folded model (all candidates FOLD,
            non-candidates as in the unperturbed 15% solution), vs equal-byte drop (window W + 65); re-solve:
              AMTR_DEVICE=cpu python3 scripts/knapsack_tools.py rl --tag lc8k --params_tag lc8k_c
Outputs: results/phase2/knapsack_sampler_<tag>.json, results/eval/knapsack_modes_<tag>_<r-source>_f<pct>.json,
results/eval/knapsack_rl_<params_tag>.json.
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
from amtr.knapsack import DROP, EXACT, FOLD, solve  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
GRID = [0.05, 0.10, 0.15, 0.25, 0.35, 0.50]
L_CTX, W, N_SINK, CONT = 8192, 256, 4, 1024
P = L_CTX - CONT  # PG-19 prompt length (last 1024 tokens scored)


def bank_tokens(variant="B3", bank_bytes=2, d=128):
    sys.argv = sys.argv[:1]
    from phase2_layer import variants  # noqa: E402
    cfg, _ = variants(W, d)[variant]
    return cfg.bank_tokens_per_kv_head(d, bank_bytes)


def mode_file(modes, n_kv, path, meta):
    json.dump({"modes": [[m] * n_kv for m in modes], "layer_modes": modes, **meta}, open(path, "w"), indent=1)


def cmd_config(args):
    tax = json.load(open(f"{RES}/phase1/taxonomy_L{L_CTX}_W{W}_pg19validation.json"))
    h = [r["h_mean"] for r in sorted(tax["layers"], key=lambda r: r["layer"])]
    cand = [r["layer"] for r in tax["layers"] if r["type"] in ("B", "B*")]
    ll = json.load(open(f"{RES}/phase2/layer_local_{args.tag}.json"))
    missing = [l for l in cand if f"{l}/B3" not in ll]
    if missing and not args.allow_missing:
        raise SystemExit(f"layer-local B3 adapters missing for candidates {missing}: run Stage 1 first")
    r = [min(max(ll[f"{l}/B3"]["r_own_bf16"], 0.0), 1.0) if f"{l}/B3" in ll else 0.0 for l in range(len(h))]
    cfg = {"h": h, "r": r, "candidates": cand, "grid": GRID, "P": P, "W": W, "n_sink": N_SINK,
           "bank_tokens": bank_tokens(), "sigma": 0.5, "r_source": f"layer-local val r_own_bf16 ({args.tag})",
           "h_source": tax["config"]}
    os.makedirs(f"{RES}/phase2", exist_ok=True)
    out = f"{RES}/phase2/knapsack_sampler_{args.tag}.json"
    json.dump(cfg, open(out, "w"), indent=1)
    n_kv = 8
    for f in GRID:
        for two in (False, True):
            modes, spent = solve(h, r, cand, f, P, W, N_SINK, cfg["bank_tokens"], two_mode=two)
            name = f"knapsack_modes_{args.tag}_{'twomode' if two else 'llr'}_f{round(100 * f)}"
            mode_file(modes, n_kv, f"{RES}/eval/{name}.json", {"budget": f, "spent": spent, "two_mode": two,
                                                               "r_source": cfg["r_source"]})
            print(f"{name}: spent {spent:.3f} EXACT {modes.count(EXACT)} FOLD {modes.count(FOLD)} DROP {modes.count(DROP)}")
    print("wrote", out)


@torch.no_grad()
def cmd_rl(args):
    from amtr.bank import FoldBank  # noqa: E402
    from amtr.data import load_model  # noqa: E402
    from amtr.patching import AttentionPatcher  # noqa: E402
    from amtr.policies import Allocation, masked_attention  # noqa: E402
    from amtr.tasks import SUITE  # noqa: E402
    sys.argv = sys.argv[:1]
    from phase2_layer import variants  # noqa: E402

    cfgj = json.load(open(f"{RES}/phase2/knapsack_sampler_{args.tag}.json"))
    h, cand = cfgj["h"], cfgj["candidates"]
    base, _ = solve(h, cfgj["r"], cand, 0.15, P, W, N_SINK, cfgj["bank_tokens"])
    modes = [FOLD if l in cand else base[l] for l in range(len(h))]
    model, tok = load_model()
    p = AttentionPatcher(model)
    bcfg, _ = variants(W, p.head_dim)["B3"]
    bcfg.n_sink = N_SINK
    banks = {}
    for l in cand:
        b = FoldBank(bcfg, p.n_q, p.n_kv, p.head_dim)
        b.load_state_dict(torch.load(f"{RES}/phase2/params/{args.params_tag}_L{l}_B3.pt", map_location="cpu"))
        banks[l] = b.to(model.device).eval()
    m = torch.tensor([[mm] * p.n_kv for mm in modes])
    alloc = Allocation(p, m, W=W, n_sink=N_SINK, banks=banks, bank_bytes=2)
    err = {l: [0.0, 0.0] for l in cand}  # [sum ||o_fold - o_full||^2, sum ||o_drop65 - o_full||^2]

    def measure(l):
        def hook(ctx):
            Pp = alloc.P
            out = ctx.full_attention()
            j = torch.arange(Pp, device=out.device)
            keep_f = ((j < N_SINK) | (j >= Pp - W))[None].repeat(p.n_kv, 1)
            keep_d = ((j < N_SINK) | (j >= Pp - W - 65))[None].repeat(p.n_kv, 1)
            o_t, lse_t = masked_attention(ctx.q_r[:, :, Pp:], ctx.k_r, ctx.v, keep_f, Pp, ctx.scale)
            o_f = banks[l].prefill_readout(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_t, lse_t, ctx.scale, Pp,
                                           E_end=Pp - W, state_dtype=torch.bfloat16)
            o_d, _ = masked_attention(ctx.q_r[:, :, Pp:], ctx.k_r, ctx.v, keep_d, Pp, ctx.scale)
            o_full = out[:, :, Pp:].float()
            err[l][0] += float((o_f.float() - o_full).square().sum())
            err[l][1] += float((o_d.float() - o_full).square().sum())
            out[:, :, Pp:] = o_f.to(out.dtype)  # the forward continues folded
            return out
        return hook

    for l in cand:
        p.hooks[l] = measure(l)
    for i in range(args.n):
        ex = SUITE["pg19_val"](tok, L_CTX, i)
        alloc.P = ex.prefill_end
        model(ex.input_ids[None].to(model.device), use_cache=False, logits_to_keep=1)
        print(f"doc {i} done", flush=True)
    r = [0.0] * len(h)
    for l in cand:
        r[l] = min(max(1 - err[l][0] / max(err[l][1], 1e-12), 0.0), 1.0)
    out = {"params_tag": args.params_tag, "r": r, "raw": {str(l): err[l] for l in cand}, "n_val_docs": args.n,
           "setup": "all candidates FOLD, non-candidates as the unperturbed 15% solution (layer-local r); "
                    "r_l = 1 - E||o_fold - o_full||^2 / E||o_drop+65 - o_full||^2 at layer l, decode positions, "
                    "PG-19 validation books (pg19_val)", "modes_used": modes}
    json.dump(out, open(f"{RES}/eval/knapsack_rl_{args.params_tag}.json", "w"), indent=1)
    for f in GRID:
        mm, spent = solve(h, r, cand, f, P, W, N_SINK, cfgj["bank_tokens"])
        name = f"knapsack_modes_{args.tag}_rl{args.params_tag}_f{round(100 * f)}"
        mode_file(mm, p.n_kv, f"{RES}/eval/{name}.json", {"budget": f, "spent": spent, "two_mode": False,
                                                          "r_source": f"re-estimated on val ({args.params_tag})"})
        print(f"{name}: spent {spent:.3f} EXACT {mm.count(EXACT)} FOLD {mm.count(FOLD)} DROP {mm.count(DROP)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["config", "rl"])
    ap.add_argument("--tag", default="lc8k", help="layer-local tag providing candidates' Stage 1 r_own")
    ap.add_argument("--params_tag", default="", help="rl: adapters inside the folded model")
    ap.add_argument("--n", type=int, default=20, help="rl: validation documents")
    ap.add_argument("--allow_missing", action="store_true")
    args = ap.parse_args()
    {"config": cmd_config, "rl": cmd_rl}[args.cmd](args)


if __name__ == "__main__":
    main()
