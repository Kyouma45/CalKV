"""Unified evaluation harness: one config -> one JSON (results/eval/<name>.json) with the full config.

    python3 scripts/eval_suite.py --method full
    python3 scripts/eval_suite.py --method drop --layers 12,26 --extra 385          # equal-byte drop on two layers
    python3 scripts/eval_suite.py --method fold --layers 12,26 --variant B5 --params_tag lc16k

Protocol: prompt compression at the prefill boundary P (amtr/policies.py). Tasks: amtr/tasks.py SUITE.
PG-19 metrics: continuation NLL over all tokens, over LongPPL key tokens (Fang et al. 2024, 2410.23771: tokens with
log p_full − log p_window > 2 and log p_full > −2, computed once per doc with the base model, window = W), and over
distance-based far-repeat tokens (bigram last seen > 4W back; appendix variant).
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from amtr.bank import BankConfig, FoldBank  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.policies import DROP, EXACT, FOLD, Allocation  # noqa: E402
from amtr.tasks import SUITE, far_repeat_mask, score  # noqa: E402

OUT = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "eval")


@torch.no_grad()
def tail_logits(model, ex):
    ids = ex.input_ids[None].to(model.device)
    return model(ids, use_cache=False, logits_to_keep=len(ex.input_ids) - ex.prefill_end + 1).logits[0, :-1]


def _gpu_info() -> dict:
    """GPU model, CUDA runtime and driver (recorded on CUDA runs; empty otherwise)."""
    if not torch.cuda.is_available():
        return {}
    import subprocess
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        drv = None
    return {"gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda, "gpu_driver": drv}


@torch.no_grad()
def key_tokens(model, patcher, ex, W, n_sink, cache_path):
    """LongPPL key-token mask for a PG-19 example (cached): full vs window-only (all layers, prompt kept = sinks + W)."""
    if os.path.exists(cache_path):
        return torch.load(cache_path)
    saved = dict(patcher.hooks)
    patcher.hooks.clear()
    lp_full = score(tail_logits(model, ex), ex)["tok_logp"]
    L, H = patcher.n_layers, patcher.n_kv
    alloc = Allocation(patcher, torch.full((L, H), DROP), W=W, n_sink=n_sink)
    alloc.P = ex.prefill_end
    lp_win = score(tail_logits(model, ex), ex)["tok_logp"]
    patcher.hooks.clear()
    patcher.hooks.update(saved)
    mask = ((lp_full - lp_win) > 2.0) & (lp_full > -2.0)
    torch.save(mask, cache_path)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="full", help="full | drop | fold | snapkv | cake | razor | lighttransfer")
    ap.add_argument("--tasks", default="niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19")
    ap.add_argument("--n", type=int, default=10, help="examples per task")
    ap.add_argument("--n_docs", type=int, default=0, help="documents for NLL tasks (pg19 / ood_*); default = --n")
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--key_W", type=int, default=0, help="window defining LongPPL key tokens and far-repeat tokens "
                    "(default = --W). Set it to the comparator's base window when --W differs from it (F2: fold at W' "
                    "vs drop at W + E), so both arms are scored on the same token set")
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--layers", default="", help="layers compressed (others exact); empty = all layers")
    ap.add_argument("--heads", default="", help="optional JSON file with a (L, Hkv) mode matrix (KV-head granularity)")
    ap.add_argument("--extra", type=int, default=0, help="drop: extra window tokens (equal-byte baselines)")
    ap.add_argument("--variant", default="B5")
    ap.add_argument("--params_tag", default="lc16k")
    ap.add_argument("--bank_bytes", type=int, default=4)
    ap.add_argument("--budget", type=int, default=0, help="snapkv / cake: retained prompt tokens per KV head (average)")
    ap.add_argument("--obs", type=int, default=0, help="observation-window queries (snapkv / cake default 32; "
                    "lighttransfer w_last default 64)")
    ap.add_argument("--ratio", type=float, default=0.5, help="lighttransfer: fraction of layers switched to streaming")
    ap.add_argument("--frac", type=float, default=0.0, help="competitors: budget as a fraction of each example's full "
                    "prompt KV (PLAN §3); overrides --budget / --ratio / Razor's --W")
    ap.add_argument("--kernel", type=int, default=5, help="snapkv / cake: pooling kernel")
    ap.add_argument("--tau1", type=float, default=1.0, help="cake")
    ap.add_argument("--tau2", type=float, default=1.0, help="cake")
    ap.add_argument("--comp", default="", help="v2 Step 1 (VALIDATION exploration): cake / snapkv plus a compensation "
                    "over the selector's evicted set at equal bytes: mean | moment")
    ap.add_argument("--plugin", default="", help="v2 (VALIDATION exploration): training-free plug-in on cake / snapkv "
                    "at equal bytes: reskv (ResKV, arXiv 2607.29591)")
    ap.add_argument("--adapt_tag", default="", help="G1: learned ResKV residual corrections (params/<tag>.pt)")
    ap.add_argument("--razor_frac", type=float, default=0.15, help="razor: protected query-head fraction "
                    "(induction = razor_frac − 0.01, echo = 0.01)")
    ap.add_argument("--g2_arm", default="", help="G2 (VALIDATION): i = keep-in-place, ii = cross-layer transfer")
    ap.add_argument("--g2_m", type=int, default=64)
    ap.add_argument("--ns_variant", default="calkv", choices=["calkv", "learnedconst", "statfree"],
                    help="--plugin nostate: CalKV, or the registration-2 controls M2b (learned constants) / M3b (stat-free)")
    ap.add_argument("--ns_hidden", type=int, default=233, help="--plugin nostate: contribution-net hidden width")
    ap.add_argument("--lora_rank", type=int, default=100, help="--plugin lora (M3a): LoRA rank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    args.key_W = args.key_W or args.W
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(args.seed)

    model, tok = load_model()
    patcher = AttentionPatcher(model)
    L, H, d = patcher.n_layers, patcher.n_kv, patcher.head_dim
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(L))
    alloc = None
    from amtr.competitors import Infeasible  # noqa: E402
    if args.method == "g2":  # G2 (VALIDATION): donors 8 / 14 fold, keep-in-place (i) vs transfer to 9 / 15 (ii)
        from amtr.competitors import SelectAllocation
        from g2_train import build
        pol, mods = build(args.g2_arm, patcher.n_q, H, d, args.n_sink, args.W, args.g2_m, 32)
        for nm, mod in mods.items():
            mod.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2",
                                                        "params", f"{args.params_tag}_{nm}.pt"), map_location="cpu"))
            mod.to(model.device).eval()
        alloc = SelectAllocation(patcher, pol)
    elif args.method in ("streaming", "snapkv", "snapkv_g3i", "snapkv_g3ii", "cake", "razor", "razor_adapted", "razor_window", "razor_window_comp", "lighttransfer", "kvzip"):
        from amtr.competitors import CAKE, LightTransfer, RazorAttention, SelectAllocation, SnapKV, razor_retrieval_heads
        frac = args.frac or None
        if args.method == "streaming":
            from amtr.competitors import Streaming
            pol = Streaming(frac, n_sink=args.n_sink)
        elif args.method in ("snapkv_g3i", "snapkv_g3ii"):  # G3 matched pair (VALIDATION diagnostic): vote source
            from amtr.competitors import SnapKVVoteSource
            pol = SnapKVVoteSource(vote_offset=0 if args.method == "snapkv_g3i" else 512, recent=512, n_sink=args.n_sink,
                                   obs=args.obs or 32, kernel=args.kernel, frac=frac)
        elif args.method == "kvzip":  # v2 D (VALIDATION): query-agnostic selector
            from amtr.competitors import KVzip
            pol = KVzip(tok, frac)
        elif args.method == "snapkv":
            pol = SnapKV(args.budget, obs=args.obs or 32, kernel=args.kernel, layers=layers if args.layers else None,
                         frac=frac)
        elif args.method == "cake":
            pol = CAKE(args.budget, obs=args.obs or 32, tau1=args.tau1, tau2=args.tau2, kernel=args.kernel, frac=frac)
        elif args.method == "lighttransfer":
            pol = LightTransfer(args.ratio, args.W, n_sink=args.n_sink, obs=args.obs or 64, frac=frac)
        else:
            from amtr.competitors import RazorAdapted, razor_adapted_order
            fi = round(args.razor_frac - 0.01, 4)
            hp = os.path.join(OUT, f"razor_heads_{MODEL_ID.split('/')[-1]}_ind{round(100 * fi)}.json")
            if not os.path.exists(hp) or "induction" not in json.load(open(hp)):
                prot, sc = razor_retrieval_heads(model, patcher, len(tok), frac_induction=fi, frac_echo=0.01,
                                                 return_scores=True)
                json.dump({"protected": prot.int().tolist(), "frac_induction": fi, "frac_echo": 0.01, "R": 2500,
                           "copies": 4, "induction": sc["induction"].tolist(), "echo": sc["echo"].tolist(),
                           "by_induction": sc["by_induction"].int().tolist()}, open(hp, "w"))
            hj = json.load(open(hp))
            prot = torch.tensor(hj["protected"]).bool()
            if args.method == "razor":
                pol = RazorAttention(prot, args.W, n_sink=args.n_sink, frac=frac)
            elif args.method in ("razor_window", "razor_window_comp"):  # Step 2b audit ablations (no bank)
                from amtr.competitors import RazorWindow
                pol = RazorWindow(prot, frac, shrink=64, n_sink=args.n_sink, keep_comp=args.method == "razor_window_comp")
            else:  # our extension (PLAN §3), only where the published rule is infeasible
                order = razor_adapted_order(prot, torch.tensor(hj["induction"]), torch.tensor(hj["echo"]),
                                            torch.tensor(hj["by_induction"]).bool())
                pol = RazorAdapted(order, patcher.n_layers, patcher.n_kv, frac=frac, n_sink=args.n_sink)
                pol.frac = frac
        if args.plugin == "nostate":  # pre-registered no-state control (Razor's solved window + stateless correction)
            from amtr.competitors import RazorWindow, SelectBank
            from amtr.nostate import NoStateComp
            from amtr.nostate_variants import LearnedConstComp, StatFreeComp
            assert args.method in ("razor", "cake", "kvzip"), "--plugin nostate: razor, cake or kvzip"
            ns_cls = {"calkv": NoStateComp, "learnedconst": LearnedConstComp, "statfree": StatFreeComp}[args.ns_variant]
            banks = {}
            for l in range(L):
                nsm = ns_cls(patcher.n_q, H, d, hidden=args.ns_hidden)
                nsm.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2",
                                                            "params", f"{args.params_tag}_L{l}_B3.pt"), map_location="cpu"))
                banks[l] = nsm.to(model.device).eval()
            if args.method == "razor":
                pol = SelectBank(RazorWindow(pol.prot, frac, shrink=1, n_sink=args.n_sink), banks, frac, 1.0, reduce_frac=False)  # window −1: kv <= Razor + bank (amtr-07)
            else:  # CAKE / KVzip no-state control: the selector at (frac − 1/P) + the stateless correction (1 token / head)
                pol = SelectBank(pol, banks, frac, 1.0)
        lora_mods = {}
        if args.plugin == "lora":  # registration 2 M3a: Razor's window (no compensation token) + decode-position LoRA
            from amtr.competitors import RazorWindow
            from amtr.lora import DecodeLoRA
            assert args.method == "razor", "--plugin lora: razor only"
            for task in args.tasks.split(","):  # key-token passes must stay exact: require the cached masks
                if task.startswith(("pg19", "ood_")):
                    for i in range(args.n_docs or args.n):
                        kp = os.path.join(OUT, f"keytok_{MODEL_ID.split('/')[-1]}_{task}_L{args.L}_W{args.key_W}_doc{i}.pt")
                        assert os.path.exists(kp), f"--plugin lora needs the cached key-token mask {kp}"
            for l in range(L):
                lm_ = DecodeLoRA(model.model.layers[l].self_attn, args.lora_rank)
                lm_.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2",
                                                            "params", f"{args.params_tag}_L{l}_B3.pt"), map_location="cpu"))
                lora_mods[l] = lm_.to(model.device).eval()
            pol = RazorWindow(pol.prot, frac, shrink=1, n_sink=args.n_sink)  # the same kept KV as Razor + CalKV
        if args.plugin == "nostate_lora":  # registration 5 §4: CalKV + decode-position LoRA, stacked (Razor only)
            from amtr.competitors import RazorWindow, SelectBank
            from amtr.lora import StackedCalKVLoRA
            assert args.method == "razor", "--plugin nostate_lora: razor only"
            for task in args.tasks.split(","):  # key-token passes must stay exact: require the cached masks
                if task.startswith(("pg19", "ood_")):
                    for i in range(args.n_docs or args.n):
                        kp = os.path.join(OUT, f"keytok_{MODEL_ID.split('/')[-1]}_{task}_L{args.L}_W{args.key_W}_doc{i}.pt")
                        assert os.path.exists(kp), f"--plugin nostate_lora needs the cached key-token mask {kp}"
            banks = {}
            for l in range(L):
                sm = StackedCalKVLoRA(model.model.layers[l].self_attn, patcher.n_q, H, d, args.lora_rank)
                sm.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2",
                                                           "params", f"{args.params_tag}_L{l}_B3.pt"), map_location="cpu"))
                banks[l] = sm.to(model.device).eval()
            lora_mods = banks  # attached to alloc after it is built (below), as for --plugin lora
            pol = SelectBank(RazorWindow(pol.prot, frac, shrink=1, n_sink=args.n_sink), banks, frac, 1.0, reduce_frac=False)
        if args.plugin == "less":  # registration 2 Idea 2: LESS (layer-local or joint); Razor's window pays its 4-token state
            from amtr.competitors import RazorWindow, SelectBank
            from amtr.less import LESSState
            assert args.method == "razor", "--plugin less: razor only"
            banks = {}
            for l in range(L):
                lm_ = LESSState(patcher.n_q, H, d)
                lm_.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2",
                                                            "params", f"{args.params_tag}_L{l}_B3.pt"), map_location="cpu"))
                banks[l] = lm_.to(model.device).eval()
            pol = SelectBank(RazorWindow(pol.prot, frac, shrink=4, n_sink=args.n_sink), banks, frac, 4.0, reduce_frac=False)
        if args.plugin == "bank":  # v2 Step 2: selector + per-layer jointly calibrated bank on its evicted set
            from amtr.competitors import SelectBank
            sys.argv = sys.argv[:1]
            from phase2_layer import variants  # noqa: E402
            bcfg, _ = variants(256, d)["B3"]
            bcfg.n_sink = args.n_sink
            banks = {}
            for l in range(L):
                bk = FoldBank(bcfg, patcher.n_q, H, d)
                bk.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2",
                                                           "params", f"{args.params_tag}_L{l}_B3.pt"), map_location="cpu"))
                banks[l] = bk.to(model.device).eval()
            if args.method == "razor":  # Step 2b: Razor's unprotected window pays for the bank (no compensation token)
                from amtr.competitors import RazorWindow
                pol = SelectBank(RazorWindow(pol.prot, frac, shrink=64, n_sink=args.n_sink), banks, frac,
                                 bcfg.bank_tokens_per_kv_head(d, args.bank_bytes), reduce_frac=False)
            else:
                pol = SelectBank(pol, banks, frac, bcfg.bank_tokens_per_kv_head(d, args.bank_bytes))
        if args.plugin == "reskv":
            from amtr.competitors import ResKV, ResKVAdapt
            assert frac and args.method in ("cake", "snapkv"), "--plugin reskv needs --frac with cake or snapkv"
            pol = ResKV(pol, frac)
            if args.adapt_tag:  # G1 arms (b) / (c): learned residual corrections
                adapt = torch.nn.ModuleDict({str(l): ResKVAdapt(H, d) for l in range(L)})
                adapt.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"),
                                                              "phase2", "params", f"{args.adapt_tag}.pt"), map_location="cpu"))
                pol.adapt = adapt.to(model.device).eval()
        if args.comp:  # selector at (frac − compensation cost) + compensation over its evicted set
            from amtr.competitors import Compensated
            assert frac and args.method in ("cake", "snapkv"), "--comp needs --frac with cake or snapkv"
            pol = Compensated(pol, args.comp, frac, d=d)
        alloc = SelectAllocation(patcher, pol)
        for l, lm_ in lora_mods.items():  # active only at decode positions while alloc's hooks are installed
            lm_.attach(model.model.layers[l].self_attn, patcher, l, alloc)
    elif args.method != "full":
        if args.heads:
            modes = torch.tensor(json.load(open(args.heads))["modes"])
        else:
            modes = torch.full((L, H), EXACT)
            modes[layers] = DROP if args.method == "drop" else FOLD
        banks = {}
        if args.method == "fold":
            sys.argv = sys.argv[:1]
            from phase2_layer import variants  # noqa: E402
            cfg, _ = variants(args.W, d)[args.variant]
            assert isinstance(cfg, BankConfig), "fold expects a state-bank variant"
            cfg.n_sink = args.n_sink
            for l in sorted({int(l) for l in (modes == FOLD).nonzero()[:, 0].tolist()}):
                bank = FoldBank(cfg, patcher.n_q, H, d)
                bank.load_state_dict(torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2", "params",
                                                             f"{args.params_tag}_L{l}_{args.variant}.pt"), map_location="cpu"))
                banks[l] = bank.to(model.device).eval()
        alloc = Allocation(patcher, modes, W=args.W, n_sink=args.n_sink, W_drop=args.W + args.extra, banks=banks,
                           bank_bytes=args.bank_bytes)

    res = {"config": {**vars(args), "model": MODEL_ID, "device": str(model.device), "torch": torch.__version__,
                      "dtype": str(next(model.parameters()).dtype), "threads": torch.get_num_threads(),
                      **_gpu_info()}, "tasks": {}}
    t0 = time.time()
    for task in args.tasks.split(","):
        rows = []
        n_task = args.n_docs if (task.startswith(("pg19", "ood_")) and args.n_docs) else args.n
        for i in range(n_task):
            try:
                ex = SUITE[task](tok, args.L, args.seed * 1000 + i)
            except IndexError:  # corpus has fewer documents with >= L tokens than requested: use all available
                break
            if alloc is not None:
                if hasattr(alloc, "prepare"):  # competitor policies (input-conditioned ones fit their choices here)
                    try:
                        alloc.prepare(model, ex.input_ids, ex.prefill_end)
                    except Infeasible as e:  # PLAN §3: infeasible at this budget -> N/A, never squeezed
                        name = args.name or f"{args.method}_f{args.frac}"
                        json.dump({"config": {**vars(args), "model": MODEL_ID}, "infeasible": str(e)},
                                  open(os.path.join(OUT, f"{MODEL_ID.split('/')[-1]}_{name}.json"), "w"), indent=1)
                        print("INFEASIBLE:", e)
                        return
                else:
                    alloc.P = ex.prefill_end
            sc = score(tail_logits(model, ex), ex)
            if task.startswith(("pg19", "ood_")):
                saved_P = alloc.P if alloc else None
                km = key_tokens(model, patcher, ex, args.key_W, args.n_sink,
                                os.path.join(OUT, f"keytok_{MODEL_ID.split('/')[-1]}_{task}_L{args.L}_W{args.key_W}_doc{i}.pt"))
                if alloc is not None:  # key_tokens temporarily replaced the hooks; restore this method's allocation
                    alloc.install()
                    alloc.P = saved_P
                far = far_repeat_mask(ex.input_ids, ex.prefill_end, 4 * args.key_W)
                lp = sc["tok_logp"]
                rows.append({"nll": float(-lp.mean()), "nll_key": float(-lp[km].mean()) if km.any() else None,
                             "n_key": int(km.sum()), "nll_far": float(-lp[far].mean()) if far.any() else None,
                             "n_far": int(far.sum())})
            else:
                rows.append({"em": sum(s["em"] for s in sc["spans"]) / len(sc["spans"]),
                             "all_em": all(s["em"] for s in sc["spans"]),
                             "span_em": [bool(s["em"]) for s in sc["spans"]],
                             "logp": sum(s["logp"] for s in sc["spans"]) / len(sc["spans"])})
        agg = {k: (sum(r[k] for r in rows if r[k] is not None) / max(1, sum(r[k] is not None for r in rows)))
               for k in rows[0] if not k.startswith("n_") and k != "span_em"}
        if rows and "span_em" in rows[0]:  # per-turn EM (multi-turn tasks: turn 1 = the question seen at compression)
            nt = len(rows[0]["span_em"])
            agg.update({f"em_turn{t + 1}": sum(r["span_em"][t] for r in rows) / len(rows) for t in range(nt)})
        res["tasks"][task] = {"mean": agg, "rows": rows, "n": len(rows)}
        print(f"{time.strftime('%H:%M:%S')} {task:16s} {json.dumps({k: round(v, 4) for k, v in agg.items()})}", flush=True)
    if alloc is not None:
        res["kv"] = alloc.kv_tokens(ex.prefill_end, d)
    res["seconds"] = round(time.time() - t0, 1)
    name = args.name or f"{args.method}_{args.variant if args.method == 'fold' else ''}_L{args.L}_W{args.W}_x{args.extra}_s{args.seed}"
    json.dump(res, open(os.path.join(OUT, f"{MODEL_ID.split('/')[-1]}_{name}.json"), "w"), indent=1)
    patcher.remove()


if __name__ == "__main__":
    main()
