"""F1 (Phase 2b): joint calibration (Stage 1b) of fold adapters with all gate layers folded together.

Starting from layer-local adapters (--init_tag), only the fold-bank parameters train (the base model stays frozen),
on KL(full-model next-token distribution || folded-model distribution) over PG-19 TRAIN books. Optionally the
layer-local output loss is added as a regulariser (--w_local; off by default).

Memory: decoder-layer gradient checkpointing (non-reentrant), KL on --kl_positions sampled positions ≥ --min_pos,
LM head chunked with gradient accumulation onto the final hidden states (never materializes N×V logits).
The peak device memory is reported in the output JSON.

    python3 scripts/phase2_joint.py --variant B3 --init_tag lc8k --tag lc8k_joint
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from amtr.attention_math import exact_set_attention  # noqa: E402
from amtr.bank import BankConfig, FoldBank  # noqa: E402
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")


def peak_gb(dev) -> float:
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="B3")
    ap.add_argument("--layers", default="12,26,25,24,14,8")
    ap.add_argument("--init_tag", default="lc8k")
    ap.add_argument("--tag", default="lc8k_joint")
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--n_train_books", type=int, default=128)
    ap.add_argument("--n_val_books", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl_positions", type=int, default=1024)
    ap.add_argument("--min_pos", type=int, default=1024)
    ap.add_argument("--lm_chunk", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_seed", type=int, default=0, help="seed of the layer-local init adapters (phase2_layer --seed; "
                    "files <init_tag>_L<l>_<variant>_s<seed>.pt). 0 = the seed-0 files without suffix")
    ap.add_argument("--max_steps_probe", type=int, default=0, help=">0: run only this many steps and report memory")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint of --tag (adapters + step)")
    ap.add_argument("--probe_out", default="", help="with --max_steps_probe: write peak memory / step time JSON here")
    ap.add_argument("--modes_json", default="", help="fixed EXACT(0) / DROP(1) / FOLD(2) assignment {'modes': [L]} "
                    "(PLAN §4 arm (a)); default: --layers FOLD, all others EXACT (F1)")
    ap.add_argument("--sampler_json", default="", help="allocation-agnostic training (PLAN §4 arm (c)): MaskSampler "
                    "config {h, r, candidates, grid, P, W, n_sink, bank_tokens, sigma}; banks for all candidates")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    model, tok = load_model()
    dev = model.device
    sys.argv = sys.argv[:1]
    from phase2_layer import variants  # noqa: E402
    cfg, _ = variants(args.W, model.config.head_dim)[args.variant]
    assert isinstance(cfg, BankConfig)
    cfg.n_sink = args.n_sink
    from amtr.knapsack import DROP, EXACT, FOLD, MaskSampler  # noqa: E402
    sampler, val_assign = None, None
    if args.sampler_json:
        sc = json.load(open(args.sampler_json))
        sampler = MaskSampler(sc["h"], sc["r"], sc["candidates"], sc["grid"], sc["P"], sc["W"], sc["n_sink"],
                              sc["bank_tokens"], sigma=sc.get("sigma", 0.5), seed=args.seed)
        layers, fixed = sorted(sc["candidates"]), None
        val_assign = {str(b): m for b, m in sampler.unperturbed().items()}  # fixed validation assignments
    elif args.modes_json:
        mj = json.load(open(args.modes_json))
        # knapsack mode files hold per-(layer, KV head) "modes" plus per-layer "layer_modes" (layer granularity)
        fixed = mj.get("layer_modes") or [row[0] if isinstance(row, list) else row for row in mj["modes"]]
        assert all(isinstance(m, int) for m in fixed), "modes_json must be layer-granular"
        layers = [l for l, m in enumerate(fixed) if m == FOLD]
    else:
        layers = [int(x) for x in args.layers.split(",")]
        fixed = None
    p = AttentionPatcher(model)
    AttentionPatcher.chunked_grad_attention = True  # avoid N×N attention in the backward pass
    banks = {}
    ck_path = os.path.join(RES, f"joint_{args.tag}_{args.variant}.ckpt.json")
    start = 0
    src_tag = args.init_tag
    if args.resume and os.path.exists(ck_path):
        start = json.load(open(ck_path))["next_step"]
        if start >= (args.max_steps_probe or args.steps) and os.path.exists(os.path.join(RES, f"joint_{args.tag}_{args.variant}.json")):
            print(f"{args.tag} {args.variant}: already complete ({start} steps); nothing to do", flush=True)
            return  # never overwrite a finished run's curve with an empty one
        src_tag = f"{args.tag}_ckpt"
        print(f"resuming at step {start} from {src_tag}", flush=True)
    for l in layers:
        b = FoldBank(cfg, p.n_q, p.n_kv, p.head_dim)
        sfx = f"_s{args.init_seed}" if (args.init_seed and src_tag == args.init_tag) else ""
        b.load_state_dict(torch.load(os.path.join(RES, "params", f"{src_tag}_L{l}_{args.variant}{sfx}.pt"), map_location="cpu"))
        banks[l] = b.to(dev).train()
    params = [q for b in banks.values() for q in b.parameters()]
    for q in params:
        q.requires_grad_(True)

    def student_hook(l):
        def hook(ctx):
            o_X, lse_X = exact_set_attention(ctx.q_r, ctx.k_r, ctx.v, args.W, args.n_sink, scale=ctx.scale)
            o, _, _ = banks[l](ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_X, lse_X, ctx.scale)
            return o
        return hook

    def drop_hook(ctx):
        o_X, _ = exact_set_attention(ctx.q_r, ctx.k_r, ctx.v, args.W, args.n_sink, scale=ctx.scale)
        return o_X

    def set_student(on: bool, modes=None):
        """modes: per-layer EXACT / DROP / FOLD list; None = the run's default (F1: --layers FOLD)."""
        p.hooks.clear()
        if not on:
            return
        if modes is None:
            modes = fixed if fixed is not None else [FOLD if l in layers else EXACT for l in range(p.n_layers)]
        for l, m in enumerate(modes):
            if m == FOLD:
                p.hooks[l] = student_hook(l)
            elif m == DROP:
                p.hooks[l] = drop_hook

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # enables checkpointing in HF layers; Qwen3 has no dropout (attention_dropout = 0)

    train = long_docs(tok, "train", length=args.L, n=args.n_train_books, source="pg19")
    val = long_docs(tok, "validation", length=args.L, n=args.n_val_books, source="pg19")
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    g = torch.Generator().manual_seed(args.seed)
    lm = model.lm_head

    def kl_and_grad(ids, sel, backward: bool, modes=None):
        ids = ids[None].to(dev)
        with torch.no_grad():
            set_student(False)
            h_t = model.model(ids, use_cache=False).last_hidden_state[0, sel]
        set_student(True, modes)
        with torch.set_grad_enabled(backward):
            h_s = model.model(ids, use_cache=False).last_hidden_state[0, sel]
        h_det = h_s.detach().requires_grad_(backward)
        total = 0.0
        for a in range(0, len(sel), args.lm_chunk):
            lt = F.log_softmax(lm(h_t[a:a + args.lm_chunk]).float(), -1)
            with torch.set_grad_enabled(backward):
                ls = F.log_softmax(lm(h_det[a:a + args.lm_chunk]).float(), -1)
                kl = (lt.exp() * (lt - ls)).sum() / len(sel)
                if backward:
                    kl.backward()
            total += float(kl.detach())
        if backward:
            h_s.backward(h_det.grad)
        return total

    def sample_positions(gen):
        return torch.randperm(args.L - 1 - args.min_pos, generator=gen)[: args.kl_positions].add_(args.min_pos).sort().values

    vgen_sel = sample_positions(torch.Generator().manual_seed(1234))
    curve, t0, mem = [], time.time(), 0.0
    n_steps = args.max_steps_probe or args.steps
    for _ in range(start):  # keep the data order (and the sampled assignments) identical on resume
        torch.randint(len(train), (1,), generator=g)
        sample_positions(g)
        if sampler is not None:
            sampler()
    for _ in range(start):
        sched.step()
    for step in range(start, n_steps):
        ids = train[int(torch.randint(len(train), (1,), generator=g))]
        opt.zero_grad(set_to_none=True)
        modes = sampler()[0] if sampler is not None else None
        loss = kl_and_grad(ids, sample_positions(g), backward=True, modes=modes)
        gnorm = float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in params if q.grad is not None)))
        n_grad = sum(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in params)
        if step == 0:
            print(f"step 0 grad: norm={gnorm:.3e}, params with nonzero grad {n_grad}/{len(params)}", flush=True)
        opt.step()
        sched.step()
        mem = max(mem, peak_gb(dev))
        if dev.type == "mps":
            torch.mps.empty_cache()  # keep the cached-allocator peak from creeping toward the watermark
        if step % args.eval_every == 0 or step == n_steps - 1:
            for b in banks.values():
                b.eval()
            if val_assign is None:
                vk, per = sum(kl_and_grad(v, vgen_sel, backward=False) for v in val) / len(val), None
            else:  # (c): mean over the grid's unperturbed knapsack assignments, also logged per budget
                per = {b: sum(kl_and_grad(v, vgen_sel, backward=False, modes=m) for v in val) / len(val)
                       for b, m in val_assign.items()}
                vk = sum(per.values()) / len(per)
            for b in banks.values():
                b.train()
            curve.append({"step": step, "train_kl": loss, "val_kl": vk, "s": round(time.time() - t0, 1),
                          **({"val_kl_per_budget": per} if per else {})})
            if not args.max_steps_probe:  # checkpoint adapters so an interruption loses minutes, not hours
                for l, b in banks.items():
                    torch.save(b.state_dict(), os.path.join(RES, "params", f"{args.tag}_ckpt_L{l}_{args.variant}.pt"))
                prev = json.load(open(ck_path))["curve"] if (args.resume and os.path.exists(ck_path) and step == start) else []
                json.dump({"next_step": step + 1, "curve": prev + curve}, open(ck_path, "w"))
            print(f"step {step:4d} train_kl={loss:.4f} val_kl={vk:.4f} peak={mem:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
    out = {"config": {**vars(args), "model": MODEL_ID, "device": str(dev), "torch": torch.__version__},
           "curve": curve, "peak_device_gb": mem, "seconds": round(time.time() - t0, 1),
           "fold_layers": layers, "val_assignments": val_assign, "fixed_modes": fixed}
    if args.max_steps_probe:
        probe = {"probe_peak_gb": mem, "s_per_step": out["seconds"] / n_steps, "steps": n_steps,
                 "config": out["config"], "gpu_limit_gb": (torch.cuda.get_device_properties(0).total_memory / 2**30
                                                           if dev.type == "cuda" else
                                                           torch.mps.recommended_max_memory() / 2**30 if dev.type == "mps" else None)}
        if dev.type == "cuda":  # rented-GPU route: record the hardware (not part of the experimental spec)
            sys.path.insert(0, os.path.join(ROOT, "scripts"))
            from cuda_sanity import device_info  # noqa: E402
            probe["device_info"] = {**device_info(), "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}
            usable = probe["gpu_limit_gb"]
        elif dev.type == "mps":
            usable = 0.9 * probe["gpu_limit_gb"]
        else:
            usable = None
        # pre-registered fit rule (PLAN.md Phase 2b, F3 joint stage): the probe steps completed without OOM (this JSON is
        # only written if they did) and peak <= 0.85 x usable memory (MPS: 0.9 x recommended max; CUDA: total memory)
        probe["usable_gb"] = usable
        probe["fits_with_margin"] = bool(usable is not None and mem <= 0.85 * usable)
        print(json.dumps({k: probe[k] for k in ("probe_peak_gb", "s_per_step", "gpu_limit_gb", "usable_gb", "fits_with_margin")}))
        if args.probe_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.probe_out)), exist_ok=True)
            json.dump(probe, open(args.probe_out, "w"), indent=1)
        return
    for l, b in banks.items():
        torch.save(b.state_dict(), os.path.join(RES, "params", f"{args.tag}_L{l}_{args.variant}.pt"))
    json.dump(out, open(os.path.join(RES, f"joint_{args.tag}_{args.variant}.json"), "w"), indent=1)
    print("saved", args.tag, args.variant)


if __name__ == "__main__":
    main()
