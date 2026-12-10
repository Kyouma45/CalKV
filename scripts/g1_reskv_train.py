"""G1 (VALIDATION exploration; PLAN exploration section): does joint calibration generalize beyond our bank?
Compensator: ResKV residual entries on tuned CAKE at 15% (equal bytes). Learned part (ResKVAdapt): per (layer, KV head) an
additive bias on the residual logits + a d×d linear map on the residual values (init identity: step 0 = arm (a)).
  --mode local  arm (b): layer-local output MSE at decode positions, inputs teacher-forced from the full model;
  --mode joint  arm (c): KL(full-model ‖ compressed-model) at decode positions with every layer compressed (F1 recipe).
Prompt-compression protocol: PG-19 TRAIN books (L 8192, P = L − 1024). 200 steps, Adam 3e-4 cosine, val every 25 (val MSE
or val KL on 2 validation books), plateau rule applied by the queue. Saves results/phase2/params/<tag>.pt.

    python3 -u scripts/g1_reskv_train.py --mode local --tag g1_local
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
from amtr.competitors import CAKE, ResKV, ResKVAdapt  # noqa: E402
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.policies import masked_attention  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "joint"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frac", type=float, default=0.15)
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--cont", type=int, default=1024)
    ap.add_argument("--n_train_books", type=int, default=128)
    ap.add_argument("--n_val_books", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl_positions", type=int, default=512)
    ap.add_argument("--lm_chunk", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, tok = load_model()
    dev = model.device
    p = AttentionPatcher(model)
    AttentionPatcher.chunked_grad_attention = True
    L, H, d = p.n_layers, p.n_kv, p.head_dim
    P = args.L - args.cont
    pol = ResKV(CAKE(obs=32, tau1=2.0, tau2=1.5), frac=args.frac)
    adapt = torch.nn.ModuleDict({str(l): ResKVAdapt(H, d) for l in range(L)}).to(dev)
    pol.adapt = adapt
    ck = os.path.join(RES, f"g1_{args.tag}.ckpt.json")
    start = 0
    if args.resume and os.path.exists(ck):
        start = json.load(open(ck))["next_step"]
        adapt.load_state_dict(torch.load(os.path.join(RES, "params", f"{args.tag}_ckpt.pt"), map_location="cpu"))
        if start >= args.steps and os.path.exists(os.path.join(RES, f"g1_{args.tag}.json")):
            print("already complete"); return
    params = list(adapt.parameters())

    def fit(ids):
        pol.fit_budget(P, L, H)
        stats = {}
        p.hooks.clear()
        for l in range(L):
            def rec(c, l=l):
                stats[l] = pol.layer_stats(c, P)
                return None
            p.hooks[l] = rec
        with torch.no_grad():
            model.model(ids[None, :P].to(dev), use_cache=False)
        p.hooks.clear()
        pol.fit_input(stats, P)

    sel_cache: dict = {}  # per forward: layer -> (keep, residual entries); cleared before every forward
    hits = [0]

    def compressed(l, ctx):
        """Decode-position output of layer l under CAKE + ResKV (+ learned correction); None if not compressed.
        The (no-grad) selection is cached per forward: gradient checkpointing re-runs the layer in backward, and a
        re-run selection can flip a near-tie on MPS (different residual-slot count -> checkpoint metadata mismatch)."""
        if l in sel_cache:
            keep, pol.res[l] = sel_cache[l]
            hits[0] += 1
        else:
            with torch.no_grad():
                keep, _ = pol.select(l, ctx, P)
            sel_cache[l] = (keep, pol.res.get(l))
        if keep is None:
            return None
        o_t, lse_t, smax = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale, return_max=True)
        return pol.merge(l, o_t, lse_t, smax, ctx.q_r[:, :, P:], ctx.scale)

    lm = model.lm_head

    def step_local(ids, backward):
        fit(ids)
        sel_cache.clear()
        losses = []
        for l in range(L):
            def hook(ctx, l=l):
                with torch.no_grad():
                    o_full = ctx.full_attention()[:, :, P:].float()
                o = compressed(l, ctx)
                if o is not None:
                    losses.append(((o - o_full) ** 2).sum() / (o_full ** 2).sum().clamp_min(1e-12))
                return None  # inputs stay teacher-forced from the full model (layer-local)
            p.hooks[l] = hook
        with torch.set_grad_enabled(backward):
            model.model(ids[None].to(dev), use_cache=False)
            loss = torch.stack(losses).mean()
            if backward:
                loss.backward()
        p.hooks.clear()
        return float(loss.detach())

    def step_joint(ids, sel, backward):
        fit(ids)
        sel_cache.clear()
        x = ids[None].to(dev)
        with torch.no_grad():
            h_t = model.model(x, use_cache=False).last_hidden_state[0, sel]
        for l in range(L):
            def hook(ctx, l=l):
                out = ctx.full_attention()
                o = compressed(l, ctx)
                return out if o is None else torch.cat([out[:, :, :P], o.to(out.dtype)], 2)
            p.hooks[l] = hook
        with torch.set_grad_enabled(backward):
            h_s = model.model(x, use_cache=False).last_hidden_state[0, sel]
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
        p.hooks.clear()
        return total

    if args.mode == "joint":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    train = long_docs(tok, "train", length=args.L, n=args.n_train_books, source="pg19")
    val = long_docs(tok, "validation", length=args.L, n=args.n_val_books, source="pg19")
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    g = torch.Generator().manual_seed(args.seed)

    def positions(gen):
        return torch.randperm(args.cont - 1, generator=gen)[: args.kl_positions].add_(P).sort().values

    vsel = positions(torch.Generator().manual_seed(1234))
    run = (lambda ids, sel, bw: step_local(ids, bw)) if args.mode == "local" else step_joint
    for _ in range(start):
        torch.randint(len(train), (1,), generator=g)
        positions(g)
        sched.step()
    curve, t0 = [], time.time()
    for step in range(start, args.steps):
        ids = train[int(torch.randint(len(train), (1,), generator=g))]
        opt.zero_grad(set_to_none=True)
        loss = run(ids, positions(g), True)
        if step == start:
            print(f"step {step}: selections reused in the backward recompute: {hits[0]}", flush=True)
        bad = not (loss == loss and abs(loss) != float("inf")) or any(
            q.grad is not None and not bool(torch.isfinite(q.grad).all()) for q in params)
        if bad:  # fail fast: never train on through non-finite losses or gradients
            print(f"NON-FINITE loss or gradient at step {step}: STOP", flush=True)
            sys.exit(3)
        opt.step()
        sched.step()
        if dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.eval_every == 0 or step == args.steps - 1:
            vk = sum(run(v, vsel, False) for v in val) / len(val)
            curve.append({"step": step, "train": loss, "val_kl": vk, "s": round(time.time() - t0, 1)})
            torch.save(adapt.state_dict(), os.path.join(RES, "params", f"{args.tag}_ckpt.pt"))
            prev = json.load(open(ck))["curve"] if (args.resume and os.path.exists(ck) and step == start) else []
            json.dump({"next_step": step + 1, "curve": prev + curve}, open(ck, "w"))
            print(f"step {step:4d} train={loss:.4f} val={vk:.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(adapt.state_dict(), os.path.join(RES, "params", f"{args.tag}.pt"))
    json.dump({"config": {**vars(args), "model": MODEL_ID, "device": str(dev), "P": P,
                          "metric": "val output MSE (local)" if args.mode == "local" else "val KL (joint)"},
               "curve": json.load(open(ck))["curve"]}, open(os.path.join(RES, f"g1_{args.tag}.json"), "w"), indent=1)
    print("saved", args.tag)


if __name__ == "__main__":
    main()
