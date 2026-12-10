"""v2 Step 2 (VALIDATION exploration; PLAN exploration section): joint calibration of per-layer B3 banks that fold ONLY a
selector's evicted prompt tokens, under the prompt-compression protocol (the eval protocol).

For each PG-19 TRAIN book (L tokens, prompt P = L − cont): the selector (tuned CAKE τ1 2, τ2 1.5, or tuned SnapKV obs 32,
kernel 7) compresses every layer at P with budget (frac − bank cost / P); decode positions [P, N) attend to the kept prompt
tokens + decode tokens, and each layer's bank folds that layer's evicted set (FoldBank.prefill_readout_masked), fused by the
LSE gate. Only the banks train (base frozen), on KL(full-model ‖ compressed-model) at decode positions (F1 recipe: Adam
3e-4, cosine, 200 steps, val KL every 25 steps, plateau rule). Banks start from a fresh init, which at step 0 equals the
mean-token compensation (E1). Equal bytes vs the selector at frac (bank bf16 ≈ 65 token-equivalents per KV head).

    python3 -u scripts/v2_step2_joint.py --selector cake --frac 0.15 --tag v2s2_cake15 --steps 200 --eval_every 25 --resume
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
from amtr.bank import FoldBank  # noqa: E402
from amtr.competitors import CAKE, SnapKV  # noqa: E402
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.policies import masked_attention  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")


def peak_gb(dev) -> float:
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selector", default="cake", choices=["cake", "snapkv", "razor", "kvzip"])
    ap.add_argument("--arm", default="bank", choices=["bank", "nostate", "nostate_gate", "nostate_value",
                                                      "nostate_learnedconst", "nostate_statfree", "lora", "less",
                                                      "nostate_shufstats", "nostate_lora"],
                    help="nostate: the pre-registered no-state control (Razor's solved window + a stateless, capacity-"
                         "matched correction of its compensation token). Registration 2 (OSF b5ewd) controls: "
                         "nostate_learnedconst = M2b (learned per-head constants for n, k̄, v̄); nostate_statfree = M3b "
                         "(query-only nets, learned share constant); lora = M3a (equal-parameter decode-position LoRA); less = "
                         "LESS (our reimplementation, amtr/less.py) calibrated jointly with this recipe (Idea 2); nostate_shufstats = "
                         "CalKV trained with SHUFFLED statistics (each book uses another book's n, k̄, v̄; registration-2 "
                         "follow-up after M1 read scenario B); nostate_lora = CalKV + the decode-position LoRA (--lora_rank), "
                         "stacked and calibrated jointly (registration 5 §4)")
    ap.add_argument("--hidden", type=int, default=233, help="contribution-net (value) hidden width (registration 2: 32)")
    ap.add_argument("--lora_rank", type=int, default=100, help="M3a: LoRA rank on q / k / v / o (100 ≈ CalKV's params)")
    ap.add_argument("--const_books", type=int, default=16, help="M2b / M3b: PG-19 TRAIN books for the constants' init")
    ap.add_argument("--razor_heads", default="results/eval/razor_heads_Qwen3-0.6B-Base_ind9.json",
                    help="razor: tuned protected-head set (10%% query heads)")
    ap.add_argument("--frac", type=float, default=0.15)
    ap.add_argument("--tag", default="v2s2_cake15")
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--cont", type=int, default=1024, help="decode tokens after the prompt (P = L − cont)")
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--n_train_books", type=int, default=128)
    ap.add_argument("--n_val_books", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl_positions", type=int, default=512)
    ap.add_argument("--lm_chunk", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_steps_probe", type=int, default=0)
    # registration 8 (LESS joint retrain): the layer-local LESS schedule, Adam state kept across resumes, early stop
    ap.add_argument("--lr_schedule", default="cosine", choices=["cosine", "step"],
                    help="cosine: the F1 recipe (cosine to 0 over --steps); step: lr halved every --halve_every steps")
    ap.add_argument("--halve_every", type=int, default=640)
    ap.add_argument("--save_optimizer", action="store_true", help="checkpoint Adam + lr schedule; a resume restores them")
    ap.add_argument("--early_stop_step", type=int, default=0,
                    help="at this step, stop (exit 4) unless val KL improved >= --early_stop_frac from step 0")
    ap.add_argument("--early_stop_frac", type=float, default=0.10)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    model, tok = load_model()
    dev = model.device
    sys.argv = sys.argv[:1]
    from phase2_layer import variants  # noqa: E402
    bcfg, _ = variants(256, model.config.head_dim)["B3"]
    bcfg.n_sink = args.n_sink
    p = AttentionPatcher(model)
    AttentionPatcher.chunked_grad_attention = True
    L, H, d = p.n_layers, p.n_kv, p.head_dim
    P = args.L - args.cont
    stateless = args.arm.startswith("nostate") or args.arm == "lora"
    assert args.arm != "lora" or args.selector == "razor", "M3a (lora) is registered on Razor only"
    assert args.arm != "less" or args.selector == "razor", "LESS joint arm is registered on Razor only"
    bank_tokens = 1.0 if stateless else (4.0 if args.arm == "less" else bcfg.bank_tokens_per_kv_head(d, 2))  # nostate: n, k̄, v̄; LESS: R x D bf16 = 4 tokens
    sel_frac = args.frac - bank_tokens / P
    if args.selector == "razor":  # Step 2b: the window shrinks by 64 to pay for the bank (no compensation token)
        from amtr.competitors import RazorWindow
        prot = torch.tensor(json.load(open(os.path.join(ROOT, args.razor_heads)))["protected"]).bool()
        sel_frac = args.frac
        selector = RazorWindow(prot, args.frac, shrink=1 if stateless else (4 if args.arm == "less" else 64),
                               n_sink=args.n_sink)
    elif args.selector == "kvzip":  # PLAN (2026-11-30): KVzip at (frac - 1/P) + the stateless correction, as for CAKE
        from amtr.competitors import KVzip
        selector = KVzip(tok, frac=sel_frac)
    else:
        selector = (CAKE(obs=32, tau1=2.0, tau2=1.5, frac=sel_frac) if args.selector == "cake"
                    else SnapKV(obs=32, kernel=7, frac=sel_frac))

    ck_path = os.path.join(RES, f"joint_{args.tag}_B3.ckpt.json")
    start = 0
    banks = {}
    if args.resume and os.path.exists(ck_path):
        start = json.load(open(ck_path))["next_step"]
        if start >= (args.max_steps_probe or args.steps) and os.path.exists(os.path.join(RES, f"joint_{args.tag}_B3.json")):
            print(f"{args.tag}: already complete", flush=True)
            return
    from types import SimpleNamespace
    from amtr.lora import DecodeLoRA
    from amtr.nostate import NoStateComp
    from amtr.nostate_variants import LearnedConstComp, StatFreeComp
    cur = SimpleNamespace(P=None)  # lora: the decode-position delta is active only while the student hooks are on

    def make(l):
        if args.arm == "lora":
            return DecodeLoRA(model.model.layers[l].self_attn, args.lora_rank)
        if args.arm == "nostate_lora":
            from amtr.lora import StackedCalKVLoRA
            return StackedCalKVLoRA(model.model.layers[l].self_attn, p.n_q, H, d, args.lora_rank)
        if args.arm == "less":
            from amtr.less import LESSState
            return LESSState(p.n_q, H, d)
        if args.arm == "nostate_learnedconst":
            return LearnedConstComp(p.n_q, H, d, hidden=args.hidden)
        if args.arm == "nostate_statfree":
            return StatFreeComp(p.n_q, H, d, hidden=args.hidden)
        if args.arm.startswith("nostate"):
            return NoStateComp(p.n_q, H, d, hidden=args.hidden)
        return FoldBank(bcfg, p.n_q, H, d)

    for l in range(L):
        b = make(l)
        if start:
            b.load_state_dict(torch.load(os.path.join(RES, "params", f"{args.tag}_ckpt_L{l}_B3.pt"), map_location="cpu"))
        banks[l] = b.to(dev).train()
        if args.arm in ("lora", "nostate_lora"):
            b.attach(model.model.layers[l].self_attn, p, l, cur)
    print(f"{args.arm}: {sum(q.numel() for q in banks[0].parameters()):,} parameters per layer", flush=True)
    # mechanism ablations (PLAN): train only the gate (value MLP frozen at its zero init) or only the value MLP (gate frozen)
    frozen = {"nostate_gate": ("w1", "b1", "w2", "b2"), "nostate_value": ("z_w1", "z_b1", "z_w2", "z_b2")}.get(args.arm, ())
    for b in banks.values():
        for n_, q in b.named_parameters():
            q.requires_grad_(n_ not in frozen)
    params = [q for b in banks.values() for n_, q in b.named_parameters() if n_ not in frozen]
    for q in params:
        q.requires_grad_(True)

    def fit_selector(ids):
        """Per-example budgets (and CAKE's layer budgets from an exact prompt pass), no grad."""
        selector.fit_budget(P, L, H)
        if hasattr(selector, "prepare_input"):  # KVzip: its own no-grad reconstruction-scoring passes (hooks restored)
            selector.prepare_input(model, p, ids, P)
            return
        if hasattr(selector, "layer_stats"):
            stats = {}
            p.hooks.clear()
            for l in range(L):
                def rec(c, l=l):
                    stats[l] = selector.layer_stats(c, P)
                    return None
                p.hooks[l] = rec
            with torch.no_grad():
                model.model(ids[None, :P].to(dev), use_cache=False)
            p.hooks.clear()
            selector.fit_input(stats, P)

    def student_hook(l):
        def hook(ctx):
            out = ctx.full_attention()
            with torch.no_grad():
                keep, _ = selector.select(l, ctx, P)
            if keep is None:
                return out
            o_t, lse_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
            if args.arm == "lora":  # M3a: Razor's window (no compensation token); q/k/v/o deltas come from the LoRA hooks
                return torch.cat([out[:, :, :P], o_t.to(out.dtype)], 2)
            o_b = banks[l].prefill_readout_masked(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_t, lse_t, ctx.scale, P,
                                                  ~keep, state_dtype=torch.bfloat16)
            return torch.cat([out[:, :, :P], o_b.to(out.dtype)], 2)
        return hook

    def set_student(on: bool):
        p.hooks.clear()
        cur.P = P if on else None
        if on:
            for l in range(L):
                p.hooks[l] = student_hook(l)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    train = long_docs(tok, "train", length=args.L, n=args.n_train_books, source="pg19")
    val = long_docs(tok, "validation", length=args.L, n=args.n_val_books, source="pg19")
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = (torch.optim.lr_scheduler.StepLR(opt, step_size=args.halve_every, gamma=0.5) if args.lr_schedule == "step"
             else torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps))
    opt_path = os.path.join(RES, "params", f"{args.tag}_ckpt_opt.pt")
    restored = False
    if args.save_optimizer and start:
        if os.path.exists(opt_path) and torch.load(opt_path, map_location="cpu")["next_step"] == start:
            ost = torch.load(opt_path, map_location="cpu")
            opt.load_state_dict(ost["opt"])
            sched.load_state_dict(ost["sched"])
            restored = True
        print(f"resume at step {start}: Adam state {'RESTORED' if restored else 'RESTARTED (no matching optimizer checkpoint)'}, "
              f"lr {sched.get_last_lr()[0] if restored else 'replayed'}", flush=True)
    g = torch.Generator().manual_seed(args.seed)
    lm = model.lm_head

    def kl_and_grad(ids, sel, backward: bool, ovr=None):
        """ovr (nostate_shufstats only): per-layer statistics of ANOTHER book that replace this book's (n, k̄, v̄)."""
        if ovr is not None:
            for l, b in banks.items():
                b.stats_override = ovr[l]
        fit_selector(ids)
        x = ids[None].to(dev)
        with torch.no_grad():
            set_student(False)
            h_t = model.model(x, use_cache=False).last_hidden_state[0, sel]
        set_student(True)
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
        set_student(False)
        if ovr is not None:
            for b in banks.values():
                b.stats_override = None
        return total

    def sample_positions(gen):  # decode positions P .. N−2 (each predicts the next token)
        return torch.randperm(args.cont - 1, generator=gen)[: args.kl_positions].add_(P).sort().values

    @torch.no_grad()
    def book_means(books):
        """M2a / M2b / M3b: per-layer, per-KV-head means over TRAIN books of this selector's evicted-set statistics
        (n, k̄ post-RoPE, v̄), from exact passes (the statistics do not depend on any trained parameter)."""
        acc = {}
        for ids in books:
            fit_selector(ids)
            set_student(False)
            for l in range(L):
                def rec(ctx, l=l):
                    keep, _ = selector.select(l, ctx, P)
                    ev = torch.zeros(H, P, dtype=torch.bool) if keep is None else ~keep
                    n_h, _, kb, vb = NoStateComp.stats(None, ctx.k_r[:, :, :P], ctx.v[:, :, :P], ev)
                    s = (n_h.cpu(), kb[0].cpu(), vb[0].cpu())
                    acc[l] = s if l not in acc else tuple(a + b for a, b in zip(acc[l], s))
                    return None
                p.hooks[l] = rec
            model.model(ids[None].to(dev), use_cache=False)
            p.hooks.clear()
        return {l: tuple(x / len(books) for x in acc[l]) for l in sorted(acc)}

    @torch.no_grad()
    def book_stats(books):
        """nostate_shufstats: per-book, per-layer evicted-set statistics (n, n >= 1, k̄, v̄) from exact passes."""
        out = []
        for ids in books:
            fit_selector(ids)
            set_student(False)
            st = {}
            for l in range(L):
                def rec(ctx, l=l):
                    keep, _ = selector.select(l, ctx, P)
                    ev = torch.zeros(H, P, dtype=torch.bool) if keep is None else ~keep
                    st[l] = tuple(x.cpu() for x in NoStateComp.stats(None, ctx.k_r[:, :, :P], ctx.v[:, :, :P], ev))
                    return None
                p.hooks[l] = rec
            model.model(ids[None].to(dev), use_cache=False)
            p.hooks.clear()
            out.append(st)
        return out

    shuf = None
    if args.arm == "nostate_shufstats":  # fixed cyclic-shift derangements (as M1), statistics cached for resumes
        sp = os.path.join(RES, "params", f"{args.tag}_bookstats.pt")
        if os.path.exists(sp):
            shuf = torch.load(sp)
        else:
            shuf = {"train": book_stats(train), "val": book_stats(val)}
            torch.save(shuf, sp)
        for split, books in (("train", train), ("val", val)):
            n_b = len(books)
            sh = int(torch.randint(1, n_b, (1,), generator=torch.Generator().manual_seed(args.seed)))
            shuf[f"perm_{split}"] = [(j + sh) % n_b for j in range(n_b)]
            assert len(shuf[split]) == n_b and all(shuf[f"perm_{split}"][j] != j for j in range(n_b))
        print(f"shuffled statistics: train shift {shuf['perm_train'][0]} of {len(train)}, val shift "
              f"{shuf['perm_val'][0]} of {len(val)}", flush=True)

    def ovr_for(split, j):
        return None if shuf is None else shuf[split][shuf[f"perm_{split}"][j]]

    if start == 0 and args.arm in ("nostate_learnedconst", "nostate_statfree"):
        consts = book_means(long_docs(tok, "train", length=args.L, n=args.const_books, source="pg19"))
        torch.save(consts, os.path.join(RES, "params", f"{args.tag}_init_consts.pt"))
        with torch.no_grad():
            for l, b in banks.items():
                n_m, k_m, v_m = (x.to(dev) for x in consts[l])
                if args.arm == "nostate_learnedconst":
                    b.init_constants(n_m, k_m, v_m)
                else:  # M3b: share constant from the mean log n; the contribution bias starts at the mean v̄
                    b.init_constants(torch.log(n_m.clamp_min(1.0)))
                    b.b2.copy_(v_m)
        print(f"constants initialised from {args.const_books} TRAIN books; layer 0 mean n per KV head "
              f"{[round(float(x)) for x in consts[0][0]]}", flush=True)

    vsel = sample_positions(torch.Generator().manual_seed(1234))
    curve, t0, mem = [], time.time(), 0.0
    n_steps = args.max_steps_probe or args.steps
    for _ in range(start):
        torch.randint(len(train), (1,), generator=g)
        sample_positions(g)
        if not restored:
            sched.step()
    for step in range(start, n_steps):
        bi = int(torch.randint(len(train), (1,), generator=g))
        ids = train[bi]
        opt.zero_grad(set_to_none=True)
        loss = kl_and_grad(ids, sample_positions(g), backward=True, ovr=ovr_for("train", bi))
        if step == start:
            n_grad = sum(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in params)
            print(f"step {step} grad: params with nonzero grad {n_grad}/{len(params)}", flush=True)
        bad = not (loss == loss and abs(loss) != float("inf")) or any(
            q.grad is not None and not bool(torch.isfinite(q.grad).all()) for q in params)
        if bad:  # fail fast: never train on through non-finite losses or gradients
            print(f"NON-FINITE loss or gradient at step {step}: STOP", flush=True)
            sys.exit(3)
        opt.step()
        sched.step()
        mem = max(mem, peak_gb(dev))
        if dev.type == "mps":
            torch.mps.empty_cache()
        if step % args.eval_every == 0 or step == n_steps - 1:
            for b in banks.values():
                b.eval()
            vk = sum(kl_and_grad(v, vsel, backward=False, ovr=ovr_for("val", j)) for j, v in enumerate(val)) / len(val)
            for b in banks.values():
                b.train()
            curve.append({"step": step, "train_kl": loss, "val_kl": vk, "s": round(time.time() - t0, 1)})
            if not args.max_steps_probe:
                for l, b in banks.items():
                    torch.save(b.state_dict(), os.path.join(RES, "params", f"{args.tag}_ckpt_L{l}_B3.pt"))
                prev = json.load(open(ck_path))["curve"] if (args.resume and os.path.exists(ck_path) and step == start) else []
                json.dump({"next_step": step + 1, "curve": prev + curve}, open(ck_path, "w"))
                if args.save_optimizer:
                    torch.save({"next_step": step + 1, "opt": opt.state_dict(), "sched": sched.state_dict()}, opt_path + ".tmp")
                    os.replace(opt_path + ".tmp", opt_path)
            print(f"step {step:4d} train_kl={loss:.4f} val_kl={vk:.4f} peak={mem:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
            if args.early_stop_step and step == args.early_stop_step and not args.max_steps_probe:
                v0 = next(c["val_kl"] for c in json.load(open(ck_path))["curve"] if c["step"] == 0)
                if vk > (1 - args.early_stop_frac) * v0:
                    print(f"DID NOT TRAIN: val_kl {vk:.4f} at step {step} vs {v0:.4f} at step 0 "
                          f"({(v0 - vk) / v0:+.1%} < {args.early_stop_frac:.0%}): STOP", flush=True)
                    sys.exit(4)
                print(f"early-stop check passed: val_kl {vk:.4f} vs {v0:.4f} at step 0 ({(v0 - vk) / v0:+.1%})", flush=True)
    out = {"config": {**vars(args), "model": MODEL_ID, "device": str(dev), "torch": torch.__version__, "P": P,
                      "bank_tokens": bank_tokens, "selector_frac": sel_frac},
           "curve": json.load(open(ck_path))["curve"] if (not args.max_steps_probe and os.path.exists(ck_path)) else curve,
           "peak_device_gb": mem, "seconds": round(time.time() - t0, 1)}
    if args.max_steps_probe:
        print(json.dumps({"peak_gb": mem, "s_per_step": out["seconds"] / max(1, n_steps - start)}))
        return
    for l, b in banks.items():
        torch.save(b.state_dict(), os.path.join(RES, "params", f"{args.tag}_L{l}_B3.pt"))
    json.dump(out, open(os.path.join(RES, f"joint_{args.tag}_B3.json"), "w"), indent=1)
    print("saved", args.tag)


if __name__ == "__main__":
    main()
