"""G2 (PLAN, VALIDATION only): cross-layer transfer (arm ii) vs keep-in-place (arm i) at equal bytes (amtr/g2.py).

Same recipe and protocol as v2 Step 2 (scripts/v2_step2_joint.py): PG-19 TRAIN books of L tokens, prompt P = L − cont,
compression at P; donors 8 and 14 fold (sinks + last W = 256 prompt tokens + a fresh B3 bf16 bank), all other layers exact.
Arm i keeps each donor head's top-m (m = 64) evicted tokens exact; arm ii folds them and transfers their donor (k, v)
through learned per-head linear maps to recipients 9 and 15 (m extra slots, shared softmax). Banks (and maps) train
jointly on KL(full ‖ compressed) at decode positions (Adam 3e-4, cosine, 200 steps, val KL every 25, plateau rule via
scripts/train_task.sh).

    scripts/train_task.sh results/phase2/joint_g2_i_B3.json python3 -u scripts/g2_train.py --arm i --tag g2_i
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
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.g2 import G2Transfer, TransferMap  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.policies import masked_attention  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")
DONORS = {8: 9, 14: 15}


def peak_gb(dev) -> float:
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def build(arm: str, n_q: int, n_kv: int, d: int, n_sink: int, W: int, m: int, obs: int):
    """Fresh donor banks (+ zero maps for arm ii) and the G2 policy. Returns (policy, {name: module})."""
    sys.argv = sys.argv[:1]
    from phase2_layer import variants  # noqa: E402
    bcfg, _ = variants(256, d)["B3"]
    bcfg.n_sink = n_sink
    banks = {l: FoldBank(bcfg, n_q, n_kv, d) for l in DONORS}
    maps = {r: TransferMap(n_kv, d) for r in DONORS.values()} if arm == "ii" else None
    pol = G2Transfer(DONORS, banks, maps, arm, W=W, n_sink=n_sink, m=m, obs=obs,
                     bank_tokens=bcfg.bank_tokens_per_kv_head(d, 2))
    mods = {f"L{l}_B3": b for l, b in banks.items()}
    if maps:
        mods.update({f"map_L{r}": mp for r, mp in maps.items()})
    return pol, mods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["i", "ii"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--cont", type=int, default=1024, help="decode tokens after the prompt (P = L − cont)")
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--obs", type=int, default=32)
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
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    model, tok = load_model()
    dev = model.device
    p = AttentionPatcher(model)
    AttentionPatcher.chunked_grad_attention = True
    P = args.L - args.cont
    pol, mods = build(args.arm, p.n_q, p.n_kv, p.head_dim, args.n_sink, args.W, args.m, args.obs)

    ck_path = os.path.join(RES, f"joint_{args.tag}_B3.ckpt.json")
    start = 0
    if args.resume and os.path.exists(ck_path):
        start = json.load(open(ck_path))["next_step"]
        if start >= (args.max_steps_probe or args.steps) and os.path.exists(os.path.join(RES, f"joint_{args.tag}_B3.json")):
            print(f"{args.tag}: already complete", flush=True)
            return
    for name, mod in mods.items():
        if start:
            mod.load_state_dict(torch.load(os.path.join(RES, "params", f"{args.tag}_ckpt_{name}.pt"), map_location="cpu"))
        mod.to(dev).train()
    params = [q for mod in mods.values() for q in mod.parameters()]
    for q in params:
        q.requires_grad_(True)
    hooked = sorted(set(DONORS) | (set(DONORS.values()) if args.arm == "ii" else set()))

    def student_hook(l):
        def hook(ctx):
            out = ctx.full_attention()
            keep, _ = pol.select(l, ctx, P)
            if keep is None:
                return out
            o_t, lse_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
            o_b = pol.readout(l, ctx, keep, o_t, lse_t, P)
            return torch.cat([out[:, :, :P], o_b.to(out.dtype)], 2)
        return hook

    def set_student(on: bool):
        p.hooks.clear()
        pol.stash.clear()
        if on:
            for l in hooked:
                p.hooks[l] = student_hook(l)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    train = long_docs(tok, "train", length=args.L, n=args.n_train_books, source="pg19")
    val = long_docs(tok, "validation", length=args.L, n=args.n_val_books, source="pg19")
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    g = torch.Generator().manual_seed(args.seed)
    lm = model.lm_head

    def kl_and_grad(ids, sel, backward: bool):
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
        return total

    def sample_positions(gen):  # decode positions P .. N−2 (each predicts the next token)
        return torch.randperm(args.cont - 1, generator=gen)[: args.kl_positions].add_(P).sort().values

    vsel = sample_positions(torch.Generator().manual_seed(1234))
    curve, t0, mem = [], time.time(), 0.0
    n_steps = args.max_steps_probe or args.steps
    for _ in range(start):
        torch.randint(len(train), (1,), generator=g)
        sample_positions(g)
        sched.step()
    if start == 0:  # step-0 reference: val KL of the configuration at init
        with torch.no_grad():
            for mod in mods.values():
                mod.eval()
            v0 = sum(kl_and_grad(v, vsel, backward=False) for v in val) / len(val)
            for mod in mods.values():
                mod.train()
        print(f"init val_kl={v0:.5f} slot_mass={pol.slot_mass}", flush=True)
    for step in range(start, n_steps):
        ids = train[int(torch.randint(len(train), (1,), generator=g))]
        opt.zero_grad(set_to_none=True)
        loss = kl_and_grad(ids, sample_positions(g), backward=True)
        if step == start:
            n_grad = {name: sum(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in mod.parameters())
                      for name, mod in mods.items()}
            g_max = {name: max(float(q.grad.abs().max()) if q.grad is not None else 0.0 for q in mod.parameters())
                     for name, mod in mods.items()}
            print(f"step {step} grad: params with nonzero grad per module {n_grad}; max |grad| {g_max}", flush=True)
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
            for mod in mods.values():
                mod.eval()
            vks, sms = [], []
            with torch.no_grad():
                for v in val:
                    vks.append(kl_and_grad(v, vsel, backward=False))
                    sms.append(dict(pol.slot_mass))
            vk = sum(vks) / len(vks)
            sm = {k: sum(d_[k] for d_ in sms) / len(sms) for k in sms[0]} if sms[0] else {}
            for mod in mods.values():
                mod.train()
            curve.append({"step": step, "train_kl": loss, "val_kl": vk, "s": round(time.time() - t0, 1), "slot_mass": sm})
            if not args.max_steps_probe:
                for name, mod in mods.items():
                    torch.save(mod.state_dict(), os.path.join(RES, "params", f"{args.tag}_ckpt_{name}.pt"))
                prev = json.load(open(ck_path))["curve"] if (args.resume and os.path.exists(ck_path) and step == start) else []
                json.dump({"next_step": step + 1, "curve": prev + curve}, open(ck_path, "w"))
            print(f"step {step:4d} train_kl={loss:.4f} val_kl={vk:.4f} peak={mem:.1f}GB ({time.time() - t0:.0f}s)"
                  + (f" slot_mass={ {k: round(v, 6) for k, v in sm.items()} }" if sm else ""), flush=True)
    out = {"config": {**vars(args), "model": MODEL_ID, "device": str(dev), "torch": torch.__version__, "P": P,
                      "donors": DONORS, "bank_tokens": pol.bank_tokens},
           "curve": json.load(open(ck_path))["curve"] if (not args.max_steps_probe and os.path.exists(ck_path)) else curve,
           "peak_device_gb": mem, "seconds": round(time.time() - t0, 1)}
    if args.max_steps_probe:
        print(json.dumps({"peak_gb": mem, "s_per_step": out["seconds"] / max(1, n_steps - start)}))
        return
    for name, mod in mods.items():
        torch.save(mod.state_dict(), os.path.join(RES, "params", f"{args.tag}_{name}.pt"))
    json.dump(out, open(os.path.join(RES, f"joint_{args.tag}_B3.json"), "w"), indent=1)
    print("saved", args.tag)


if __name__ == "__main__":
    main()
