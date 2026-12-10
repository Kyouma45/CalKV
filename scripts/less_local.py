"""LESS fitted layer by layer AS PUBLISHED (registration 2, OSF b5ewd, Idea 2 (i); our reimplementation, amtr/less.py).

Each layer's kernels are fitted independently on that layer's inputs from the EXACT model (one exact forward per book
feeds all 28 layers; the compressed output never propagates). Loss (paper Sec. 4): ℓ2 (MSE) between o_proj(LESS
attention output) and o_proj(the original attention output), here at the decode positions [P, N), where our protocol
compresses. Paper hyperparameters: Adam, lr 1e-3 halved every 10 epochs, 40 epochs, batch 2, dropout 0.3, ψ scalars
1e-4. Our eviction setting: RazorAttention @15% whose window pays for the state (4 bf16 tokens per KV head, R = 8), no
compensation token. Data: the same PG-19 TRAIN books (128 at 8K) as our joint recipe; validation loss on 2 VAL books.
The jointly calibrated counterpart is `v2_step2_joint.py --arm less` (same module, same memory, our recipe).

    python3 -u scripts/less_local.py --tag v2r2_lesslocal_razor15 --resume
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
from amtr.competitors import RazorWindow  # noqa: E402
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.less import LESSState  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.policies import masked_attention  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")
ap = argparse.ArgumentParser()
ap.add_argument("--frac", type=float, default=0.15)
ap.add_argument("--tag", default="v2r2_lesslocal_razor15")
ap.add_argument("--razor_heads", default="results/eval/razor_heads_Qwen3-0.6B-Base_ind9.json")
ap.add_argument("--L", type=int, default=8192)
ap.add_argument("--cont", type=int, default=1024)
ap.add_argument("--n_sink", type=int, default=4)
ap.add_argument("--state_tokens", type=int, default=4, help="R x D bf16 state = 4 KV tokens at R = 8 (paper)")
ap.add_argument("--n_train_books", type=int, default=128)
ap.add_argument("--n_val_books", type=int, default=2)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--halve_every", type=int, default=10, help="epochs")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--max_steps_probe", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)

model, tok = load_model()
dev = model.device
for q in model.parameters():
    q.requires_grad_(False)
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
P = args.L - args.cont
prot = torch.tensor(json.load(open(os.path.join(ROOT, args.razor_heads)))["protected"]).bool()
selector = RazorWindow(prot, args.frac, shrink=args.state_tokens, n_sink=args.n_sink)
ck_path = os.path.join(RES, f"less_{args.tag}.ckpt.json")
start_ep, curve = 0, []
if args.resume and os.path.exists(ck_path):
    ck = json.load(open(ck_path))
    start_ep, curve = ck["next_epoch"], ck["curve"]
    if start_ep >= args.epochs and os.path.exists(os.path.join(RES, f"less_{args.tag}.json")):
        print(f"{args.tag}: already complete", flush=True)
        sys.exit(0)
mods = {}
for l in range(L):
    m = LESSState(p.n_q, H, d)
    if start_ep:
        m.load_state_dict(torch.load(os.path.join(RES, "params", f"{args.tag}_ckpt_L{l}_B3.pt"), map_location="cpu"))
    mods[l] = m.to(dev).train()
params = [q for m in mods.values() for q in m.parameters()]
print(f"LESS layer-local: {sum(q.numel() for q in mods[0].parameters()):,} parameters per layer", flush=True)
train = long_docs(tok, "train", length=args.L, n=args.n_train_books, source="pg19")
val = long_docs(tok, "validation", length=args.L, n=args.n_val_books, source="pg19")
spe = len(train) // args.batch  # steps per epoch
opt = torch.optim.Adam(params, lr=args.lr)  # resume restarts Adam (as every resume in this project)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.halve_every * spe, gamma=0.5)
for _ in range(start_ep * spe):
    sched.step()
losses: dict[int, float] = {}
mode = {"train": True}


def hook(l):
    def h(ctx):
        out = ctx.full_attention()
        keep, _ = selector.select(l, ctx, P)
        if keep is None:
            return out
        o_t, lse_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
        attn = model.model.layers[l].self_attn
        B, Hq, T, _ = o_t.shape
        with torch.enable_grad():
            o_l = mods[l].prefill_readout_masked(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_t, lse_t, ctx.scale, P, ~keep,
                                                 state_dtype=torch.bfloat16)
            y = attn.o_proj(o_l.to(out.dtype).transpose(1, 2).reshape(B, T, -1)).float()
            tgt = attn.o_proj(out[:, :, P:].transpose(1, 2).reshape(B, T, -1)).float()
            loss = F.mse_loss(y, tgt)
            if mode["train"]:
                (loss / args.batch).backward()
        losses[l] = losses.get(l, 0.0) + float(loss)
        return out  # layer-local: every layer sees the exact model's inputs
    return h


def run_book(ids):
    selector.fit_budget(P, L, H)
    p.hooks.clear()
    for l in range(L):
        p.hooks[l] = hook(l)
    with torch.no_grad():
        model.model(ids[None].to(dev), use_cache=False)
    p.hooks.clear()


def val_loss():
    mode["train"] = False
    for m in mods.values():
        m.eval()
    losses.clear()
    for v in val:
        run_book(v)
    for m in mods.values():
        m.train()
    mode["train"] = True
    return sum(losses.values()) / (len(val) * L)


t0, step = time.time(), start_ep * spe
if start_ep == 0 and not args.max_steps_probe:
    curve.append({"epoch": 0, "step": 0, "val_loss": val_loss(), "s": 0.0})
    print(f"epoch 0 val_loss={curve[-1]['val_loss']:.6f}", flush=True)
for ep in range(start_ep, args.epochs):
    perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed * 1000 + ep))
    ep_loss = 0.0
    for b in range(spe):
        opt.zero_grad(set_to_none=True)
        losses.clear()
        for i in perm[b * args.batch:(b + 1) * args.batch]:
            run_book(train[int(i)])
        tl = sum(losses.values()) / (args.batch * L)
        if step == start_ep * spe:
            n_grad = sum(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in params)
            print(f"step {step} loss={tl:.6f} params with nonzero grad {n_grad}/{len(params)}", flush=True)
        if not (tl == tl and abs(tl) != float("inf")) or any(q.grad is not None and not bool(torch.isfinite(q.grad).all())
                                                             for q in params):
            print(f"NON-FINITE loss or gradient at step {step}: STOP", flush=True)
            sys.exit(3)
        opt.step()
        sched.step()
        if dev.type == "mps":
            torch.mps.empty_cache()
        ep_loss += tl
        step += 1
        if args.max_steps_probe and step - start_ep * spe >= args.max_steps_probe:
            print(json.dumps({"probe_steps": args.max_steps_probe, "last_loss": tl, "lr": sched.get_last_lr()[0],
                              "s_per_step": round((time.time() - t0) / args.max_steps_probe, 1),
                              "val_loss": val_loss()}), flush=True)
            sys.exit(0)
    vl = val_loss()
    curve.append({"epoch": ep + 1, "step": step, "train_loss": ep_loss / spe, "val_loss": vl, "lr": sched.get_last_lr()[0],
                  "s": round(time.time() - t0, 1)})
    for l, m in mods.items():
        torch.save(m.state_dict(), os.path.join(RES, "params", f"{args.tag}_ckpt_L{l}_B3.pt"))
    json.dump({"next_epoch": ep + 1, "curve": curve}, open(ck_path, "w"))
    print(f"epoch {ep + 1:3d} train_loss={ep_loss / spe:.6f} val_loss={vl:.6f} ({time.time() - t0:.0f}s)", flush=True)
for l, m in mods.items():
    torch.save(m.state_dict(), os.path.join(RES, "params", f"{args.tag}_L{l}_B3.pt"))
json.dump({"config": {**vars(args), "model": MODEL_ID, "device": str(dev), "torch": torch.__version__, "P": P},
           "curve": curve, "seconds": round(time.time() - t0, 1)}, open(os.path.join(RES, f"less_{args.tag}.json"), "w"),
          indent=1)
print("saved", args.tag)
