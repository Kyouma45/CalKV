"""Phase 2: layer-local attention transfer of fold mechanisms (frozen base).

For each selected layer: capture exact attention inputs on train/val documents, fit every fold variant on
    ‖o_hyb − o_full‖² / ‖o_full‖²  +  w_λ · BCE(λ̂, λ*)          (eviction region t ≥ n_sink + W only)
and report, per KV head, the fraction of the pure-eviction error each variant removes ("recovered").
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
from amtr.attention_math import decomposed_attention, exact_set_attention  # noqa: E402
from amtr.data import load_model, long_docs  # noqa: E402
from amtr.fold import FoldConfig, FoldLayer, tau_preset  # noqa: E402
from amtr.bank import BankConfig, FoldBank, bands  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402

OUT = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase2")


def variants(W: int, d: int) -> dict[str, tuple[FoldConfig, bool]]:
    """name -> (config, trainable)."""
    rel, prop, single = tau_preset("evict_rel", W), tau_preset("proposal", W), tau_preset("single", W)
    return {
        "B0_evict": (FoldConfig("evict", W), False),
        "B1_mean": (FoldConfig("mean", W), False),
        "B_zero_readout": (FoldConfig("zero", W), False),
        "B1_mean+gate": (FoldConfig("mean", W), True),
        "B1m_moment": (FoldConfig("moment", W), False),
        "B3_gdn1": (FoldConfig("gdn", W, taus=single, d_feat=d), True),
        "B3w_gdn1_3x": (FoldConfig("gdn", W, taus=single, d_feat=3 * d), True),
        "B4_gdn3_proposal": (FoldConfig("gdn", W, taus=prop, d_feat=d), True),
        "B5_gdn3_evictrel": (FoldConfig("gdn", W, taus=rel, d_feat=d), True),
        "A4_gdn3_evictrel_router": (FoldConfig("gdn", W, taus=rel, d_feat=d, fusion="router"), True),
        "A3_add3_evictrel": (FoldConfig("gdn", W, taus=rel, d_feat=d, delta=False), True),
        # ---- GDN-2 state-bank ladder (idea.md §4.4, §6) ----
        "B3": (BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=d), True),
        "B3w": (BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=3 * d), True),
        "B4": (BankConfig(W, taus=bands("free", W), tau_init=(W / 2, 2 * W, 64 * W),
                                  regimes=("moderate",) * 3, surprise_long=False, d_feat=d), True),
        "B5": (BankConfig(W, taus=bands("window_rel", W), d_feat=d), True),
        "B5_winbase": (BankConfig(W, taus=bands("window_rel", W), d_feat=d, base="window"), True),
        "B5_M2": (BankConfig(W, taus=bands("window_rel2", W), regimes=("dense", "sparse"), d_feat=d), True),
        # multi-head memory (user idea): each state split into H independent sub-heads; bytes = M·d_feat·d/H
        "B3mh2": (BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=d, sub_heads=2), True),
        "B3mh4": (BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=d, sub_heads=4), True),
        "B3mh2w": (BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=2 * d, sub_heads=2), True),
        "B3mh4w": (BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=4 * d, sub_heads=4), True),
        "B5_nosurprise": (BankConfig(W, taus=bands("window_rel", W), surprise_long=False, d_feat=d), True),
        "A_bands_abs": (BankConfig(W, taus=bands("abs", W), d_feat=d), True),
        "H4_gdn": (BankConfig(W, taus=bands("window_rel", W), op="gdn", surprise_long=False, d_feat=d), True),
        "H5_qgate": (BankConfig(W, taus=bands("window_rel", W), gate="q", d_feat=d), True),
    }


@torch.no_grad()
def capture_bytes(model, n_docs, n_layers, N):
    """fp16 q, k, v, o_X, o_full (+ fp32 lse_X, lam) per doc per layer. RoPE-rotated q/k are NOT stored."""
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    per = N * hd * 2 * (3 * c.num_attention_heads + 2 * c.num_key_value_heads) + N * c.num_attention_heads * 8
    return per * n_docs * n_layers


def capture(model, docs, layers, W, n_sink, store="same", upstream=None):
    """Per layer: list of dicts with fp16 q, k, v, o_X, o_full, fp32 lse_X, lam, and a shared (cos, sin) table.
    q_r / k_r are recomputed from (cos, sin) when needed (saves ~30% of capture memory).
    upstream (registration 2, Idea 2 (ii), sequential layer-local): {layer: fitted bank} folded during the capture
    (sinks + window W at every position + the bank, as in phase2_joint's student), so the captured layers see inputs
    from the already-compressed earlier layers; the target stays the layer's exact attention on those inputs."""
    from amtr.rope import apply_rope  # noqa: F401  (used by rotated())
    p = AttentionPatcher(model)
    data = {l: [] for l in layers}
    rope = {}

    def make(l):
        def hook(ctx):
            dec = decomposed_attention(ctx.q_r, ctx.k_r, ctx.v, W, n_sink, scale=ctx.scale)
            tgt = ctx.q.device if store == "same" else torch.device(store)
            h = lambda x: x.to(torch.float16).to(tgt)  # noqa: E731
            if "cos" not in rope:  # positions are identical across docs of the same length
                rope["cos"], rope["sin"] = ctx.cos.float(), ctx.sin.float()
            data[l].append(dict(q=h(ctx.q), k=h(ctx.k), v=h(ctx.v), o_X=h(dec.o_X), o_full=h(dec.o_full),
                                lse_X=dec.lse_X.to(tgt), lam=dec.lam.to(tgt), cos=rope["cos"].to(tgt), sin=rope["sin"].to(tgt)))
            del dec
            return None
        return hook

    for lu, bank in (upstream or {}).items():
        def fold(ctx, bank=bank):
            o_X, lse_X = exact_set_attention(ctx.q_r, ctx.k_r, ctx.v, W, n_sink, scale=ctx.scale)
            return bank(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_X, lse_X, ctx.scale)[0]
        p.hooks[lu] = fold
    for l in layers:
        p.hooks[l] = make(l)
    for ids in docs:
        with torch.no_grad():
            model(ids[None].to(model.device), use_cache=False, logits_to_keep=1)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    p.remove()
    return data


RUN_DEVICE = None  # set in main(); captured examples are moved here per step when stored in host RAM


def on_device(ex):
    if RUN_DEVICE is None or ex["q"].device == RUN_DEVICE:
        return ex
    return {k: v.to(RUN_DEVICE, non_blocking=True) for k, v in ex.items()}


def rotated(ex):
    """(q_r, k_r) in fp32, recomputed from the stored pre-RoPE q, k and the shared (cos, sin)."""
    from amtr.rope import apply_rope
    return apply_rope(ex["q"].float(), ex["cos"], ex["sin"]), apply_rope(ex["k"].float(), ex["cos"], ex["sin"])


def run_fold(fold, ex, scale):
    """-> (o, lam, aux); FoldLayer (v1) has no aux."""
    ex = on_device(ex)
    f = lambda x: x.float()  # noqa: E731
    q_r, k_r = rotated(ex)
    out = fold(f(ex["q"]), f(ex["k"]), f(ex["v"]), q_r, k_r, f(ex["o_X"]), ex["lse_X"], scale)
    return out if len(out) == 3 else (*out, {})


def loss_fn(o, lam, ex, s0, w_lam, aux=None, l1=0.0):
    ex = on_device(ex)
    tgt = ex["o_full"].float()[:, :, s0:]
    mse = (o[:, :, s0:] - tgt).square().sum() / tgt.square().sum()
    lam_t = ex["lam"][:, :, s0:].clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(lam[:, :, s0:].clamp(1e-6, 1 - 1e-6), lam_t)
    reg = l1 * aux["l1"] if aux and "l1" in aux else 0.0
    return mse + w_lam * bce + reg, mse


EXTRAS = (64, 128, 192, 256, 385)


@torch.no_grad()
def evaluate(fold, val, scale, s0, n_kv, W=512, n_sink=4, eq_extra=385, own_extra=None):
    """recovered* = 1 − err_fold/err_drop (plain drop at W); r_eq* = 1 − err_fold/err_drop_eq (window W + eq_extra,
    the equal-byte drop baseline for an M=3 fp32 bank; idea.md H1a)."""
    err = num_evict = num_eq = den = lam_err = 0.0
    extras = sorted(set(EXTRAS) | ({int(round(x)) for x in own_extra} if own_extra else set()))
    num_x = {x: 0.0 for x in extras}
    mon = []
    for ex in val:
        ex = on_device(ex)
        o, lam, aux = run_fold(fold, ex, scale)
        mon.append(aux)
        tgt = ex["o_full"].float()[:, :, s0:]
        err = err + (o[:, :, s0:] - tgt).square().sum((0, 2, 3))
        num_evict = num_evict + (ex["o_X"].float()[:, :, s0:] - tgt).square().sum((0, 2, 3))
        q_r, k_r = rotated(ex)
        for x in extras:
            o_x, _ = exact_set_attention(q_r, k_r, ex["v"].float(), W + x, n_sink, scale)
            num_x[x] = num_x[x] + (o_x[:, :, s0:] - tgt).square().sum((0, 2, 3))
        num_eq = num_x[eq_extra] if eq_extra in num_x else num_eq
        den = den + tgt.square().sum((0, 2, 3))
        lam_err = lam_err + (lam[:, :, s0:] - ex["lam"][:, :, s0:]).abs().mean((0, 2))
    G = err.shape[0] // n_kv
    kv = lambda x: x.view(n_kv, G).sum(-1)  # noqa: E731
    return {
        "rel_err_q": (err / den).tolist(),
        "rel_err_evict_q": (num_evict / den).tolist(),
        "recovered_kv": (1 - kv(err) / kv(num_evict)).tolist(),
        "recovered_layer": float(1 - err.sum() / num_evict.sum()),
        "r_eq_kv": (1 - kv(err) / kv(num_eq)).tolist(),
        "r_eq_layer": float(1 - err.sum() / num_eq.sum()),
        "r_vs_extra": {str(x): float(1 - err.sum() / num_x[x].sum()) for x in extras},
        **({"r_own_fp32": float(1 - err.sum() / num_x[int(round(own_extra[0]))].sum()),
            "r_own_bf16": float(1 - err.sum() / num_x[int(round(own_extra[1]))].sum()),
            "r_own_fp32_kv": (1 - kv(err) / kv(num_x[int(round(own_extra[0]))])).tolist(),
            "r_own_bf16_kv": (1 - kv(err) / kv(num_x[int(round(own_extra[1]))])).tolist(),
            "own_extra_tokens": list(own_extra)} if own_extra else {}),
        "rel_err_layer": float(err.sum() / den.sum()),
        "lam_mae": float((lam_err / len(val)).mean()),
        **({"router_mean": torch.stack([a["router_mean"] for a in mon]).mean(0).tolist(),
            "router_entropy": float(torch.stack([a["router_entropy"] for a in mon]).mean()),
            "one_minus_lam_hat": float(torch.stack([a["one_minus_lam"] for a in mon]).mean()),
            "write_long": float(torch.stack([a["l1"] for a in mon]).mean())} if mon and mon[0] else {}),
    }


def grouped_step(fold, ex, scale, s0, w_lam, n_groups):
    """One step's loss accumulated over KV-head groups (exact: banks of different KV heads are independent).
    Calls backward per group; returns the total loss and MSE as floats."""
    ex = on_device(ex)
    n_kv = fold.n_kv
    hq = fold.n_q
    den = ex["o_full"].float()[:, :, s0:].square().sum()
    lam_all = ex["lam"][:, :, s0:].clamp(1e-6, 1 - 1e-6)
    tot = mse_tot = 0.0
    for grp in torch.arange(n_kv).chunk(n_groups):
        grp = grp.to(ex["q"].device)
        q_r, k_r = rotated(ex)
        f = lambda x: x.float()  # noqa: E731
        o, lam, aux = fold(f(ex["q"]), f(ex["k"]), f(ex["v"]), q_r, k_r, f(ex["o_X"]), ex["lse_X"], scale, kv=grp)
        qi = fold._q_index(grp)
        mse = (o[:, :, s0:] - ex["o_full"].float()[:, qi, s0:]).square().sum() / den
        bce = F.binary_cross_entropy(lam[:, :, s0:].clamp(1e-6, 1 - 1e-6), lam_all[:, qi]) * (len(qi) / hq)
        reg = getattr(fold.cfg, "l1_long", 0.0) * aux["l1"] * (len(grp) / n_kv) if "l1" in aux else 0.0
        loss = mse + w_lam * bce + reg
        loss.backward()
        tot += float(loss)
        mse_tot += float(mse)
    return tot, mse_tot


def train(fold, train_data, scale, s0, steps, w_lam, lr_phi=1e-3, lr_rest=1e-2, log_every=50, val=None, curve=None,
          head_groups=1):
    phi = [p for n, p in fold.named_parameters() if n.startswith("phi")]
    rest = [p for n, p in fold.named_parameters() if not n.startswith("phi")]
    opt = torch.optim.Adam([{"params": phi, "lr": lr_phi}, {"params": rest, "lr": lr_rest}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(torch.initial_seed())  # follows --seed (set before each adapter)
    for step in range(steps):
        ex = train_data[int(torch.randint(len(train_data), (1,), generator=g))]
        opt.zero_grad()
        if head_groups > 1 and isinstance(fold, FoldBank):
            loss_v, mse_v = grouped_step(fold, ex, scale, s0, w_lam, head_groups)
        else:
            o, lam, aux = run_fold(fold, ex, scale)
            loss, mse = loss_fn(o, lam, ex, s0, w_lam, aux, getattr(fold.cfg, "l1_long", 0.0))
            loss.backward()
            loss_v, mse_v = float(loss), float(mse)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            vmse = None
            if val is not None:
                with torch.no_grad():
                    vm = [loss_fn(*run_fold(fold, ex, scale)[:2], ex, s0, 0.0)[1].item() for ex in val[:2]]
                vmse = sum(vm) / len(vm)
                if curve is not None:
                    curve.append({"step": step, "train_mse": mse_v, "val_mse": vmse})
            print(f"      step {step:4d} loss={loss_v:.4f} mse={mse_v:.4f}"
                  + (f" val_mse={vmse:.4f}" if vmse is not None else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,8,13,18,23,27")
    ap.add_argument("--variants", default="all")
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--n_train", type=int, default=12)
    ap.add_argument("--n_val", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--w_lam", type=float, default=0.1)
    ap.add_argument("--lr_phi", type=float, default=1e-3)
    ap.add_argument("--lr_rest", type=float, default=1e-2)
    ap.add_argument("--group", type=int, default=3, help="layers captured at once (memory)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--source", default="wikitext", help="wikitext | pg19")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--max_capture_gb", type=float, default=8.0)
    ap.add_argument("--head_groups", type=int, default=1, help="accumulate each step over this many KV-head groups "
                    "(exact; divides peak training memory; use 2-4 at 8K on 32 GB, 4-8 on 8 GB GPUs)")
    ap.add_argument("--seed", type=int, default=0, help="adapter init / data-order seed (multi-seed runs)")
    ap.add_argument("--capture_store", default="same", help="'same' (accelerator) or 'cpu' (host RAM; small-VRAM GPUs)")
    ap.add_argument("--offload_model", action="store_true", help="move the base model to CPU while fold adapters train")
    ap.add_argument("--rescore", action="store_true", help="re-evaluate existing result keys (e.g. to add r_eq)")
    ap.add_argument("--sequential", action="store_true", help="registration 2 Idea 2 (ii): fit the layers in increasing "
                    "order, each on inputs from the earlier layers already folded with this run's fitted banks")
    args = ap.parse_args()
    os.makedirs(f"{OUT}/params", exist_ok=True)
    res_path = f"{OUT}/layer_local_{args.tag}.json"
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    model, tok = load_model()
    cfg_m = model.config
    n_q, n_kv, d = cfg_m.num_attention_heads, cfg_m.num_key_value_heads, cfg_m.head_dim
    scale = d ** -0.5
    s0 = args.n_sink + args.W
    train_docs = long_docs(tok, "train", length=args.L, n=args.n_train, source=args.source)
    val_docs = long_docs(tok, "validation", length=args.L, n=args.n_val, source=args.source)
    curves = {}
    vs = variants(args.W, d)
    names = list(vs) if args.variants == "all" else args.variants.split(",")
    layers = [int(x) for x in args.layers.split(",")]
    if args.sequential:
        assert args.group == 1 and len(names) == 1 and isinstance(vs[names[0]][0], BankConfig), \
            "--sequential: --group 1 and one bank variant"
        layers = sorted(layers)

    need = 0 if args.capture_store == "cpu" else capture_bytes(model, args.n_train + args.n_val, args.group, args.L)
    print(f"capture estimate: {need / 2**30:.1f} GB per group of {args.group} layer(s)", flush=True)
    if need > args.max_capture_gb * 2**30:
        raise SystemExit(f"capture would need {need / 2**30:.1f} GB > --max_capture_gb {args.max_capture_gb}; "
                         "reduce --n_train / --group / --L (one MPS job at a time; this machine has 32 GB)")
    def needs_work(key):
        """Train / evaluate if missing; with --rescore, re-evaluate results lacking newer metrics (r_eq, per-head r_own)."""
        if key not in results:
            return True
        r = results[key]
        return args.rescore and ("r_eq_layer" not in r or ("r_own_fp32" in r and "r_own_fp32_kv" not in r))

    for gi in range(0, len(layers), args.group):
        group = layers[gi : gi + args.group]
        if all(not needs_work(f"{l}/{n}" + (f"/s{args.seed}" if args.seed else "")) for l in group for n in names):
            continue
        t0 = time.time()
        global RUN_DEVICE
        RUN_DEVICE = torch.device(model.device) if args.capture_store != "same" else None
        dev0 = model.device
        if args.offload_model and next(model.parameters()).device.type == "cpu":
            model.to(dev0 if RUN_DEVICE is None else RUN_DEVICE)
        upstream = None
        if args.sequential:  # the earlier layers, folded with the banks this run already fitted
            upstream = {}
            for lu in layers[:gi]:
                cfg_u, _ = vs[names[0]]
                cfg_u.n_sink = args.n_sink
                bu = FoldBank(cfg_u, n_q, n_kv, d)
                bu.load_state_dict(torch.load(f"{OUT}/params/{args.tag}_L{lu}_{names[0]}" + (f"_s{args.seed}" if args.seed else "")
                                              + ".pt", map_location="cpu"))
                upstream[lu] = bu.to(model.device).eval()
            print(f"sequential: layer {group[0]} captured with layers {sorted(upstream)} folded", flush=True)
        tr = capture(model, train_docs, group, args.W, args.n_sink, store=args.capture_store, upstream=upstream)
        va = capture(model, val_docs, group, args.W, args.n_sink, store=args.capture_store, upstream=upstream)
        if args.offload_model:  # training reads only the captured tensors
            RUN_DEVICE = RUN_DEVICE or torch.device(dev0)
            model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"captured layers {group} ({time.time() - t0:.0f}s)", flush=True)
        for l in group:
            for name in names:
                key = f"{l}/{name}" + (f"/s{args.seed}" if args.seed else "")
                if not needs_work(key):
                    continue
                cfg, trainable = vs[name]
                cfg.n_sink = args.n_sink
                torch.manual_seed(args.seed)
                acc = RUN_DEVICE or model.device  # accelerator even when the base model is offloaded
                fold = (FoldBank if isinstance(cfg, BankConfig) else FoldLayer)(cfg, n_q, n_kv, d).to(acc)
                t1 = time.time()
                ppath = f"{OUT}/params/{args.tag}_L{l}_{name}" + (f"_s{args.seed}" if args.seed else "") + ".pt"
                if trainable and os.path.exists(ppath):  # resume / re-score without retraining
                    fold.load_state_dict(torch.load(ppath, map_location=acc))
                elif trainable:
                    print(f"  layer {l} {name}: training", flush=True)
                    curves[key] = []
                    train(fold, tr[l], scale, s0, args.steps, args.w_lam, args.lr_phi, args.lr_rest,
                          log_every=args.eval_every, val=va[l], curve=curves[key], head_groups=args.head_groups)
                    torch.save(fold.state_dict(), ppath)
                own = ((cfg.bank_tokens_per_kv_head(d, 4), cfg.bank_tokens_per_kv_head(d, 2)) if isinstance(cfg, BankConfig)
                       else (cfg.state_floats_per_kv_head(d) / d, cfg.state_floats_per_kv_head(d) / (2 * d)) if cfg.kind != "evict" else None)
                r = evaluate(fold, va[l], scale, s0, n_kv, args.W, args.n_sink, own_extra=own)
                if trainable and curves.get(key):
                    r["learning_curve"] = curves[key]
                r["train_s"] = time.time() - t1
                r["config"] = {"L": args.L, "W": args.W, "n_sink": args.n_sink, "source": args.source, "steps": args.steps,
                               "n_train": args.n_train, "n_val": args.n_val, "lr_rest": args.lr_rest,
                               "device": str(acc), "torch": torch.__version__, "seed": args.seed,
                               "head_groups": args.head_groups}
                r["n_params"] = sum(p.numel() for p in fold.parameters()) if trainable else 0
                r["bank_tokens_per_kv_head"] = (cfg.bank_tokens_per_kv_head(d) if isinstance(cfg, BankConfig)
                                                else cfg.state_floats_per_kv_head(d) * 4 / (4 * d))
                results[key] = r
                extra = (f" router={[round(x, 2) for x in r['router_mean']]} 1-lam^={r['one_minus_lam_hat']:.3f}"
                         if "router_mean" in r else "")
                print(f"  layer {l:2d} {name:26s} recovered={r['recovered_layer']:+.3f} r_eq={r['r_eq_layer']:+.3f}{(' r_own=' + format(r['r_own_fp32'], '+.3f') + '/' + format(r['r_own_bf16'], '+.3f')) if 'r_own_fp32' in r else ''} rel_err={r['rel_err_layer']:.4f} "
                      f"lam_mae={r['lam_mae']:.3f} ({r['train_s']:.0f}s){extra}", flush=True)
                json.dump(results, open(res_path, "w"), indent=1)
        del tr, va
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None


if __name__ == "__main__":
    main()
