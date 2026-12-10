"""Registration 5 §3 (filed zcb89; reported analysis): kept versus evicted evidence.

Per PG-19 TEST document (task `pg19`, docs 0..n-1, L 8192, P = L - 1024) and per key token t (the cached LongPPL mask of
the main evaluation, key_W 256):
  m_t  = the full model's attention at the query position predicting t, over the prompt positions after the 4 sinks
         ([4, P); the scored continuation is not part of the prompt), summed over all layers and query heads (each mapped
         to its KV head's keep mask), as the fraction falling on positions the BASE method keeps for that KV head
         (always-kept positions -- Razor's recent window and protected heads, CAKE's observation window -- count as kept).
         Computed from the full model and the keep mask only, before any CalKV output is read.
  gain = NLL(t | base) - NLL(t | base + CalKV), the eval_suite paths (base: RazorAttention / CAKE; + CalKV: SelectBank).
Primary: terciles of m_t (boundaries = the 1/3 and 2/3 quantiles over all key tokens of the setting; a token exactly
on a boundary goes to the UPPER tercile, np.digitize with right=False), mean gain per tercile, top - bottom with a
bootstrap over documents (10k). Secondary: Spearman rho(m_t, gain); mean m_t.

    AMTR_MODEL=Qwen/Qwen3-8B-Base python3 scripts/evidence_split.py --setting razor --frac 0.25 --calkv_tag 8b_calkv25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from amtr.competitors import CAKE, RazorAttention, RazorWindow, SelectAllocation, SelectBank  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE, score  # noqa: E402
from eval_suite import key_tokens, tail_logits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--setting", required=True, choices=["razor", "cake"])
ap.add_argument("--frac", type=float, required=True)
ap.add_argument("--calkv_tag", required=True)
ap.add_argument("--n_docs", type=int, default=20)
ap.add_argument("--L", type=int, default=8192)
ap.add_argument("--key_W", type=int, default=256)
ap.add_argument("--n_sink", type=int, default=4)
ap.add_argument("--boot", type=int, default=10000)
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
OUT = os.path.join(RES, "eval")
MID = MODEL_ID.split("/")[-1]
model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
prot = torch.tensor(json.load(open(os.path.join(OUT, f"razor_heads_{MID}_ind9.json")))["protected"]).bool()
banks = {}
for l in range(L):
    m = NoStateComp(p.n_q, H, d)
    m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.calkv_tag}_L{l}_B3.pt"), map_location="cpu"))
    banks[l] = m.to(model.device).eval()


def base_policy():  # as eval_suite (--method razor --razor_frac 0.1 / --method cake --tau1 2 --tau2 1.5)
    if args.setting == "razor":
        return RazorAttention(prot, 256, n_sink=args.n_sink, frac=args.frac)
    return CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=args.frac)


def calkv_policy():  # as eval_suite --plugin nostate
    if args.setting == "razor":
        return SelectBank(RazorWindow(prot, args.frac, shrink=1, n_sink=args.n_sink), banks, args.frac, 1.0, reduce_frac=False)
    return SelectBank(CAKE(0, obs=32, tau1=2.0, tau2=1.5, kernel=5, frac=args.frac), banks, args.frac, 1.0)


@torch.no_grad()
def tok_logp(pol, ex):
    alloc = SelectAllocation(p, pol)
    alloc.prepare(model, ex.input_ids, ex.prefill_end)
    lp = score(tail_logits(model, ex), ex)["tok_logp"].float().cpu()
    p.hooks.clear()
    return lp


@torch.no_grad()
def evidence_share(ex, qpos):
    """m_t for query positions qpos (each predicts the next token), from the full model + the base keep mask."""
    P = ex.prefill_end
    pol = base_policy()
    alloc = SelectAllocation(p, pol)
    alloc.prepare(model, ex.input_ids, P)  # budgets (and CAKE's layer statistics), as in the evaluation
    p.hooks.clear()
    num = torch.zeros(len(qpos), dtype=torch.float64)
    den = torch.zeros(len(qpos), dtype=torch.float64)
    qp = torch.tensor(qpos, device=model.device)

    def make(l):
        def hook(ctx):
            keep, _ = pol.select(l, ctx, P)  # (Hkv, P) or None (every prompt position kept)
            Hq, Hkv = ctx.q_r.shape[1], ctx.k_r.shape[1]
            G = Hq // Hkv
            q = ctx.q_r[0, :, qp].float()  # (Hq, nq, d)
            k = ctx.k_r[0].float()  # (Hkv, N, d)
            s = torch.einsum("hgqd,hkd->hgqk", q.view(Hkv, G, len(qpos), -1), k) * ctx.scale
            s = s.masked_fill(torch.arange(k.shape[1], device=k.device)[None, :] > qp[:, None], float("-inf"))
            a = torch.softmax(s, -1)[..., args.n_sink:P]  # (Hkv, G, nq, P - 4): the full model's attention on the prompt
            kept = torch.ones(Hkv, P, dtype=torch.bool, device=a.device) if keep is None else keep.to(a.device)
            num.add_((a * kept[:, None, None, args.n_sink:P]).sum((0, 1, 3)).double().cpu())
            den.add_(a.sum((0, 1, 3)).double().cpu())
            return None  # exact attention: the full model
        return hook

    for l in range(L):
        p.hooks[l] = make(l)
    model(ex.input_ids[None].to(model.device), use_cache=False, logits_to_keep=1)
    p.hooks.clear()
    return (num / den.clamp_min(1e-30)).numpy()


rows, t0 = [], time.time()
for i in range(args.n_docs):
    ex = SUITE["pg19"](tok, args.L, i)
    P, N = ex.prefill_end, len(ex.input_ids)
    km = key_tokens(model, p, ex, args.key_W, args.n_sink,
                    os.path.join(OUT, f"keytok_{MID}_pg19_L{args.L}_W{args.key_W}_doc{i}.pt")).cpu()
    jj = km.nonzero().flatten().tolist()  # tok_logp index j = token at position P + j, predicted by query P - 1 + j
    if not jj:
        continue
    m = evidence_share(ex, [P - 1 + j for j in jj])  # before any CalKV output is read
    lb, lc = tok_logp(base_policy(), ex), tok_logp(calkv_policy(), ex)
    for j, mt in zip(jj, m):
        rows.append({"doc": i, "j": j, "m": float(mt), "nll_base": float(-lb[j]), "nll_calkv": float(-lc[j]),
                     "gain": float(lc[j] - lb[j])})
    print(f"{time.strftime('%H:%M:%S')} doc {i}: {len(jj)} key tokens, mean m {np.mean(m):.3f}", flush=True)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


mm = np.array([r["m"] for r in rows])
gg = np.array([r["gain"] for r in rows])
dd = np.array([r["doc"] for r in rows])
b1, b2 = np.quantile(mm, [1 / 3, 2 / 3])
terc = np.digitize(mm, [b1, b2])  # 0 bottom, 1 middle, 2 top
docs = np.unique(dd)
rng = np.random.default_rng(0)
diffs = []
for _ in range(args.boot):
    pick = rng.choice(docs, len(docs), replace=True)
    sel = np.concatenate([np.nonzero(dd == x)[0] for x in pick])
    t, g = terc[sel], gg[sel]
    if (t == 2).any() and (t == 0).any():
        diffs.append(g[t == 2].mean() - g[t == 0].mean())
diff = float(gg[terc == 2].mean() - gg[terc == 0].mean())
lo, hi = np.percentile(diffs, [2.5, 97.5])
reading = ("gain concentrates where evidence was kept" if lo > 0 else
           "gain concentrates where evidence was evicted (consistent with restoring lost content)" if hi < 0 else
           "no concentration")
out = {"status": "REPORTED (registration 5 §3, filed zcb89)", "model": MODEL_ID, "device": str(model.device),
       "setting": args.setting, "frac": args.frac, "calkv_tag": args.calkv_tag, "n_docs": int(len(docs)),
       "n_key_tokens": int(len(rows)), "tercile_bounds": [float(b1), float(b2)],
       "mean_gain_by_tercile": {k: float(gg[terc == v].mean()) for k, v in (("bottom", 0), ("middle", 1), ("top", 2))},
       "n_by_tercile": {k: int((terc == v).sum()) for k, v in (("bottom", 0), ("middle", 1), ("top", 2))},
       "top_minus_bottom": [diff, float(lo), float(hi)], "spearman_m_gain": spearman(mm, gg), "mean_m": float(mm.mean()),
       "mean_gain": float(gg.mean()), "reading": reading, "rows": rows, "seconds": round(time.time() - t0, 1)}
os.makedirs(os.path.join(RES, "v2"), exist_ok=True)
path = os.path.join(RES, "v2", f"reg5_evidence_{MID}_{args.setting}{round(100 * args.frac)}.json")
json.dump(out, open(path, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
print("wrote", path)
