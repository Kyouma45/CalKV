"""Registration 6 §2 (OSF w6q72; PLAN, exact runs): direct measurement of the shift that CalKV repairs.

At every decoder layer ℓ and every scored position (the last 1,024 tokens, [P, N)), δ_ℓ = h_ℓ(compressed) − h_ℓ(full),
h_ℓ = the output of decoder layer ℓ. Two conditions: E = RazorAttention with its compensation token (the base method of
every Razor row), C = Razor + CalKV (SelectBank, RazorWindow shrink 1). Simulation path (SelectAllocation), as eval_suite.
Per layer and condition, ridge without intercept from h_ℓ(full) to δ_ℓ, leave-one-book-out (amtr/shift.py):
  - penalty from {1e-2, ..., 1e4} by LOBO-CV on PG-19 VALIDATION books 0..n_val-1 (minimum held-out ‖δ − p‖²);
  - then LOBO on PG-19 TEST books 0..n_test-1 with that penalty: p = predictable part, r = δ − p.
Reported: ‖δ‖², ‖p‖², ‖r‖² under E and C (per layer and summed), R_p = Σ(‖p_E‖² − ‖p_C‖²), R_r = Σ(‖r_E‖² − ‖r_C‖²),
the cross term Σ 2(⟨p_E, r_E⟩ − ⟨p_C, r_C⟩), S = R_p / (R_p + R_r) with a bootstrap over TEST books (10k, no refit).
Reading: S >= 0.75 supports "calibration mainly repairs a systematic shift"; S <= 0.25 contradicts it; otherwise mixed.
Layers are processed in chunks (all books re-run per chunk) so that only one chunk of activations is held in memory.

    AMTR_DEVICE=cpu python3 scripts/shift_measure.py --frac 0.15 --calkv_tag v2nostate_razor15          # 0.6B, Mac
    AMTR_MODEL=Qwen/Qwen3-8B-Base python3 scripts/shift_measure.py --frac 0.25 --calkv_tag 8b_calkv25  # 8B, GPU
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
sys.path.insert(0, ROOT)
from amtr.competitors import RazorAttention, RazorWindow, SelectAllocation, SelectBank  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.decode_batch import gpu_info  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.shift import GRID, choose_penalty, gram_blocks, lobo  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--frac", type=float, required=True)
ap.add_argument("--calkv_tag", required=True)
ap.add_argument("--L", type=int, default=8192)
ap.add_argument("--n_val", type=int, default=20)
ap.add_argument("--n_test", type=int, default=20)
ap.add_argument("--layer_chunk", type=int, default=7)
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--math_device", default="", help="device for the fp64 linear algebra (default: the model's)")
ap.add_argument("--penalty", default="absolute", choices=["absolute", "relative"], help="absolute: the filed grid; "
                "relative: grid x the training Gram's mean eigenvalue per layer (proposed amendment)")
ap.add_argument("--intercept", action="store_true", help="unpenalised intercept per layer and condition (proposed amendment)")
ap.add_argument("--smoke", action="store_true", help="VALIDATION books for both roles, written to /tmp (no TEST book)")
args = ap.parse_args()
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
MID = MODEL_ID.split("/")[-1]
t_start = time.time()

model, tok = load_model()
p = AttentionPatcher(model)
L, H, d = p.n_layers, p.n_kv, p.head_dim
dev = model.device
mdev = torch.device(args.math_device) if args.math_device else dev
prot = torch.tensor(json.load(open(os.path.join(RES, "eval", f"razor_heads_{MID}_ind9.json")))["protected"]).bool()
banks = {}
for l in range(L):
    m = NoStateComp(p.n_q, H, d)
    m.load_state_dict(torch.load(os.path.join(RES, "phase2", "params", f"{args.calkv_tag}_L{l}_B3.pt"), map_location="cpu"))
    banks[l] = m.to(dev).eval()


def policy(cond):  # as eval_suite: --method razor --razor_frac 0.1 (E) / + --plugin nostate (C)
    if cond == "E":
        return RazorAttention(prot, 256, n_sink=4, frac=args.frac)
    return SelectBank(RazorWindow(prot, args.frac, shrink=1, n_sink=4), banks, args.frac, 1.0, reduce_frac=False)


if args.smoke:  # validation books only: "val" role = books 0..n_val-1, "test" role = the next n_test books
    books = {"val": [SUITE["pg19_val"](tok, args.L, i) for i in range(args.n_val)],
             "test": [SUITE["pg19_val"](tok, args.L, args.n_val + i) for i in range(args.n_test)]}
else:
    books = {"val": [SUITE["pg19_val"](tok, args.L, i) for i in range(args.n_val)],
             "test": [SUITE["pg19"](tok, args.L, i) for i in range(args.n_test)]}
P, N = books["val"][0].prefill_end, len(books["val"][0].input_ids)
assert all(e.prefill_end == P and len(e.input_ids) == N for v in books.values() for e in v)


@torch.no_grad()
def capture(ex, cond, layers):
    """Outputs of the given decoder layers at positions [P, N), fp32, under full attention (cond None) or E / C."""
    got = {}

    def mk(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            got[l] = h[0, P:N].float().to(mdev)
        return hook

    handles = [model.model.layers[l].register_forward_hook(mk(l)) for l in layers]
    try:
        if cond is not None:
            SelectAllocation(p, policy(cond)).prepare(model, ex.input_ids, P)
        model(ex.input_ids[None].to(dev), use_cache=False, logits_to_keep=1)
    finally:
        p.hooks.clear()
        for h_ in handles:
            h_.remove()
    return got


out = {"status": ("SMOKE (validation books only; not a result)" if args.smoke else
                  "REPORTED (registration 6 §2, OSF w6q72)"), "model": MODEL_ID, "frac": args.frac,
       "calkv_tag": args.calkv_tag, "L": args.L, "P": P, "n_positions": N - P, "n_val": args.n_val, "n_test": args.n_test,
       "conditions": {"E": "RazorAttention (compensation token)", "C": "Razor + CalKV"}, "grid": list(GRID),
       "penalty": args.penalty, "intercept": args.intercept,
       "dtype": str(next(model.parameters()).dtype), "statistics": "fp64 Gram blocks from fp32 activations", **gpu_info(),
       "layers": {}}
test_rows = {c: {k: np.zeros((L, args.n_test)) for k in ("d2", "p2", "pd")} for c in ("E", "C")}
for c0 in range(0, L, args.layer_chunk):
    layers = list(range(c0, min(L, c0 + args.layer_chunk)))
    acts = {}
    for split, exs in books.items():
        X = {l: [] for l in layers}
        Y = {c: {l: [] for l in layers} for c in ("E", "C")}
        for ex in exs:
            hf = capture(ex, None, layers)
            for c in ("E", "C"):
                hc = capture(ex, c, layers)
                for l in layers:
                    Y[c][l].append(hc[l] - hf[l])
            for l in layers:
                X[l].append(hf[l])
        acts[split] = (X, Y)
    for l in layers:
        Xv, Yv = acts["val"][0][l], {c: acts["val"][1][c][l] for c in ("E", "C")}
        cv = lobo(gram_blocks(Xv, Yv), GRID, relative=args.penalty == "relative", intercept=args.intercept)
        lam, cverr = {}, {}
        for c in ("E", "C"):
            lam[c], cverr[c] = choose_penalty(cv[c])
        Xt, Yt = acts["test"][0][l], {c: acts["test"][1][c][l] for c in ("E", "C")}
        te = lobo(gram_blocks(Xt, Yt), lam, relative=args.penalty == "relative", intercept=args.intercept)
        rec = {"penalty": lam, "val_cv_error": {c: {str(k): v for k, v in cverr[c].items()} for c in ("E", "C")}}
        for c in ("E", "C"):
            r = te[c][lam[c]]
            for k in ("d2", "p2", "pd"):
                test_rows[c][k][l] = r[k]
            d2, p2, pd = np.array(r["d2"]), np.array(r["p2"]), np.array(r["pd"])
            rec[c] = {"d2": float(d2.sum()), "p2": float(p2.sum()), "r2": float((d2 - 2 * pd + p2).sum()),
                      "cross": float((2 * (pd - p2)).sum())}
        rec["diagnostics"] = {c: {"penalty_interior": lam[c] not in (GRID[0], GRID[-1]),
                                  "beats_zero": rec[c]["r2"] <= rec[c]["d2"]} for c in ("E", "C")}
        rec["R_p"] = rec["E"]["p2"] - rec["C"]["p2"]
        rec["R_r"] = rec["E"]["r2"] - rec["C"]["r2"]
        rec["reduction"] = rec["E"]["d2"] - rec["C"]["d2"]
        out["layers"][l] = rec
        print(f"{time.strftime('%H:%M:%S')} layer {l:2d} λ E {lam['E']:g} C {lam['C']:g} | ‖δ‖² E {rec['E']['d2']:.4g} "
              f"C {rec['C']['d2']:.4g} | R_p {rec['R_p']:.4g} R_r {rec['R_r']:.4g}", flush=True)
    del acts


def totals(idx):
    t = {}
    for c in ("E", "C"):
        d2, p2, pd = (test_rows[c][k][:, idx].sum() for k in ("d2", "p2", "pd"))
        t[c] = {"d2": d2, "p2": p2, "r2": d2 - 2 * pd + p2, "cross": 2 * (pd - p2)}
    Rp, Rr = t["E"]["p2"] - t["C"]["p2"], t["E"]["r2"] - t["C"]["r2"]
    return t, Rp, Rr, Rp / (Rp + Rr)


allb = np.arange(args.n_test)
t, Rp, Rr, S = totals(allb)
rng = np.random.default_rng(0)
boot = [totals(rng.integers(0, args.n_test, args.n_test))[3] for _ in range(args.boot)]
out["total"] = {c: {k: float(v) for k, v in t[c].items()} for c in ("E", "C")}
out["total"].update({"R_p": float(Rp), "R_r": float(Rr), "reduction": float(t["E"]["d2"] - t["C"]["d2"]),
                     "cross_term": float(t["E"]["cross"] - t["C"]["cross"]), "predictable_share_E": float(t["E"]["p2"] / t["E"]["d2"]),
                     "S": float(S), "S_ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]})
out["reading"] = ("supports 'calibration mainly repairs a systematic shift'" if S >= 0.75 else
                  "contradicts it" if S <= 0.25 else "mixed")
diag = [v["diagnostics"][c] for v in out["layers"].values() for c in ("E", "C")]
out["diagnostics"] = {"layer_conditions": len(diag), "penalty_interior": sum(d["penalty_interior"] for d in diag),
                      "beats_zero": sum(d["beats_zero"] for d in diag)}
out["per_book"] = {c: {k: test_rows[c][k].tolist() for k in ("d2", "p2", "pd")} for c in ("E", "C")}
out["seconds"] = round(time.time() - t_start, 1)
path = (f"/tmp/reg6_shift_smoke_{MID}.json" if args.smoke else
        os.path.join(RES, "v2", f"reg6_shift_{MID}_razor{round(100 * args.frac)}.json"))
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("diagnostics", "total", "reading", "seconds")}, indent=1))
print("wrote", path)
