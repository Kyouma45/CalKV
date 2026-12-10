"""F4 regime-validity check (pre-registered in docs/PLAN.md, Phase 2b F4). Run BEFORE any F4 fold or drop eval.

For each candidate N (default 131072, then 65536), the full-attention model (YaRN-extended) must satisfy:
  (a) PG-19 NLL on positions ≥ --mid (32K) is no worse than on positions [--lo, --mid) (16K–32K) by more than --margin
      (+0.05 nats), measured on PG-19 VALIDATION books with ≥ N tokens (no test data touched);
  (b) single-key NIAH exact match ≥ 0.8 at that N (n = --n_niah).
The deciding N is the largest valid candidate. If none is valid, F4 is "invalid regime" and no fold conclusions are
drawn. Writes <AMTR_RESULTS_DIR>/f4_feasibility.json (merged with any bench-based memory feasibility already there).

    AMTR_ROPE_YARN=4 AMTR_DTYPE=bfloat16 AMTR_RESULTS_DIR=results/m4pro python3 scripts/f4_validity.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE, score  # noqa: E402


@torch.no_grad()
def bucket_nll(model, ids, lo, mid, chunk=2048):
    """Mean next-token NLL over target positions [lo, mid) and [mid, N) with full (chunked-exact) attention."""
    ids = ids[None].to(model.device)
    h = model.model(ids, use_cache=False).last_hidden_state[0]
    sums, cnts = [0.0, 0.0], [0, 0]
    for a in range(lo - 1, ids.shape[1] - 1, chunk):
        b = min(a + chunk, ids.shape[1] - 1)
        nll = F.cross_entropy(model.lm_head(h[a:b]).float(), ids[0, a + 1 : b + 1], reduction="none")
        pos = torch.arange(a + 1, b + 1, device=nll.device)
        for k, m in enumerate((pos < mid, pos >= mid)):
            sums[k] += float(nll[m].sum())
            cnts[k] += int(m.sum())
    return sums[0] / max(cnts[0], 1), sums[1] / max(cnts[1], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ns", default="131072,65536")
    ap.add_argument("--lo", type=int, default=16384)
    ap.add_argument("--mid", type=int, default=32768)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--n_books", type=int, default=8)
    ap.add_argument("--n_niah", type=int, default=20)
    args = ap.parse_args()
    model, tok = load_model()
    AttentionPatcher(model)  # patched forward: exact chunked attention above AMTR_CHUNKED_ATTN_ABOVE
    out_path = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "f4_feasibility.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    res["validity"] = {"model": MODEL_ID, "rope_yarn": os.environ.get("AMTR_ROPE_YARN"), "margin_nats": args.margin,
                       "buckets": [args.lo, args.mid], "split": "PG-19 validation books", "per_N": {}}
    decided = None
    for N in [int(x) for x in args.Ns.split(",")]:
        books = long_docs(tok, "validation", length=N, n=args.n_books, source="pg19")
        nl = [bucket_nll(model, b, args.lo, args.mid) for b in books]
        early = sum(x for x, _ in nl) / max(len(nl), 1)
        late = sum(y for _, y in nl) / max(len(nl), 1)
        hits = []
        for s in range(args.n_niah):
            ex = SUITE["niah_single"](tok, N, s)
            logits = model(ex.input_ids[None].to(model.device), use_cache=False,
                           logits_to_keep=len(ex.input_ids) - ex.prefill_end + 1).logits[0, :-1]
            hits += [sp["em"] for sp in score(logits, ex)["spans"]]
        em = sum(hits) / max(len(hits), 1)
        ok_a = len(books) > 0 and late <= early + args.margin
        ok_b = em >= 0.8
        res["validity"]["per_N"][str(N)] = {"n_books": len(books), "nll_16_32K": early, "nll_gt_32K": late,
                                            "nll_delta": late - early, "niah_single_em": em,
                                            "pass_a": bool(ok_a), "pass_b": bool(ok_b), "valid": bool(ok_a and ok_b)}
        print(N, res["validity"]["per_N"][str(N)], flush=True)
        if ok_a and ok_b and decided is None:
            decided = N
    res["validity"]["N_valid"] = decided
    res["validity"]["verdict"] = (f"valid at N = {decided}" if decided else
                                  "invalid regime: YaRN-extended 0.6B does not use long context; no fold conclusions from F4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1)
    print(res["validity"]["verdict"], "->", out_path)


if __name__ == "__main__":
    main()
