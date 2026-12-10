"""Step 2b audit 1 (amtr-07, 2026-11-27): causality / future-leakage test on the exact eval path of tuned Razor and
Razor + bank (v2s2b_razor15). For validation docs, the tokens after a decode position t are replaced with random tokens;
the logits at every position P−1 .. t must be unchanged. Also records how the eval path handles decode tokens (always kept
exactly, never folded: the bank folds only evicted PROMPT tokens [0, P)) and the unprotected window actually used.

    AMTR_DEVICE=cpu python3 scripts/audit_2b_causality.py
"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from amtr.bank import FoldBank  # noqa: E402
from amtr.competitors import RazorAttention, RazorWindow, SelectAllocation, SelectBank  # noqa: E402
from amtr.data import load_model  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.tasks import SUITE  # noqa: E402


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    model, tok = load_model()
    p = AttentionPatcher(model)
    L, H, d = p.n_layers, p.n_kv, p.head_dim
    prot = torch.tensor(json.load(open(os.path.join(ROOT, "results/eval/razor_heads_Qwen3-0.6B-Base_ind9.json")))["protected"]).bool()
    sys.argv = sys.argv[:1]
    from phase2_layer import variants  # noqa: E402
    bcfg, _ = variants(256, d)["B3"]
    bcfg.n_sink = 4
    banks = {}
    for l in range(L):
        b = FoldBank(bcfg, p.n_q, H, d)
        b.load_state_dict(torch.load(os.path.join(ROOT, f"results/phase2/params/v2s2b_razor15_L{l}_B3.pt"), map_location="cpu"))
        banks[l] = b.eval()
    methods = {"razor": lambda: RazorAttention(prot, frac=0.15, n_sink=4),
               "razor_bank": lambda: SelectBank(RazorWindow(prot, 0.15, shrink=64, n_sink=4), banks, 0.15,
                                                bcfg.bank_tokens_per_kv_head(d, 2), reduce_frac=False)}
    g = torch.Generator().manual_seed(0)
    out = {"docs": [], "decode_tokens": "always kept exactly (masked_attention: keys j in [P, t] visible to query t); the "
                                        "bank folds only evicted prompt tokens [0, P) (prefill_readout_masked); no shifted "
                                        "query at eval: decode queries read the final prompt state"}
    for i in range(2):
        ex = SUITE["pg19_val"](tok, 8192, i)
        ids, P = ex.input_ids, ex.prefill_end
        t = P + 300
        ids2 = ids.clone()
        ids2[t + 1:] = torch.randint(100, len(tok) - 100, (len(ids) - t - 1,), generator=g)
        row = {"doc": i, "P": P, "t": t}
        for name, mk in methods.items():
            pol = mk()
            a = SelectAllocation(p, pol)
            logits = []
            for x in (ids, ids2):
                a.prepare(model, x, P)
                lg = model(x[None], use_cache=False, logits_to_keep=len(x) - P + 1).logits[0]  # positions P−1 .. N−1
                logits.append(lg[: t - (P - 1) + 1].float())
            row[name] = {"max_abs_diff_logits_upto_t": float((logits[0] - logits[1]).abs().max())}
            if name == "razor_bank":
                row[name]["unprotected_window"] = pol.base.inner.W
            p.hooks.clear()
        out["docs"].append(row)
        print(row, flush=True)
    out["pass"] = all(r[m]["max_abs_diff_logits_upto_t"] < 1e-4 for r in out["docs"] for m in methods)
    json.dump(out, open(os.path.join(ROOT, "results/v2/step2b_audit1_causality.json"), "w"), indent=1)
    print("AUDIT1 PASS" if out["pass"] else "AUDIT1 FAIL")


if __name__ == "__main__":
    main()
