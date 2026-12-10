"""1-doc VALIDATION parity check for a new device / model (8B pilot, PLAN): logits at the decode positions of one PG-19
validation book from (a) the native HF forward, (b) the patched model with no hooks (our full-attention path) and
(c) the masked-attention path with every prompt token kept (the path every compression method uses at decode
positions). Writes <AMTR_RESULTS_DIR>/parity_<model>.json; exits non-zero if the decode NLLs differ by more than 0.01
or argmax agreement is below 0.99 (bf16 tolerance)."""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import MODEL_ID, load_model, long_docs  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402
from amtr.policies import masked_attention  # noqa: E402

L, CONT = 8192, 1024
P = L - CONT
model, tok = load_model()
doc = long_docs(tok, "validation", length=L, n=1, source="pg19")[0]
x = doc[None].to(model.device)
tgt = doc[P:].to(model.device)


@torch.no_grad()
def tail():
    return model(x, use_cache=False, logits_to_keep=CONT + 1).logits[0, :-1].float()


def nll(lg):
    return float(-torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).mean())


a = tail()
p = AttentionPatcher(model)
b = tail()


def keep_all(ctx):
    out = ctx.full_attention()
    keep = torch.ones(ctx.k.shape[1], P, dtype=torch.bool, device=ctx.k.device)
    o, _ = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
    return torch.cat([out[:, :, :P], o.to(out.dtype)], 2)


for l in range(p.n_layers):
    p.hooks[l] = keep_all
c = tail()
p.hooks.clear()
res = {"model": MODEL_ID, "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "nll_native": nll(a), "nll_patched": nll(b), "nll_masked_keepall": nll(c),
       "max_abs_logit_diff_patched": float((a - b).abs().max()), "max_abs_logit_diff_masked": float((a - c).abs().max()),
       "argmax_agree_patched": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
       "argmax_agree_masked": float((a.argmax(-1) == c.argmax(-1)).float().mean())}
res["pass"] = bool(abs(res["nll_patched"] - res["nll_native"]) < 0.01 and abs(res["nll_masked_keepall"] - res["nll_native"]) < 0.01
                   and res["argmax_agree_patched"] > 0.99 and res["argmax_agree_masked"] > 0.99)
out = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), f"parity_{MODEL_ID.split('/')[-1]}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
