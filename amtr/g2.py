"""G2, cross-layer transfer vs keep-in-place (PLAN, user's idea; VALIDATION only, key-NLL).

Prompt-compression protocol (prefill exact, compression at P, decode tokens always kept). Two donors fold (layers 8 and
14: sinks + the last W prompt tokens exact, a jointly calibrated B3 bf16 bank on the rest); all other layers are exact.
Each donor KV head picks its top-m evicted tokens (candidates [n_sink, P − W)) by its attention mass from the last `obs`
prompt queries (summed over the GQA group and the observation queries, causal). Equal bytes, two arms:
  (i)  keep-in-place: those m tokens stay exact in the donor (the bank folds the remaining evicted tokens);
  (ii) transfer: the donor folds all evicted tokens; the m tokens' donor (k, v) go through learned per-head linear maps
       (k pre-RoPE, re-rotated at the token's original position; v separately) and are appended as m extra slots to
       the nearest EXACT recipient (9, 15) for the decode queries, one shared softmax with the recipient's own keys.
The maps start at zero and a learnable per-KV-head slot logit bias starts at −6 (PLAN amendment, 2026-11-29), so arm (ii)
starts ≈ "donor folded, recipient unchanged"; the banks start fresh, as in v2 Step 2.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .bank import FoldBank
from .rope import rotate_half


class TransferMap(nn.Module):
    """Per-KV-head linear maps for keys (pre-RoPE) and values, zero-initialised, plus a learnable per-KV-head slot logit
    bias inside the shared softmax (PLAN amendment, user-confirmed 2026-11-29: init −6, so the slots start at ~1e-4 of
    the recipient's mass while their gradients stay above Adam's eps; −20 would freeze them)."""

    def __init__(self, n_kv: int, d: int, bias_init: float = -6.0):
        super().__init__()
        self.a_k = nn.Parameter(torch.zeros(n_kv, d, d))
        self.a_v = nn.Parameter(torch.zeros(n_kv, d, d))
        self.bias = nn.Parameter(torch.full((n_kv,), bias_init))

    def forward(self, k: torch.Tensor, v: torch.Tensor):  # (B, Hkv, m, d)
        return torch.einsum("hed,bhmd->bhme", self.a_k, k.float()), torch.einsum("hed,bhmd->bhme", self.a_v, v.float())


class G2Transfer:
    """Selection policy for SelectAllocation (bank_merge interface) and the G2 training hooks."""

    bank_merge = True
    frac = None

    def __init__(self, donors: dict[int, int], banks: dict[int, FoldBank], maps: dict[int, TransferMap] | None,
                 arm: str, W: int = 256, n_sink: int = 4, m: int = 64, obs: int = 32, bank_tokens: float = 65.0,
                 state_dtype=torch.bfloat16):
        assert arm in ("i", "ii")
        assert arm == "i" or maps is not None and set(maps) == set(donors.values())
        self.donors, self.recipients = donors, {r: dn for dn, r in donors.items()}
        self.banks, self.maps, self.arm = banks, maps, arm
        self.W, self.n_sink, self.m, self.obs, self.bank_tokens, self.state_dtype = W, n_sink, m, obs, bank_tokens, state_dtype
        self.stash: dict[int, tuple] = {}
        self.cur: dict[int, float] = {}
        self.slot_mass: dict[int, float] = {}

    @torch.no_grad()
    def top_m(self, ctx, P: int) -> torch.Tensor:
        """(Hkv, m) positions in [n_sink, P − W) with the largest donor attention mass from the last obs prompt queries."""
        B, Hq, _, d = ctx.q_r.shape
        Hkv = ctx.k_r.shape[1]
        G = Hq // Hkv
        q = ctx.q_r[:, :, P - self.obs:P].float().reshape(B, Hkv, G, self.obs, d)
        s = torch.einsum("bhgqd,bhkd->bhgqk", q, ctx.k_r[:, :, :P].float()) * ctx.scale
        t = torch.arange(P - self.obs, P, device=s.device)
        s = s.masked_fill(torch.arange(P, device=s.device)[None, :] > t[:, None], float("-inf"))
        mass = torch.softmax(s, -1).sum((0, 2, 3))  # (Hkv, P)
        cand = mass[:, self.n_sink:P - self.W]
        assert cand.shape[1] >= self.m, "fewer candidates than m"
        return cand.topk(self.m, -1).indices + self.n_sink

    def select(self, l: int, ctx, P: int):
        Hkv = ctx.k.shape[1]
        dev = ctx.k.device
        if l in self.donors:
            idx = self.top_m(ctx, P)
            keep = torch.zeros(Hkv, P, dtype=torch.bool, device=dev)
            keep[:, :self.n_sink] = True
            keep[:, P - self.W:] = True
            if self.arm == "i":
                keep.scatter_(1, idx, True)
            else:
                gi = idx[None, :, :, None].expand(ctx.k.shape[0], Hkv, self.m, ctx.k.shape[-1])
                cos = ctx.cos[:, idx]  # (B, Hkv, m, d) at the tokens' original positions
                sin = ctx.sin[:, idx]
                self.stash[self.donors[l]] = (ctx.k.gather(2, gi), ctx.v.gather(2, gi), cos, sin)  # keeps the graph
            self.cur[l] = self.bank_tokens * Hkv
            return keep, None
        if self.arm == "ii" and l in self.recipients:
            self.cur[l] = float(self.m * Hkv)
            return torch.ones(Hkv, P, dtype=torch.bool, device=dev), None
        self.cur[l] = 0.0
        return None, None

    def readout(self, l: int, ctx, keep, o_t, lse_t, P: int):
        if l in self.donors:
            return self.banks[l].prefill_readout_masked(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_t, lse_t, ctx.scale, P,
                                                        ~keep, state_dtype=self.state_dtype)
        k_d, v_d, cos, sin = self.stash[l]  # not popped: gradient checkpointing re-runs this layer in backward
        k_m, v_m = self.maps[l](k_d, v_d)
        k_m = k_m * cos.float() + rotate_half(k_m) * sin.float()  # RoPE at the original positions
        B, Hq, Tq, d = o_t.shape
        Hkv = k_m.shape[1]
        G = Hq // Hkv
        q = ctx.q_r[:, :, P:].float().reshape(B, Hkv, G, Tq, d)
        s = torch.einsum("bhgtd,bhmd->bhgtm", q, k_m) * ctx.scale + self.maps[l].bias[None, :, None, None, None]
        lse_x = torch.logsumexp(s, -1)
        o_x = torch.einsum("bhgtm,bhmd->bhgtd", torch.softmax(s, -1), v_m)
        lse_o = lse_t.float().reshape(B, Hkv, G, Tq)
        lse = torch.logaddexp(lse_o, lse_x)
        self.slot_mass[l] = float(torch.exp(lse_x - lse).detach().mean())  # diagnostic: softmax mass on the m slots
        o = (torch.exp(lse_o - lse)[..., None] * o_t.float().reshape(B, Hkv, G, Tq, d)
             + torch.exp(lse_x - lse)[..., None] * o_x)
        return o.reshape(B, Hq, Tq, d)

    def slots(self, l: int) -> float:
        return self.cur.get(l, 0.0)
