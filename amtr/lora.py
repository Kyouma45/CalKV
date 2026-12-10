"""M3a equal-parameter adapter (registration 2, OSF b5ewd): rank-r LoRA on one layer's q / k / v / o projections,
trained with the same KL objective on the evicted model (Razor's window, no compensation token, no statistics).

Scope (matches CalKV's): the delta applies only at the decode positions [P, N), and only while a compression hook is
installed on that layer. The prompt prefill, the full-model teacher and the key-token passes stay exact, so the adapter
cannot move document content into the kept window; it can only repair the decode-time distribution shift.
B is zero-initialised (identity at init). Rank 100 on Qwen3-0.6B: 1,024,000 parameters per layer (CalKV: 1,024,856).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class DecodeLoRA(nn.Module):
    def __init__(self, attn, r: int):
        super().__init__()
        for n in "qkvo":
            lin = getattr(attn, f"{n}_proj")
            setattr(self, f"A_{n}", nn.Parameter(torch.randn(r, lin.in_features) / math.sqrt(lin.in_features)))
            setattr(self, f"B_{n}", nn.Parameter(torch.zeros(lin.out_features, r)))
        self.src = self.patcher = self.l = None
        self._handles = []

    def attach(self, attn, patcher, l: int, src):
        """src: any object with attribute P (the prompt length; None = inactive), e.g. a SelectAllocation."""
        self.patcher, self.l, self.src = patcher, l, src
        for n in "qkvo":
            self._handles.append(getattr(attn, f"{n}_proj").register_forward_hook(self._hook(n)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def active_P(self, T: int):
        P = getattr(self.src, "P", None)
        if P is None or P >= T or self.patcher.hooks.get(self.l) is None:
            return None
        return P

    def _hook(self, n):
        def hook(mod, inp, out):
            P = self.active_P(out.shape[1])
            if P is None:
                return None
            A, B = getattr(self, f"A_{n}"), getattr(self, f"B_{n}")
            delta = (inp[0][:, P:].to(A.dtype) @ A.t()) @ B.t()
            return torch.cat([out[:, :P], out[:, P:] + delta.to(out.dtype)], 1)
        return hook


class StackedCalKVLoRA(nn.Module):
    """Registration 5 §4: CalKV (NoStateComp) + the decode-position LoRA, one module per layer, calibrated jointly. Acts
    as a CalKV bank (stats / readout / prefill_readout_masked delegate to it) and attaches its LoRA like DecodeLoRA."""

    def __init__(self, attn, n_q: int, n_kv: int, d: int, rank: int):
        super().__init__()
        from .nostate import NoStateComp
        self.calkv = NoStateComp(n_q, n_kv, d)
        self.lora = DecodeLoRA(attn, rank)

    def attach(self, attn, patcher, l: int, src):
        self.lora.attach(attn, patcher, l, src)
        return self

    def detach(self):
        self.lora.detach()

    def stats(self, *a, **k):
        return self.calkv.stats(*a, **k)

    def readout(self, *a, **k):
        return self.calkv.readout(*a, **k)

    def prefill_readout_masked(self, *a, **k):
        return self.calkv.prefill_readout_masked(*a, **k)
