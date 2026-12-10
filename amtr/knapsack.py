"""Three-mode (EXACT / FOLD / DROP) multiple-choice knapsack allocation (idea.md §4.3; PLAN.md §4 "Knapsack adapters").

Per layer (all KV heads of a layer share its mode at layer granularity), options with cost in prompt-KV
token-equivalents per KV head and expected loss:
    EXACT  cost P                       loss 0
    FOLD   cost n_sink + W + bank       loss h·(1 − r)      (candidates only)
    DROP   cost n_sink + W              loss h
Value = loss reduction relative to DROP. The greedy solution walks each layer's upper convex hull of
(cost, value) points and takes hull segments across layers in order of value per token until the budget is spent
(the standard greedy for the multiple-choice knapsack; exact for the LP relaxation, near-optimal here because the
items are small relative to the budget). A two-mode allocator is the same procedure without FOLD.
"""
from __future__ import annotations

import math

import torch

EXACT, DROP, FOLD = 0, 1, 2  # same codes as amtr/policies.py


def layer_hull(h: float, r: float | None, c_drop: float, c_fold: float, c_exact: float):
    """Upper-hull upgrade segments of one layer, starting from DROP: list of (slope, d_cost, d_value, new_mode)."""
    e_val, e_cost = h, c_exact - c_drop
    if r is None or r <= 0 or e_cost <= 0:
        return [(e_val / e_cost if e_cost > 0 else math.inf, e_cost, e_val, EXACT)]
    f_val, f_cost = h * r, c_fold - c_drop
    if f_val / f_cost > e_val / e_cost and f_cost < e_cost:
        segs = [(f_val / f_cost, f_cost, f_val, FOLD)]
        rest_cost, rest_val = e_cost - f_cost, e_val - f_val
        segs.append((rest_val / rest_cost, rest_cost, rest_val, EXACT))
        return segs
    return [(e_val / e_cost, e_cost, e_val, EXACT)]


def solve(h, r, candidates, frac: float, P: int, W: int, n_sink: int, bank_tokens: float, two_mode: bool = False):
    """h: per-layer headroom (L,); r: per-layer fold recovery (L,) or None; candidates: layers allowed to FOLD.
    frac: budget as a fraction of the full prompt KV (all layers EXACT). Returns a list of modes (L,) and the
    spent fraction. Layers start at DROP; upgrades are taken greedily by value per token while they fit."""
    L = len(h)
    c_drop, c_fold, c_exact = n_sink + W, n_sink + W + bank_tokens, P
    budget = frac * L * P
    modes = [DROP] * L
    spent = L * c_drop
    if spent > budget + 1e-6:
        raise ValueError(f"budget {frac:.3f} below the all-DROP floor {c_drop / P:.3f}")
    segs = []
    for l in range(L):
        rl = None if (two_mode or l not in set(candidates) or r is None) else float(r[l])
        for k, (slope, dc, dv, m) in enumerate(layer_hull(float(h[l]), rl, c_drop, c_fold, c_exact)):
            segs.append((slope, k, l, dc, m))
    segs.sort(key=lambda s: (-s[0], s[1], s[2]))
    blocked = set()  # a layer whose earlier hull segment did not fit cannot take later ones
    for slope, k, l, dc, m in segs:
        if l in blocked:
            continue
        if spent + dc <= budget + 1e-6:
            spent += dc
            modes[l] = m
        else:
            blocked.add(l)
    return modes, spent / (L * P)


def jittered(h, sigma: float, gen: torch.Generator):
    """Multiplicative score jitter for the allocation-agnostic sampler: h · exp(sigma · ε), ε ~ N(0, 1) per layer."""
    h = torch.as_tensor(h, dtype=torch.float64)
    return (h * torch.exp(sigma * torch.randn(len(h), generator=gen, dtype=torch.float64))).tolist()


class MaskSampler:
    """PLAN.md §4 sampler (c): each call draws a budget uniformly from the grid, jitters h, solves the knapsack
    and returns the EXACT / FOLD / DROP assignment (list of length L)."""

    def __init__(self, h, r, candidates, grid, P, W, n_sink, bank_tokens, sigma=0.5, seed=0):
        self.h, self.r, self.cand, self.grid = list(h), r, list(candidates), list(grid)
        self.kw = dict(P=P, W=W, n_sink=n_sink, bank_tokens=bank_tokens)
        self.sigma, self.g = sigma, torch.Generator().manual_seed(seed)

    def __call__(self):
        b = self.grid[int(torch.randint(len(self.grid), (1,), generator=self.g))]
        modes, _ = solve(jittered(self.h, self.sigma, self.g), self.r, self.cand, b, **self.kw)
        return modes, b

    def unperturbed(self):
        """The grid's unperturbed knapsack solutions {budget: modes} (fixed validation assignments)."""
        return {b: solve(self.h, self.r, self.cand, b, **self.kw)[0] for b in self.grid}
