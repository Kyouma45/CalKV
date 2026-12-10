"""Three-mode knapsack (amtr/knapsack.py)."""
import itertools

import pytest
import torch

from amtr.knapsack import DROP, EXACT, FOLD, MaskSampler, solve

KW = dict(P=1000, W=96, n_sink=4, bank_tokens=50)


def _cost_loss(modes, h, r):
    c = {EXACT: 1000, FOLD: 150, DROP: 100}
    loss = {EXACT: lambda l: 0.0, FOLD: lambda l: h[l] * (1 - r[l]), DROP: lambda l: h[l]}
    return sum(c[m] for m in modes), sum(loss[m](l) for l, m in enumerate(modes))


def test_budget_respected_and_monotone():
    g = torch.Generator().manual_seed(0)
    h, r = torch.rand(12, generator=g).tolist(), torch.rand(12, generator=g).tolist()
    prev = None
    for frac in (0.11, 0.2, 0.35, 0.5, 0.8, 1.0):
        modes, spent = solve(h, r, range(12), frac, **KW)
        assert spent <= frac + 1e-9
        _, loss = _cost_loss(modes, h, r)
        if prev is not None:
            assert loss <= prev + 1e-9
        prev = loss
    assert solve(h, r, range(12), 1.0, **KW)[0] == [EXACT] * 12


def test_near_optimal_vs_bruteforce():
    g = torch.Generator().manual_seed(1)
    for trial in range(20):
        h, r = torch.rand(6, generator=g).tolist(), torch.rand(6, generator=g).tolist()
        frac = 0.1 + 0.5 * float(torch.rand(1, generator=g))
        modes, _ = solve(h, r, range(6), frac, **KW)
        best = min(_cost_loss(m, h, r)[1] for m in itertools.product((EXACT, FOLD, DROP), repeat=6)
                   if _cost_loss(m, h, r)[0] <= frac * 6 * 1000)
        # greedy on small items: within one item's largest loss of the optimum
        assert _cost_loss(modes, h, r)[1] <= best + max(h) + 1e-9


def test_two_mode_and_candidates():
    h, r = [0.5] * 4, [0.9] * 4
    modes, _ = solve(h, r, [1, 2], 0.2, **KW)
    assert all(m != FOLD for l, m in enumerate(modes) if l not in (1, 2))
    assert FOLD in modes
    assert FOLD not in solve(h, r, [1, 2], 0.2, two_mode=True, **KW)[0]
    with pytest.raises(ValueError):
        solve(h, r, [], 0.05, **KW)


def test_sampler_reproducible_and_on_grid():
    s1 = MaskSampler([0.3, 0.1, 0.5, 0.2], [0.5] * 4, [0, 2], [0.15, 0.3], sigma=0.5, seed=3, **KW)
    s2 = MaskSampler([0.3, 0.1, 0.5, 0.2], [0.5] * 4, [0, 2], [0.15, 0.3], sigma=0.5, seed=3, **KW)
    draws = [s1() for _ in range(10)]
    assert draws == [s2() for _ in range(10)]
    assert {b for _, b in draws} <= {0.15, 0.3}
    assert set(s1.unperturbed()) == {0.15, 0.3}
