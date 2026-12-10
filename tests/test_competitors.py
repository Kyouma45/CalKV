"""Competitor policies (amtr/competitors.py): exactness of the shared machinery and budget accounting."""
import pytest
import torch

from amtr.competitors import (CAKE, LightTransfer, RazorAttention, SelectAllocation, SnapKV, merge_compensation,
                              topk_keep)
from amtr.data import load_model, long_docs
from amtr.patching import AttentionPatcher


def test_compensation_equals_n_copies():
    torch.manual_seed(0)
    B, Hq, Hkv, Tq, K, d, n = 1, 4, 2, 5, 9, 8, 3
    q, k, v = torch.randn(B, Hq, Tq, d), torch.randn(B, Hkv, K, d), torch.randn(B, Hkv, K, d)
    kc, vc = torch.randn(B, Hkv, d), torch.randn(B, Hkv, d)
    G, scale = Hq // Hkv, 0.3
    kk, vv = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
    s = torch.einsum("bhqd,bhkd->bhqk", q, kk) * scale
    lse = torch.logsumexp(s, -1)
    o = torch.softmax(s, -1) @ vv
    oc, lc = merge_compensation(o, lse, q, kc, vc, torch.full((Hkv,), float(n)).log(), scale)
    k2 = torch.cat([kk, kc.repeat_interleave(G, 1)[:, :, None].expand(B, Hq, n, d)], 2)
    v2 = torch.cat([vv, vc.repeat_interleave(G, 1)[:, :, None].expand(B, Hq, n, d)], 2)
    s2 = torch.einsum("bhqd,bhkd->bhqk", q, k2) * scale
    assert torch.allclose(oc, torch.softmax(s2, -1) @ v2, atol=1e-5)
    assert torch.allclose(lc, torch.logsumexp(s2, -1), atol=1e-5)


def test_topk_keep_counts():
    score = torch.rand(3, 50)
    always = torch.zeros(60, dtype=torch.bool)
    always[-10:] = True
    keep = topk_keep(score, torch.tensor([0, 5, 50]), 60, always)
    assert keep.sum(1).tolist() == [10, 15, 60]


def test_cake_budgets_sum_to_total():
    c = CAKE(budget_per_head=100, obs=16)
    stats = {l: (1.0 + l % 3, 0.1 * (1 + l % 5)) for l in range(28)}
    c.fit_input(stats, P=2000)
    assert abs(sum(c.budgets.values()) - 100 * 28) <= 28
    assert all(16 <= b <= 2000 for b in c.budgets.values())


@pytest.fixture(scope="module")
def mt():
    model, tok = load_model(device="cpu")
    return model, tok, AttentionPatcher(model)


def _logits(model, ids):
    with torch.no_grad():
        return model(ids[None], use_cache=False).logits[0].float()


class _KeepAll:
    def select(self, l, ctx, P):
        return torch.ones(ctx.k.shape[1], P, dtype=torch.bool, device=ctx.k.device), None


def test_keep_all_selection_equals_full(mt):
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    p.hooks.clear()
    ref = _logits(model, ids)
    a = SelectAllocation(p, _KeepAll())
    a.P = 384
    out = _logits(model, ids)
    p.hooks.clear()
    assert (out - ref).abs().max() < 2e-3
    assert a.kv_tokens(384)["fraction"] == pytest.approx(1.0)


def test_policies_budgets_and_identities(mt):
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    P, L, H = 384, p.n_layers, p.n_kv
    p.hooks.clear()
    ref = _logits(model, ids)
    # SnapKV: exactly `budget` tokens per (layer, KV head); budget >= P is the identity
    a = SelectAllocation(p, SnapKV(budget=64, obs=16))
    a.prepare(model, ids, P)
    _logits(model, ids)
    assert a.kv_tokens(P)["tokens"] == pytest.approx(L * H * 64)
    a = SelectAllocation(p, SnapKV(budget=P))
    a.prepare(model, ids, P)
    assert (_logits(model, ids) - ref).abs().max() < 2e-3
    # CAKE: total budget preserved up to rounding
    a = SelectAllocation(p, CAKE(budget_per_head=64, obs=16))
    a.prepare(model, ids, P)
    _logits(model, ids)
    assert abs(a.kv_tokens(P)["tokens"] - L * H * 64) <= L * H
    # RazorAttention: protected heads keep P, others sinks + W + 1 compensation token
    prot = torch.zeros(L, H, dtype=torch.bool)
    prot[3, 1] = prot[10, 0] = True
    a = SelectAllocation(p, RazorAttention(prot, W=32, n_sink=4))
    a.prepare(model, ids, P)
    _logits(model, ids)
    assert a.kv_tokens(P)["tokens"] == pytest.approx(2 * P + (L * H - 2) * (4 + 32 + 1))
    # LightTransfer: ratio 0 is the identity; ratio 0.5 streams half the layers
    a = SelectAllocation(p, LightTransfer(ratio=0.0, W=32))
    a.prepare(model, ids, P)
    assert (_logits(model, ids) - ref).abs().max() < 2e-3
    a = SelectAllocation(p, LightTransfer(ratio=0.5, W=32))
    a.prepare(model, ids, P)
    _logits(model, ids)
    assert a.kv_tokens(P)["tokens"] == pytest.approx((L // 2) * H * P + (L // 2) * H * 36)
    p.hooks.clear()


def test_frac_budgets(mt):
    """--frac: each policy meets the requested fraction of the prompt's full KV (from below, up to rounding);
    infeasible budgets raise Infeasible."""
    from amtr.competitors import Infeasible
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    P, L, H = 384, p.n_layers, p.n_kv
    prot = torch.zeros(L, H, dtype=torch.bool)
    prot[:2] = True  # 16 of 224 KV heads
    for pol, tol in ((SnapKV(frac=0.25, obs=16), 0.005), (CAKE(frac=0.25, obs=16), 0.01),
                     (RazorAttention(prot, frac=0.25), 0.01), (LightTransfer(frac=0.25, W=32), 0.04)):
        a = SelectAllocation(p, pol)
        a.prepare(model, ids, P)
        _logits(model, ids)
        f = a.kv_tokens(P)["fraction"]
        assert f <= 0.25 + 0.005 and f >= 0.25 - tol, (type(pol).__name__, f)
    with pytest.raises(Infeasible):
        SelectAllocation(p, RazorAttention(prot, frac=0.05)).prepare(model, ids, P)
    with pytest.raises(Infeasible):
        SelectAllocation(p, LightTransfer(frac=0.05, W=32)).prepare(model, ids, P)
    p.hooks.clear()


def test_razor_adapted_fits_with_window_floor(mt):
    from amtr.competitors import RazorAdapted, razor_adapted_order
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    P, L, H = 384, p.n_layers, p.n_kv
    prot = torch.zeros(L, H, dtype=torch.bool)
    prot[:4] = True  # 32 groups: published Razor is infeasible at 15%
    by_ind = prot.clone()
    by_ind[3] = False  # layer 3 is echo-only
    ind = torch.rand(L, p.n_q)
    order = razor_adapted_order(prot, ind, torch.rand(L, p.n_q), by_ind)
    assert len(order) == 32 and all(l != 3 for l, _ in order[:24]) and all(l == 3 for l, _ in order[24:])
    pol = RazorAdapted(order, L, H, frac=0.15, W_floor=16)
    a = SelectAllocation(p, pol)
    a.prepare(model, ids, P)
    _logits(model, ids)
    assert 0 < pol.n_protected < 32 and pol.inner.W >= 16
    assert a.kv_tokens(P)["fraction"] <= 0.15 + 1e-6
    assert int(pol.inner.prot.sum()) == pol.n_protected
    p.hooks.clear()


def test_streaming_frac(mt):
    from amtr.competitors import Streaming
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    a = SelectAllocation(p, Streaming(frac=0.25))
    a.prepare(model, ids, 384)
    _logits(model, ids)
    assert a.kv_tokens(384)["fraction"] == pytest.approx(0.25, abs=0.003)
    p.hooks.clear()


def test_moment_compensation_exact_for_identical_evicted_keys():
    """With identical evicted keys the first-order expansion is exact: moment compensation equals full attention."""
    from amtr.competitors import moment_compensation
    torch.manual_seed(0)
    B, Hq, Hkv, T, P, d, scale = 1, 4, 2, 3, 12, 8, 0.3
    q = torch.randn(B, Hq, T, d)
    k, v = torch.randn(B, Hkv, P, d), torch.randn(B, Hkv, P, d)
    drop = torch.zeros(Hkv, P, dtype=torch.bool)
    drop[:, 2:9] = True
    k[:, :, 2:9] = torch.randn(B, Hkv, 1, d)  # identical evicted keys per head
    G = Hq // Hkv
    kk, vv = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
    s = torch.einsum("bhtd,bhpd->bhtp", q, kk) * scale
    keepq = (~drop).repeat_interleave(G, 0)[None, :, None]
    sX = s.masked_fill(~keepq, float("-inf"))
    lse_t, o_t = torch.logsumexp(sX, -1), torch.softmax(sX, -1) @ vv
    n = drop.sum(1).float()
    k_c = (drop[None, :, :, None] * k).sum(2) / n[None, :, None]
    v_c = (drop[None, :, :, None] * v).sum(2) / n[None, :, None]
    o = moment_compensation(o_t, lse_t, q, k, v, drop, k_c, v_c, n.log(), scale)
    assert torch.allclose(o, torch.softmax(s, -1) @ vv, atol=1e-5)


def test_mass_compensation_reduces_to_mean_token_for_zero_key_variance():
    """With identical evicted keys the key variance is 0, so E2 / E3 equal the mean-token (E1) compensation."""
    from amtr.competitors import mass_compensation
    torch.manual_seed(1)
    B, Hq, Hkv, T, P, d, scale = 1, 4, 2, 3, 12, 8, 0.3
    q, k, v = torch.randn(B, Hq, T, d), torch.randn(B, Hkv, P, d), torch.randn(B, Hkv, P, d)
    drop = torch.zeros(Hkv, P, dtype=torch.bool)
    drop[:, 3:10] = True
    k[:, :, 3:10] = torch.randn(B, Hkv, 1, d)
    G = Hq // Hkv
    kk, vv = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
    s = torch.einsum("bhtd,bhpd->bhtp", q, kk) * scale
    sX = s.masked_fill(~(~drop).repeat_interleave(G, 0)[None, :, None], float("-inf"))
    lse_t, o_t = torch.logsumexp(sX, -1), torch.softmax(sX, -1) @ vv
    n = drop.sum(1).float()
    k_c = (drop[None, :, :, None] * k).sum(2) / n[None, :, None]
    v_c = (drop[None, :, :, None] * v).sum(2) / n[None, :, None]
    ref, _ = merge_compensation(o_t, lse_t, q, k_c, v_c, n.log(), scale)
    for full in (False, True):
        assert torch.allclose(mass_compensation(o_t, lse_t, q, k, drop, k_c, v_c, n.log(), scale, full), ref, atol=1e-5)


def test_reskv_reduces_to_base_and_keeps_budget(mt):
    from amtr.competitors import ResKV
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    P = 384
    a = SelectAllocation(p, SnapKV(frac=0.25, obs=16))
    a.prepare(model, ids, P)
    ref = _logits(model, ids)
    b = SelectAllocation(p, ResKV(SnapKV(obs=16), frac=0.25, grid=(0.0,)))  # r = 0 everywhere: plain SnapKV
    b.prepare(model, ids, P)
    assert (_logits(model, ids) - ref).abs().max() < 1e-4
    c = SelectAllocation(p, ResKV(SnapKV(obs=16), frac=0.25))
    c.prepare(model, ids, P)
    _logits(model, ids)
    assert c.kv_tokens(P)["fraction"] == pytest.approx(0.25, abs=0.003)  # residual entries replace main-cache slots
    p.hooks.clear()


def test_reskv_merge_single_token_entries_equal_exact_tokens():
    """A residual entry with count 1 and an open gate is exactly an extra kept token (shared softmax)."""
    from amtr.competitors import ResKV
    torch.manual_seed(2)
    B, Hq, Hkv, T, d, scale = 1, 4, 2, 3, 8, 0.3
    q = torch.randn(B, Hq, T, d)
    km, vm = torch.randn(B, Hkv, 6, d), torch.randn(B, Hkv, 6, d)
    kx, vx = torch.randn(Hkv, 2, d), torch.randn(Hkv, 2, d)
    G = Hq // Hkv
    s = torch.einsum("bhtd,bhnd->bhtn", q, km.repeat_interleave(G, 1)) * scale
    o_t, lse_t, smax = torch.softmax(s, -1) @ vm.repeat_interleave(G, 1), torch.logsumexp(s, -1), s.amax(-1)
    r = ResKV(SnapKV(), frac=0.25, tau=100.0)  # g = σ(12·(100 − p_max)) ≈ 1
    r.res[0] = (kx, vx, torch.zeros(Hkv, 2), 4)
    out = r.merge(0, o_t, lse_t, smax, q, scale)
    k_all = torch.cat([km, kx[None]], 2).repeat_interleave(G, 1)
    v_all = torch.cat([vm, vx[None]], 2).repeat_interleave(G, 1)
    ref = torch.softmax(torch.einsum("bhtd,bhnd->bhtn", q, k_all) * scale, -1) @ v_all
    assert torch.allclose(out, ref, atol=1e-5)


def test_kvzip_budget_and_chunks(mt):
    from amtr.competitors import KVzip
    model, tok, p = mt
    ids = long_docs(tok, "test", length=512, n=1)[0]
    P = 384
    pol = KVzip(tok, frac=0.25, chunk=128)  # 3 chunks: exercises the carry-over prompt
    a = SelectAllocation(p, pol)
    a.prepare(model, ids, P)
    _logits(model, ids)
    assert a.kv_tokens(P)["fraction"] == pytest.approx(0.25, abs=0.003)
    assert len(pol.keep) == p.n_layers and all(k.shape == (p.n_kv, P) for k in pol.keep.values())
    p.hooks.clear()


def test_reskv_merge_head_without_entries_is_finite_and_unchanged():
    """A KV head whose residual set is empty (padding logc = −inf) must return its main-cache output unchanged."""
    from amtr.competitors import ResKV
    torch.manual_seed(4)
    B, Hq, Hkv, T, d = 1, 4, 2, 3, 8
    q = torch.randn(B, Hq, T, d)
    o_t, lse_t, smax = torch.randn(B, Hq, T, d), torch.randn(B, Hq, T), torch.randn(B, Hq, T)
    r = ResKV(SnapKV(), frac=0.25)
    lc = torch.full((Hkv, 2), float("-inf"))
    lc[1] = 0.0  # head 0: no entries; head 1: two entries
    r.res[0] = (torch.randn(Hkv, 2, d), torch.randn(Hkv, 2, d), lc, 2)
    out = r.merge(0, o_t, lse_t, smax, q, 0.3)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[:, :2], o_t[:, :2])  # query heads of KV head 0 untouched


def test_nostate_control_init_equals_razor_compensation_and_grads_finite():
    """No-state control: at init it is exactly Razor's compensation token; gradients are finite (incl. empty heads)."""
    from amtr.nostate import NoStateComp
    torch.manual_seed(6)
    B, Hq, Hkv, P, T, d, scale = 1, 4, 2, 24, 5, 16, 0.25
    N = P + T
    q, k, v = torch.randn(B, Hq, N, d), torch.randn(B, Hkv, N, d), torch.randn(B, Hkv, N, d)
    o_X, lse_X = torch.randn(B, Hq, T, d), torch.randn(B, Hq, T)
    ev = torch.zeros(Hkv, P, dtype=torch.bool)
    ev[0, 4:18] = True  # head 1: nothing evicted
    m = NoStateComp(Hq, Hkv, d, hidden=8, gate_hidden=4)
    o = m.prefill_readout_masked(q, k, v, q, k, o_X, lse_X, scale, P, ev)
    n = ev.sum(1).clamp_min(1).float()
    kc = torch.einsum("hp,bhpd->bhd", ev.float(), k[:, :, :P]) / n[None, :, None]
    vc = torch.einsum("hp,bhpd->bhd", ev.float(), v[:, :, :P]) / n[None, :, None]
    logn = torch.where(ev.any(1), n.log(), torch.full_like(n, float("-inf")))
    ref, _ = merge_compensation(o_X, lse_X, q[:, :, P:], kc, vc, logn, scale)
    assert torch.allclose(o, ref, atol=1e-5)
    o.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in m.parameters()) >= 2
