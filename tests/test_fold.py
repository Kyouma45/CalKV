import math

import torch

from amtr.attention_math import decomposed_attention
from amtr.fold import FoldConfig, FoldLayer, evicted_running_stats, tau_preset


def _toy(N=300, Hq=4, Hkv=2, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k, v = torch.randn(1, Hq, N, d, generator=g), torch.randn(1, Hkv, N, d, generator=g), torch.randn(1, Hkv, N, d, generator=g)
    return q, k, v


def test_running_stats_match_bruteforce():
    q, k, v = _toy()
    W, ns, scale = 32, 3, 0.25
    n, f1, vbar, *_ = evicted_running_stats(q, k, v, W, ns, scale)
    t = 200  # stream index t - s0
    E = slice(ns, t - W + 1)
    s = t - ns - W
    assert n[s] == t - W - ns + 1
    h = 3  # query head 3 -> kv head 1
    assert torch.allclose(vbar[0, h, s], v[0, 1, E].mean(0), atol=1e-5)
    assert torch.allclose(f1[0, h, s], scale * (q[0, h, t] @ k[0, 1, E].T).mean(), atol=1e-5)


def test_moment_and_mean_are_exact_when_scores_constant():
    """If all evicted scores are equal, the compensation token and moment expansion are exact."""
    q, k, v = _toy()
    k = torch.zeros_like(k)  # all scores 0 -> uniform attention
    W, ns = 32, 3
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    for kind in ("mean", "moment"):
        fold = FoldLayer(FoldConfig(kind=kind, W=W, n_sink=ns), 4, 2, 16)
        o, lam = fold(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        assert torch.allclose(o, dec.o_full, atol=1e-5), kind
        assert torch.allclose(lam, dec.lam, atol=1e-5)


def test_moment_beats_mean_for_small_score_spread():
    q, k, v = _toy()
    k = k * 0.1  # small score spread -> first-order expansion accurate
    W, ns, sc = 32, 3, 0.25
    dec = decomposed_attention(q, k, v, W, ns, scale=sc)
    errs = {}
    for kind in ("evict", "mean", "moment"):
        o, _ = FoldLayer(FoldConfig(kind=kind, W=W, n_sink=ns), 4, 2, 16)(q, k, v, q, k, dec.o_X, dec.lse_X, sc)
        errs[kind] = (o - dec.o_full).square().sum().item()
    assert errs["moment"] < errs["mean"] < errs["evict"]


def test_gdn_shapes_causality_and_grad():
    q, k, v = _toy(N=260)
    W, ns = 32, 3
    dec = decomposed_attention(q, k, v, W, ns)
    for fusion in ("lse", "router"):
        cfg = FoldConfig(kind="gdn", W=W, n_sink=ns, taus=tau_preset("evict_rel", W), d_feat=16, fusion=fusion, chunk=16)
        fold = FoldLayer(cfg, 4, 2, 16)
        o, lam = fold(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        assert o.shape == dec.o_full.shape and torch.all(lam[..., : W + ns] == 1)
        assert torch.equal(o[..., : W + ns, :], dec.o_X[..., : W + ns, :])
        (o - dec.o_full).square().mean().backward()
        assert all(p.grad is not None for n_, p in fold.named_parameters() if not n_.startswith(("g_", "w_fuse", "b_fuse", "w_route", "b_route"))
                   or (fusion == "router") == n_.startswith(("w_fuse", "b_fuse")))
    # causality: perturbing token 200 must not change outputs before 200 (in the eviction region)
    cfg = FoldConfig(kind="gdn", W=W, n_sink=ns, taus=tau_preset("evict_rel", W), d_feat=16, chunk=16)
    fold = FoldLayer(cfg, 4, 2, 16)
    with torch.no_grad():
        o1, _ = fold(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, 200] += 5.0
        v2[:, :, 200] += 5.0
        o2, _ = fold(q, k2, v2, q, k2, dec.o_X, dec.lse_X, 0.25)
    # token 200 enters the state only at query t = 200 + W
    assert torch.allclose(o1[..., : 200 + W, :], o2[..., : 200 + W, :], atol=1e-6)
    assert not torch.allclose(o1[..., 200 + W :, :], o2[..., 200 + W :, :])


def test_state_memory_accounting():
    d = 128
    assert FoldConfig(kind="gdn", taus=tau_preset("evict_rel", 512)).state_floats_per_kv_head(d) == 3 * d * d + d + 1
    assert FoldConfig(kind="gdn", taus=tau_preset("single", 512), d_feat=3 * d).state_floats_per_kv_head(d) == 3 * d * d + d + 1
    assert math.isclose(tau_preset("evict_rel", 512)[1][0], 512)


from amtr.bank import BankConfig, FoldBank, bands  # noqa: E402


def test_bank_untrained_equals_mean_compensation():
    """W_o' = 0 and a zero gate MLP output => the untrained bank is exactly the B1 compensation token."""
    q, k, v = _toy()
    W, ns = 32, 3
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    b1, _ = FoldLayer(FoldConfig(kind="mean", W=W, n_sink=ns), 4, 2, 16)(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
    cfg = BankConfig(W=W, n_sink=ns, taus=bands("window_rel", W), d_feat=16, chunk=16)
    o, lam, aux = FoldBank(cfg, 4, 2, 16)(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
    assert torch.allclose(o, b1, atol=1e-5)


def test_bank_variants_run_grad_and_causal():
    q, k, v = _toy(N=260)
    W, ns = 32, 3
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    for kw in (dict(), dict(op="gdn", surprise_long=False), dict(gate="q"), dict(taus=bands("free", W), surprise_long=False),
               dict(taus=bands("abs", W)), dict(taus=((8.0, 1e6),), regimes=("moderate",), surprise_long=False, d_feat=48)):
        cfg = BankConfig(W=W, n_sink=ns, d_feat=kw.pop("d_feat", 16), chunk=16, **kw)
        bank = FoldBank(cfg, 4, 2, 16)
        with torch.no_grad():
            bank.w_o.normal_(0, 0.1)  # make the bank readout matter
        o, lam, aux = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        assert o.shape == dec.o_full.shape and torch.isfinite(o).all()
        ((o - dec.o_full).square().mean() + aux["l1"]).backward()
        assert bank.g_w2.grad.abs().sum() > 0 and bank.w_o.grad.abs().sum() > 0
        with torch.no_grad():  # causality: token 200 enters the bank at query 200 + W
            k2, v2 = k.clone(), v.clone()
            k2[:, :, 200] += 3.0
            v2[:, :, 200] += 3.0
            o2, _, _ = bank(q, k2, v2, q, k2, dec.o_X, dec.lse_X, 0.25)
            o1, _, _ = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        assert torch.allclose(o1[..., : 200 + W, :], o2[..., : 200 + W, :], atol=1e-5)


def test_bank_bands_and_accounting():
    assert bands("window_rel", 512) == ((128, 512), (512, 4096), (4096, 1e6))
    lo, hi = bands("abs", 512)[0]
    assert abs(lo - 1.4427) < 1e-3 and abs(hi - 9.49) < 0.01  # α ∈ [0.5, 0.9]
    assert round(BankConfig(d_feat=128).bank_tokens_per_kv_head(128)) == 385  # 384 + running key sum


def test_erase_guard_makes_transition_non_expansive():
    from amtr.bank import erase_guard
    torch.manual_seed(0)
    d = 32
    k = torch.nn.functional.normalize(torch.randn(200, d, dtype=torch.float64), dim=-1)
    b = torch.rand(200, d, dtype=torch.float64)
    for tau in (4.0, 128.0, 8192.0):
        la = torch.full((200, d), -1.0 / tau, dtype=torch.float64) * (0.5 + torch.rand(200, d, dtype=torch.float64))
        def norms(bb):
            M = (torch.eye(d, dtype=torch.float64) - k[:, :, None] * (bb * k)[:, None, :]) * la.exp()[:, None, :]
            return torch.linalg.matrix_norm(M, ord=2)
        if tau >= 128:  # with slow decay the unguarded channel-wise erase is expansive
            assert norms(b).max() > 1.0
        bg = erase_guard(k, b, la)
        assert norms(bg).max() <= 1.0 + 1e-9
        assert (bg >= 0).all() and (bg <= 1).all()
        # scalar (uniform) erase gates are untouched
        bs = torch.full_like(b, 0.7)
        assert torch.allclose(erase_guard(k, bs, la), bs)


def test_bank_window_base_equals_drop_at_init():
    q, k, v = _toy()
    W, ns = 32, 3
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    cfg = BankConfig(W=W, n_sink=ns, taus=bands("window_rel", W), d_feat=16, chunk=16, base="window")
    o, _, _ = FoldBank(cfg, 4, 2, 16)(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
    assert torch.allclose(o, dec.o_X, atol=1e-5)


def test_bank_prefill_readout_matches_streaming_forward_at_P():
    """At the boundary query t = P, folding E = [n_sink, P−W] once and reading the final state must equal the
    streaming forward (state after token P−W) given the same exact set."""
    torch.manual_seed(0)
    q, k, v = _toy(N=300)
    W, ns, P = 32, 3, 250
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    cfg = BankConfig(W=W, n_sink=ns, taus=bands("window_rel", W), d_feat=16, chunk=16)
    bank = FoldBank(cfg, 4, 2, 16)
    with torch.no_grad():
        bank.w_o.normal_(0, 0.1)
        for prm in (bank.w_r, bank.g_w2):
            prm.normal_(0, 0.05)
        o_stream, _, _ = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        o_pre = bank.prefill_readout(q, k, v, q, k, dec.o_X[:, :, P:], dec.lse_X[:, :, P:], 0.25, P, E_end=P - W + 1)
    assert torch.allclose(o_pre[:, :, 0], o_stream[:, :, P], atol=1e-4), (o_pre[:, :, 0] - o_stream[:, :, P]).abs().max()


def test_masked_attention_full_keep_equals_causal_tail():
    from amtr.policies import masked_attention
    torch.manual_seed(0)
    q, k, v = _toy(N=200)
    P = 150
    ref = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                                                           is_causal=True, scale=0.25)
    o, lse = masked_attention(q[:, :, P:], k, v, torch.ones(2, P, dtype=torch.bool), P, 0.25, q_chunk=16)
    assert torch.allclose(o, ref[:, :, P:], atol=1e-5)
    # keeping only sinks + last 10 prompt keys == decomposition's exact set restricted accordingly
    keep = torch.zeros(2, P, dtype=torch.bool)
    keep[:, :3] = True
    keep[:, P - 10:] = True
    o2, _ = masked_attention(q[:, :, P:], k, v, keep, P, 0.25)
    s = torch.einsum("bhqd,bhkd->bhqk", q[:, :, P:], k.repeat_interleave(2, 1)) * 0.25
    j = torch.arange(200)
    t = torch.arange(P, 200)
    m = ((j[None] < 3) | ((j[None] >= P - 10) & (j[None] < P)) | ((j[None] >= P) & (j[None] <= t[:, None])))
    ref2 = torch.softmax(s.masked_fill(~m, float("-inf")), -1) @ v.repeat_interleave(2, 1)
    assert torch.allclose(o2, ref2, atol=1e-5)


def test_bank_head_groups_equal_full_forward_and_gradients():
    """Banks of different KV heads are independent: per-group forwards concatenate to the full forward, and
    accumulating a head-decomposed loss over groups reproduces the full-loss gradients exactly."""
    torch.manual_seed(0)
    q, k, v = _toy(N=200, Hq=8, Hkv=4)
    W, ns = 32, 3
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    cfg = BankConfig(W=W, n_sink=ns, taus=bands("window_rel", W), d_feat=16, chunk=16)
    bank = FoldBank(cfg, 8, 4, 16)
    with torch.no_grad():
        bank.w_o.normal_(0, 0.1)
        bank.g_w2.normal_(0, 0.05)
    o_full, lam_full, _ = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
    tgt = dec.o_full
    loss_full = (o_full - tgt).square().sum() / tgt.square().sum()
    loss_full.backward()
    g_full = {n: p.grad.clone() for n, p in bank.named_parameters() if p.grad is not None}
    bank.zero_grad()
    parts = []
    for grp in (torch.tensor([0, 1]), torch.tensor([2, 3])):
        o_g, _, _ = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25, kv=grp)
        qi = bank._q_index(grp)
        ((o_g - tgt[:, qi]).square().sum() / tgt.square().sum()).backward()
        parts.append(o_g.detach())
    assert torch.allclose(torch.cat(parts, 1), o_full.detach(), atol=1e-5)
    for n, p in bank.named_parameters():
        if n in g_full:
            assert torch.allclose(p.grad, g_full[n], atol=1e-6, rtol=1e-4), n


def test_bank_sub_heads_prefill_matches_stream_causal_and_bytes():
    """Multi-head memory: prefill readout equals the streaming forward at t = P; causal; gradients flow; bytes / H."""
    torch.manual_seed(0)
    q, k, v = _toy(N=300)
    W, ns, P = 32, 3, 250
    dec = decomposed_attention(q, k, v, W, ns, scale=0.25)
    for H, kw in ((2, dict()), (4, dict(taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False))):
        cfg = BankConfig(W=W, n_sink=ns, d_feat=16, chunk=16, sub_heads=H, **kw)
        bank = FoldBank(cfg, 4, 2, 16)
        with torch.no_grad():
            bank.w_o.normal_(0, 0.1)
            bank.g_w2.normal_(0, 0.05)
            o_s, _, _ = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
            o_p = bank.prefill_readout(q, k, v, q, k, dec.o_X[:, :, P:], dec.lse_X[:, :, P:], 0.25, P, E_end=P - W + 1)
        assert torch.allclose(o_p[:, :, 0], o_s[:, :, P], atol=1e-4), (H, (o_p[:, :, 0] - o_s[:, :, P]).abs().max())
        o, _, aux = bank(q, k, v, q, k, dec.o_X, dec.lse_X, 0.25)
        ((o - dec.o_full).square().mean() + aux["l1"]).backward()
        assert bank.g_w2.grad.abs().sum() > 0 and bank.phi_k.grad.abs().sum() > 0
        with torch.no_grad():
            k2 = k.clone()
            k2[:, :, 200] += 3.0
            o2, _, _ = bank(q, k2, v, q, k2, dec.o_X, dec.lse_X, 0.25)
        assert torch.allclose(o.detach()[..., : 200 + W, :], o2[..., : 200 + W, :], atol=1e-5)
    full = BankConfig(d_feat=128).bank_tokens_per_kv_head(128, 2)
    assert abs(BankConfig(d_feat=128, sub_heads=2).bank_tokens_per_kv_head(128, 2) - (3 * 128 * 128 / 2 + 129) * 2 / (4 * 128)) < 1e-6
    assert full > BankConfig(d_feat=128, sub_heads=4).bank_tokens_per_kv_head(128, 2)


def test_masked_bank_readout_equals_window_readout():
    """v2: folding an arbitrary evicted set with identity updates for kept tokens reproduces the contiguous
    window-eviction readout when the evicted set is exactly [n_sink, P - W)."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    sys.argv = sys.argv[:1]
    from phase2_layer import variants
    torch.manual_seed(3)
    Hq, Hkv, d, P, Tq, W = 4, 2, 16, 96, 7, 32
    cfg, _ = variants(W, d)["B3"]
    cfg.n_sink, cfg.chunk = 3, 16
    bank = FoldBank(cfg, Hq, Hkv, d)
    with torch.no_grad():
        for n, p in bank.named_parameters():
            if n in ("w_o", "g_w2", "z_w2"):
                p.normal_(0, 0.1)
    N = P + Tq
    q, k, v = torch.randn(1, Hq, N, d), torch.randn(1, Hkv, N, d), torch.randn(1, Hkv, N, d)
    o_X, lse_X = torch.randn(1, Hq, Tq, d), torch.randn(1, Hq, Tq)
    ref = bank.prefill_readout(q, k, v, q, k, o_X, lse_X, 0.25, P, E_end=P - W)
    ev = torch.zeros(Hkv, P, dtype=torch.bool)
    ev[:, cfg.n_sink:P - W] = True
    out = bank.prefill_readout_masked(q, k, v, q, k, o_X, lse_X, 0.25, P, ev)
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()
