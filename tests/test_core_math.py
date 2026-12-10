import math

import pytest
import torch

from amtr.attention_math import decomposed_attention, region_masks, windowed_sdpa
from amtr.delta_rule import chunk_gated_delta_rule, recurrent_gated_delta_rule
from amtr.rope import apply_rope, invert_rope

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _rope_tables(N, d, theta=1e6):
    inv = 1.0 / theta ** (torch.arange(0, d, 2).float() / d)
    freqs = torch.outer(torch.arange(N).float(), inv)
    emb = torch.cat([freqs, freqs], -1)[None]
    return emb.cos(), emb.sin()


def test_rope_inverse_exact():
    torch.manual_seed(0)
    cos, sin = _rope_tables(300, 128)
    x = torch.randn(2, 4, 300, 128)
    assert torch.allclose(invert_rope(apply_rope(x, cos, sin), cos, sin), x, atol=1e-5)


def test_region_masks_semantics():
    W, ns, N = 4, 2, 12
    exact, ev = region_masks(torch.arange(N), N, W, ns)
    t = 10  # exact: sinks {0,1} + window {7..10}; evicted {2..6}
    assert exact[t].nonzero().flatten().tolist() == [0, 1, 7, 8, 9, 10]
    assert ev[t].nonzero().flatten().tolist() == [2, 3, 4, 5, 6]
    assert ev[: ns + W].sum() == 0  # nothing evicted before t = n_sink + W
    assert ev[ns + W].nonzero().flatten().tolist() == [ns]


@pytest.mark.parametrize("device", DEVICES)
def test_decomposition_identity_and_full(device):
    torch.manual_seed(0)
    B, Hq, Hkv, N, d = 1, 4, 2, 200, 32
    q, k, v = torch.randn(B, Hq, N, d), torch.randn(B, Hkv, N, d), torch.randn(B, Hkv, N, d)
    q, k, v = q.to(device), k.to(device), v.to(device)
    dec = decomposed_attention(q, k, v, W=16, n_sink=3, q_chunk=64, with_stats=True)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
    assert torch.allclose(dec.o_full, ref, atol=1e-4)
    lam = dec.lam[..., None]
    recon = lam * dec.o_X + (1 - lam) * dec.o_E
    assert torch.allclose(recon, dec.o_full, atol=1e-5)
    # window output equals masked SDPA
    assert torch.allclose(dec.o_X, windowed_sdpa(q, k, v, 16, 3), atol=1e-4)
    # nothing evicted early on -> λ = 1, headroom = 0
    assert torch.all(dec.lam[..., : 3 + 16] == 1)
    assert torch.all(dec.stats["headroom"][..., : 3 + 16] == 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("delta", [True, False])
def test_chunk_matches_recurrent(device, delta):
    torch.manual_seed(0)
    B, H, T, dk, dv = 2, 3, 150, 16, 24
    q = torch.randn(B, H, T, dk)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, dk), dim=-1)
    v = torch.randn(B, H, T, dv)
    log_alpha = torch.log(torch.empty(B, H, T).uniform_(0.5, 1.0))
    beta = torch.rand(B, H, T)
    S0 = torch.randn(B, H, dk, dv) * 0.1
    args = [x.to(device) for x in (q, k, v, log_alpha, beta)]
    o_ref, S_ref = recurrent_gated_delta_rule(*args, initial_state=S0.to(device), delta=delta)
    o_chk, S_chk = chunk_gated_delta_rule(*args, chunk_size=32, initial_state=S0.to(device), delta=delta)
    assert torch.allclose(o_ref, o_chk, atol=1e-4), (o_ref - o_chk).abs().max()
    assert torch.allclose(S_ref, S_chk, atol=1e-4)


def test_delta_rule_recalls_orthogonal_associations():
    """With α=1, β=1 and orthonormal keys, the delta rule stores associations exactly."""
    d = 32
    K = torch.linalg.qr(torch.randn(d, d))[0][:20]  # 20 orthonormal keys
    V = torch.randn(20, 8)
    q = K[None, None]  # query with the same keys
    o, S = recurrent_gated_delta_rule(q, K[None, None], V[None, None], torch.zeros(1, 1, 20), torch.ones(1, 1, 20))
    readout = K @ S[0, 0]
    assert torch.allclose(readout, V, atol=1e-4)


def test_chunk_grad_flows():
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 70, 8), torch.nn.functional.normalize(torch.randn(1, 2, 70, 8), dim=-1)
    v = torch.randn(1, 2, 70, 8)
    la = torch.full((1, 2, 70), math.log(0.95), requires_grad=True)
    b = torch.full((1, 2, 70), 0.5, requires_grad=True)
    o, _ = chunk_gated_delta_rule(q, k, v, la, b, chunk_size=32)
    o.square().sum().backward()
    assert la.grad is not None and torch.isfinite(la.grad).all() and b.grad.abs().sum() > 0


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_queries(device):
    """Grouped (GQA) queries == running each query group separately."""
    torch.manual_seed(0)
    B, H, G, T, dk, dv = 1, 2, 3, 90, 8, 8
    q = torch.randn(B, H, G, T, dk, device=device)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, dk, device=device), dim=-1)
    v = torch.randn(B, H, T, dv, device=device)
    la = torch.log(torch.empty(B, H, T, device=device).uniform_(0.8, 1.0))
    b = torch.rand(B, H, T, device=device)
    o_grp, _ = chunk_gated_delta_rule(q, k, v, la, b, chunk_size=32)
    o_rec, _ = recurrent_gated_delta_rule(q, k, v, la, b)
    assert torch.allclose(o_grp, o_rec, atol=1e-4)
    for g in range(G):
        o_g, _ = chunk_gated_delta_rule(q[:, :, g], k, v, la, b, chunk_size=32)
        assert torch.allclose(o_grp[:, :, g], o_g, atol=1e-5)


from amtr.delta_rule import chunk_gdn2, recurrent_gdn2  # noqa: E402


def _gdn2_inputs(device, B=1, H=2, G=2, T=100, dk=16, dv=12, min_tau=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, G, T, dk, generator=g)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, dk, generator=g), dim=-1)
    v = torch.randn(B, H, T, dv, generator=g)
    tau = min_tau * torch.exp(torch.rand(B, H, T, dk, generator=g) * 6)  # τ in [min_tau, ~400·min_tau]
    la = -1.0 / tau
    b, w = torch.rand(B, H, T, dk, generator=g), torch.rand(B, H, T, dv, generator=g)
    return [x.to(device) for x in (q, k, v, la, b, w)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("min_tau", [1.0, 64.0])
def test_gdn2_chunk_matches_recurrent(device, min_tau):
    args = _gdn2_inputs(device, min_tau=min_tau)
    S0 = (torch.randn(1, 2, 16, 12) * 0.1).to(device)
    o_r, S_r = recurrent_gdn2(*args, initial_state=S0)
    o_c, S_c = chunk_gdn2(*args, chunk_size=32, initial_state=S0)
    assert torch.allclose(o_r, o_c, atol=1e-4), (o_r - o_c).abs().max()
    assert torch.allclose(S_r, S_c, atol=1e-4)


def test_gdn2_reduces_to_gated_delta_rule():
    """b = w = β·1 and scalar α -> Gated DeltaNet."""
    q, k, v, la, b, w = _gdn2_inputs("cpu", G=1)
    q = q[:, :, 0]
    la_s, beta = la[..., 0], b[..., 0]
    o2, _ = chunk_gdn2(q, k, v, la_s[..., None].expand_as(la), beta[..., None].expand_as(b), beta[..., None].expand_as(w))
    o1, _ = chunk_gated_delta_rule(q, k, v, la_s, beta, chunk_size=32)
    assert torch.allclose(o1, o2, atol=1e-4)


def test_gdn2_grad_flows():
    q, k, v, la, b, w = _gdn2_inputs("cpu", T=70)
    for x in (la, b, w):
        x.requires_grad_(True)
    o, _ = chunk_gdn2(q, k, v, la, b, w, chunk_size=32)
    o.square().sum().backward()
    assert all(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0 for x in (la, b, w))


from amtr.delta_rule import chunk_gdn2_hooked  # noqa: E402


@pytest.mark.parametrize("device", DEVICES)
def test_gdn2_hooked_matches_and_hook_is_chunk_lagged(device):
    args = _gdn2_inputs(device, T=128)
    o_ref, _ = recurrent_gdn2(*args)
    o_h, _ = chunk_gdn2_hooked(*args, chunk_size=32)
    assert torch.allclose(o_ref, o_h, atol=1e-4)
    # a hook that zeroes writes in chunk 2 only == recurrent run with w zeroed on those tokens
    calls = {"i": 0}

    def hook(S, k_i, v_i, w_i):
        out = torch.zeros_like(w_i) if calls["i"] == 2 else w_i
        calls["i"] += 1
        return out
    o_h2, _ = chunk_gdn2_hooked(*args, chunk_size=32, w_hook=hook)
    q, k, v, la, b, w = args
    w2 = w.clone()
    w2[:, :, 64:96] = 0
    o_ref2, _ = recurrent_gdn2(q, k, v, la, b, w2)
    assert torch.allclose(o_ref2, o_h2, atol=1e-4)


def test_exact_set_attention_matches_decomposition():
    from amtr.attention_math import exact_set_attention
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 4, 300, 16), torch.randn(1, 2, 300, 16), torch.randn(1, 2, 300, 16)
    dec = decomposed_attention(q, k, v, W=40, n_sink=3, q_chunk=64)
    o, lse = exact_set_attention(q, k, v, W=40, n_sink=3, q_chunk=64)
    assert torch.allclose(o, dec.o_X, atol=1e-5) and torch.allclose(lse, dec.lse_X, atol=1e-5)


def test_causal_attention_chunked_matches_sdpa_and_grads():
    from amtr.attention_math import causal_attention_chunked
    torch.manual_seed(0)
    q = torch.randn(1, 4, 300, 16, requires_grad=True)
    k = torch.randn(1, 2, 300, 16, requires_grad=True)
    v = torch.randn(1, 2, 300, 16, requires_grad=True)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                                                           is_causal=True, scale=0.25)
    out = causal_attention_chunked(q, k, v, 0.25, chunk=64)
    assert torch.allclose(out, ref, atol=1e-5)
    g_ref = torch.autograd.grad(ref.square().sum(), (q, k, v))
    g_out = torch.autograd.grad(out.square().sum(), (q, k, v))
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(g_ref, g_out))
