"""Registration 5 §5 batched decode engine (amtr/decode_batch.py) on Qwen3-0.6B-Base, CPU, fp32. The 8B fp32 gates run
on the timing GPU (scripts/batch_parity.py); these check the same properties on the small model first."""
import pytest
import torch

from amtr.data import load_model, long_docs
from amtr.decode import CompressedKV
from amtr.decode_batch import ARMS, BatchedCompressedKV, SkipCalKV, arm_policy_fn, simulate_logits
from amtr.lora import DecodeLoRA
from amtr.nostate import NoStateComp
from amtr.patching import AttentionPatcher

N, P = 640, 512


@pytest.fixture(scope="module")
def S():
    model, tok = load_model(device="cpu", dtype=torch.float32)
    p = AttentionPatcher(model)
    docs = long_docs(tok, "test", length=N, n=2)
    L, H, d = p.n_layers, p.n_kv, p.head_dim
    g = torch.Generator().manual_seed(0)
    prot = torch.zeros(L * H, dtype=torch.bool)
    prot[torch.randperm(L * H, generator=g)[:16]] = True  # 16 protected KV heads (Razor stays feasible at P = 512)
    prot = prot.view(L, H)

    def bank():
        out = {}
        for l in range(L):
            m = NoStateComp(p.n_q, H, d)
            with torch.no_grad():  # non-trivial readout (the zero init would equal Razor's token)
                m.w2.normal_(0, 0.02, generator=g)
                m.z_w2.normal_(0, 0.5, generator=g)
            out[l] = m.eval()
        return out

    loras = {}
    for l in range(L):
        m = DecodeLoRA(model.model.layers[l].self_attn, 8)
        with torch.no_grad():
            for n in "qkvo":
                getattr(m, f"B_{n}").normal_(0, 0.01, generator=g)
        loras[l] = m.eval()
    return {"model": model, "p": p, "docs": docs, "prot": prot, "br": bank(), "bc": bank(), "lora": loras}


def _fn(S, name):
    return arm_policy_fn(name, S["prot"], 0.25, 0.25, S["br"], S["bc"])


def _kw(S, name):
    return {"lora": S["lora"], "lora_merged": name.endswith("_merged")} if name.startswith("razor_lora") else {}


def _batched(S, name, docs):
    eng = BatchedCompressedKV(S["model"], S["p"], _fn(S, name), **_kw(S, name))
    l0 = eng.prefill([x[:P] for x in docs])
    l1 = eng.step(torch.stack([x[P:N - 1] for x in docs]))
    eng.close()
    return eng, torch.cat([l0[:, None], l1], 1).float()


def test_skip_readout_equals_full_readout():
    torch.manual_seed(0)
    Hq, Hkv, d, B, T = 16, 8, 128, 3, 2
    bank = NoStateComp(Hq, Hkv, d)
    with torch.no_grad():
        bank.w2.normal_(0, 0.05)
        bank.z_w2.normal_(0, 0.5)
    n_h = torch.randint(1, 50, (B, Hkv)).float()
    n_h[:, [1, 5]] = 0  # heads that evict nothing in every sequence (skipped)
    n_h[0, 3] = 0  # evicts nothing in one sequence only (not skipped; lambda = 1 there)
    nn_, kbar, vbar = n_h.clamp_min(1), torch.randn(B, Hkv, d), torch.randn(B, Hkv, d)
    q, q_r, o_X = torch.randn(B, Hq, T, d), torch.randn(B, Hq, T, d), torch.randn(B, Hq, T, d)
    lse = torch.randn(B, Hq, T)
    ev = (n_h > 0).any(0).nonzero().squeeze(1)
    m = SkipCalKV(bank, 0.088, ev, Hq // Hkv)
    out = m(q, q_r, o_X, lse, (n_h == 0).repeat_interleave(2, 1), nn_, kbar, vbar)
    for b in range(B):  # the original readout, one sequence at a time
        ref = bank.readout(q[b:b + 1], q_r[b:b + 1], o_X[b:b + 1], lse[b:b + 1], 0.088,
                           (n_h[b], nn_[b], kbar[b:b + 1], vbar[b:b + 1]))
        assert (out[b:b + 1] - ref).abs().max() < 1e-5
    skipped = torch.tensor([2, 3, 10, 11])  # query heads of KV heads 1 and 5
    assert torch.equal(out[:, skipped], o_X[:, skipped])


@pytest.mark.parametrize("name", ARMS)
def test_batch1_equals_packed_engine(S, name):
    ids = S["docs"][0]
    eng = CompressedKV(S["model"], S["p"], _fn(S, name)(), layout="packed", **_kw(S, name))
    ref = torch.cat([eng.prefill(ids[:P])[None], eng.step(ids[P:N - 1])]).float()
    eng.close()
    beng, out = _batched(S, name, [ids])
    # fp32 rounding only (head-subset / batched einsums vs the B = 1 ones; logits ~10): 50x below the 0.05 gate
    assert (out[0] - ref).abs().max() < 1e-3
    assert torch.equal(out[0].argmax(-1), ref.argmax(-1))
    assert beng.kv_fraction()[0] == pytest.approx(eng.kv_tokens()["fraction"], abs=1e-9)


@pytest.mark.parametrize("name", ARMS)
def test_batch2_each_sequence_matches_its_simulation(S, name):
    eng, out = _batched(S, name, S["docs"])
    fr = eng.kv_fraction()
    for i, ids in enumerate(S["docs"]):
        sim, kv = simulate_logits(S["model"], S["p"], ids, P, _fn(S, name)(),
                                  S["lora"] if name.startswith("razor_lora") else None)
        tgt = ids[P:N]
        nll = lambda lg: float(-torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).mean())  # noqa: E731
        assert abs(nll(out[i]) - nll(sim)) < 1e-4  # December item 2 thresholds
        assert float((out[i].argmax(-1) == sim.argmax(-1)).float().mean()) >= 0.999
        assert float((out[i] - sim).abs().max()) < 0.05
        assert fr[i] == pytest.approx(kv, abs=1e-3)


@pytest.mark.parametrize("name", ARMS)
def test_kv_release_and_padding(S, name):
    eng = BatchedCompressedKV(S["model"], S["p"], _fn(S, name), **_kw(S, name))
    eng.prefill([x[:P] for x in S["docs"]])
    for c in eng.cache.values():  # nothing in the cache is a view into a prompt's full K / V
        for _, K, V, _, _ in c["buckets"]:
            for t in (K, V):
                assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
    pad = eng.padding()
    if name.startswith("cake"):
        assert pad["padded"] >= 0
    else:  # RazorAttention / full: the same kept sets for every prompt
        assert pad["padded"] == 0
    cb = eng.cache_bytes()
    assert cb["padding"] == pad["padded"] * 2 * S["p"].head_dim * 4  # K + V, fp32
    eng.close()
