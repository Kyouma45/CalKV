"""Integration tests against the real (locally cached) Qwen3-0.6B-Base checkpoint."""
import pytest
import torch

from amtr.data import load_model, long_docs, make_niah
from amtr.patching import AttentionPatcher
from amtr.rope import invert_rope


@pytest.fixture(scope="module")
def model_tok():
    return load_model()


def test_patched_full_matches_hf(model_tok):
    model, tok = model_tok
    ids = long_docs(tok, "test", length=1024, n=1)[0][None].to(model.device)
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        p = AttentionPatcher(model)
        out = model(ids, use_cache=False).logits
        p.remove()
        again = model(ids, use_cache=False).logits
    assert (ref - out).abs().max() < 1e-3
    assert torch.equal(ref, again)  # removal restores the original forward


def test_rope_inverse_on_model_keys(model_tok):
    model, tok = model_tok
    ids = long_docs(tok, "test", length=256, n=1)[0][None].to(model.device)
    seen = {}

    def hook(ctx):
        seen["err"] = (invert_rope(ctx.k_r, ctx.cos, ctx.sin) - ctx.k).abs().max().item()
        return None

    p = AttentionPatcher(model)
    p.hooks[5] = hook
    with torch.no_grad():
        model(ids, use_cache=False)
    p.remove()
    assert seen["err"] < 1e-4


def test_eviction_with_huge_window_is_identity(model_tok):
    model, tok = model_tok
    ids = long_docs(tok, "test", length=512, n=1)[0][None].to(model.device)
    p = AttentionPatcher(model)
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        p.set_eviction(torch.ones(p.n_layers, p.n_kv, dtype=torch.bool), W=10_000, n_sink=4)
        out = model(ids, use_cache=False).logits
        p.set_eviction(torch.ones(p.n_layers, p.n_kv, dtype=torch.bool), W=64, n_sink=4)
        small = model(ids, use_cache=False).logits
    p.remove()
    assert (ref - out).abs().max() < 1e-3
    assert (ref - small).abs().max() > 1e-2  # a tiny window does change the output


def test_niah_construction(model_tok):
    _, tok = model_tok
    ex = make_niah(tok, 2048, n_keys=3, seed=1)
    assert ex.input_ids.shape[0] == 2048
    text = tok.decode(ex.input_ids[ex.answer_start: ex.answer_start + ex.answer_len])
    assert text.strip().isdigit() and len(text.strip()) == 7
    for pos in ex.needle_positions:
        assert "secret number" in tok.decode(ex.input_ids[pos: pos + 12])


def test_prefix_runner_matches_full_model(model_tok):
    from amtr.data import doc_nll
    from amtr.profiling import PrefixRunner
    model, tok = model_tok
    doc = long_docs(tok, "test", length=768, n=1)[0]
    ref = doc_nll(model, [doc], model.device, start=100)
    p = AttentionPatcher(model)
    r = PrefixRunner(model)
    pref = r.prefix(doc)
    assert abs(r.nll(pref, 0, 100) - ref) < 1e-4
    assert abs(r.nll(pref, 17, 100) - ref) < 1e-4  # restarting mid-stack is exact
    # evicting a head at layer 17 changes the result only when restarting at <= 17
    mask = torch.zeros(p.n_layers, p.n_kv, dtype=torch.bool)
    mask[17, 3] = True
    p.set_eviction(mask, W=64, n_sink=4)
    assert abs(r.nll(pref, 17, 100) - r.nll(pref, 0, 100)) < 1e-4
    assert r.nll(pref, 17, 100) != ref
    p.remove()
