"""Competitor KV policies, "our reimplementation" in pure PyTorch, under the shared prompt-compression protocol of
amtr/policies.py: exact prefill; at the prefill boundary P each (layer, KV head) keeps a subset of the prompt KV
(optionally plus one compensation token); decode tokens [P, t] are always kept and excluded from the byte budget.

Implemented (each docstring names what is reproduced and what is simplified):
  * SnapKV       (Li et al. 2024, arXiv 2404.14469): observation-window voting + pooling, top-k per KV head.
  * CAKE         (Qin et al., ICLR 2025, arXiv 2503.12491): layer budgets from spatial dispersion x temporal shift,
                 mean + gamma * variance eviction indicator.
  * RazorAttention (Tang et al. 2024, arXiv 2407.15891): retrieval (induction / echo) KV heads keep everything;
                 other heads keep sinks + window + one compensation token.
  * LightTransfer-Test (Zhang et al., TMLR 2025, arXiv 2410.13846 v3; v1 was titled SimLayerKV): per-input lazy
                 ratio at prefill; the laziest layers switch to streaming attention (sinks + window).
Policies that need statistics from every layer before choosing (CAKE, LightTransfer) run one extra exact pass over
the prompt (`SelectAllocation.prepare`). Prefill is exact under this protocol, so the two-pass simulation equals the
online algorithms' decisions.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .patching import AttentionPatcher, AttnContext
from .policies import masked_attention


# ---------------------------------------------------------------------------------------------------------------
# generic machinery
# ---------------------------------------------------------------------------------------------------------------
def obs_attention(ctx: AttnContext, P: int, obs: int) -> torch.Tensor:
    """Softmax attention of the last `obs` prompt queries over prompt keys [0, P) (causal), fp32.
    Returns (Hkv, G, obs, P)."""
    q = ctx.q_r[0, :, P - obs:P].float()  # (Hq, obs, d)
    k = ctx.k_r[0, :, :P].float()  # (Hkv, P, d)
    Hq, Hkv = q.shape[0], k.shape[0]
    G = Hq // Hkv
    s = torch.einsum("hgqd,hkd->hgqk", q.view(Hkv, G, obs, -1), k) * ctx.scale
    t = torch.arange(P - obs, P, device=q.device)
    s = s.masked_fill(torch.arange(P, device=q.device)[None, :] > t[:, None], float("-inf"))
    return torch.softmax(s, -1)


def merge_compensation(o_t, lse_t, q_tail, k_c, v_c, log_n, scale: float):
    """Add one compensation token standing for n dropped tokens (key k_c, value v_c; score biased by log n) to an
    attention result (o_t, lse_t) over the kept keys. q_tail: (B, Hq, Tq, d); k_c, v_c: (B, Hkv, d); log_n: (Hkv,).
    Exact equivalent of attending to n identical copies of (k_c, v_c) alongside the kept keys."""
    B, Hq, Tq, _ = q_tail.shape
    G = Hq // k_c.shape[1]
    kq = k_c.repeat_interleave(G, 1).float()  # (B, Hq, d)
    vq = v_c.repeat_interleave(G, 1).float()
    s_c = torch.einsum("bhqd,bhd->bhq", q_tail.float(), kq) * scale + log_n.repeat_interleave(G)[None, :, None]
    lse = torch.logaddexp(lse_t, s_c)
    o = torch.exp(lse_t - lse)[..., None] * o_t + torch.exp(s_c - lse)[..., None] * vq[:, :, None]
    return o, lse


def moment_compensation(o_t, lse_t, q_tail, k, v, drop, k_c, v_c, log_n, scale: float):
    """MomentKV-style (B1m) compensation over an arbitrary evicted set E (bool `drop`, (Hkv, P)): first-order expansion
    of the softmax over E around its mean score, ô_E = v̄ + scale·q^T M − s̄·v̄ with M = (1/n) Σ_{j∈E} k_j v_j^T, fused by
    the LSE gate λ = σ(LSE_X − ζ), ζ = log n + s̄ (the compensation-token normalizer). Exact sufficient statistics:
    n, k̄, v̄ and M (d×d) per KV head. q_tail (B, Hq, T, d); k, v (B, Hkv, P, d)."""
    B, Hq, T, d = q_tail.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    n = drop.sum(1).clamp_min(1).float()
    M = torch.einsum("hp,bhpd,bhpe->bhde", drop.float(), k.float(), v.float()) / n[None, :, None, None]
    Mq = M.repeat_interleave(G, 1)  # (B, Hq, d, d)
    kq, vq = k_c.repeat_interleave(G, 1), v_c.repeat_interleave(G, 1)
    qf = q_tail.float()
    sbar = torch.einsum("bhtd,bhd->bht", qf, kq) * scale
    oE = vq[:, :, None] + torch.einsum("bhtd,bhde->bhte", qf, Mq) * scale - sbar[..., None] * vq[:, :, None]
    zeta = sbar + log_n.repeat_interleave(G)[None, :, None]
    lam = torch.sigmoid(lse_t - zeta)
    return lam[..., None] * o_t + (1 - lam[..., None]) * oE


def mass_compensation(o_t, lse_t, q_tail, k, drop, k_c, v_c, log_n, scale: float, full_cov: bool):
    """v2 E2 / E3 (VALIDATION exploration): mean value v̄_E with a second-order estimate of the evicted mass,
    ζ̂ = log n + s̄ + ½·Var(δ), δ_j = s_j − s̄, Var(δ) = scale²·qᵀ Σ_k q (Σ_k: covariance of the evicted keys; E2 uses its
    diagonal, E3 the full matrix). Output λ̂·o_X + (1 − λ̂)·v̄_E with λ̂ = σ(LSE_X − ζ̂). E1 (the plain mean token) is the
    same without the ½·Var term."""
    B, Hq, T, d = q_tail.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    n = drop.sum(1).clamp_min(1).float()
    kf = k.float()
    qf = q_tail.float()
    kq, vq = k_c.repeat_interleave(G, 1), v_c.repeat_interleave(G, 1)
    sbar = torch.einsum("bhtd,bhd->bht", qf, kq) * scale
    if full_cov:
        S = torch.einsum("hp,bhpd,bhpe->bhde", drop.float(), kf, kf) / n[None, :, None, None]
        S = S - k_c[..., :, None] * k_c[..., None, :]
        var = torch.einsum("bhtd,bhde,bhte->bht", qf, S.repeat_interleave(G, 1), qf) * scale ** 2
    else:
        sq = torch.einsum("hp,bhpd->bhd", drop.float(), kf * kf) / n[None, :, None] - k_c ** 2
        var = torch.einsum("bhtd,bhd->bht", qf * qf, sq.repeat_interleave(G, 1)) * scale ** 2
    zeta = sbar + log_n.repeat_interleave(G)[None, :, None] + 0.5 * var.clamp_min(0)
    lam = torch.sigmoid(lse_t - zeta)
    return lam[..., None] * o_t + (1 - lam[..., None]) * vq[:, :, None]


class Compensated:
    """v2 Step 1 (VALIDATION exploration): a selector (CAKE / SnapKV) at a reduced budget plus a training-free
    compensation over ITS EVICTED set, at equal bytes. kind "mean": one compensation token (1 token-equivalent);
    "moment": MomentKV-style first-order expansion (n, k̄, v̄, M = d×d: 1 + d/2 token-equivalents per KV head)."""

    def __init__(self, base, kind: str, frac: float, d: int = 128):
        self.base, self.comp_kind, self.frac = base, kind, frac
        # token-equivalents per KV head (a token = k + v = 2d values): mean (E1) k̄, v̄; mean2 (E2) + diag Σ_k (d);
        # cov (E3) + Σ_k (d²); moment (MomentKV) + M = E[k vᵀ] (d²)
        self.comp_tokens = {"mean": 1.0, "mean2": 1.5, "cov": 1.0 + d / 2, "moment": 1.0 + d / 2}[kind]

    def fit_budget(self, P, L, H):
        self.base.frac = self.frac - self.comp_tokens / P
        self.base.fit_budget(P, L, H)

    def __getattr__(self, name):  # layer_stats / fit_input of the base selector (CAKE)
        if name in ("layer_stats", "fit_input"):
            return getattr(self.base, name)
        raise AttributeError(name)

    def select(self, l, ctx, P):
        keep, _ = self.base.select(l, ctx, P)
        if keep is None:
            return None, None
        return keep, torch.ones(keep.shape[0], dtype=torch.bool, device=keep.device)


def _kmeans_keys(x, init, iters: int):
    """Lloyd iterations in key space (ResKV Eq. 12). x (n, d), init (r, d). Returns assignment (n,) and centers."""
    c = init.clone()
    for _ in range(iters):
        a = (x @ c.T * 2 - (c * c).sum(1)[None]).argmax(1)
        cnt = torch.bincount(a, minlength=c.shape[0]).float()
        new = torch.zeros_like(c).index_add_(0, a, x) / cnt.clamp_min(1)[:, None]
        c = torch.where(cnt[:, None] > 0, new, c)
    a = (x @ c.T * 2 - (c * c).sum(1)[None]).argmax(1)
    return a, c


def _residual_out(q, k_main, v_main, mask_main, kc, vc, logc, scale, tau, alpha, g_min):
    """Shared-softmax output with residual entries (ResKV Eqs. 13–22) for one query group.
    q (G, T, d); k_main/v_main (n, d); mask_main (T, n) bool; kc/vc (r, d); logc (r,)."""
    s = torch.einsum("gtd,nd->gtn", q, k_main) * scale
    s = s.masked_fill(~mask_main[None], float("-inf"))
    lse_m = torch.logsumexp(s, -1)
    pmax = torch.exp(s.amax(-1) - lse_m)
    g = torch.clamp(torch.sigmoid(alpha * (tau - pmax)), min=g_min)
    if kc.shape[0] == 0:
        return torch.softmax(s, -1) @ v_main
    sr = torch.einsum("gtd,rd->gtr", q, kc) * scale + logc[None, None] + torch.log(g.clamp_min(1e-30))[..., None]
    z = torch.cat([s, sr], -1)
    return torch.softmax(z, -1) @ torch.cat([v_main, vc], 0)


class ResKVAdapt(torch.nn.Module):
    """G1 (VALIDATION exploration): learnable per-(layer, KV head) correction of ResKV's residual entries: an additive
    bias on their logits and a d×d linear map on their values (init identity, so step 0 = training-free ResKV).
    Model weights, not per-input cache: no KV bytes."""

    def __init__(self, n_kv: int, d: int):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(n_kv))
        self.W = torch.nn.Parameter(torch.eye(d).repeat(n_kv, 1, 1))


class ResKV:
    """ResKV (Zhan, Chen, Shang 2026, arXiv 2607.29591 v2), our reimplementation, training-free plug-in on a selector.
    Each (layer, KV head) splits its budget b = m + r into an exact main cache (the selector's top-(m − obs) + the
    observation window) and r residual entries: k-means in key space over the evicted set E (Lloyd, 4 iterations,
    initialised at the evicted keys with the highest selector scores), each entry = (mean key, mean value, count c_j),
    one KV slot each (the count is not charged, as in the paper). Residual logits ⟨q, k̄_j⟩/√d + log c_j + log g(q) join
    the main-cache logits in ONE shared softmax (Eqs. 13–17); decode-time gate g(q) = max(g_min, σ((τ − p_max^M(q))·α))
    with τ = 0.25, α = 12, g_min = 0 (Eqs. 20–22). r per (layer, KV head) from the construction-time validation proxy:
    ratios {0, .05, .10, .15, .20} of b, chosen by the output MSE vs the full prompt attention on validation queries,
    used only if it beats r = 0 by 1% (Eq. 18, δ = 0.01).
    Adaptations (documented): the base selectors keep their tuned observation window (32 queries); the proxy's
    validation queries are the 32 prompt positions just before that window (disjoint, as in the paper's 96 / 32 split);
    proxy centroids may include evicted tokens a few positions after a validation query (≤ obs + 32 tokens)."""

    residual_merge = True

    def __init__(self, base, frac: float, grid=(0.0, 0.05, 0.10, 0.15, 0.20), iters: int = 4, tau: float = 0.25,
                 alpha: float = 12.0, g_min: float = 0.0, n_val: int = 32, delta: float = 0.01):
        self.base, self.frac, self.grid, self.iters = base, frac, grid, iters
        self.tau, self.alpha, self.g_min, self.n_val, self.delta = tau, alpha, g_min, n_val, delta
        self.res: dict[int, tuple] = {}
        self.adapt: dict[int, ResKVAdapt] | None = None  # G1 arms (b) / (c): learned residual corrections

    def fit_budget(self, P, L, H):
        self.base.frac = self.frac
        self.base.fit_budget(P, L, H)

    def __getattr__(self, name):
        if name in ("layer_stats", "fit_input"):
            return getattr(self.base, name)
        raise AttributeError(name)

    def select(self, l, ctx, P):
        sc = self.base.score(l, ctx, P)
        if sc is None:
            self.res[l] = None
            return None, None
        s, obs, b = sc
        Hkv, Pc = s.shape
        Hq = ctx.q_r.shape[1]
        G = Hq // Hkv
        dev = s.device
        kr, vv = ctx.k_r[0, :, :P].float(), ctx.v[0, :, :P].float()
        v0 = max(0, Pc - self.n_val)
        vpos = torch.arange(v0, Pc, device=dev)
        qv = ctx.q_r[0, :, v0:Pc].float().view(Hkv, G, -1, kr.shape[-1])
        causal = torch.arange(P, device=dev)[None] <= vpos[:, None]  # (nv, P)
        window = torch.arange(P, device=dev) >= Pc
        keep = torch.zeros(Hkv, P, dtype=torch.bool, device=dev)
        kcs, vcs, lcs = [], [], []
        for h in range(Hkv):
            sf = torch.einsum("gtd,nd->gtn", qv[h], kr[h]) * ctx.scale
            o_S = torch.softmax(sf.masked_fill(~causal[None], float("-inf")), -1) @ vv[h]
            order = s[h].argsort(descending=True)
            best = None
            for rho in self.grid:
                r = int(round(rho * b))
                m = b - r
                if m < obs or (rho > 0 and r == 0):
                    continue
                kp = window.clone()
                kp[order[: m - obs]] = True
                E = (~kp[:Pc]).nonzero().flatten()
                if r > 0 and len(E) > 0:
                    r_eff = min(r, len(E))
                    init_idx = E[s[h, E].argsort(descending=True)[:r_eff]]
                    a, kc = _kmeans_keys(kr[h, E], kr[h, init_idx], self.iters)
                    cnt = torch.bincount(a, minlength=r_eff).float()
                    vc = torch.zeros(r_eff, vv.shape[-1], device=dev).index_add_(0, a, vv[h, E]) / cnt.clamp_min(1)[:, None]
                    ok = cnt > 0
                    kc, vc, lc = kc[ok], vc[ok], cnt[ok].log()
                else:
                    kc = vc = torch.zeros(0, kr.shape[-1], device=dev)
                    lc = torch.zeros(0, device=dev)
                o = _residual_out(qv[h], kr[h], vv[h], causal & kp[None], kc, vc, lc, ctx.scale, self.tau, self.alpha,
                                  self.g_min)
                loss = float((o - o_S).square().mean())
                cand = (loss, r, kp, kc, vc, lc)
                if r == 0:
                    base_c = cand
                elif best is None or loss < best[0]:
                    best = cand
            chosen = best if (best is not None and best[0] < (1 - self.delta) * base_c[0]) else base_c
            keep[h] = chosen[2]
            kcs.append(chosen[3]); vcs.append(chosen[4]); lcs.append(chosen[5])
        R = max(1, max(len(x) for x in lcs))
        d = kr.shape[-1]
        kc_t = torch.zeros(Hkv, R, d, device=dev)
        vc_t = torch.zeros(Hkv, R, d, device=dev)
        lc_t = torch.full((Hkv, R), -1e4, device=dev)  # finite padding: e^-1e4 = 0 in fp32, and finite gradients
        for h in range(Hkv):
            n = len(lcs[h])
            kc_t[h, :n], vc_t[h, :n], lc_t[h, :n] = kcs[h], vcs[h], lcs[h]
        self.res[l] = (kc_t, vc_t, lc_t, sum(len(x) for x in lcs))
        return keep, None

    def slots(self, l) -> float:
        return 0.0 if self.res.get(l) is None else float(self.res[l][3])

    def merge(self, l, o_t, lse_t, smax_t, q_tail, scale):
        """Add the residual entries of layer l to an attention result over the main cache (shared softmax)."""
        if self.res.get(l) is None or self.res[l][3] == 0:
            return o_t
        kc, vc, lc, _ = self.res[l]
        G = q_tail.shape[1] // kc.shape[0]
        if self.adapt is not None and str(l) in self.adapt:  # G1: learned bias on residual logits, linear map on values
            a = self.adapt[str(l)]
            vc = torch.einsum("hrd,hed->hre", vc, a.W)
            lc = lc + a.bias[:, None]
        kq, vq, lq = kc.repeat_interleave(G, 0), vc.repeat_interleave(G, 0), lc.repeat_interleave(G, 0)
        pmax = torch.exp(smax_t - lse_t)
        g = torch.clamp(torch.sigmoid(self.alpha * (self.tau - pmax)), min=self.g_min)
        sr = torch.einsum("bhtd,hrd->bhtr", q_tail.float(), kq) * scale + lq[None, :, None] + torch.log(g.clamp_min(1e-30))[..., None]
        lse_r = torch.logsumexp(sr, -1)
        o_r = torch.nan_to_num(torch.softmax(sr, -1) @ vq[None])  # heads with no residual entries: softmax of all −inf
        lse = torch.logaddexp(lse_t, lse_r)
        return torch.exp(lse_t - lse)[..., None] * o_t + torch.exp(lse_r - lse)[..., None] * o_r


class KVzip:
    """KVzip (Kim et al. 2025, arXiv 2505.23416), our reimplementation: QUERY-AGNOSTIC selection by context reconstruction.
    The prompt KV [0, P) is scored by a teacher-forced "repeat the context" pass, chunked (m = 2K): for chunk t the input
    is "Repeat the previous context:" (chunks >= 2: "Repeat the previous context starting with <last 8 tokens of the
    previous chunk>:") + the chunk's tokens, forwarded on the full prompt KV (positions continue after P). Score of a KV
    pair = max attention it receives over the grouped query heads and all input positions, with the softmax restricted
    to the chunk's cache keys + the input's own keys (causal). Allocation: global top-(frac · L · H · P) across all
    layers and heads (the paper's non-uniform default). No sink / recent protection (none in the paper).
    Simplifications: no chat template (base model); the restricted softmax is computed on the side while the forward
    itself uses exact attention over the full prompt KV + input (as in the paper's conditioning on KV_c)."""

    def __init__(self, tok, frac: float, chunk: int = 2048, carry: int = 8):
        self.tok, self.frac, self.chunk, self.carry = tok, frac, chunk, carry
        self.keep: dict[int, torch.Tensor] = {}

    def fit_budget(self, P, L, H):
        pass  # the global top-k is taken in prepare_input

    @torch.no_grad()
    def prepare_input(self, model, patcher: AttentionPatcher, input_ids: torch.Tensor, P: int):
        L, H = patcher.n_layers, patcher.n_kv
        ctx = input_ids[:P]
        scores = torch.zeros(L, H, P)
        saved = dict(patcher.hooks)
        for t0 in range(0, P, self.chunk):
            t1 = min(P, t0 + self.chunk)
            text = ("\nRepeat the previous context:" if t0 == 0 else
                    "\nRepeat the previous context starting with " + self.tok.decode(ctx[t0 - self.carry:t0]) + ":")
            inp = torch.tensor(self.tok(text, add_special_tokens=False).input_ids + ctx[t0:t1].tolist())
            n_in = len(inp)
            seq = torch.cat([ctx, inp])
            patcher.hooks.clear()
            for l in range(L):
                def rec(c, l=l):
                    q = c.q_r[0, :, P:].float()  # (Hq, n_in, d)
                    kk = torch.cat([c.k_r[0, :, t0:t1], c.k_r[0, :, P:]], 1).float()  # (H, m + n_in, d)
                    G = q.shape[0] // H
                    sc = torch.einsum("hgid,hkd->hgik", q.view(H, G, n_in, -1), kk) * c.scale
                    m = t1 - t0
                    i = torch.arange(n_in, device=sc.device)
                    own = torch.arange(n_in, device=sc.device)[None] <= i[:, None]  # causal among input tokens
                    mask = torch.cat([torch.ones(n_in, m, dtype=torch.bool, device=sc.device), own], 1)
                    a = torch.softmax(sc.masked_fill(~mask, float("-inf")), -1)[..., :m]
                    scores[l, :, t0:t1] = a.amax((1, 2)).cpu()
                    return None
                patcher.hooks[l] = rec
            model(seq[None].to(model.device), use_cache=False, logits_to_keep=1)
        patcher.hooks.clear()
        patcher.hooks.update(saved)
        k = max(1, round(self.frac * L * H * P))
        thr = scores.flatten().topk(k).values[-1]
        keep = scores >= thr
        self.keep = {l: keep[l] for l in range(L)}

    def select(self, l, ctx, P):
        kp = self.keep[l].to(ctx.k.device)
        if kp.all():
            return None, None
        return kp, None


class SelectBank:
    """v2 Step 2 (VALIDATION exploration): a selector (CAKE / SnapKV) at (frac − bank cost) keeps its tokens exactly;
    each layer's FoldBank (B3, jointly calibrated) folds ONLY that layer's evicted prompt tokens
    (FoldBank.prefill_readout_masked), fused by the LSE gate with X = the kept set. Equal bytes vs the selector at frac."""

    bank_merge = True

    def __init__(self, base, banks: dict, frac: float, bank_tokens: float, state_dtype=torch.bfloat16,
                 reduce_frac: bool = True):
        self.base, self.banks, self.frac, self.bank_tokens, self.state_dtype = base, banks, frac, bank_tokens, state_dtype
        self.reduce_frac = reduce_frac  # False when the base pays for the bank itself (RazorWindow shrinks its window)
        self.cur: dict[int, int] = {}

    def fit_budget(self, P, L, H):
        self.base.frac = self.frac - (self.bank_tokens / P if self.reduce_frac else 0.0)
        self.base.fit_budget(P, L, H)

    def __getattr__(self, name):
        if name in ("layer_stats", "fit_input", "prepare_input") and hasattr(self.base, name):  # prepare_input: KVzip
            return getattr(self.base, name)
        raise AttributeError(name)

    def select(self, l, ctx, P):
        keep, _ = self.base.select(l, ctx, P)
        self.cur[l] = 0 if keep is None else int((~keep).any(1).sum())  # heads that evict something carry a bank
        return keep, None

    def readout(self, l, ctx, keep, o_t, lse_t, P):
        return self.banks[l].prefill_readout_masked(ctx.q, ctx.k, ctx.v, ctx.q_r, ctx.k_r, o_t, lse_t, ctx.scale, P,
                                                    ~keep, state_dtype=self.state_dtype)

    def slots(self, l) -> float:
        return self.bank_tokens * self.cur.get(l, 0)


class Infeasible(ValueError):
    """The policy cannot meet the requested budget fraction (PLAN §3: reported as N/A, never squeezed)."""


class SelectAllocation:
    """Installs per-layer hooks that apply `policy.select(l, ctx, P) -> (keep, comp)`:
    keep: bool (Hkv, P) prompt keys kept per KV head, or None for exact attention;
    comp: bool (Hkv,) heads that add a compensation token over their dropped prompt keys, or None.
    Set `.P` (or call `prepare`) before each forward. Records retained prompt-KV token-equivalents per forward."""

    def __init__(self, patcher: AttentionPatcher, policy):
        self.p, self.policy, self.P = patcher, policy, None
        self.kv_hist: list[list[float]] = []  # per forward: [tokens, P]
        self.install()

    def install(self):
        for l in range(self.p.n_layers):
            self.p.hooks[l] = self._hook(l)

    @torch.no_grad()
    def prepare(self, model, input_ids: torch.Tensor, P: int):
        """Set P; for input-conditioned policies, run one exact pass over the prompt and hand per-layer statistics
        to `policy.fit_input` (CAKE layer budgets, LightTransfer lazy layers)."""
        self.P = P
        if getattr(self.policy, "frac", None) is not None:  # per-example budget = frac of this prompt's full KV
            self.policy.fit_budget(P, self.p.n_layers, self.p.n_kv)
        if hasattr(self.policy, "prepare_input"):  # selectors with their own scoring passes (KVzip)
            self.policy.prepare_input(model, self.p, input_ids, P)
            return
        if not hasattr(self.policy, "layer_stats"):
            return
        stats = {}
        saved = dict(self.p.hooks)
        self.p.hooks.clear()
        for l in range(self.p.n_layers):
            def rec(ctx, l=l):
                stats[l] = self.policy.layer_stats(ctx, P)
                return None
            self.p.hooks[l] = rec
        model(input_ids[None, :P].to(model.device), use_cache=False, logits_to_keep=1)
        self.p.hooks.clear()
        self.p.hooks.update(saved)
        self.policy.fit_input(stats, P)

    def _hook(self, l: int):
        def hook(ctx: AttnContext):
            P = self.P
            out = ctx.full_attention()
            if P is None or P >= out.shape[2]:
                return out
            if l == 0:
                self.kv_hist.append([0.0, P])
            keep, comp = self.policy.select(l, ctx, P)
            Hkv = ctx.k.shape[1]
            if keep is None:
                self.kv_hist[-1][0] += Hkv * P
                return out
            if getattr(self.policy, "bank_merge", False):
                o_t, lse_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
                o_t = self.policy.readout(l, ctx, keep, o_t, lse_t, P)
            elif getattr(self.policy, "residual_merge", False):
                o_t, lse_t, smax_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale,
                                                      return_max=True)
                o_t = self.policy.merge(l, o_t, lse_t, smax_t, ctx.q_r[:, :, P:], ctx.scale)
            else:
                o_t, lse_t = masked_attention(ctx.q_r[:, :, P:], ctx.k_r, ctx.v, keep, P, ctx.scale)
            n_tok = float(keep.sum()) + (self.policy.slots(l) if hasattr(self.policy, "slots") else 0.0)
            if comp is not None and comp.any():
                drop = (~keep) & comp[:, None]  # (Hkv, P)
                n = drop.sum(1).clamp_min(1).float()
                k_c = (drop[None, :, :, None] * ctx.k_r[:, :, :P].float()).sum(2) / n[None, :, None]
                v_c = (drop[None, :, :, None] * ctx.v[:, :, :P].float()).sum(2) / n[None, :, None]
                log_n = torch.where(drop.any(1), n.log(), torch.full_like(n, float("-inf")))
                kind = getattr(self.policy, "comp_kind", "mean")
                if kind == "moment":
                    o_c = moment_compensation(o_t, lse_t, ctx.q_r[:, :, P:], ctx.k_r[:, :, :P], ctx.v[:, :, :P], drop,
                                              k_c, v_c, log_n, ctx.scale)
                elif kind in ("mean2", "cov"):
                    o_c = mass_compensation(o_t, lse_t, ctx.q_r[:, :, P:], ctx.k_r[:, :, :P], drop, k_c, v_c, log_n,
                                            ctx.scale, full_cov=(kind == "cov"))
                else:
                    o_c, _ = merge_compensation(o_t, lse_t, ctx.q_r[:, :, P:], k_c, v_c, log_n, ctx.scale)
                G = out.shape[1] // Hkv
                hq = comp.repeat_interleave(G)
                o_t = torch.where(hq[None, :, None, None], o_c, o_t)
                n_tok += float(drop.any(1).sum()) * getattr(self.policy, "comp_tokens", 1.0)
            out[:, :, P:] = o_t.to(out.dtype)
            self.kv_hist[-1][0] += n_tok
            return out
        return hook

    def kv_tokens(self, P: int, d: int | None = None) -> dict:
        """Mean retained prompt-KV token-equivalents per forward (bf16 KV), and the fraction of full."""
        L, H = self.p.n_layers, self.p.n_kv
        n = max(len(self.kv_hist), 1)
        tot = sum(t for t, _ in self.kv_hist) / n
        frac = sum(t / (L * H * q) for t, q in self.kv_hist) / n  # each forward against its own prompt length
        return {"tokens": tot, "full": L * H * P, "fraction": frac, "n_forwards": len(self.kv_hist)}


def topk_keep(score: torch.Tensor, k: torch.Tensor | int, P: int, always: torch.Tensor) -> torch.Tensor:
    """score: (Hkv, P') over candidate positions [0, P'); keep the top-k per head (k scalar or (Hkv,)) plus the
    `always` positions (bool (P,)). Returns bool (Hkv, P)."""
    Hkv, Pc = score.shape
    keep = always[None].repeat(Hkv, 1)
    kk = torch.as_tensor(k, device=score.device).expand(Hkv).clamp(0, Pc)
    if int(kk.max()) > 0:
        idx = score.topk(int(kk.max()), -1).indices  # (Hkv, kmax)
        valid = torch.arange(idx.shape[1], device=score.device)[None] < kk[:, None]
        keep[:, :Pc].scatter_(1, idx, valid | keep[:, :Pc].gather(1, idx))
    return keep


# ---------------------------------------------------------------------------------------------------------------
# StreamingLLM at a budget fraction
# ---------------------------------------------------------------------------------------------------------------
class Streaming:
    """StreamingLLM (Xiao et al. 2023, arXiv 2309.17453) at a per-example budget: every (layer, KV head) keeps the
    n_sink attention sinks + the last (frac·P − n_sink) prompt tokens. No free hyperparameters."""

    def __init__(self, frac: float, n_sink: int = 4):
        self.frac, self.n_sink, self.W = frac, n_sink, 0

    def fit_budget(self, P, L, H):
        self.W = int(round(self.frac * P)) - self.n_sink
        if self.W < 1:
            raise Infeasible(f"streaming: budget {self.frac:.3f} below the sinks")

    def select(self, l, ctx, P):
        if self.n_sink + self.W >= P:
            return None, None
        j = torch.arange(P, device=ctx.k.device)
        return ((j < self.n_sink) | (j >= P - self.W))[None].repeat(ctx.k.shape[1], 1), None


# ---------------------------------------------------------------------------------------------------------------
# SnapKV
# ---------------------------------------------------------------------------------------------------------------
class SnapKV:
    """SnapKV: each KV head keeps its observation window (the last `obs` prompt tokens) plus the top
    (budget − obs) earlier prompt tokens by pooled attention votes from the observation-window queries.
    Reproduced (official code defaults, FasterDecoding/SnapKV `snapkv_utils.py`): fp32 softmax of the last `obs` = 32
    prompt queries over the prefix keys, votes summed over the observation queries, 1-D average pooling (kernel 5,
    stride 1), per-head top-(budget − obs), concatenated with the observation window.
    Simplifications: GQA votes are summed over each KV head's query group (the official code works per query head);
    uniform budget for every compressed layer and head; `layers` restricts compression to a layer subset."""

    def __init__(self, budget: int = 0, obs: int = 32, kernel: int = 5, layers=None, frac: float | None = None):
        self.budget, self.obs, self.kernel, self.layers, self.frac = budget, obs, kernel, layers, frac

    def fit_budget(self, P, L, H):
        self.budget = max(1, round(self.frac * P))

    def score(self, l, ctx, P):
        """(scores (Hkv, P − obs) over the prefix, obs, per-head budget) or None when this layer is not compressed."""
        if (self.layers is not None and l not in self.layers) or self.budget >= P:
            return None
        obs = min(self.obs, self.budget, P)
        a = obs_attention(ctx, P, obs)  # (Hkv, G, obs, P)
        votes = a[..., : P - obs].sum((1, 2))  # (Hkv, P - obs)
        votes = F.avg_pool1d(votes[:, None], self.kernel, 1, self.kernel // 2, count_include_pad=False)[:, 0]
        return votes, obs, self.budget

    def select(self, l, ctx, P):
        sc = self.score(l, ctx, P)
        if sc is None:
            return None, None
        votes, obs, b = sc
        always = torch.arange(P, device=votes.device) >= P - obs
        return topk_keep(votes, b - obs, P, always), None


class SnapKVVoteSource(SnapKV):
    """G3 query-visibility diagnostic (PLAN exploration section; VALIDATION only), a matched pair in which only the
    vote source differs. Both arms protect the n_sink sinks + the last `recent` (512) prompt tokens (budget-neutral) and
    select the rest of the budget from the same candidates [0, P − recent) by pooled SnapKV votes from `obs` (32)
    queries: arm (i) vote_offset = 0, the last 32 prompt queries; arm (ii) vote_offset = 512, the 32 queries ending 512
    tokens before the end of the prompt. Votes are causal in both arms (a query votes only for keys at or before it), so
    the candidate set is identical. Reading: (i) − (ii) = the effect of query visibility at fixed recency protection."""

    def __init__(self, vote_offset: int = 0, recent: int = 512, n_sink: int = 4, **kw):
        super().__init__(**kw)
        self.vote_offset, self.recent, self.n_sink = vote_offset, recent, n_sink

    def select(self, l, ctx, P):
        if self.budget >= P:
            return None, None
        obs, end, cand = self.obs, P - self.vote_offset, P - self.recent
        q = ctx.q_r[0, :, end - obs:end].float()
        k = ctx.k_r[0, :, :end].float()
        Hq, Hkv = q.shape[0], k.shape[0]
        G = Hq // Hkv
        sc = torch.einsum("hgqd,hkd->hgqk", q.view(Hkv, G, obs, -1), k) * ctx.scale
        t = torch.arange(end - obs, end, device=q.device)
        sc = sc.masked_fill(torch.arange(end, device=q.device)[None, :] > t[:, None], float("-inf"))
        votes = torch.softmax(sc, -1)[..., :cand].sum((1, 2))  # causal votes over the shared candidates [0, cand)
        votes = F.avg_pool1d(votes[:, None], self.kernel, 1, self.kernel // 2, count_include_pad=False)[:, 0]
        votes[:, : self.n_sink] = float("-inf")  # sinks are protected anyway: exact budget in both arms
        j = torch.arange(P, device=q.device)
        always = (j < self.n_sink) | (j >= cand)
        return topk_keep(votes, max(0, self.budget - self.n_sink - self.recent), P, always), None


# ---------------------------------------------------------------------------------------------------------------
# CAKE
# ---------------------------------------------------------------------------------------------------------------
class CAKE:
    """CAKE (paper Eqs. 4–12): layer preference P_l = H_l^(1/tau1) * V_l^(1/tau2) on A = the attention of the last
    S_w = `obs` prompt queries over the keys before them (A[-S_w:, :-S_w]); spatial dispersion H = sum of row entropies,
    temporal shift V = sum over keys of the column variance (both averaged over heads). Budgets
    B_l = P_l / sum(P) * B_total (the cascading schedule ends at this allocation, the paper's Theorem 1). Eviction
    indicator I = mean_t(A) + gamma * var_t(A) over the observation queries, average-pooled (SnapKV-style, kernel 5);
    each KV head keeps its observation window plus the top (B_l − S_w) tokens.
    Reproduced: Eqs. 4–7, 11–12, S_w = 32, gamma = 200 (fixed in the paper).
    Simplifications: the cascading memory schedule is replaced by its final allocation, computed from one exact prompt
    pass (prefill is exact under the shared protocol); GQA statistics are averaged over each query group; tau1, tau2
    were grid-searched per model in the paper (0.2–2, 0.4–3): here they are arguments, to be tuned on validation
    data only; budgets clipped to [S_w, P]."""

    def __init__(self, budget_per_head: int = 0, obs: int = 32, tau1: float = 1.0, tau2: float = 1.0,
                 gamma: float = 200.0, kernel: int = 5, frac: float | None = None):
        self.avg, self.obs, self.tau1, self.tau2, self.gamma = budget_per_head, obs, tau1, tau2, gamma
        self.kernel, self.frac = kernel, frac

    def fit_budget(self, P, L, H):
        self.avg = max(self.obs, round(self.frac * P))
        self.budgets: dict[int, int] = {}

    def layer_stats(self, ctx, P):
        obs = min(self.obs, P - 1)
        a = obs_attention(ctx, P, obs).mean(1)[..., : P - obs]  # (Hkv, obs, P − obs): A[-S_w:, :-S_w]
        H = -(a.clamp_min(1e-12).log() * a).sum((-1, -2)).mean()
        V = a.var(1, unbiased=False).sum(-1).mean()
        return float(H), float(V)

    def fit_input(self, stats, P):
        L = len(stats)
        pref = torch.tensor([stats[l][0] ** (1 / self.tau1) * stats[l][1] ** (1 / self.tau2) for l in range(L)])
        pref = pref / pref.sum()
        b = (pref * self.avg * L).clamp(min(self.obs, P), P)
        # re-normalise after clipping so the total stays L * avg (bounded redistribution, two passes suffice)
        for _ in range(2):
            free = b < P
            extra = self.avg * L - float(b.sum())
            if free.any():
                b[free] = (b[free] + extra * pref[free] / pref[free].sum()).clamp(min(self.obs, P), P)
        self.budgets = {l: int(round(float(b[l]))) for l in range(L)}

    def score(self, l, ctx, P):
        B = self.budgets[l]
        if B >= P:
            return None
        obs = min(self.obs, B, P)
        a = obs_attention(ctx, P, obs).mean(1)  # (Hkv, obs, P)
        ind = (a.mean(1) + self.gamma * a.var(1, unbiased=False))[:, : P - obs]  # (Hkv, P − obs)
        ind = F.avg_pool1d(ind[:, None], self.kernel, 1, self.kernel // 2, count_include_pad=False)[:, 0]
        return ind, obs, B

    def select(self, l, ctx, P):
        sc = self.score(l, ctx, P)
        if sc is None:
            return None, None
        ind, obs, B = sc
        always = torch.arange(P, device=ind.device) >= P - obs
        return topk_keep(ind, B - obs, P, always), None


# ---------------------------------------------------------------------------------------------------------------
# RazorAttention
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def razor_retrieval_heads(model, patcher: AttentionPatcher, vocab_size: int, R: int = 2500, copies: int = 4,
                          seed: int = 0, frac_induction: float = 0.14, frac_echo: float = 0.01,
                          q_chunk: int = 512, return_scores: bool = False):
    """Retrieval-head identification (RazorAttention §3.2, Table 2): R = 2500 random tokens repeated 4 times. For each
    query in copies 2..4, the echo score is its attention to the previous occurrence of the same token (t − R) and
    the induction score its attention to the token that followed that occurrence (t − R + 1); both are averaged over
    queries. The top 14% of query heads by induction score and the top 1% by echo score are retrieval heads; for GQA
    a KV head is protected if any query head of its group is (the paper's rule for Llama-3). Returns bool (L, Hkv)."""
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(100, vocab_size - 100, (R,), generator=g)
    ids = seq.repeat(copies)[None].to(model.device)
    N = R * copies
    L, Hq, Hkv = patcher.n_layers, patcher.n_q, patcher.n_kv
    ind, echo = torch.zeros(L, Hq), torch.zeros(L, Hq)
    saved = dict(patcher.hooks)
    patcher.hooks.clear()
    for l in range(L):
        def rec(ctx, l=l):
            k = ctx.k_r[0].float().repeat_interleave(Hq // Hkv, 0)  # (Hq, N, d)
            si, se, n = torch.zeros(Hq), torch.zeros(Hq), 0
            for a0 in range(R, N - 1, q_chunk):
                t = torch.arange(a0, min(a0 + q_chunk, N - 1), device=k.device)
                s = torch.einsum("hqd,hkd->hqk", ctx.q_r[0, :, t].float(), k) * ctx.scale
                s = s.masked_fill(torch.arange(N, device=k.device)[None] > t[:, None], float("-inf"))
                p = torch.softmax(s, -1)
                se += p.gather(2, (t - R)[None, :, None].expand(Hq, -1, 1))[..., 0].sum(1).cpu()
                si += p.gather(2, (t - R + 1)[None, :, None].expand(Hq, -1, 1))[..., 0].sum(1).cpu()
                n += len(t)
            ind[l], echo[l] = si / n, se / n
            return None
        patcher.hooks[l] = rec
    model(ids, use_cache=False, logits_to_keep=1)
    patcher.hooks.clear()
    patcher.hooks.update(saved)
    sel_i = torch.zeros(L * Hq, dtype=torch.bool)
    sel_i[ind.flatten().topk(max(1, round(frac_induction * L * Hq))).indices] = True
    sel_e = torch.zeros(L * Hq, dtype=torch.bool)
    sel_e[echo.flatten().topk(max(1, round(frac_echo * L * Hq))).indices] = True
    prot = (sel_i | sel_e).view(L, Hkv, Hq // Hkv).any(-1)
    if not return_scores:
        return prot
    return prot, {"induction": ind, "echo": echo, "by_induction": sel_i.view(L, Hkv, Hq // Hkv).any(-1)}


def razor_adapted_order(prot: torch.Tensor, ind: torch.Tensor, echo: torch.Tensor, by_induction: torch.Tensor):
    """Ranking of the published protection set for RazorAttention (budget-adapted) (PLAN §3): induction-protected
    KV groups by their maximum query-head induction score, then echo-only groups by maximum echo score.
    prot / by_induction: bool (L, Hkv); ind / echo: (L, Hq). Returns a list of (layer, kv_head)."""
    L, Hkv = prot.shape
    G = ind.shape[1] // Hkv
    gi, ge = ind.view(L, Hkv, G).amax(-1), echo.view(L, Hkv, G).amax(-1)
    a = sorted([(l, h) for l in range(L) for h in range(Hkv) if by_induction[l, h]], key=lambda x: -float(gi[x]))
    b = sorted([(l, h) for l in range(L) for h in range(Hkv) if prot[l, h] and not by_induction[l, h]],
               key=lambda x: -float(ge[x]))
    return a + b


class RazorAdapted:
    """RazorAttention (budget-adapted), OUR EXTENSION (not the paper's method; PLAN §3): protects the longest prefix of
    `order` (the published protection set, ranked) such that every unprotected KV head keeps at least
    n_sink + W_floor + 1 tokens; leftover budget widens the unprotected heads' window. Otherwise as RazorAttention."""

    def __init__(self, order, n_layers: int, n_kv: int, frac: float, W_floor: int = 256, n_sink: int = 4):
        self.order, self.frac, self.W_floor, self.n_sink = list(order), frac, W_floor, n_sink
        self.L, self.H = n_layers, n_kv
        self.inner = None

    def fit_budget(self, P, L, H):
        floor = self.n_sink + self.W_floor + 1
        total = self.frac * L * H * P
        if L * H * floor > total + 1e-6:
            raise Infeasible(f"razor_adapted: window floor alone exceeds budget {self.frac:.3f}")
        n = int(min(len(self.order), (total - L * H * floor) // max(P - floor, 1)))
        prot = torch.zeros(L, H, dtype=torch.bool)
        for l, h in self.order[:n]:
            prot[l, h] = True
        self.inner = RazorAttention(prot, frac=self.frac, n_sink=self.n_sink)
        self.inner.fit_budget(P, L, H)
        self.n_protected = n

    def select(self, l, ctx, P):
        return self.inner.select(l, ctx, P)


class RazorWindow:
    """Step 2b base (VALIDATION exploration): tuned RazorAttention whose unprotected heads keep sinks + a window SHRUNK
    by `shrink` tokens and NO compensation token (the bank replaces it: SelectBank with reduce_frac=False). Infeasible if
    the window would fall below `min_window` (reported, never squeezed)."""

    def __init__(self, protected, frac: float, shrink: int = 64, min_window: int = 64, n_sink: int = 4,
                 keep_comp: bool = False):
        self.inner = None
        self.prot, self.frac, self.shrink, self.min_window, self.n_sink = protected, frac, shrink, min_window, n_sink
        self.keep_comp = keep_comp  # audit ablation: shrunken window WITH Razor's compensation token (no bank)

    def fit_budget(self, P, L, H):
        r = RazorAttention(self.prot, frac=self.frac, n_sink=self.n_sink)
        r.fit_budget(P, L, H)
        if r.W - self.shrink < self.min_window:
            raise Infeasible(f"razor+bank: window {r.W} - {self.shrink} < {self.min_window}")
        r.W -= self.shrink
        self.inner = r

    def select(self, l, ctx, P):
        keep, comp = self.inner.select(l, ctx, P)
        return keep, (comp if self.keep_comp else None)


class RazorAttention:
    """RazorAttention: retrieval heads (`protected`, bool (L, Hkv)) keep the full prompt KV; every other KV head keeps
    n_sink sinks + the last W prompt tokens + one compensation token (mean key and mean value of its dropped tokens,
    weighted as n_dropped tokens).
    Reproduced: induction / echo retrieval-head protection, sinks + window, compensation token.
    Reproduced: Eq. 4 (mean of the dropped post-RoPE keys / values) and Eq. 5 (its weight multiplied by N_d), 4 sinks.
    Simplifications: the window W is set per budget point for equal-byte comparison (the paper uses
    max(4000, N/5)); KV-head granularity for GQA (a group is protected if any of its heads is retrieval, as in the
    paper for Llama-3); the compensation token is held in fp32 and counted as one bf16 token."""

    def __init__(self, protected: torch.Tensor, W: int = 0, n_sink: int = 4, frac: float | None = None):
        self.prot, self.W, self.n_sink, self.frac = protected, W, n_sink, frac

    def fit_budget(self, P, L, H):
        n_prot = int(self.prot.sum())
        n_rest = L * H - n_prot
        W = int((self.frac * L * H * P - n_prot * P) // max(n_rest, 1)) - self.n_sink - 1
        if W < 0:
            raise Infeasible(f"razor: protected heads ({n_prot}/{L * H}) alone exceed budget {self.frac:.3f}")
        self.W = W

    def select(self, l, ctx, P):
        prot = self.prot[l].to(ctx.k.device)
        if prot.all() or self.n_sink + self.W >= P:
            return None, None
        j = torch.arange(P, device=ctx.k.device)
        win = (j < self.n_sink) | (j >= P - self.W)
        keep = prot[:, None] | win[None]
        return keep, ~prot


# ---------------------------------------------------------------------------------------------------------------
# LightTransfer-Test
# ---------------------------------------------------------------------------------------------------------------
class LightTransfer:
    """LightTransfer (test-time variant): per input, each layer's lazy ratio is the attention mass that the last
    `obs` prompt queries put on the sinks + the most recent W prompt tokens (averaged over queries and heads). The
    `ratio` fraction of layers with the highest lazy ratio switch to streaming attention (n_sink sinks + last W
    tokens); the others stay exact.
    Reproduced: the prefill lazy score (SimLayerKV Eq. 1: attention mass on the 4 initial + W recent tokens, averaged
    over the last w_last prompt queries and over heads); a fixed fraction of layers is switched, ranked by laziness
    (LightTransfer's "half of the layers" setting = ratio 0.5).
    Simplifications: no fine-tuning variant; w_last = 64 (not stated in the paper)."""

    def __init__(self, ratio: float = 0.5, W: int = 256, n_sink: int = 4, obs: int = 64, frac: float | None = None):
        self.ratio, self.W, self.n_sink, self.obs, self.frac = ratio, W, n_sink, obs, frac
        self.lazy: set[int] = set()

    def fit_budget(self, P, L, H):
        c = self.n_sink + self.W
        if self.frac * P < c:
            raise Infeasible(f"lighttransfer: all-streaming floor {c / P:.3f} exceeds budget {self.frac:.3f}")
        n = min(L, max(0, math.ceil((L * P - self.frac * L * P) / max(P - c, 1) - 1e-9)))
        self.ratio = n / L

    def layer_stats(self, ctx, P):
        a = obs_attention(ctx, P, min(self.obs, P))  # (Hkv, G, obs, P)
        j = torch.arange(P, device=a.device)
        near = (j < self.n_sink) | (j >= P - self.W)
        return float(a[..., near].sum(-1).mean())

    def fit_input(self, stats, P):
        L = len(stats)
        n = int(round(self.ratio * L))
        if self.n_sink + self.W >= P:
            n = 0
        order = sorted(range(L), key=lambda l: -stats[l])
        self.lazy = set(order[:n])

    def select(self, l, ctx, P):
        if l not in self.lazy or self.n_sink + self.W >= P:
            return None, None
        j = torch.arange(P, device=ctx.k.device)
        win = (j < self.n_sink) | (j >= P - self.W)
        return win[None].repeat(ctx.k.shape[1], 1), None
