"""State-bank fold (idea.md §4.4–4.5): a bank of M Gated DeltaNet-2 states per KV head.

Write side (cached k, v only):  k̃ = L2norm(φ_k k_pre), ṽ = φ_v v; per-state gates from an MLP of [k_pre; v]:
    channel-wise decay α ∈ (0,1)^{d_f} confined to a band  log τ ∈ [log τ_lo, log τ_hi],  α = exp(−1/τ)
    erase gate b ∈ (0,1)^{d_f}, write gate w ∈ (0,1)^{d_v}
    S_long (last state, B5 only): w ← w · σ(γ(surprise − θ)),  surprise = ‖ṽ − Sᵀk̃‖/‖ṽ‖, chunk-lagged
Readout:  u_m = S_mᵀ q̃,  r = softmax(W_r [q̂; log n_E; LSE_X]),
          ô_E = v̄_E + W_o′ Σ_m r_m c_m RMSNorm(u_m)          (W_o′ = 0 at init ⇒ untrained adapter == B1)
Fusion:   λ̂ = σ(LSE_X − ζ̂),  ζ̂ = log n_E + s̄ + MLP([log n_E, s̄, q̂])   (s̄ = exact mean evicted score)
          or the query-only gate λ̂ = σ(u·q̂ + b) (H5 ablation).

Readout base (cfg.base): zero-initialized W_o′ alone would give o = λ̂·o_X, a shrunken window output that is NOT
the drop baseline (measured worse than drop on 3/4 layers, ANALYSIS R1). So the readout is a residual on a base:
"window" (ô_E = o_X + W_o′(·), exactly drop at init, idea.md §4.4) or "mean" (ô_E = v̄_E + W_o′(·), exactly B1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta_rule import chunk_gdn2_hooked
from .fold import evicted_running_stats


def erase_guard(k: torch.Tensor, b: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    """Shrink the channel-wise erase gate toward its key-weighted mean so that the per-step transition
    (I − k(b⊙k)ᵀ)·Diag(α) has spectral norm ≤ 1 (GDN-2 repo guard; not in the paper text).
    With ‖k‖ = 1 write e = b⊙k = a·k + r·u (u ⊥ k). In the (k, u) basis I − keᵀ = [[1−a, −r], [0, 1]], whose top
    singular value is ≤ c = 1/max_c α  iff  r² ≤ (c²−1)(1 − (1−a)²/c²). Straight-through gradient.
    k: (..., T, d) unit rows; b, log_alpha: broadcastable (..., T, d)."""
    k2 = k.square()
    a = (b * k2).sum(-1, keepdim=True)
    r2 = ((b.square() * k2).sum(-1, keepdim=True) - a.square()).clamp_min(0)
    c2 = torch.exp(-2 * log_alpha.amax(-1, keepdim=True))
    crit = ((c2 - 1) * (1 - (1 - a).square() / c2)).clamp_min(0)
    eta = torch.sqrt((1 - 1 / 32) * crit / r2.clamp_min(1e-12)).clamp(max=1.0)
    guarded = torch.where(r2 > crit, a + eta * (b - a), b)
    return b + (guarded - b).detach()


def bands(name: str, W: int, M: int = 3) -> tuple[tuple[float, float], ...]:
    """Horizon bands τ (folded tokens) per state."""
    if name == "window_rel":  # idea.md §4.4 table
        return ((W / 4, W), (W, 8 * W), (8 * W, 1e6))[:M] if M == 3 else tuple((W / 4, 1e6) for _ in range(M))
    if name == "abs":  # first draft: α ∈ [0.5,0.9] / [0.9,0.99] / [0.99,0.9999] -> τ = −1/log α
        return tuple((-1 / math.log(a), -1 / math.log(b)) for a, b in ((0.5, 0.9), (0.9, 0.99), (0.99, 0.9999)))
    if name == "window_rel2":  # M = 2: just-behind-the-window and long
        return ((W / 4, 4 * W), (4 * W, 1e6))
    if name == "free":  # unconstrained
        return tuple((1.0, 1e6) for _ in range(M))
    raise ValueError(name)


@dataclass
class BankConfig:
    W: int = 512
    n_sink: int = 4
    taus: tuple = field(default_factory=lambda: bands("window_rel", 512))
    tau_init: tuple | None = None  # per-state initial τ (defaults to band geometric midpoints)
    d_feat: int = 128
    regimes: tuple = ("dense", "moderate", "sparse")  # write/erase init per state
    surprise_long: bool = True  # surprise-gated writes into the last state
    op: str = "gdn2"  # gdn2 | gdn (scalar decay, b = w = β: H4 reference)
    gate: str = "lse"  # lse | q (query-only, H5)
    hidden: int = 32
    chunk: int = 64
    l1_long: float = 1e-3
    erase_guard: bool = True
    sub_heads: int = 1  # split each state into H independent sub-heads (multi-head memory); bytes = M·d_feat·d/H
    base: str = "mean"  # readout base at init: "mean" -> ô_E = v̄_E + W_o′(·) (== B1); "window" -> ô_E = o_X + W_o′(·) (== drop)  # GDN-2 repo's non-expansiveness guard on the channel-wise erase gate

    @property
    def M(self) -> int:
        return len(self.taus)

    def bank_tokens_per_kv_head(self, d: int, state_bytes: int = 4) -> float:
        """Bank (fp32 by default; bf16 with state_bytes=2) + running key sum, in bf16 KV-token equivalents
        (one cached token = 2·d·2 bytes)."""
        return (self.M * self.d_feat * d / self.sub_heads + d + 1) * state_bytes / (4 * d)


_REGIME_BIAS = {"dense": (2.0, 2.0), "moderate": (0.0, 0.0), "sparse": (0.0, -1.5)}  # (erase b, write w) logits


class FoldBank(nn.Module):
    def __init__(self, cfg: BankConfig, n_q: int, n_kv: int, d: int):
        super().__init__()
        self.cfg, self.n_q, self.n_kv, self.d = cfg, n_q, n_kv, d
        M, df, hid = cfg.M, cfg.d_feat, cfg.hidden
        self.n_out = 2 * df + d if cfg.op == "gdn2" else 2  # per state: (τ, b) per channel + w per value dim
        # --- write side
        blocks = [torch.eye(d)] + [torch.linalg.qr(torch.randn(d, d))[0] for _ in range(math.ceil(df / d) - 1)]
        feat = torch.cat(blocks, 0)[:df]
        self.phi_k = nn.Parameter(feat[None].repeat(n_kv, 1, 1))
        self.phi_q = nn.Parameter(feat[None].repeat(n_q, 1, 1))
        self.phi_v = nn.Parameter(torch.eye(d)[None].repeat(n_kv, 1, 1))
        self.g_w1 = nn.Parameter(torch.randn(n_kv, hid, 2 * d) / math.sqrt(2 * d))
        self.g_b1 = nn.Parameter(torch.zeros(n_kv, hid))
        self.g_w2 = nn.Parameter(torch.zeros(n_kv, M, self.n_out, hid))
        lo = torch.tensor([math.log(a) for a, _ in cfg.taus])
        hi = torch.tensor([math.log(b) for _, b in cfg.taus])
        self.register_buffer("log_tau_lo", lo)
        self.register_buffer("log_tau_hi", hi)
        init_tau = torch.tensor([math.log(t) for t in cfg.tau_init]) if cfg.tau_init else (lo + hi) / 2
        tau_logit = torch.logit(((init_tau - lo) / (hi - lo)).clamp(1e-3, 1 - 1e-3))
        b2 = torch.zeros(n_kv, M, self.n_out)
        for m, reg in enumerate(cfg.regimes[:M]):
            eb, wb = _REGIME_BIAS[reg]
            if cfg.op == "gdn2":
                b2[:, m, :df], b2[:, m, df : 2 * df], b2[:, m, 2 * df :] = tau_logit[m], eb, wb
            else:
                b2[:, m, 0], b2[:, m, 1] = tau_logit[m], (eb + wb) / 2
        self.g_b2 = nn.Parameter(b2)
        if cfg.surprise_long:
            self.s_gamma = nn.Parameter(torch.full((n_kv,), 4.0))
            self.s_theta = nn.Parameter(torch.full((n_kv,), 0.5))
        # --- read side
        self.c = nn.Parameter(torch.ones(n_q, M))
        self.w_r = nn.Parameter(torch.zeros(n_q, M, d + 2))
        self.b_r = nn.Parameter(torch.zeros(n_q, M))
        self.w_o = nn.Parameter(torch.zeros(n_q, d, d))
        # --- fusion gate
        if cfg.gate == "lse":
            self.z_w1 = nn.Parameter(torch.randn(n_q, hid, d + 2) / math.sqrt(d + 2))
            self.z_b1 = nn.Parameter(torch.zeros(n_q, hid))
            self.z_w2 = nn.Parameter(torch.zeros(n_q, hid))
            self.z_b2 = nn.Parameter(torch.zeros(n_q))
        else:
            self.qg_w = nn.Parameter(torch.zeros(n_q, d))
            self.qg_b = nn.Parameter(torch.full((n_q,), 2.0))

    # ------------------------------------------------------------------------------------------------
    _KV_PARAMS = ("phi_k", "phi_v", "g_w1", "g_b1", "g_w2", "g_b2", "s_gamma", "s_theta")
    _Q_PARAMS = ("phi_q", "c", "w_r", "b_r", "w_o", "z_w1", "z_b1", "z_w2", "z_b2", "qg_w", "qg_b")

    def _q_index(self, kv: torch.Tensor) -> torch.Tensor:
        G = self.n_q // self.n_kv
        return (kv[:, None] * G + torch.arange(G, device=kv.device)[None]).flatten()

    def _view(self, kv: torch.Tensor | None) -> dict:
        """Per-head parameters, optionally restricted to KV heads `kv` (and their query heads). Indexing keeps the
        result differentiable w.r.t. the full parameters."""
        out = {}
        qi = self._q_index(kv) if kv is not None else None
        for n in self._KV_PARAMS + self._Q_PARAMS:
            if hasattr(self, n):
                p = getattr(self, n)
                out[n] = p if kv is None else p[kv if n in self._KV_PARAMS else qi]
        return out

    def _gates(self, ks, vs, Pv):
        """ks, vs: (B,Hkv,T,d) pre-RoPE keys / values -> log_alpha, b (B,Hkv,M,T,df), w (B,Hkv,M,T,d)."""
        cfg, M, df, d = self.cfg, self.cfg.M, self.cfg.d_feat, self.d
        x = torch.cat([ks * torch.rsqrt(ks.square().mean(-1, keepdim=True) + 1e-6),
                       vs * torch.rsqrt(vs.square().mean(-1, keepdim=True) + 1e-6)], -1)
        h = F.silu(torch.einsum("hid,bhtd->bhti", Pv["g_w1"], x) + Pv["g_b1"][None, :, None])
        out = torch.einsum("hmoi,bhti->bhmto", Pv["g_w2"], h) + Pv["g_b2"][None, :, :, None]
        lo, hi = self.log_tau_lo[None, None, :, None, None], self.log_tau_hi[None, None, :, None, None]
        if cfg.op == "gdn2":
            log_tau = lo + (hi - lo) * torch.sigmoid(out[..., :df])
            b, w = torch.sigmoid(out[..., df : 2 * df]), torch.sigmoid(out[..., 2 * df :])
        else:  # scalar decay, b = w = β (Gated DeltaNet)
            log_tau = (lo + (hi - lo) * torch.sigmoid(out[..., :1])).expand(*out.shape[:-1], df)
            beta = torch.sigmoid(out[..., 1:2])
            b, w = beta.expand(*out.shape[:-1], df), beta.expand(*out.shape[:-1], d)
        return -torch.exp(-log_tau), b, w

    def _split(self, kf, vf, qf, log_alpha, b, w, Hkv):
        """Lay out inputs for the batched kernel with heads ordered (KV head, state, sub-head).
        kf (B,Hkv,T,df), vf (B,Hkv,T,d), qf (B,Hq,Tq,df) or None, log_alpha / b (B,Hkv,M,T,df), w (B,Hkv,M,T,d)."""
        cfg = self.cfg
        H, M = cfg.sub_heads, cfg.M
        B, _, T, df = kf.shape
        d = vf.shape[-1]
        fh, dh = df // H, d // H
        if H > 1:  # each sub-head key / query is unit-norm on its own channel group
            kf = F.normalize(kf.view(B, Hkv, T, H, fh), dim=-1).view(B, Hkv, T, df)
            if qf is not None:
                qf = F.normalize(qf.view(*qf.shape[:-1], H, fh), dim=-1).view(qf.shape)
        Kx = kf.view(B, Hkv, T, H, fh).permute(0, 1, 3, 2, 4)[:, :, None].expand(B, Hkv, M, H, T, fh).reshape(B, Hkv * M * H, T, fh)
        Vx = vf.view(B, Hkv, T, H, dh).permute(0, 1, 3, 2, 4)[:, :, None].expand(B, Hkv, M, H, T, dh).reshape(B, Hkv * M * H, T, dh)
        LA = log_alpha.view(B, Hkv, M, T, H, fh).permute(0, 1, 2, 4, 3, 5).reshape(B, Hkv * M * H, T, fh)
        Bx = b.view(B, Hkv, M, T, H, fh).permute(0, 1, 2, 4, 3, 5).reshape(B, Hkv * M * H, T, fh)
        Wx = w.view(B, Hkv, M, T, H, dh).permute(0, 1, 2, 4, 3, 5).reshape(B, Hkv * M * H, T, dh)
        Qx = None
        if qf is not None:
            G, Tq = qf.shape[1] // Hkv, qf.shape[2]
            Qx = (qf.view(B, Hkv, G, Tq, H, fh).permute(0, 1, 4, 2, 3, 5)[:, :, None]
                  .expand(B, Hkv, M, H, G, Tq, fh).reshape(B, Hkv * M * H, G, Tq, fh))
        return Qx, Kx, Vx, LA, Bx, Wx

    def _merge(self, o, Hkv):
        """(B, Hkv·M·H, G, T, d/H) -> (B, Hkv·M, G, T, d) (sub-head value chunks concatenated)."""
        H, M = self.cfg.sub_heads, self.cfg.M
        B, _, G, T, dh = o.shape
        return o.view(B, Hkv, M, H, G, T, dh).permute(0, 1, 2, 4, 5, 3, 6).reshape(B, Hkv * M, G, T, H * dh)

    def _surprise_hook(self, Hkv, Pv, writes, device):
        """Chunk-lagged surprise gating of the long state's writes (per sub-head)."""
        cfg = self.cfg
        H, M = cfg.sub_heads, cfg.M
        long_idx = ((torch.arange(Hkv, device=device) * M + (M - 1))[:, None] * H + torch.arange(H, device=device)).flatten()
        gamma = Pv["s_gamma"].repeat_interleave(H)
        theta = Pv["s_theta"].repeat_interleave(H)

        def hook(S, k_i, v_i, w_i):
            pred = torch.einsum("bhck,bhkv->bhcv", k_i[:, long_idx], S[:, long_idx])
            vv = v_i[:, long_idx]
            surprise = (vv - pred).norm(dim=-1) / vv.norm(dim=-1).clamp_min(1e-6)
            g = torch.sigmoid(gamma[None, :, None] * (surprise - theta[None, :, None]))
            w_i = w_i.clone()
            w_i[:, long_idx] = w_i[:, long_idx] * g[..., None]
            if writes is not None:
                writes.append(w_i[:, long_idx].mean())
            return w_i
        return hook

    def _write_path(self, ks, vs, kf, vf, qf, Pv):
        """Gates -> erase guard -> M-state chunkwise GDN-2 with chunk-lagged surprise writes.
        Returns per-state readouts o (B, Hkv·M, G, T, d) and the mean long-state write mass (for the L1 term)."""
        cfg = self.cfg
        B, Hkv, T, d = vs.shape
        M, df = cfg.M, cfg.d_feat
        G = qf.shape[1] // Hkv
        log_alpha, b, w = self._gates(ks, vs, Pv)
        if cfg.sub_heads > 1:
            H = cfg.sub_heads
            fh = df // H
            kfn = F.normalize(kf.view(B, Hkv, T, H, fh), dim=-1)
            if cfg.erase_guard and cfg.op == "gdn2":
                b = erase_guard(kfn[:, :, None], b.view(B, Hkv, M, T, H, fh),
                                log_alpha.view(B, Hkv, M, T, H, fh)).view(B, Hkv, M, T, df)
            Qx, Kx, Vx, LA, Bx, Wx = self._split(kf, vf, qf, log_alpha, b, w, Hkv)
            writes = []
            hook = self._surprise_hook(Hkv, Pv, writes, ks.device) if cfg.surprise_long else None
            o, _ = chunk_gdn2_hooked(Qx, Kx, Vx, LA, Bx, Wx, chunk_size=cfg.chunk, w_hook=hook)
            wmean = torch.stack(writes).mean() if writes else torch.zeros((), device=ks.device)
            return self._merge(o, Hkv), wmean
        if cfg.erase_guard and cfg.op == "gdn2":
            b = erase_guard(kf[:, :, None], b, log_alpha)
        Kx = kf[:, :, None].expand(B, Hkv, M, T, df).reshape(B, Hkv * M, T, df)
        Vx = vf[:, :, None].expand(B, Hkv, M, T, d).reshape(B, Hkv * M, T, d)
        Qx = qf.reshape(B, Hkv, G, T, df)[:, :, None].expand(B, Hkv, M, G, T, df).reshape(B, Hkv * M, G, T, df)
        writes = []
        hook = None
        if cfg.surprise_long:
            long_idx = torch.arange(Hkv, device=ks.device) * M + (M - 1)

            def hook(S, k_i, v_i, w_i):
                pred = torch.einsum("bhck,bhkv->bhcv", k_i[:, long_idx], S[:, long_idx])
                vv = v_i[:, long_idx]
                surprise = (vv - pred).norm(dim=-1) / vv.norm(dim=-1).clamp_min(1e-6)
                g = torch.sigmoid(Pv["s_gamma"][None, :, None] * (surprise - Pv["s_theta"][None, :, None]))
                w_i = w_i.clone()
                w_i[:, long_idx] = w_i[:, long_idx] * g[..., None]
                writes.append(w_i[:, long_idx].mean())
                return w_i

        o, _ = chunk_gdn2_hooked(Qx, Kx, Vx, log_alpha.reshape(B, Hkv * M, T, df), b.reshape(B, Hkv * M, T, df),
                                 w.reshape(B, Hkv * M, T, d), chunk_size=cfg.chunk, w_hook=hook)
        wmean = torch.stack(writes).mean() if writes else torch.zeros((), device=ks.device)
        return o, wmean

    def forward(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float, kv: torch.Tensor | None = None):
        """kv: optional subset of KV-head indices (with their query heads). Banks of different KV heads are
        independent, so training over head groups with gradient accumulation equals joint training at a fraction
        of the peak memory. Inputs are full-width; outputs cover only the selected heads."""
        Pv = self._view(kv)
        if kv is not None:
            qi = self._q_index(kv)
            q, q_r, o_X, lse_X = q[:, qi], q_r[:, qi], o_X[:, qi], lse_X[:, qi]
            k, v, k_r = k[:, kv], v[:, kv], k_r[:, kv]
        cfg = self.cfg
        B, Hq, N, d = q.shape
        Hkv = k.shape[1]
        M, df, G = cfg.M, cfg.d_feat, Hq // Hkv
        s0 = cfg.n_sink + cfg.W
        o_X = o_X.float()
        if N <= s0:
            return o_X, torch.ones_like(lse_X, dtype=torch.float32), {}
        T = N - s0
        n, sbar, vbar, *_ = evicted_running_stats(q_r, k_r, v, cfg.W, cfg.n_sink, scale)
        ks, vs = k[:, :, cfg.n_sink : N - cfg.W].float(), v[:, :, cfg.n_sink : N - cfg.W].float()
        kf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_k"], ks), dim=-1)
        vf = torch.einsum("hed,bhtd->bhte", Pv["phi_v"], vs)
        q_pre = q[:, :, s0:].float()
        q_hat = F.normalize(q_pre, dim=-1)
        qf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_q"], q_pre), dim=-1)
        if torch.is_grad_enabled():  # recompute the write path in backward (halves training memory at long N)
            o, wmean = torch.utils.checkpoint.checkpoint(self._write_path, ks, vs, kf, vf, qf, Pv, use_reentrant=False)
        else:
            o, wmean = self._write_path(ks, vs, kf, vf, qf, Pv)
        aux = {"write_long": [wmean] if cfg.surprise_long else []}
        u = o.view(B, Hkv, M, G, T, d).permute(0, 1, 3, 2, 4, 5).reshape(B, Hq, M, T, d)
        u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)  # per-state RMSNorm
        logn = torch.log(n)[None, None, :, None].expand(B, Hq, T, 1)
        lse_t = lse_X[:, :, s0:].float()
        feats = torch.cat([q_hat, logn, (lse_t - torch.log(n))[..., None]], -1)  # LSE enters relative to log n
        r = torch.softmax(torch.einsum("hmi,bhti->bhmt", Pv["w_r"], feats) + Pv["b_r"][None, :, :, None], dim=2)
        mix = (r[..., None] * Pv["c"][None, :, :, None, None] * u).sum(2)
        base = vbar if cfg.base == "mean" else o_X[:, :, s0:]
        oE = base + torch.einsum("hed,bhtd->bhte", Pv["w_o"], mix)

        if cfg.gate == "lse":
            zf = torch.cat([q_hat, logn, sbar[..., None]], -1)
            hz = F.silu(torch.einsum("hid,bhtd->bhti", Pv["z_w1"], zf) + Pv["z_b1"][None, :, None])
            zeta = torch.log(n) + sbar + torch.einsum("hi,bhti->bht", Pv["z_w2"], hz) + Pv["z_b2"][None, :, None]
            lam_t = torch.sigmoid(lse_t - zeta)
        else:
            lam_t = torch.sigmoid(torch.einsum("hd,bhtd->bht", Pv["qg_w"], q_hat) + Pv["qg_b"][None, :, None])
        o_t = lam_t[..., None] * o_X[:, :, s0:] + (1 - lam_t[..., None]) * oE
        o_out = torch.cat([o_X[:, :, :s0], o_t], dim=2)
        lam = torch.cat([torch.ones_like(lse_X[:, :, :s0], dtype=torch.float32), lam_t], dim=2)
        aux_out = {
            "l1": torch.stack(aux["write_long"]).mean() if aux["write_long"] else torch.zeros((), device=q.device),
            "router_mean": r.mean((0, 1, 3)).detach(),
            "router_entropy": (-(r * r.clamp_min(1e-9).log()).sum(2)).mean().detach(),
            "one_minus_lam": (1 - lam_t).mean().detach(),
        }
        return o_out, lam, aux_out

    # ------------------------------------------------------------------------------------------------
    def prefill_readout_masked(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float, P: int, evict: torch.Tensor,
                               state_dtype=None, return_parts: bool = False):
        """v2 (selection + bank): fold an ARBITRARY per-KV-head evicted prompt set, evict (Hkv, P) bool, under the
        prompt-compression protocol. The recurrence runs over all prompt tokens in order, with identity updates for
        kept tokens (log α = 0, b = 0, w = 0), so the final state equals the recurrence over the evicted tokens alone.
        n, k̄, v̄ (the gate's normalizer and the mean base) are per KV head over its evicted set. Single-state banks
        (M = 1, sub_heads = 1; B3) only. Returns o for t ≥ P (and, with return_parts, (λ̂, ô_E))."""
        cfg = self.cfg
        assert cfg.sub_heads == 1, "masked readout: sub_heads = 1 only"
        Pv = self._view(None)
        B, Hq, N, d = q.shape
        Hkv = k.shape[1]
        M, df, G = cfg.M, cfg.d_feat, Hq // Hkv
        ks, vs = k[:, :, :P].float(), v[:, :, :P].float()
        T = P
        ev = evict.to(q.device).float()  # (Hkv, P)
        n_h = ev.sum(1)  # (Hkv,)
        if float(n_h.max()) == 0:
            return o_X.float()
        kf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_k"], ks), dim=-1)
        vf = torch.einsum("hed,bhtd->bhte", Pv["phi_v"], vs)
        log_alpha, b, w = self._gates(ks, vs, Pv)
        if cfg.erase_guard and cfg.op == "gdn2":
            b = erase_guard(kf[:, :, None], b, log_alpha)
        m5 = ev[None, :, None, :, None]  # (1, Hkv, 1, T, 1): identity update for kept tokens
        log_alpha, b, w = log_alpha * m5, b * m5, w * m5
        Kx = kf[:, :, None].expand(B, Hkv, M, T, df).reshape(B, Hkv * M, T, df)
        Vx = vf[:, :, None].expand(B, Hkv, M, T, d).reshape(B, Hkv * M, T, d)
        hook = None
        if cfg.surprise_long:
            long_idx = torch.arange(Hkv, device=q.device) * M + (M - 1)

            def hook(S, k_i, v_i, w_i):
                pred = torch.einsum("bhck,bhkv->bhcv", k_i[:, long_idx], S[:, long_idx])
                vv = v_i[:, long_idx]
                surprise = (vv - pred).norm(dim=-1) / vv.norm(dim=-1).clamp_min(1e-6)
                g = torch.sigmoid(Pv["s_gamma"][None, :, None] * (surprise - Pv["s_theta"][None, :, None]))
                w_i = w_i.clone()
                w_i[:, long_idx] = w_i[:, long_idx] * g[..., None]
                return w_i

        dummy_q = torch.zeros(B, Hkv * M, T, df, device=q.device)
        _, S = chunk_gdn2_hooked(dummy_q, Kx, Vx, log_alpha.reshape(B, Hkv * M, T, df), b.reshape(B, Hkv * M, T, df),
                                 w.reshape(B, Hkv * M, T, d), chunk_size=cfg.chunk, w_hook=hook)
        S = S.view(B, Hkv, M, df, d)
        if state_dtype is not None:
            S = S.to(state_dtype).float()
        q_pre = q[:, :, P:].float()
        Tq = q_pre.shape[2]
        q_hat = F.normalize(q_pre, dim=-1)
        qf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_q"], q_pre), dim=-1).view(B, Hkv, G, Tq, df)
        u = torch.einsum("bhmfd,bhgtf->bhgmtd", S, qf).reshape(B, Hq, M, Tq, d)
        u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)
        nn_ = n_h.clamp_min(1.0)
        kbar = torch.einsum("hp,bhpd->bhd", ev, k_r[:, :, :P].float()) / nn_[None, :, None]  # post-RoPE
        vbar = torch.einsum("hp,bhpd->bhd", ev, vs) / nn_[None, :, None]
        qg = q_r[:, :, P:].float().view(B, Hkv, G, Tq, d)
        sbar = (scale * torch.einsum("bhgtd,bhd->bhgt", qg, kbar)).reshape(B, Hq, Tq)
        vbar_q = vbar[:, :, None, None].expand(B, Hkv, G, Tq, d).reshape(B, Hq, Tq, d)
        logn_h = torch.log(nn_).repeat_interleave(G)  # (Hq,)
        logn = logn_h[None, :, None, None].expand(B, Hq, Tq, 1)
        lse_t = lse_X.float()
        feats = torch.cat([q_hat, logn, (lse_t - logn[..., 0])[..., None]], -1)
        r = torch.softmax(torch.einsum("hmi,bhti->bhmt", Pv["w_r"], feats) + Pv["b_r"][None, :, :, None], dim=2)
        mix = (r[..., None] * Pv["c"][None, :, :, None, None] * u).sum(2)
        base = vbar_q if cfg.base == "mean" else o_X.float()
        oE = base + torch.einsum("hed,bhtd->bhte", Pv["w_o"], mix)
        if cfg.gate == "lse":
            zf = torch.cat([q_hat, logn, sbar[..., None]], -1)
            hz = F.silu(torch.einsum("hid,bhtd->bhti", Pv["z_w1"], zf) + Pv["z_b1"][None, :, None])
            zeta = logn[..., 0] + sbar + torch.einsum("hi,bhti->bht", Pv["z_w2"], hz) + Pv["z_b2"][None, :, None]
            lam = torch.sigmoid(lse_t - zeta)
        else:
            lam = torch.sigmoid(torch.einsum("hd,bhtd->bht", Pv["qg_w"], q_hat) + Pv["qg_b"][None, :, None])
        empty = (n_h == 0).repeat_interleave(G)[None, :, None]  # heads with nothing evicted read nothing
        lam = torch.where(empty, torch.ones_like(lam), lam)
        o = lam[..., None] * o_X.float() + (1 - lam[..., None]) * oE
        return (o, lam, oE) if return_parts else o

    @torch.no_grad()
    def prefill_readout(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float, P: int, E_end: int, state_dtype=None):
        """state_dtype: storage precision of the bank (e.g. torch.bfloat16). The catch-up fold runs in fp32 and the
        final state is rounded to the storage dtype, which is exactly what a bf16-stored bank reads at decode."""
        Pv = self._view(None)
        """Prompt compression at the prefill boundary P (eval harness). The bank folds the evicted prompt tokens
        E = [n_sink, E_end) once; queries t ≥ P read the FINAL state (decode tokens are kept exactly).
        o_X, lse_X: exact attention for queries t ≥ P over the kept set (B, Hq, T_q, d) / (B, Hq, T_q).
        Returns o for t ≥ P: λ̂·o_X + (1 − λ̂)·ô_E."""
        cfg = self.cfg
        B, Hq, N, d = q.shape
        Hkv = k.shape[1]
        M, df, G = cfg.M, cfg.d_feat, Hq // Hkv
        ks, vs = k[:, :, cfg.n_sink:E_end].float(), v[:, :, cfg.n_sink:E_end].float()
        T = ks.shape[2]
        if T <= 0:
            return o_X.float()
        kf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_k"], ks), dim=-1)
        vf = torch.einsum("hed,bhtd->bhte", Pv["phi_v"], vs)
        log_alpha, b, w = self._gates(ks, vs, Pv)
        if cfg.sub_heads > 1:  # multi-head memory: fold once, read each sub-head state with its query slice
            H = cfg.sub_heads
            fh, dh = df // H, d // H
            kfn = F.normalize(kf.view(B, Hkv, T, H, fh), dim=-1)
            if cfg.erase_guard and cfg.op == "gdn2":
                b = erase_guard(kfn[:, :, None], b.view(B, Hkv, M, T, H, fh),
                                log_alpha.view(B, Hkv, M, T, H, fh)).view(B, Hkv, M, T, df)
            _, Kx, Vx, LA, Bx, Wx = self._split(kf, vf, None, log_alpha, b, w, Hkv)
            hook = self._surprise_hook(Hkv, Pv, None, q.device) if cfg.surprise_long else None
            _, S = chunk_gdn2_hooked(torch.zeros_like(Kx), Kx, Vx, LA, Bx, Wx, chunk_size=cfg.chunk, w_hook=hook)
            if state_dtype is not None:
                S = S.to(state_dtype).float()
            S = S.view(B, Hkv, M, H, fh, dh)
            q_pre = q[:, :, P:].float()
            Tq = q_pre.shape[2]
            q_hat = F.normalize(q_pre, dim=-1)
            qf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_q"], q_pre).view(B, Hkv, G, Tq, H, fh), dim=-1)
            u = torch.einsum("bhmjfe,bhgtjf->bhgmtje", S, qf).reshape(B, Hq, M, Tq, d)
        else:
            if cfg.erase_guard and cfg.op == "gdn2":
                b = erase_guard(kf[:, :, None], b, log_alpha)
            Kx = kf[:, :, None].expand(B, Hkv, M, T, df).reshape(B, Hkv * M, T, df)
            Vx = vf[:, :, None].expand(B, Hkv, M, T, d).reshape(B, Hkv * M, T, d)
            hook = None
            if cfg.surprise_long:
                long_idx = torch.arange(Hkv, device=q.device) * M + (M - 1)

                def hook(S, k_i, v_i, w_i):
                    pred = torch.einsum("bhck,bhkv->bhcv", k_i[:, long_idx], S[:, long_idx])
                    vv = v_i[:, long_idx]
                    surprise = (vv - pred).norm(dim=-1) / vv.norm(dim=-1).clamp_min(1e-6)
                    g = torch.sigmoid(Pv["s_gamma"][None, :, None] * (surprise - Pv["s_theta"][None, :, None]))
                    w_i = w_i.clone()
                    w_i[:, long_idx] = w_i[:, long_idx] * g[..., None]
                    return w_i

            dummy_q = torch.zeros(B, Hkv * M, T, df, device=q.device)
            _, S = chunk_gdn2_hooked(dummy_q, Kx, Vx, log_alpha.reshape(B, Hkv * M, T, df), b.reshape(B, Hkv * M, T, df),
                                     w.reshape(B, Hkv * M, T, d), chunk_size=cfg.chunk, w_hook=hook)
            S = S.view(B, Hkv, M, df, d)
            if state_dtype is not None:
                S = S.to(state_dtype).float()
            q_pre = q[:, :, P:].float()
            Tq = q_pre.shape[2]
            q_hat = F.normalize(q_pre, dim=-1)
            qf = F.normalize(torch.einsum("hfd,bhtd->bhtf", Pv["phi_q"], q_pre), dim=-1).view(B, Hkv, G, Tq, df)
            u = torch.einsum("bhmfd,bhgtf->bhgmtd", S, qf).reshape(B, Hq, M, Tq, d)
        u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)
        n = torch.tensor(float(T), device=q.device)
        kbar = k_r[:, :, cfg.n_sink:E_end].float().mean(2)  # (B, Hkv, d) post-RoPE
        vbar = vs.mean(2)
        qg = q_r[:, :, P:].float().view(B, Hkv, G, Tq, d)
        sbar = (scale * torch.einsum("bhgtd,bhd->bhgt", qg, kbar)).reshape(B, Hq, Tq)
        vbar_q = vbar[:, :, None, None].expand(B, Hkv, G, Tq, d).reshape(B, Hq, Tq, d)
        logn = torch.log(n).expand(B, Hq, Tq, 1)
        lse_t = lse_X.float()
        feats = torch.cat([q_hat, logn, (lse_t - torch.log(n))[..., None]], -1)
        r = torch.softmax(torch.einsum("hmi,bhti->bhmt", Pv["w_r"], feats) + Pv["b_r"][None, :, :, None], dim=2)
        mix = (r[..., None] * Pv["c"][None, :, :, None, None] * u).sum(2)
        base = vbar_q if cfg.base == "mean" else o_X.float()
        oE = base + torch.einsum("hed,bhtd->bhte", Pv["w_o"], mix)
        if cfg.gate == "lse":
            zf = torch.cat([q_hat, logn, sbar[..., None]], -1)
            hz = F.silu(torch.einsum("hid,bhtd->bhti", Pv["z_w1"], zf) + Pv["z_b1"][None, :, None])
            zeta = torch.log(n) + sbar + torch.einsum("hi,bhti->bht", Pv["z_w2"], hz) + Pv["z_b2"][None, :, None]
            lam = torch.sigmoid(lse_t - zeta)
        else:
            lam = torch.sigmoid(torch.einsum("hd,bhtd->bht", Pv["qg_w"], q_hat) + Pv["qg_b"][None, :, None])
        return lam[..., None] * o_X.float() + (1 - lam[..., None]) * oE
