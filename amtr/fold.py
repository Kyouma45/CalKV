"""Phase 2: fold mechanisms for evicted KV (simulation mode over full teacher-forced sequences).

Notation (docs/ANALYSIS.md §1, §3): for query t ≥ s0 = n_sink + W the evicted set is E_t = [n_sink, t−W].
    o_hyb = λ̂·o_X + (1 − λ̂)·ô_E,     λ̂ = σ(LSE_X − ζ̂)      ("lse" fusion)
    o_hyb = w_0·o_X + Σ_m w_m·o^(m),  w = softmax(W q)      ("router" fusion, as written in idea.md)

Kinds:
    evict   B0  ô_E = 0, λ̂ = 1 (StreamingLLM)
    mean    B1  ô_E = v̄_E, ζ̂ = log n_E + q_t·k̄_E·scale  (compensation token; training-free at init)
    moment  B1m ô_E = v̄_E + (1/n)Σ s_j v_j − s̄ v̄_E   (first-order moment expansion, MomentKV-style)
    gdn     B3/B3w/B4/B5  M gated delta-rule states with banded timescales, routed readout

Shifted-query trick: the state read by query t has absorbed exactly tokens n_sink..t−W, so with the fold
stream j = n_sink..N−W−1 and queries q'_j = q_{j+W}, the readout is a standard causal GDN pass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta_rule import chunk_gated_delta_rule


def tau_preset(name: str, W: int) -> tuple[tuple[float, float], ...]:
    """Timescale bands in tokens, τ = 1/(1−α). 'proposal' = idea.md §3.3; 'evict_rel' = ANALYSIS Issue 1."""
    return {
        "proposal": ((2.0, 10.0), (10.0, 100.0), (100.0, 10_000.0)),
        "evict_rel": ((W / 8, W), (W, 8 * W), (8 * W, 1e6)),
        "evict_rel2": ((W / 8, 2 * W), (2 * W, 1e6)),
        "single": ((4.0, 1e5),),
    }[name]


@dataclass
class FoldConfig:
    kind: str = "gdn"  # evict | mean | moment | gdn
    W: int = 512
    n_sink: int = 4
    taus: tuple = field(default_factory=lambda: tau_preset("evict_rel", 512))
    d_feat: int = 128  # fold key/query feature dim (3×d gives B3w, the equal-memory single state)
    delta: bool = True  # False -> additive (gated linear attention) state
    fusion: str = "lse"  # lse | router
    chunk: int = 64

    @property
    def M(self) -> int:
        return len(self.taus)

    def state_floats_per_kv_head(self, d: int) -> int:
        if self.kind == "evict":
            return 0
        if self.kind == "zero":  # running key sum + count (for the gate)
            return d + 1
        if self.kind == "mean":
            return 2 * d + 1
        if self.kind == "moment":
            return d * d + 2 * d + 1
        return self.M * self.d_feat * d + d + 1  # states + running key sum + count


def evicted_running_stats(q_r, k_r, v, W: int, n_sink: int, scale: float):
    """Training-free sufficient statistics of E_t for t = s0..N-1 (post-RoPE keys, exact at decode time).
    Returns n (T_f,), f1 = s̄ = scale·q_t·k̄_E (B,Hq,T_f), vbar (B,Hq,T_f,d), and the grouped query view."""
    B, Hq, N, d = q_r.shape
    Hkv = k_r.shape[1]
    G = Hq // Hkv
    s0 = n_sink + W
    T_f = N - s0
    ks, vs = k_r[:, :, n_sink : N - W].float(), v[:, :, n_sink : N - W].float()
    n = torch.arange(1, T_f + 1, device=q_r.device, dtype=torch.float32)
    kbar = ks.cumsum(2) / n[:, None]
    vbar = vs.cumsum(2) / n[:, None]
    qg = q_r[:, :, s0:].float().reshape(B, Hkv, G, T_f, d)
    f1 = scale * torch.einsum("bhgtd,bhtd->bhgt", qg, kbar).reshape(B, Hq, T_f)
    vbar_q = vbar[:, :, None].expand(B, Hkv, G, T_f, d).reshape(B, Hq, T_f, d)
    return n, f1, vbar_q, qg, ks, vs


class FoldLayer(nn.Module):
    """Fold parameters for all heads of one attention layer."""

    def __init__(self, cfg: FoldConfig, n_q: int, n_kv: int, d: int):
        super().__init__()
        self.cfg, self.n_q, self.n_kv, self.d = cfg, n_q, n_kv, d
        M, df = cfg.M, cfg.d_feat
        # LSE-aware gate: ζ = a·log n + c·s̄ + u·q̂ + b  (init = compensation-token normalizer)
        self.g_a = nn.Parameter(torch.ones(n_q))
        self.g_c = nn.Parameter(torch.ones(n_q))
        self.g_u = nn.Parameter(torch.zeros(n_q, d))
        self.g_b = nn.Parameter(torch.zeros(n_q))
        if cfg.kind != "gdn":
            return

        def feat_init(h):
            blocks = [torch.eye(d)] + [torch.linalg.qr(torch.randn(d, d))[0] for _ in range(math.ceil(df / d) - 1)]
            return torch.cat(blocks, 0)[:df][None].repeat(h, 1, 1)

        self.phi_k = nn.Parameter(feat_init(n_kv))  # (Hkv, df, d)
        self.phi_q = nn.Parameter(feat_init(n_q))  # (Hq, df, d)
        lo = torch.tensor([math.log(a) for a, _ in cfg.taus])
        hi = torch.tensor([math.log(b) for _, b in cfg.taus])
        self.register_buffer("log_tau_lo", lo)
        self.register_buffer("log_tau_hi", hi)
        self.w_tau = nn.Parameter(torch.zeros(n_kv, M, d))
        self.b_tau = nn.Parameter(torch.zeros(n_kv, M))
        self.w_beta = nn.Parameter(torch.zeros(n_kv, M, d))
        self.b_beta = nn.Parameter(torch.zeros(n_kv, M))
        self.w_route = nn.Parameter(torch.zeros(n_q, M, d))
        self.b_route = nn.Parameter(torch.zeros(n_q, M))
        self.out_scale = nn.Parameter(torch.ones(n_q, M))  # per-state readout scale (slow-state norm dominance)
        self.w_fuse = nn.Parameter(torch.zeros(n_q, M + 1, d))  # proposal's router fusion over [attn, states]
        self.b_fuse = nn.Parameter(torch.tensor([math.log(9.0 * M)] + [0.0] * M).repeat(n_q, 1))

    # ------------------------------------------------------------------------------------------------
    def state_readout(self, q, k, v):
        """Per-state readouts o^(m) for t = s0..N-1: (B, Hq, M, T_f, d)."""
        cfg = self.cfg
        B, Hq, N, d = q.shape
        Hkv, M, G = self.n_kv, cfg.M, Hq // self.n_kv
        s0, T_f = cfg.n_sink + cfg.W, N - cfg.n_sink - cfg.W
        ks = k[:, :, cfg.n_sink : N - cfg.W].float()
        vs = v[:, :, cfg.n_sink : N - cfg.W].float()
        kf = F.normalize(torch.einsum("hfd,bhtd->bhtf", self.phi_k, ks), dim=-1)
        qf = F.normalize(torch.einsum("hfd,bhtd->bhtf", self.phi_q, q[:, :, s0:].float()), dim=-1)
        kn = F.normalize(ks, dim=-1)
        log_tau = self.log_tau_lo[:, None] + (self.log_tau_hi - self.log_tau_lo)[:, None] * torch.sigmoid(
            torch.einsum("hmd,bhtd->bhmt", self.w_tau, kn) + self.b_tau[None, :, :, None])
        log_alpha = torch.log1p(-torch.exp(-log_tau))  # α = 1 − 1/τ
        beta = torch.sigmoid(torch.einsum("hmd,bhtd->bhmt", self.w_beta, kn) + self.b_beta[None, :, :, None])
        df = kf.shape[-1]
        K = kf[:, :, None].expand(B, Hkv, M, T_f, df).reshape(B, Hkv * M, T_f, df)
        V = vs[:, :, None].expand(B, Hkv, M, T_f, d).reshape(B, Hkv * M, T_f, d)
        Q = qf.reshape(B, Hkv, G, T_f, df)[:, :, None].expand(B, Hkv, M, G, T_f, df).reshape(B, Hkv * M, G, T_f, df)
        o, _ = chunk_gated_delta_rule(Q, K, V, log_alpha.reshape(B, Hkv * M, T_f), beta.reshape(B, Hkv * M, T_f),
                                      chunk_size=cfg.chunk, delta=cfg.delta)
        o = o.view(B, Hkv, M, G, T_f, d).permute(0, 1, 3, 2, 4, 5).reshape(B, Hq, M, T_f, d)
        return o * self.out_scale[None, :, :, None, None]

    def forward(self, q, k, v, q_r, k_r, o_X, lse_X, scale: float):
        """q, q_r: (B,Hq,N,d) pre/post-RoPE; k, k_r, v: (B,Hkv,N,d); o_X (B,Hq,N,d); lse_X (B,Hq,N).
        Returns o_hyb (B,Hq,N,d) and λ̂ (B,Hq,N)."""
        cfg = self.cfg
        s0 = cfg.n_sink + cfg.W
        N = q.shape[2]
        o_X = o_X.float()
        if cfg.kind == "evict" or N <= s0:
            return o_X, torch.ones_like(lse_X, dtype=torch.float32)
        n, f1, vbar, qg, ks, vs = evicted_running_stats(q_r, k_r, v, cfg.W, cfg.n_sink, scale)
        q_hat = F.normalize(q[:, :, s0:].float(), dim=-1)
        oX_t, lse_t = o_X[:, :, s0:], lse_X[:, :, s0:].float()

        if cfg.kind == "gdn" and cfg.fusion == "router":
            o_m = self.state_readout(q, k, v)  # (B,Hq,M,T,d)
            w = torch.softmax(torch.einsum("hmd,bhtd->bhmt", self.w_fuse, q_hat) + self.b_fuse[None, :, :, None], dim=2)
            o_t = w[:, :, 0, :, None] * oX_t + (w[:, :, 1:, :, None] * o_m).sum(2)
            lam_t = w[:, :, 0]
        else:
            if cfg.kind == "zero":  # what a zero-initialized W_o' alone gives: o = λ̂·o_X
                oE = torch.zeros_like(vbar)
            elif cfg.kind == "mean":
                oE = vbar
            elif cfg.kind == "moment":
                # (1/n) Σ_j s_j v_j  ==  scale · (causal linear attention with α=1, β=1) / n
                lin, _ = chunk_gated_delta_rule(qg, ks, vs, torch.zeros_like(ks[..., 0]), torch.ones_like(ks[..., 0]),
                                                chunk_size=cfg.chunk, delta=False)
                lin = lin.reshape(vbar.shape) * scale / n[:, None]
                oE = vbar + lin - f1[..., None] * vbar
            else:
                o_m = self.state_readout(q, k, v)
                r = torch.softmax(torch.einsum("hmd,bhtd->bhmt", self.w_route, q_hat) + self.b_route[None, :, :, None], dim=2)
                oE = (r[..., None] * o_m).sum(2)
            zeta = (self.g_a[:, None] * torch.log(n) + self.g_c[:, None] * f1
                    + torch.einsum("hd,bhtd->bht", self.g_u, q_hat) + self.g_b[:, None])
            lam_t = torch.sigmoid(lse_t - zeta)
            o_t = lam_t[..., None] * oX_t + (1 - lam_t[..., None]) * oE
        o = torch.cat([o_X[:, :, :s0], o_t], dim=2)
        lam = torch.cat([torch.ones_like(lse_X[:, :, :s0], dtype=torch.float32), lam_t], dim=2)
        return o, lam
