"""Gated delta rule (and its additive special case), recurrent reference + chunkwise form.

Convention (docs/PLAN.md): S ∈ R^{d_k×d_v},
    delta:     S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ
    additive:  S_t = α_t S_{t−1} + β_t k_t v_tᵀ                       (gated linear attention, scalar decay)
    output:    o_t = S_tᵀ q_t          (state *after* absorbing token t)

Multi-state / multi-timescale memories are handled by the caller by folding the state index into the
head dimension (each state has its own α, β streams).

Chunkwise derivation (delta case). Write u_t = β_t (v_t − α_t S_{t−1}ᵀ k_t), so S_t = α_t S_{t−1} + k_t u_tᵀ.
Inside a chunk with entering state S_0 and cumulative decay γ_t = Π_{s≤t} α_s:
    (I + A) U = diag(β) V − diag(βγ) K S_0,   A_ts = β_t (γ_t/γ_s) k_tᵀk_s  (s < t)
    O   = diag(γ) Q S_0 + (Q Kᵀ ⊙ Γ) U,       Γ_ts = γ_t/γ_s (s ≤ t)
    S_C = γ_C S_0 + (diag(γ_C/γ) K)ᵀ U
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def recurrent_gated_delta_rule(q, k, v, log_alpha, beta, initial_state=None, delta: bool = True):
    """Reference O(T) loop. q: (B,H,T,dk) or grouped (B,H,G,T,dk); k: (B,H,T,dk); v: (B,H,T,dv);
    log_alpha, beta: (B,H,T). Grouped queries read the same state (GQA)."""
    grouped = q.dim() == 5
    if not grouped:
        q = q[:, :, None]
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = initial_state.float() if initial_state is not None else k.new_zeros(B, H, dk, dv, dtype=torch.float32)
    q, k, v, log_alpha, beta = (x.float() for x in (q, k, v, log_alpha, beta))
    outs = []
    for t in range(T):
        a = log_alpha[:, :, t].exp()[..., None, None]
        b = beta[:, :, t][..., None]
        kt, vt = k[:, :, t], v[:, :, t]
        S = a * S
        if delta:
            pred = torch.einsum("bhk,bhkv->bhv", kt, S)
            S = S + torch.einsum("bhk,bhv->bhkv", kt, b * (vt - pred))
        else:
            S = S + torch.einsum("bhk,bhv->bhkv", kt, b * vt)
        outs.append(torch.einsum("bhgk,bhkv->bhgv", q[:, :, :, t], S))
    o = torch.stack(outs, dim=3)
    return (o if grouped else o[:, :, 0]), S


def chunk_gated_delta_rule(q, k, v, log_alpha, beta, chunk_size: int = 64, initial_state=None, delta: bool = True):
    """Chunkwise-parallel equivalent of recurrent_gated_delta_rule (same shapes). Differentiable."""
    grouped = q.dim() == 5
    if not grouped:
        q = q[:, :, None]
    B, H, T, dk = k.shape
    Gq = q.shape[2]
    dv = v.shape[-1]
    C = chunk_size
    pad = (C - T % C) % C
    q, k, v, log_alpha, beta = (x.float() for x in (q, k, v, log_alpha, beta))
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))  # pads dim -2 (time) in all cases
        log_alpha, beta = F.pad(log_alpha, (0, pad)), F.pad(beta, (0, pad))  # α=1, β=0 on padding
    n = (T + pad) // C
    q = q.reshape(B, H, Gq, n, C, dk)
    k, v = (x.reshape(B, H, n, C, -1) for x in (k, v))
    g = log_alpha.reshape(B, H, n, C).cumsum(-1)  # log γ_t within chunk
    beta = beta.reshape(B, H, n, C)

    idx = torch.arange(C, device=k.device)
    lower_incl = idx[:, None] >= idx[None, :]
    diff = g[..., :, None] - g[..., None, :]
    Gamma = diff.masked_fill(~lower_incl, float("-inf")).exp()  # γ_t/γ_s for s<=t

    if delta:
        KK = k @ k.transpose(-1, -2)
        A = (beta[..., :, None] * KK * Gamma).tril(-1)  # strictly lower
        I = torch.eye(C, device=k.device, dtype=k.dtype).expand_as(A)
        rhs = torch.cat([beta[..., None] * v, (beta * g.exp())[..., None] * k], dim=-1)
        sol = torch.linalg.solve_triangular(I + A, rhs, upper=False, unitriangular=True)
        U_, W_ = sol[..., :dv], sol[..., dv:]
    else:
        U_ = beta[..., None] * v
        W_ = None

    QK = torch.einsum("bhgncd,bhnsd->bhgncs", q, k) * Gamma[:, :, None]
    S = initial_state.float() if initial_state is not None else k.new_zeros(B, H, dk, dv)
    decay_out = g.exp()  # γ_t
    decay_state = (g[..., -1:] - g).exp()  # γ_C/γ_t
    outs = []
    for i in range(n):
        U = U_[:, :, i] - W_[:, :, i] @ S if delta else U_[:, :, i]
        outs.append(decay_out[:, :, None, i, :, None] * (q[:, :, :, i] @ S[:, :, None]) + QK[:, :, :, i] @ U[:, :, None])
        S = g[:, :, i, -1].exp()[..., None, None] * S + (decay_state[:, :, i, :, None] * k[:, :, i]).transpose(-1, -2) @ U
    o = torch.stack(outs, dim=3).reshape(B, H, Gq, n * C, dv)[:, :, :, :T]
    return (o if grouped else o[:, :, 0]), S


# ---------------------------------------------------------------------------------------------------
# Gated DeltaNet-2 (arXiv 2605.22791, Eq. 8-10): channel-wise decay, decoupled erase / write gates.
#     S̄_t = Diag(α_t) S_{t−1};   r_t = S̄_tᵀ (b_t ⊙ k_t);   S_t = S̄_t + k_t (w_t ⊙ v_t − r_t)ᵀ;   o_t = S_tᵀ q_t
# Reduces to KDA when b = w = β·1, and to Gated DeltaNet when α is also scalar.
#
# Chunkwise (WY) form. With e_t = b_t⊙k_t, z_t = w_t⊙v_t, δ_t = z_t − r_t and per-channel cumulative
# log-decay G_t = Σ_{s≤t} log α_s inside a chunk with entering state S_0:
#     (I + A) Δ = Z − (E ⊙ e^G) S_0,      A_ts = Σ_c e_tc k_sc e^{G_tc − G_sc}   (s < t)
#     O = (Q ⊙ e^G) S_0 + (B ⊙ M_≤) Δ,    B_ts = Σ_c q_tc k_sc e^{G_tc − G_sc}   (s ≤ t)
#     S_C = Diag(e^{G_C}) S_0 + (K ⊙ e^{G_C − G})ᵀ Δ
# e^{G_t − G_s} is factored around the chunk midpoint, so each factor stays within e^{±C/2·max|log α|}.
# ---------------------------------------------------------------------------------------------------
def recurrent_gdn2(q, k, v, log_alpha, b, w, initial_state=None):
    """Reference loop. q: (B,H,T,dk) or (B,H,G,T,dk); k: (B,H,T,dk); v: (B,H,T,dv);
    log_alpha, b: (B,H,T,dk); w: (B,H,T,dv)."""
    grouped = q.dim() == 5
    if not grouped:
        q = q[:, :, None]
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    q, k, v, log_alpha, b, w = (x.float() for x in (q, k, v, log_alpha, b, w))
    S = initial_state.float() if initial_state is not None else k.new_zeros(B, H, dk, dv)
    outs = []
    for t in range(T):
        Sb = log_alpha[:, :, t].exp()[..., None] * S
        r = torch.einsum("bhk,bhkv->bhv", b[:, :, t] * k[:, :, t], Sb)
        S = Sb + torch.einsum("bhk,bhv->bhkv", k[:, :, t], w[:, :, t] * v[:, :, t] - r)
        outs.append(torch.einsum("bhgk,bhkv->bhgv", q[:, :, :, t], S))
    o = torch.stack(outs, dim=3)
    return (o if grouped else o[:, :, 0]), S


def chunk_gdn2(q, k, v, log_alpha, b, w, chunk_size: int = 32, initial_state=None):
    """Chunkwise-parallel GDN-2 (same shapes as recurrent_gdn2). Differentiable."""
    grouped = q.dim() == 5
    if not grouped:
        q = q[:, :, None]
    B, H, T, dk = k.shape
    Gq, dv, C = q.shape[2], v.shape[-1], chunk_size
    pad = (C - T % C) % C
    q, k, v, log_alpha, b, w = (x.float() for x in (q, k, v, log_alpha, b, w))
    if pad:  # padding: α = 1, zero keys/values -> no effect on the state
        q, k, v, log_alpha, b, w = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, log_alpha, b, w))
    n = (T + pad) // C
    q = q.reshape(B, H, Gq, n, C, dk)
    k, v, b, w = (x.reshape(B, H, n, C, -1) for x in (k, v, b, w))
    G = log_alpha.reshape(B, H, n, C, dk).cumsum(3)  # per-channel cumulative log decay
    ref = G[:, :, :, C // 2 : C // 2 + 1]  # midpoint reference
    up, down = (G - ref).exp(), (ref - G).exp()  # e^{G_t - ref}, e^{ref - G_s}
    e, z = b * k, w * v
    ks = k * down  # k_s e^{ref - G_s}
    A = ((e * up) @ ks.transpose(-1, -2)).tril(-1)
    I = torch.eye(C, device=k.device, dtype=k.dtype).expand_as(A)
    rhs = torch.cat([z, e * G.exp()], dim=-1)
    sol = torch.linalg.solve_triangular(I + A, rhs, upper=False, unitriangular=True)
    Z_, W_ = sol[..., :dv], sol[..., dv:]  # Δ = Z_ − W_ S_0
    Bm = torch.einsum("bhgncd,bhnsd->bhgncs", q * up[:, :, None], ks).tril()
    qG = q * G.exp()[:, :, None]
    k_end = k * (G[:, :, :, -1:] - G).exp()
    S = initial_state.float() if initial_state is not None else k.new_zeros(B, H, dk, dv)
    outs = []
    for i in range(n):
        D = Z_[:, :, i] - W_[:, :, i] @ S
        outs.append(qG[:, :, :, i] @ S[:, :, None] + Bm[:, :, :, i] @ D[:, :, None])
        S = G[:, :, i, -1].exp()[..., None] * S + k_end[:, :, i].transpose(-1, -2) @ D
    o = torch.stack(outs, dim=3).reshape(B, H, Gq, n * C, dv)[:, :, :, :T]
    return (o if grouped else o[:, :, 0]), S


def chunk_gdn2_hooked(q, k, v, log_alpha, b, w, chunk_size: int = 64, w_hook=None):
    """chunk_gdn2 with an optional per-chunk write-gate hook (for state-dependent, e.g. surprise-gated, writes).
    w_hook(S, k_i, v_i, w_i) -> w_i is called with the state at the START of chunk i ("chunk-lagged"), which is
    exactly the semantics of folding in blocks of C tokens at decode time. The write gate only enters the RHS of
    the WY solve, so T = (I + A)^{-1} is precomputed for all chunks."""
    grouped = q.dim() == 5
    if not grouped:
        q = q[:, :, None]
    B, H, T, dk = k.shape
    Gq, dv, C = q.shape[2], v.shape[-1], chunk_size
    pad = (C - T % C) % C
    q, k, v, log_alpha, b, w = (x.float() for x in (q, k, v, log_alpha, b, w))
    if pad:
        q, k, v, log_alpha, b, w = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, log_alpha, b, w))
    n = (T + pad) // C
    q = q.reshape(B, H, Gq, n, C, dk)
    k, v, b, w = (x.reshape(B, H, n, C, -1) for x in (k, v, b, w))
    G = log_alpha.reshape(B, H, n, C, dk).cumsum(3)
    ref = G[:, :, :, C // 2 : C // 2 + 1]
    up, down = (G - ref).exp(), (ref - G).exp()
    e = b * k
    ks = k * down
    A = ((e * up) @ ks.transpose(-1, -2)).tril(-1)
    I = torch.eye(C, device=k.device, dtype=k.dtype).expand_as(A)
    Tinv = torch.linalg.solve_triangular(I + A, I.contiguous(), upper=False, unitriangular=True)
    W_ = Tinv @ (e * G.exp())
    Bm = torch.einsum("bhgncd,bhnsd->bhgncs", q * up[:, :, None], ks).tril()
    qG = q * G.exp()[:, :, None]
    k_end = k * (G[:, :, :, -1:] - G).exp()
    S = k.new_zeros(B, H, dk, dv)
    outs = []
    for i in range(n):
        w_i = w[:, :, i] if w_hook is None else w_hook(S, k[:, :, i], v[:, :, i], w[:, :, i])
        D = Tinv[:, :, i] @ (w_i * v[:, :, i]) - W_[:, :, i] @ S
        outs.append(qG[:, :, :, i] @ S[:, :, None] + Bm[:, :, :, i] @ D[:, :, None])
        S = G[:, :, i, -1].exp()[..., None] * S + k_end[:, :, i].transpose(-1, -2) @ D
    o = torch.stack(outs, dim=3).reshape(B, H, Gq, n * C, dv)[:, :, :, :T]
    return (o if grouped else o[:, :, 0]), S
