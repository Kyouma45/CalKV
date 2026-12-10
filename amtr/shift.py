"""Registration 6 §2 (OSF w6q72): leave-one-book-out ridge decomposition of the residual-stream difference.

For one layer: per book b, X_b (n x D) = h(full) and Y_b (n x D) = δ = h(compressed) − h(full) at the scored positions.
Ridge without intercept, W = (Σ_{b'≠b} X_b'ᵀX_b' + λI)^{-1} Σ_{b'≠b} X_b'ᵀY_b'; the held-out prediction p_b = X_b W.
Everything needed is a function of the per-book Gram blocks, so nothing of size (n x D) is kept beyond the inputs.
One fp64 eigendecomposition of Σ_{b'≠b} X_b'ᵀX_b' per held-out book serves every λ and every target (condition).
"""
from __future__ import annotations

import torch

GRID = tuple(10.0 ** k for k in range(-2, 5))  # {1e-2, 1e-1, ..., 1e4}, fixed by the registration


def gram_blocks(X: list, Ys: dict) -> dict:
    """X: list over books of (n_b, D); Ys: {condition: list over books of (n_b, D)}. fp64 blocks per book:
    A_b = XᵀX, B_b[c] = XᵀY_c, s_b[c] = ‖Y_c‖²."""
    out = {"A": [], "B": {c: [] for c in Ys}, "s": {c: [] for c in Ys}, "n": [], "sx": [], "sy": {c: [] for c in Ys}}
    for i, x in enumerate(X):
        x = x.double()
        out["A"].append(x.T @ x)
        out["n"].append(x.shape[0])
        out["sx"].append(x.sum(0))
        for c, Y in Ys.items():
            y = Y[i].double()
            out["B"][c].append(x.T @ y)
            out["s"][c].append(float((y * y).sum()))
            out["sy"][c].append(y.sum(0))
    return out


def lobo(blocks: dict, lams: dict | tuple, relative: bool = False, intercept: bool = False) -> dict:
    """Leave-one-book-out ridge for every held-out book.
    lams: a tuple of penalties (each evaluated: model selection) or {condition: one penalty} (fixed).
    relative: each value is a multiple of the training Gram's mean eigenvalue (trace / D), i.e. scale-free per layer
    (proposed amendment, 2026-12-02); False = the absolute penalties of the filed text.
    intercept: an unpenalised intercept fitted on the training books (centred ridge); the penalty then refers to the
    centred Gram (relative: κ x trace(centred Gram) / D). Prediction p_b = (X_b − μ_X) W + μ_Y.
    Returns per condition and penalty, per book: d2 = ‖Y_b‖², p2 = ‖p_b‖², pd = ⟨p_b, Y_b⟩ (then ‖r‖² = d2 − 2pd + p2,
    ⟨p, r⟩ = pd − p2, held-out error = ‖r‖²)."""
    A = blocks["A"]
    nb = len(A)
    At = sum(A)
    conds = list(blocks["B"])
    Bt = {c: sum(blocks["B"][c]) for c in conds}
    per = {c: (lams[c],) for c in conds} if isinstance(lams, dict) else {c: tuple(lams) for c in conds}
    res = {c: {lam: {"d2": [], "p2": [], "pd": []} for lam in per[c]} for c in conds}
    if intercept:
        Nt, sxt = sum(blocks["n"]), sum(blocks["sx"])
        syt = {c: sum(blocks["sy"][c]) for c in conds}
    for b in range(nb):
        M = At - A[b]
        if intercept:  # centred training Gram
            n_tr, sx_tr = Nt - blocks["n"][b], sxt - blocks["sx"][b]
            mu_x = sx_tr / n_tr
            M = M - torch.outer(sx_tr, mu_x)
        evals, Q = torch.linalg.eigh(M)  # M = Q diag(evals) Qᵀ, fp64
        unit = float(torch.trace(M)) / M.shape[0] if relative else 1.0
        Ab_q = Q.T @ A[b] @ Q  # held-out Gram in the eigenbasis
        if intercept:
            sxb_q, mux_q, nb_ = Q.T @ blocks["sx"][b], Q.T @ mu_x, blocks["n"][b]
        for c in conds:
            Gfull = Bt[c] - blocks["B"][c][b]
            if intercept:
                sy_tr = syt[c] - blocks["sy"][c][b]
                mu_y = sy_tr / n_tr
                Gfull = Gfull - torch.outer(sx_tr, mu_y)  # centred cross-product
            G = Q.T @ Gfull  # (D, D)
            Bb_q = Q.T @ blocks["B"][c][b]  # Qᵀ X_bᵀ Y_b
            for lam in per[c]:
                inv = 1.0 / (evals + lam * unit)
                Wq = inv[:, None] * G  # W in the eigenbasis: W = Q Wq
                p2 = float((Wq * (Ab_q @ Wq)).sum())  # tr(Wᵀ A_b W)
                pd = float((Wq * Bb_q).sum())  # tr(Wᵀ X_bᵀ Y_b)
                if intercept:  # p = X_b W + 1 b0ᵀ, b0 = μ_Y − Wᵀ μ_X
                    b0 = mu_y - Wq.T @ mux_q
                    p2 += 2 * float((Wq.T @ sxb_q) @ b0) + nb_ * float(b0 @ b0)
                    pd += float(b0 @ blocks["sy"][c][b])
                r = res[c][lam]
                r["d2"].append(blocks["s"][c][b])
                r["p2"].append(p2)
                r["pd"].append(pd)
    return res


def choose_penalty(res_c: dict) -> tuple:
    """The penalty with the minimum summed held-out error Σ_b ‖Y_b − p_b‖² (ties: the larger penalty)."""
    err = {lam: sum(d - 2 * pd + p for d, p, pd in zip(v["d2"], v["p2"], v["pd"])) for lam, v in res_c.items()}
    best = min(err, key=lambda lam: (err[lam], -lam))
    return best, err
