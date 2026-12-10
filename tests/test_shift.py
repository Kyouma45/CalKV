"""Registration 6 §2: the leave-one-book-out ridge decomposition (amtr/shift.py) against a direct computation."""
import torch

from amtr.shift import choose_penalty, gram_blocks, lobo


def _direct(X, Y, b, lam):
    Xt = torch.cat([x for i, x in enumerate(X) if i != b]).double()
    Yt = torch.cat([y for i, y in enumerate(Y) if i != b]).double()
    W = torch.linalg.solve(Xt.T @ Xt + lam * torch.eye(Xt.shape[1], dtype=torch.float64), Xt.T @ Yt)
    p = X[b].double() @ W
    y = Y[b].double()
    return float((y * y).sum()), float((p * p).sum()), float((p * y).sum())


def test_lobo_matches_direct_ridge():
    g = torch.Generator().manual_seed(0)
    D, nbooks = 16, 5
    W_true = torch.randn(D, D, generator=g)
    X = [torch.randn(30, D, generator=g) * 3 for _ in range(nbooks)]
    Y = {"E": [x @ W_true * 0.1 + torch.randn(30, D, generator=g) for x in X],
         "C": [x @ W_true * 0.02 + 0.5 * torch.randn(30, D, generator=g) for x in X]}
    blocks = gram_blocks(X, Y)
    res = lobo(blocks, (0.01, 1.0, 100.0))
    for c in ("E", "C"):
        for lam in (0.01, 1.0, 100.0):
            for b in range(nbooks):
                d2, p2, pd = _direct(X, Y[c], b, lam)
                r = res[c][lam]
                assert abs(r["d2"][b] - d2) < 1e-6 * max(1, d2)
                assert abs(r["p2"][b] - p2) < 1e-6 * max(1, p2)
                assert abs(r["pd"][b] - pd) < 1e-6 * max(1, abs(pd))
    fixed = lobo(blocks, {"E": 1.0, "C": 100.0})
    assert fixed["E"][1.0]["p2"] == res["E"][1.0]["p2"] and fixed["C"][100.0]["pd"] == res["C"][100.0]["pd"]
    lam, err = choose_penalty(res["E"])
    assert lam in (0.01, 1.0, 100.0) and err[lam] == min(err.values())


def test_predictable_part_is_recovered():
    """A purely systematic shift (δ = X W) is almost all predictable; pure noise is not."""
    g = torch.Generator().manual_seed(1)
    D = 8
    X = [torch.randn(200, D, generator=g) for _ in range(6)]
    W = torch.randn(D, D, generator=g)
    res = lobo(gram_blocks(X, {"sys": [x @ W for x in X], "noise": [torch.randn(200, D, generator=g) for _ in X]}),
               {"sys": 0.01, "noise": 0.01})
    s = res["sys"][0.01]
    n = res["noise"][0.01]
    assert sum(s["p2"]) / sum(s["d2"]) > 0.99
    assert sum(n["p2"]) / sum(n["d2"]) < 0.1


def test_relative_penalty_matches_direct_ridge():
    g = torch.Generator().manual_seed(2)
    D, nb = 12, 4
    X = [torch.randn(25, D, generator=g) * 50 for _ in range(nb)]
    Y = {"E": [x @ torch.randn(D, D, generator=g) * 0.01 + torch.randn(25, D, generator=g) for x in X]}
    res = lobo(gram_blocks(X, Y), (0.1, 10.0), relative=True)
    for b in range(nb):
        Xt = torch.cat([x for i, x in enumerate(X) if i != b]).double()
        unit = float(torch.trace(Xt.T @ Xt)) / D
        for k in (0.1, 10.0):
            _, p2, pd = _direct(X, Y["E"], b, k * unit)
            assert abs(res["E"][k]["p2"][b] - p2) < 1e-6 * max(1, p2)
            assert abs(res["E"][k]["pd"][b] - pd) < 1e-6 * max(1, abs(pd))


def test_intercept_matches_centred_ridge():
    g = torch.Generator().manual_seed(3)
    D, nb = 10, 5
    X = [torch.randn(40, D, generator=g) * 20 + 7 for _ in range(nb)]
    off = torch.randn(D, generator=g) * 3  # a constant shift: what the intercept must capture
    Y = {"E": [x @ torch.randn(D, D, generator=g) * 0.02 + off + torch.randn(40, D, generator=g) for x in X]}
    res = lobo(gram_blocks(X, Y), (0.01, 1.0), relative=True, intercept=True)
    for b in range(nb):
        Xt = torch.cat([x for i, x in enumerate(X) if i != b]).double()
        Yt = torch.cat([y for i, y in enumerate(Y["E"]) if i != b]).double()
        mx, my = Xt.mean(0), Yt.mean(0)
        Xc, Yc = Xt - mx, Yt - my
        for k in (0.01, 1.0):
            lam = k * float(torch.trace(Xc.T @ Xc)) / D
            W = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(D, dtype=torch.float64), Xc.T @ Yc)
            p = (X[b].double() - mx) @ W + my
            y = Y["E"][b].double()
            assert abs(res["E"][k]["p2"][b] - float((p * p).sum())) < 1e-6 * float((p * p).sum())
            assert abs(res["E"][k]["pd"][b] - float((p * y).sum())) < 1e-6 * abs(float((p * y).sum()))
    # a pure constant shift is fully predictable with the intercept
    res2 = lobo(gram_blocks(X, {"E": [torch.zeros(40, D) + off for _ in X]}), {"E": 1e4}, relative=True, intercept=True)
    r = res2["E"][1e4]
    assert all(abs(p2 - d2) < 1e-6 * d2 for p2, d2 in zip(r["p2"], r["d2"]))
