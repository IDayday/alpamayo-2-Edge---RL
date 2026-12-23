"""Small, inspectable examples for a fixed teacher assignment and response-dependent evaluation."""

import numpy as np


def bound(offsets, slopes, curvature, response, mixture):
    """Bracket the largest common gain for a fixed assignment.

    Each normalized gain is c_i+2*a_i.T@w-w.T@V_i@w. The response is
    a primal witness, the simplex mixture a dual witness. The bounds use
    floating-point linear algebra and have no directed rounding.
    """
    c, a, V, w, p = (
        np.asarray(x, dtype=float) for x in [offsets, slopes, curvature, response, mixture]
    )
    if a.ndim != 2:
        raise ValueError("Expected one slope vector per scene")
    n, d = a.shape
    if (
        not n
        or not d
        or c.shape != (n,)
        or V.shape != (n, d, d)
        or w.shape != (d,)
        or p.shape != (n,)
    ):
        raise ValueError("Shape mismatch")
    if not all(np.all(np.isfinite(q)) for q in [c, a, V, w, p]):
        raise ValueError("Nonfinite input")
    if (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Expected a simplex weight")
    p = p / p.sum()
    if not np.allclose(V, V.transpose(0, 2, 1), atol=1e-12, rtol=1e-12):
        raise ValueError("Asymmetric curvature")
    V = (V + V.transpose(0, 2, 1)) / 2
    np.linalg.cholesky(V)
    primal = np.min(c + 2 * a @ w - np.einsum("i,nij,j->n", w, V, w))
    H = np.einsum("i,ijk->jk", p, V)
    v = p @ a
    dual = p @ c + v @ np.linalg.solve(H, v)
    return float(primal), float(dual)


def unequal_costs(eta):
    """Return verified values in the three-direction counterexample.

    Fix any eta strictly between zero and one. Unit vectors 120 degrees apart
    give equal curvature and potential. Only the initial losses differ.
    """
    if not 0 < eta < 1:
        raise ValueError("Require 0 < eta < 1")
    angle = np.arange(3) * (2 * np.pi / 3)
    V = np.column_stack((np.cos(angle), np.sin(angle)))

    def gains(w):
        s = V @ w
        return np.maximum(2 * s, -2 * s - 1 + eta) - w @ w

    shared = gains(-(1 - eta) * V[0])
    lottery = np.stack([gains(-2 * v / 3) for v in V])
    np.testing.assert_allclose(shared, eta * (1 - eta), atol=1e-13)
    np.testing.assert_allclose(lottery.mean(0), (1 + 3 * eta) / 9, atol=1e-13)
    # Every jointly positive fixed response needs a minus label in the triple.
    # Its gain is at most eta while the other two gains are at most one.
    return {
        "pure_feasible": eta * (1 - eta),
        "pure_upper": eta ** (1 / 3),
        "relaxed_feasible": float(lottery.mean(0).min()),
        "ratio_lower": float(lottery.mean(0).min() / eta ** (1 / 3)),
    }


def critical_cost(n):
    """Finite threshold of Theorem 25, with a stable expression for large n."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError("Require integer n >= 3")
    h = np.pi / (n - 1)
    return float(8 * np.cos(h / 2) * np.sin(h / 4) ** 2)


if __name__ == "__main__":
    for eta in (1e-3, 1e-6, 1e-9):
        print(eta, unequal_costs(eta))
    for n in (3, 10, 100, 1000):
        print(n, critical_cost(n))
