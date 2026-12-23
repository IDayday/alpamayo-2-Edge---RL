"""A small sufficient optimality test for the response problem in theory/CORE.md.

This is a self-contained conservative verifier for small problems. Large-bank
screening also mixed matrix covers and pre-eliminated alternatives. A false
return is inconclusive. All margins in this module are floating point.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


@dataclass(frozen=True)
class Certificate:
    closed: bool
    checked: int
    leaves: int
    reason: str


def gains(problem, chosen):
    """Return a [candidate,d+1,d+1] array of homogenized decreases in cost."""
    _, w, H = problem.value(chosen)
    d = len(w)
    T = np.eye(d + 1)
    T[:d, :d] = solve_triangular(np.linalg.cholesky(H).T, np.eye(d))
    T[:d, -1] = w
    blocks = np.zeros((len(problem.d), d + 1, d + 1))
    blocks[:, :d, :d] = problem.H
    blocks[:, -1, :d] = blocks[:, :d, -1] = -problem.q
    blocks[:, -1, -1] = problem.d
    base = np.empty(len(problem.d), dtype=int)
    for old, group in zip(chosen, problem.groups):
        base[group] = old
    delta = T.T @ (blocks[base] - blocks) @ T
    return (delta + delta.swapaxes(-1, -2)) * 0.5


def cover(matrices):
    """Construct one positive-semidefinite upper bound via positive parts."""
    C = np.zeros_like(matrices[0])
    for Q in matrices:
        v, V = np.linalg.eigh(Q - C)
        C += (V * v.clip(min=0)) @ V.T
    return (C + C.T) * 0.5


def positive(M):
    return np.linalg.eigvalsh((M + M.T) * 0.5)[0] > 0.0


def certify(problem, chosen, label="J", tol=1e-7, limit=20000, pilot=None):
    """Try to bound F(chosen) - min_{allowed} F by tol. No claim about DS."""
    if not np.isfinite(tol) or tol <= 0 or limit <= 0:
        raise ValueError("tol and limit must be positive")
    x = problem.check(chosen)
    groups = problem.restrictions(label, pilot)
    if any(i not in g for i, g in zip(x, groups)):
        raise ValueError("Infeasible incumbent")
    K = gains(problem, x)
    target = np.eye(K.shape[1])
    target[-1, -1] = tol
    envelopes = []
    for g in groups:
        M = cover(K[g])
        # Check the cover directly, also for the zero change.
        M += 1e-11 * max(1.0, float(np.linalg.norm(M))) * np.eye(len(M))
        if not all(positive(M - K[i]) for i in g):
            return Certificate(False, 0, 0, "numerical margin")
        envelopes.append(M)
    size = leaves = 0
    cause = "covered"

    def visit(free, used):
        nonlocal size, leaves, cause
        if size >= limit:
            cause = "node budget"
            return False
        size += 1
        bound = target - used - sum((envelopes[i] for i in free), start=np.zeros_like(used))
        if positive(bound):
            leaves += 1
            return True
        if not free:
            cause = "unresolved leaf"
            return False
        _, vec = np.linalg.eigh((bound + bound.T) / 2)
        v = vec[:, 0]

        def slack(i):
            return float(v @ envelopes[i] @ v - max(v @ K[j] @ v for j in groups[i]))

        i = max(free, key=slack)
        return all(visit(free - {i}, used + K[j]) for j in groups[i])

    ok = visit(set(range(len(groups))), np.zeros_like(target))
    return Certificate(ok, size, leaves, cause)
