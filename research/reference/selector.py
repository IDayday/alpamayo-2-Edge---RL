"""Choose one intact successful branch per case under a shared student response.

A row already includes the square root of its training weight. Each branch may
have a different number of rows. The autonomous student uses only native
observations at test time.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Hashable

import networkx as nx
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def solve(H, q):
    return cho_solve(cho_factor(H), q)


@dataclass(frozen=True)
class Branch:
    case: Hashable
    time: int
    program: Hashable
    A: np.ndarray
    y: np.ndarray


def retention(anchors, n, ridge=1.0, strength=0.6, weights=None):
    """B = ridge*I + strength*n times the weighted mean anchor Gramian."""
    if len(anchors) == 0 or n <= 0 or ridge <= 0 or strength < 0:
        raise ValueError("Expected nonempty anchors, positive n and ridge, nonnegative strength")
    weights = np.ones(len(anchors)) if weights is None else np.asarray(weights, dtype=float)
    if (
        weights.shape != (len(anchors),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid anchor weights")
    grams = [np.asarray(a, dtype=float).T @ np.asarray(a, dtype=float) for a in anchors]
    return ridge * np.eye(grams[0].shape[0]) + strength * n * np.average(
        grams, axis=0, weights=weights
    )


def cut(d, P):
    """Minimize the chord upper bound to d'x - x'Px over binary switches."""
    linear = d.copy() - P.diagonal()
    graph = nx.DiGraph()
    m = len(d)
    src, dst = m, m + 1
    graph.add_nodes_from(range(m + 2))
    for i, j in combinations(range(m), 2):
        w = float(P[i, j])
        linear[i] -= w
        linear[j] -= w
        if w > 0:
            graph.add_edge(i, j, capacity=w)
            graph.add_edge(j, i, capacity=w)
    for i, w in enumerate(linear):
        graph.add_edge(src, i, capacity=max(0.0, float(w)))
        graph.add_edge(i, dst, capacity=max(0.0, -float(w)))
    _, (_, sink) = nx.minimum_cut(
        graph, src, dst, flow_func=nx.algorithms.flow.shortest_augmenting_path
    )
    return np.array([i in sink for i in range(m)])


class Problem:
    """Indices refer to the branch list. Case order follows first appearance."""

    def __init__(self, branches, B):
        self.branches = tuple(branches)
        self.B = np.asarray(B, dtype=np.float64)
        if self.B.ndim != 2 or self.B.shape[0] != self.B.shape[1] or not self.B.size:
            raise ValueError("B must be nonempty and square")
        if not np.isfinite(self.B).all() or not np.allclose(
            self.B, self.B.T, atol=1e-10, rtol=1e-10
        ):
            raise ValueError("B must be finite and symmetric")
        np.linalg.cholesky(self.B)
        table = {}
        H, q, d = [], [], []
        for j, b in enumerate(self.branches):
            A = np.asarray(b.A, dtype=np.float64)
            y = np.asarray(b.y, dtype=np.float64)
            if A.shape != (y.size, len(self.B)) or y.ndim != 1 or not y.size:
                raise ValueError(
                    "A must have one row per target and one column per response coordinate"
                )
            if not (np.isfinite(A).all() and np.isfinite(y).all()):
                raise ValueError("Nonfinite data")
            table.setdefault(b.case, []).append(j)
            H.append(A.T @ A)
            q.append(A.T @ y)
            d.append(y @ y)
        self._initialize(table, H, q, d)

    def _initialize(self, table, H, q, d):
        if not table:
            raise ValueError("Supply at least one successful branch")
        self.cases = tuple(table)
        self.groups = [np.array(g, dtype=int) for g in table.values()]
        self.H, self.q, self.d = map(np.asarray, (H, q, d))
        self.ind = self.d.copy()
        for j, v in enumerate(self.q):
            self.ind[j] -= v @ solve(self.H[j] + self.B / len(self.groups), v)

    def pick(self, costs, groups=None):
        g = self.groups if groups is None else groups
        return np.array([ix[np.argmin(costs[ix])] for ix in g])

    def restrictions(self, label, pilot=None):
        """L independent. T time only. P program only. B either per case. J both."""
        if label not in ("L", "T", "P", "B", "J"):
            raise ValueError("Unknown restriction")
        pilot = self.pick(self.ind) if pilot is None else self.check(pilot)
        groups = []
        for group, old in zip(self.groups, pilot):
            p = self.branches[old]
            subset = []
            for j in group:
                b = self.branches[j]
                time_only = b.program == p.program
                program_only = b.time == p.time
                if {
                    "L": j == old,
                    "T": time_only,
                    "P": program_only,
                    "B": time_only or program_only,
                    "J": True,
                }[label]:
                    subset.append(j)
            groups.append(np.asarray(subset, dtype=int))
        return groups

    def check(self, x):
        x = np.asarray(x)
        if (
            x.shape != (len(self.groups),)
            or x.dtype.kind not in "iu"
            or any(i not in g for i, g in zip(x, self.groups))
        ):
            raise ValueError("Choose exactly one candidate in each case, in case order")
        return x

    def value(self, x):
        x = self.check(x)
        H = self.B + self.H[x].sum(0)
        q = self.q[x].sum(0)
        w = solve(H, q)
        return float(self.d[x].sum() - w @ q), w, H

    def gradient(self, w):
        a = self.H @ w
        return (a - 2 * self.q) @ w + self.d, a - self.q

    def moves(self, x, groups=None):
        """Exact refitted change per single replacement. Negative means improvement."""
        _, w, H = self.value(x)
        losses, grads = self.gradient(w)
        gains = np.full(len(self.d), np.inf)
        for old, g in zip(x, self.groups if groups is None else groups):
            for j in g:
                z = grads[j] - grads[old]
                gains[j] = losses[j] - losses[old] - z @ solve(H + self.H[j] - self.H[old], z)
        return gains

    def fuse(self, x, proposal):
        x, proposal = self.check(x), self.check(proposal)
        baseline, w, H = self.value(x)
        L, G = self.gradient(w)
        indices = np.flatnonzero(x != proposal)
        if not len(indices):
            return x.copy()
        a, b = x[indices], proposal[indices]
        upper = H + self.H[b].sum(0)
        Z = G[b] - G[a]
        P = Z @ solve(upper, Z.T)
        mask = cut(L[b] - L[a], P)
        trial = x.copy()
        trial[indices[mask]] = b[mask]
        return trial if self.value(trial)[0] <= baseline else x.copy()

    def optimize(self, label="J", seed=61422, pilot=None):
        groups = self.restrictions(label, pilot)
        rng = np.random.default_rng(seed)
        starts = [self.pick(self.ind, groups), self.pick(self.d, groups)]
        starts.extend(np.array([rng.choice(g) for g in groups]) for _ in range(4))
        pool = []
        for x in starts:
            for _ in range(12):
                _, w, _ = self.value(x)
                proposal = self.pick(self.gradient(w)[0], groups)
                if np.array_equal(proposal, x):
                    break
                x = proposal
            pool.append(x)

        def cost(x):
            return self.value(x)[0]

        x = min(pool, key=cost)
        for proposal in pool + starts:
            x = self.fuse(x, proposal)
        for _ in range(25):
            before = cost(x)
            d = self.moves(x, groups)
            proposal = self.pick(d, groups)
            i = np.argmin(d[proposal])
            single = x.copy()
            single[i] = proposal[i]
            x = min([x, single, self.fuse(x, proposal), proposal], key=cost)
            if before - cost(x) < 1.0e-9:
                break
        return x
