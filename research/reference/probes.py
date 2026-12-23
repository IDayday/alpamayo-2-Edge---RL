"""Counterfactual tests on successful demonstrations.

Each call asks whether replacing one decision, with the exact original suffix
policy, still qualifies. Tests never replace more than one action at a time.
"""

from dataclasses import dataclass
from itertools import product
from math import prod
from numbers import Integral

import numpy as np


def exposure(masses, accepted):
    """Sharp uncapped marginal exposure. Use min(1, value) for probability bounds."""
    x = np.asarray(masses, dtype=float)
    good = np.asarray(accepted)
    if (
        x.ndim != 1
        or x.shape != good.shape
        or good.dtype.kind != "b"
        or np.any(x < 0)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected nonnegative finite masses and a boolean mask")
    safe = x[good]
    return float(x.sum() - max(safe.max(initial=0), safe.sum() / 2))


def crossed():
    """Enumerate the 16 hidden tables for the limiting example in Proposition 28."""
    c = np.array([[1, a, b] for a, b in product((-1.0, 1.0), repeat=2)])
    masses = (c @ c.T) ** 2 / 12
    tables = list(product([False, True], repeat=4))
    result = {}
    for name, rows, miss in [
        ("both", masses, np.full(4, 0.25)),
        ("one", masses[:2], np.array([1, 1, 33, 33]) / 68),
    ]:

        def cost(mask):
            return min(exposure(x, mask) for x in rows)

        ratios = []
        for table in tables:
            oracle = cost(table)
            ratios.append(
                [cost(np.logical_and(table, np.arange(4) != j)) / oracle for j in range(4)]
            )
        r = np.array(ratios)
        result[name] = dict(fixed=float(r.max(0).min()), randomized=float((r @ miss).max()))
    return result


@dataclass(frozen=True)
class Solution:
    cost: float
    # (branch index, omitted decision index or None), in the order of problem.cases
    choices: tuple


def query(problem, blocks, ask, budget=4, max_combinations=100000):
    """Exact small-menu reference for one full discount per selected branch.

    blocks[b][j] lists the residual rows for decision j of branch b. Leave
    untestable rows out of every block. ask(b, j) returns a boolean. The two
    fitted costs bracket the full-table optimum, up to floating point error.
    """
    if not isinstance(budget, Integral) or budget < 0 or len(blocks) != len(problem.branches):
        raise ValueError("Invalid budget or number of branches")
    rows = {}
    for i, br in enumerate(problem.branches):
        used = set()
        for j, indices in enumerate(blocks[i]):
            ix = np.asarray(indices)
            if (
                ix.ndim != 1
                or not ix.size
                or ix.dtype.kind not in "iu"
                or ix.min() < 0
                or ix.max() >= len(br.y)
            ):
                raise ValueError("Expected a nonempty block of valid row indices")
            if len(set(ix)) != len(ix) or used.intersection(ix):
                raise ValueError("Overlapping decisions")
            used.update(ix)
            rows[i, j] = ix
    known = {}

    def fit(allow_unknown):
        groups = []
        for g in problem.groups:
            terms = []
            for b in map(int, g):
                br = problem.branches[b]
                for j in [None, *range(len(blocks[b]))]:
                    if j is not None and not known.get((b, j), allow_unknown):
                        continue
                    keep = np.ones(len(br.y), dtype=bool)
                    if j is not None:
                        keep[rows[b, j]] = False
                    A = np.asarray(br.A, dtype=float)[keep]
                    y = np.asarray(br.y, dtype=float)[keep]
                    terms.append(((b, j), A, y))
            groups.append(terms)
        if prod(map(len, groups)) > max_combinations:
            raise ValueError("This reference enumerates small menus only")
        best = None
        prior = np.linalg.cholesky(problem.B).T
        for trial in product(*groups):
            A = np.vstack([prior, *[a for _, a, _ in trial]])
            y = np.concatenate([np.zeros(len(prior)), *[v for _, _, v in trial]])
            w = np.linalg.lstsq(A, y, rcond=None)[0]
            residual = A @ w - y
            score = float(residual @ residual)
            if best is None or score < best.cost:
                best = Solution(score, tuple(v[0] for v in trial))
        return best

    history = []
    for i in range(budget + 1):
        upper = fit(False)
        lower = fit(True)
        if upper.cost < lower.cost - 1.0e-9 * max(1.0, upper.cost):
            raise ArithmeticError("Numerical order of the two fits was reversed")
        history.append((len(known), lower.cost, upper.cost))
        pending = [pair for pair in lower.choices if pair[1] is not None and pair not in known]
        if i == budget or not pending:
            break
        for b, j in pending:
            answer = ask(b, j)
            if not isinstance(answer, (bool, np.bool_)):
                raise ValueError("The simulator must return a boolean")
            known[b, j] = bool(answer)
    return upper, known, history


if __name__ == "__main__":
    print(crossed())
