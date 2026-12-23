"""Small equal-reward counterexample from Theorem 2, using only synthetic data."""

from itertools import product

import numpy as np

from .certificate import certify
from .selector import Branch, Problem


def menu(n=4, R=2.0, rho=0.5):
    if n < 2 or n % 2 or R <= 0 or not 0 <= rho <= 1:
        raise ValueError("Expected even n, R>0, 0<=rho<=1")
    branches = []
    for i in range(n):
        A = np.zeros((1, n + 1))
        A[0, 0] = np.sqrt(rho * R)
        A[0, i + 1] = np.sqrt((1 - rho) * R)
        # All four labels pass the hypothetical teacher success test.
        matrix = ((1, -3), (3, -1)) if i < n // 2 else ((-1, -1), (-1, -1))
        for t, p in product(range(2), repeat=2):
            branches.append(Branch(i, t, p, A, np.array([matrix[t][p] / 3])))
    return Problem(branches, np.eye(n + 1))


def exact(problem, label):
    feasible = product(*problem.restrictions(label))
    return np.array(min(feasible, key=lambda x: problem.value(x)[0]))


if __name__ == "__main__":
    problem = menu()
    for label in ("L", "T", "P", "B", "J"):
        x = problem.optimize(label)
        optimum = exact(problem, label)
        gap = problem.value(x)[0] - problem.value(optimum)[0]
        print(
            label,
            "heuristic",
            round(problem.value(x)[0], 8),
            "gap",
            round(gap, 8),
            "certificate",
            certify(problem, x, label).closed,
        )
