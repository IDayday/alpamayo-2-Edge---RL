import itertools
import unittest

import numpy as np

from research.reference import report
from research.reference.certificate import certify, gains
from research.reference.example import exact, menu
from research.reference.selector import Branch, Problem, cut, retention


class SupervisionSelection(unittest.TestCase):
    @staticmethod
    def small(rng):
        anchors = [rng.normal(size=(3, 5)), rng.normal(size=(8, 5))]
        B = retention(anchors, 3, weights=[3, 1])
        return Problem(
            [
                Branch(i, j // 2, j % 2, rng.normal(size=(j + 1, 5)), rng.normal(size=(j + 1,)))
                for i in range(3)
                for j in range(4)
            ],
            B,
        )

    def test_refit_and_changes(self):
        p = self.small(np.random.default_rng(34))
        x = p.pick(p.ind)
        old, w, H = p.value(x)
        direct = sum(np.linalg.norm(p.branches[i].A @ w - p.branches[i].y) ** 2 for i in x)
        self.assertAlmostEqual(old, w @ p.B @ w + direct)
        delta = p.moves(x)
        for i, g in enumerate(p.groups):
            for j in g:
                y = x.copy()
                y[i] = j
                self.assertAlmostEqual(delta[j], p.value(y)[0] - old)
        K = gains(p, x)
        for y in itertools.product(*p.groups):
            packed = np.diag([1.0] * len(H) + [0.0]) - K[list(y)].sum(0)
            change = packed[-1, -1] - packed[:-1, -1] @ np.linalg.solve(
                packed[:-1, :-1], packed[:-1, -1]
            )
            self.assertAlmostEqual(change, p.value(y)[0] - old)

    def test_mixed_sign_fusion(self):
        rng = np.random.default_rng(19)
        for _ in range(12):
            Z = rng.normal(size=(6, 4))
            P = Z @ Z.T
            d = rng.normal(size=6)

            def upper(t):
                t = np.asarray(t, dtype=float)
                return (
                    d @ t
                    - t @ P @ t
                    + sum(
                        -min(P[i, j], 0) * abs(t[i] - t[j])
                        for i, j in itertools.combinations(range(6), 2)
                    )
                )

            m = cut(d, P)
            self.assertAlmostEqual(
                upper(m), min(upper(t) for t in itertools.product([0, 1], repeat=6))
            )
            p = self.small(rng)
            a, b = [np.array([rng.choice(g) for g in p.groups]) for _ in range(2)]
            y = p.fuse(a, b)
            self.assertLessEqual(p.value(y)[0], p.value(a)[0] + 1e-9)
            self.assertTrue(np.all((y == a) | (y == b)))

    def test_axis_restriction_and_sharpness(self):
        for rho in [0.0, 0.3, 1.0]:
            for R in [0.3, 2.0]:
                p = menu(n=4, R=R, rho=rho)
                z = {a: p.value(exact(p, a))[0] for a in "LTPBJ"}
                for a in "TPB":
                    self.assertAlmostEqual(z[a], z["L"])
                self.assertAlmostEqual(
                    z["L"] / z["J"], (1 + (1 + 3 * rho) * R) / (1 + (1 - rho) * R)
                )
                self.assertTrue(certify(p, exact(p, "J")).closed)
        p = menu()
        self.assertFalse(certify(p, p.pick(p.ind)).closed)
        self.assertFalse(certify(p, p.pick(p.ind), limit=1).closed)

    def test_missing_rectangle(self):
        p = Problem(
            [
                Branch(0, 1, "P", np.eye(1), np.array([1.0])),
                Branch(0, 3, "D", np.eye(1), np.array([2.0])),
            ],
            np.eye(1),
        )
        for a in "TPB":
            self.assertEqual(len(p.restrictions(a)[0]), 1)
        self.assertEqual(len(p.restrictions("J")[0]), 2)
        with self.assertRaises(ValueError):
            p.value([0, 1])
        with self.assertRaises(ValueError):
            certify(p, [1], "B")

    def test_small_certificates(self):
        rng = np.random.default_rng(26)
        for _ in range(6):
            p = self.small(rng)
            for a in "TPBJ":
                y = exact(p, a)
                self.assertTrue(certify(p, y, a).closed)
                candidate = p.optimize(a)
                if certify(p, candidate, a).closed:
                    self.assertLessEqual(p.value(candidate)[0], p.value(y)[0] + 1e-7)


class MeasuredResults(unittest.TestCase):
    def test_paired_scores(self):
        results = report.tests(report.verify())
        first = results["A mean J minus L"]
        self.assertAlmostEqual(first["ds"], 1.62307857, places=6)
        self.assertEqual(first["drives"], 43)
        np.testing.assert_allclose(first["interval"], [0.75694258, 2.47311518], atol=1e-6)
        best = results["B selected vs 85 replay"]
        self.assertEqual((best["fixed"], best["regressed"]), (24, 7))
        self.assertAlmostEqual(best["ds"], 4.9090464, places=5)
        report.selection()
