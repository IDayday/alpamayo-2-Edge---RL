import unittest

import numpy as np

from research.reference import learning, margins


class TestLearning(unittest.TestCase):
    def test_crossed_and_shared(self):
        g = np.array([[[1.0, 2.0], [0.0, 2.0]], [[0.0, 2.0], [1.0, 2.0]]])
        q = learning.matched(g, [0, 1])
        np.testing.assert_equal(q["optimism"], [0.5, 0])
        np.testing.assert_equal(q["assigned"], [1, 2])
        np.testing.assert_equal(q["leave_one"], [0, 2])
        with self.assertRaises(ValueError):
            learning.matched(g[:1], [0])
        with self.assertRaises(ValueError):
            learning.matched(g, [1, 2])

    def test_ground_truth(self):
        diffs, p = learning.verify()
        self.assertAlmostEqual(diffs["raw", "all", "mixed"], 0.006571, 6)
        self.assertAlmostEqual(diffs["raw", "all", "joint"], 0.000049, 6)
        self.assertEqual(p["joint"][:2], (11, 3))
        self.assertEqual(p["balanced"][:2], (0, 0))
        self.assertAlmostEqual(p["balanced"][4], 0.149149, 6)

    def test_incompatible_gains(self):
        # Each case separately allows positive gain. Their average bounds
        # the worst gain above by a negative number, attained at zero.
        np.testing.assert_allclose(
            margins.bound([-0.25, -0.25], [[1], [-1]], [[[1]], [[1]]], [0], [0.5, 0.5]),
            [-0.25, -0.25],
        )
        with self.assertRaises(ValueError):
            margins.bound([0, 0], [[1], [-1]], [[[1]], [[1]]], [0], [0.5, 0.4])
        with self.assertRaises(np.linalg.LinAlgError):
            margins.bound([0], [[1]], [[[-1]]], [0], [1])

    def test_decoupling(self):
        for eta in (1e-1, 1e-3, 1e-6, 1e-9):
            record = margins.unequal_costs(eta)
            self.assertLessEqual(record["pure_feasible"], record["pure_upper"])
        self.assertGreater(record["ratio_lower"], 100)
        self.assertAlmostEqual(margins.critical_cost(3), 2 * np.sqrt(2) - 2)
        n = 100000
        self.assertAlmostEqual(margins.critical_cost(n) * n * n, np.pi**2 / 2, 3)
        with self.assertRaises(ValueError):
            margins.critical_cost(2)
