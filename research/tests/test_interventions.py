import unittest
from itertools import product
from statistics import mean

import numpy as np

from research.reference import interventions, probes
from research.reference.selector import Branch, Problem


class TestProbes(unittest.TestCase):
    def test_crossed(self):
        result = probes.crossed()
        self.assertAlmostEqual(result["both"]["fixed"], 4)
        self.assertAlmostEqual(result["one"]["fixed"], 12 / 11)
        self.assertAlmostEqual(result["both"]["randomized"], 7 / 4)
        self.assertAlmostEqual(result["one"]["randomized"], 71 / 68)
        self.assertAlmostEqual(probes.exposure([1, 1, 1], [True, True, True]), 1.5)

    def test_bounds_over_all_tables(self):
        p = Problem(
            [
                Branch(1, 0, "a", np.array([[1.0], [0.5]]), np.array([1.0, -0.6])),
                Branch(1, 5, "b", np.array([[1.0]]), np.array([0.9])),
                Branch(2, 0, "a", np.array([[1.0], [-1.0]]), np.array([2.0, 0.1])),
            ],
            np.eye(1),
        )
        blocks = [[[0], [1]], [[0]], [[1]]]
        for bits in product([False, True], repeat=4):
            answers = dict(zip([(0, 0), (0, 1), (1, 0), (2, 0)], bits))
            calls = []

            def ask(b, j):
                self.assertNotIn((b, j), calls)
                calls.append((b, j))
                return answers[b, j]

            best, observed, path = probes.query(p, blocks, ask)
            self.assertEqual(len(observed), len(calls))
            full = []
            for i, j in product([0, 1], [2]):
                for a in [None, *range(len(blocks[i]))]:
                    for b in [None, 0]:
                        if (a is not None and not answers[i, a]) or (
                            b is not None and not answers[j, b]
                        ):
                            continue
                        H, q, d = 1.0, 0.0, 0.0
                        for x, omitted in [(i, a), (j, b)]:
                            t = p.branches[x]
                            for idx, (f, y) in enumerate(zip(t.A[:, 0], t.y)):
                                if omitted is not None and idx in blocks[x][omitted]:
                                    continue
                                H += f * f
                                q += f * y
                                d += y * y
                        full.append(d - q * q / H)
            oracle = min(full)
            for count, lower, upper in path:
                self.assertLessEqual(lower, oracle + 1.0e-9)
                self.assertGreaterEqual(upper, oracle - 1.0e-9)
            self.assertAlmostEqual(best.cost, oracle)
            self.assertTrue(all(j is None or observed[b, j] for b, j in best.choices))
        with self.assertRaises(ValueError):
            probes.query(p, [[[0], [0]], [[0]], [[1]]], ask)

    def test_diagnostic_tables(self):
        z = interventions.audit("C")
        self.assertEqual((z["pairs"], z["reached"], z["later_loss"]), (693, 682, 148))
        self.assertEqual(z["errors"]["qualified"], (61, 1152))
        self.assertEqual(z["differences"]["success"], 46)
        self.assertEqual(z["reversals"]["ds"], 0)
        self.assertEqual(interventions.audit("A")["later_loss"], 34)
        self.assertAlmostEqual(interventions.paired()["repair"]["mean"], -0.00295252602)
        for bank in ("A", "C"):
            x = interventions.query_budget(bank)
            self.assertLess(x["active"]["calls"], x["preview"]["calls"])
        data = [[2, 2, 1], [4, 3, 1, 0], [2, 2, 1]]
        self.assertAlmostEqual(interventions.minimum(data), mean(min(v) for v in product(*data)))
