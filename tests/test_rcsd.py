"""CPU regression tests for the recorded training defaults."""

import random
import unittest

import numpy as np
import torch

from rcsd_fit import assign, difficulty, fm_inputs, group_loss, passes
from rcsd_online import N, rate, schedule
from rcsd_rules import bernstein, clearance, connected_routes, project


class Contract(unittest.TestCase):
    def test_targets(self):
        y = torch.arange(8 * 64 * 2).reshape(8, 64, 2).float()
        b = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool)
        r = torch.tensor([1, 0, 0, 0, 0, 0, 1, 0], dtype=torch.bool)
        rng = random.Random(7)
        row = assign(b, r, y, rng)
        self.assertEqual(row["dest"][0], 0)
        self.assertEqual(row["dest"][6:], [6, 7])
        self.assertTrue(set(row["dest"]).issubset({0, 6, 7}))
        self.assertTrue(torch.equal(y[row["dest"]], row["target"]))
        self.assertEqual(row["fresh"].nonzero().flatten().tolist(), [7])
        row["source"] = torch.randn_like(y)
        x, t, v = fm_inputs(row, "cpu", torch.Generator().manual_seed(203))
        z = x - t * v
        self.assertTrue(torch.allclose(z[:7], row["source"][:7], atol=1e-4))
        self.assertFalse(torch.allclose(z[7], row["source"][7]))
        self.assertTrue(torch.allclose(z + v, row["target"], atol=1e-4))
        self.assertIsNone(assign(b & False, r, y, rng))
        self.assertIsNone(assign(b | True, r & False, y, rng))

    def test_loss(self):
        b = torch.tensor([1] * 7 + [0], dtype=torch.bool)
        x = torch.ones((8, 64, 2))
        x[-1] *= 2
        x[:, 40:] = 500
        self.assertEqual(group_loss(x, torch.zeros_like(x), b, 40).item(), 2.0)
        self.assertEqual(group_loss(x, torch.zeros_like(x), b | True, 40).item(), 11 / 8)

    def test_geometry(self):
        p = torch.tensor([[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]])
        d, s = project(torch.tensor([[[3.0, 1.0], [4.0, 4.0]]]), p)
        self.assertTrue(torch.allclose(d, torch.ones_like(d)))
        self.assertEqual(s.tolist(), [[3.0, 9.0]])
        a = torch.zeros(3, 2)
        b = torch.tensor(
            [
                [[1.0, 0.0, 0.0, 4.0, 2.0]],
                [[10.0, 0.0, 0.0, 4.0, 2.0]],
                [[-3.0, 0.0, 0.0, 4.0, 2.0]],
            ]
        )
        self.assertEqual((clearance(a, torch.zeros(3), b) < 0).tolist(), [True, False, False])
        self.assertTrue(torch.allclose(bernstein(a).sum(-1), torch.ones(64)))

    def test_route_ahead(self):
        ref = np.stack((np.arange(200), np.zeros(200)), -1)
        valid = np.ones(200, bool)
        valid[120] = False
        route = torch.tensor(connected_routes(ref, valid, [8]), dtype=torch.float32)
        # At 8 + 64, a car at x=80 is still on the recorded route.
        d, arc = project(torch.tensor([[[80.0, 0.0], [130.0, 0.0]]]), route)
        self.assertTrue(torch.allclose(d, torch.tensor([[0.0, 11.0]]), atol=1e-4))
        self.assertAlmostEqual(float(arc[0, 0]), 80.0, places=4)

    def test_passes(self):
        items = list(range(37))
        sets = list(passes(items, 7))
        for epoch in range(10):
            self.assertEqual(sorted(i for e, b in sets if e == epoch for i in b), items)

    def test_full(self):
        tokens = [str(i) for i in range(280)]
        stats = {}
        self.assertEqual(N, 60)
        self.assertEqual(difficulty(0, 0), 1)
        self.assertLess(difficulty(0, 1), difficulty(1, 0))
        for v in range(N):
            batch = schedule(tokens, v, stats)
            self.assertEqual(len(set(batch)), 16)
            self.assertTrue(0 < rate(v) <= 1e-5)
            for t in batch:
                stats.setdefault(t, dict(m=0.4, f=0.3, n=0))["n"] += 1
            if v % 20 == 19:
                self.assertTrue(all(stats[t]["n"] >= 1 + v // 20 for t in tokens))
        self.assertEqual(sum(r["n"] for r in stats.values()), 960)


if __name__ == "__main__":
    unittest.main()
