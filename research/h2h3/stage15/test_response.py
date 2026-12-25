"""CPU checks for paired fixed-history responses."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.h2h3.stage15 import response


class ResponseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "scores"

    def test_stage1_reference(self):
        result = response.run(self.out)
        self.assertEqual((result["cases"], result["partitions"]), (32, 3))
        keys = [
            "fit0",
            "fit1",
            "fit_inter",
            "split0",
            "split1",
            "split2",
            "pred_cross",
            "meas_cross",
        ]
        np.testing.assert_allclose(
            [result["mean"][k] for k in keys],
            [0.420011, 0.300456, 0.196037, 0.897933, 0.927512, 0.800113, 0.987121, 0.821302],
            atol=1e-6,
        )
        self.assertEqual(len((self.out / "per_case.csv").read_text().splitlines()), 33)
        with self.assertRaises(FileExistsError):
            response.run(self.out)

    def test_checkpoint_identity_only_as_sanity_check(self):
        result = response.run(self.out, checkpoint=response.AUDIT)
        for key in ("fit0", "fit1", "fit_inter"):
            self.assertAlmostEqual(result["mean"][key], 1.0)

    def test_alignment_failures(self):
        with np.load(response.AUDIT / "bg0.npz") as f:
            raw = dict(f)
        for key in ("noise_seed", "text_sha256", "arm", "head_sha256", "commands", "order_seed"):
            x = raw[key].copy()
            if key == "commands":
                x[0, 0, 0, 0] += 1
            elif key == "order_seed":
                x += 1
            elif key in ("text_sha256", "head_sha256"):
                x[0] = "0" * 64
            else:
                x = x[::-1]
            np.savez(self.base / "bg0.npz", **(raw | {key: x}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                response.run(self.out, checkpoint=self.base)
            self.assertFalse(self.out.exists())

    def test_bounded_balanced_splits(self):
        for n in (2, 5):
            with self.assertRaises(ValueError):
                response.splits(n)
        for n, count in [(4, 3), (8, 35), (16, 64)]:
            pairs = response.splits(n)
            self.assertEqual(len({tuple(x) for x, y in pairs}), count)
            self.assertEqual(pairs, response.splits(n))
            for x, y in pairs:
                self.assertTrue(0 in x and len(x) == len(y) and sorted(x + y) == list(range(n)))
        zeros = np.zeros((4, 1, 22))
        self.assertTrue(np.isnan(response.split_score(zeros, response.splits(4))[0]))
