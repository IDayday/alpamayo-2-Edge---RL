"""CPU-only archive and pairing checks for probe.py."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.h2h3 import drift, probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.args = probe.parse(
            [
                "--heads",
                "base.pt",
                "left.pt",
                "right.pt",
                "--arms",
                "root",
                "L",
                "J",
                "--order-seed",
                "1222240",
                "--noise-seeds",
                "5",
                "7",
                "--out",
                str(root / "out.npz"),
                "--rows",
                str(root / "rows.jsonl"),
            ]
        )
        np.save(root / "image.npy", np.zeros((2, 3, 4, 3), np.uint8))
        self.row = dict(
            scene="c065",
            group="keep",
            frame=8,
            rgb="image.npy",
            ids=[1, 6],
            ts=[20, 20],
            hist=[[0, 0, 0]] * 20,
            nav="go straight",
            ctx=[0] * 31 + [1, 1, 1, 0, 0] + [0] * 5,
        )
        self.write(self.row)

    def write(self, *rows):
        self.args.rows.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")

    def test_round_trip(self):
        calls = []

        def backend(gpu):
            def sample(row, seed):
                calls.append(seed)
                self.assertTrue(Path(row["rgb"]).exists())
                return np.zeros(11) + seed, "a" * 64

            return lambda path: "1" * 64, sample

        probe.capture(self.args, backend)
        self.assertEqual(calls, [5, 7] * 3)
        drift.run(self.args.out, self.args.out.parent / "audit")
        with np.load(self.args.out, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["mask"], [[1, 1, 1, 0, 0]])
            self.assertEqual(data["commands"].shape, (3, 1, 2, 11))
        with self.assertRaises(FileExistsError):
            probe.capture(self.args, backend)

    def test_reject_mismatched_tokens(self):
        def backend(gpu):
            return lambda path: "2" * 64, lambda row, seed: (np.zeros(11), str(seed))

        with self.assertRaisesRegex(ValueError, "text tokens"):
            probe.capture(self.args, backend)
        self.assertFalse(self.args.out.exists())

    def test_validation(self):
        for v in (dict(ids=[2]), dict(group="bad"), dict(ctx=[0] * 41), dict(frame=15)):
            self.write(self.row | v)
            with self.assertRaises(ValueError):
                probe.read_rows(self.args.rows)
        self.write(self.row, self.row)
        with self.assertRaises(ValueError):
            probe.read_rows(self.args.rows)


if __name__ == "__main__":
    unittest.main()
