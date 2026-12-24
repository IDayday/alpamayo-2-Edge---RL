"""Synthetic checks for the paired native-command drift estimator."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.h2h3 import drift


class EnergyTests(unittest.TestCase):
    def test_permutation_separates_paired_and_distribution_change(self):
        x = np.zeros((1, 2, 11))
        x[0, 1, 0] = 1.6  # d(X_0,X_1)=sqrt(.25)*1.6/.8=1
        mask = np.ones((1, 5), bool)
        same = drift.estimate(x, x, mask)
        swapped = drift.estimate(x, x[:, ::-1], mask)
        for v in same.values():
            np.testing.assert_allclose(v, 0, atol=1e-12)
        # The draws are paired differently while both empirical distributions agree.
        np.testing.assert_allclose(swapped["paired_mse"], 1)
        np.testing.assert_allclose(swapped["energy_v"], 0, atol=1e-12)
        np.testing.assert_allclose(swapped["energy_u"], -2)

    def test_explicit_ordered_pairs(self):
        x, y = np.random.default_rng(12).normal(size=(2, 3, 5, 11))
        mask = np.arange(5) < np.array([1, 3, 5])[:, None]
        stats = drift.estimate(x, y, mask)
        for row, m in enumerate(mask):
            weights = np.r_[0.25, 0.10 * m, 0.05 * m]
            units = np.array([0.8] + [0.085] * 5 + [0.15] * 5)

            def d(a, b):
                z = a[row, :, None, :] - b[row, None, :, :]
                return np.sqrt(np.average((z / units) ** 2, axis=2, weights=weights))

            cross = d(x, y)
            energy = 2 * cross - d(x, x) - d(y, y)
            self.assertAlmostEqual(stats["paired_mse"][row], np.mean(cross.diagonal() ** 2))
            self.assertAlmostEqual(stats["energy_v"][row], energy.mean())
            self.assertAlmostEqual(stats["energy_u"][row], energy[~np.eye(5, dtype=bool)].mean())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "controls.npz"
        self.out = Path(work.name) / "stats"
        commands = np.zeros((3, 4, 3, 11))
        commands[1, 0, :, 0] = 1.6
        commands[2, 0, :, 0] = -1.6
        commands[2, 3, :, 3] = 2  # masked padding
        self.data = dict(
            commands=commands,
            mask=[[1] * 5] * 3 + [[1, 0, 0, 0, 0]],
            scene=["s1", "s1", "s2", "s3"],
            frame=[8, 13, 8, 8],
            group=["source", "source", "source", "keep"],
            noise_seed=[11, 13, 17],
            order_seed=1222240,
            arm=["base", "a", "b"],
            head_sha256=["1" * 64, "2" * 64, "3" * 64],
            probe_sha256="a" * 64,
        )

    def read(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_cli_and_equal_scene_weighting(self):
        np.savez(self.source, **self.data)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.h2h3.drift",
                "--input",
                self.source,
                "--out",
                self.out,
            ],
            check=True,
            cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.DEVNULL,
        )
        meta = json.loads((self.out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["draws"], meta["rows"], meta["scenes"]), (3, 4, 3))
        self.assertEqual(len(self.read("scenes.csv")), 6)
        for row in self.read("groups.csv"):
            expected = dict(keep=0, source=0.25, all=1 / 6)[row["group"]]
            self.assertAlmostEqual(float(row["paired_mse_mean"]), expected)
            self.assertAlmostEqual(float(row["energy_v_mean"]), 2 * expected)
        for row in self.read("balance.csv"):
            self.assertEqual(float(row["relative_gap"]), 0.0)
        with self.assertRaises(FileExistsError):
            drift.run(self.source, self.out)

    def test_invalid_inputs(self):
        for bad in [
            dict(noise_seed=[1, 2, 2]),
            dict(noise_seed=[1, 2]),
            dict(commands=np.zeros((3, 4, 1, 11))),
            dict(commands=np.full((3, 4, 3, 11), np.nan)),
            dict(scene=["s1", "s1", "s2", "s1"], frame=[8, 13, 8, 18]),
            dict(mask=[[1, 0, 1, 0, 0]] * 4),
            dict(mask=[[0] * 5] * 4),
            dict(arm=["root", "a", "a"]),
            dict(probe_sha256="swapped"),
            dict(frame=[8] * 4),
            dict(group=["src"] * 4),
        ]:
            with self.subTest(key=list(bad)):
                np.savez(self.source, **(self.data | bad))
                with self.assertRaises(ValueError):
                    drift.run(self.source, self.out)
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
