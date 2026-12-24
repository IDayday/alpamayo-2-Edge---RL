"""Tiny synthetic H2 panels; no simulator or private assets required."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.h2h3 import outcomes


class OutcomesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "panel.csv"
        self.out = self.path.parent / "summary"
        self.data = []
        for i in range(4):
            group = "source" if i < 2 else "keep"
            for r in ("0", "1"):
                for arm, seed in (("parent", ""), ("A", "1"), ("B", "1"), ("A", "2"), ("B", "2")):
                    ok = group == "keep" if arm == "parent" else True
                    # A and parent fail in different repeats. B always succeeds officially,
                    # yet has a contact exactly when the parent fails.
                    if i == 2:
                        ok = arm == "B" or (arm == "parent") == (r == "0")
                    contact = int(i == 2 and arm == "B" and r == "1")
                    self.data.append(
                        dict(
                            case=f"c{i}",
                            drive=f"d{i}",
                            group=group,
                            train_seed=seed,
                            eval_repeat=r,
                            arm=arm,
                            success=int(ok),
                            termination="goal_reached" if ok else "off_drivable",
                            contacts=contact,
                            ds=100 if ok else 10,
                        )
                    )

    def report(self, data):
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, outcomes.COLUMNS)
            w.writeheader()
            w.writerows(data)
        return outcomes.run(self.path, self.out)

    def test_pair_before_averaging(self):
        result = self.report(list(reversed(self.data)))
        k = result["groups"]["keep"]
        self.assertEqual(k["parent_mismatch_strict"], 1)
        self.assertEqual(k["strict_regress"]["delta"], -25.0)
        self.assertEqual(k["strict_repair"]["delta"], -25.0)
        self.assertEqual(k["repair"]["delta"], 0.0)
        self.assertEqual(k["strict"]["delta"], 0.0)
        self.assertEqual(k["success"]["delta"], 25.0)
        self.assertEqual(k["strict_regress"]["p_sign_flip"], 0.5)
        self.assertTrue(result["source_screen"]["passed"])
        self.assertEqual(json.loads((self.out / "summary.json").read_text()), result)
        for name in ("per_order", "per_case"):
            with (self.out / (name + ".csv")).open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)
        with self.assertRaises(FileExistsError):
            self.report(self.data)

    def test_malformed(self):
        for data in [self.data[:-1], self.data + [self.data[0]]] + [
            [self.data[0] | change] + self.data[1:]
            for change in (
                dict(ds="nan"),
                dict(group="other"),
                dict(arm="A"),
                dict(success=2),
                dict(contacts=-1),
            )
        ]:
            with self.assertRaises(ValueError):
                self.report(data)
            self.assertFalse(self.out.exists())

    def test_single_drive_cannot_pass(self):
        result = self.report([r | dict(drive="one") for r in self.data])
        self.assertFalse(result["source_screen"]["passed"])
        self.assertEqual(result["groups"]["source"]["ds"]["ci90_drive"], [None, None])

    def test_quality_floor(self):
        result = self.report(
            [r | dict(contacts=1) if r["group"] == "source" else r for r in self.data]
        )
        self.assertFalse(result["source_screen"]["passed"])
        self.assertTrue(result["source_screen"]["strict_inside"])

    def test_cross_order(self):
        a = np.zeros((3, 2))
        b = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
        drives = ["x", "y", "z"]
        self.assertIsNone(outcomes.cross_order(a[:, :1], b[:, :1], drives))
        result = outcomes.cross_order(a, b, drives)
        self.assertAlmostEqual(result["repeatable"], 1 / 3)
        self.assertAlmostEqual(result["centered"], 1 / 9)
        self.assertEqual(result["same_direction_cases"], 1)
        self.assertEqual(outcomes.cross_order(a, a + 1, drives)["centered"], 0)
        self.assertEqual(outcomes.cross_order(a, b[:, ::-1], drives), result)
        a[:, 0] = 1
        self.assertEqual(outcomes.cross_order(a, 1 - a, drives)["repeatable"], -1.0)

    def test_order_flip(self):
        self.assertEqual(outcomes.sign_flip([1, 1, 1]), 0.25)
        self.assertEqual(outcomes.sign_flip([1, -1]), 1.0)
        self.assertIsNone(outcomes.sign_flip([1.0] * 21))
