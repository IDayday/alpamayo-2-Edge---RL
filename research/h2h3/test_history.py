"""Pinned historical counts and leave-one-order-out leakage checks."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.h2h3.history import recurrence, run


class TestHistory(unittest.TestCase):
    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "report"
            summary = run(out)
            with (out / "contrasts.csv").open() as f:
                rows = {(r["left"], r["metric"], r["group"]): r for r in csv.DictReader(f)}
            with (out / "recurrence.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 663)
            self.assertTrue((out / "summary.json").is_file())
            with self.assertRaises(FileExistsError):
                run(out)

        a = summary["A_recurrence"]["all_kept"]
        self.assertEqual((a["correct"], a["wrong"], a["tied"]), (20, 4, 7))
        self.assertAlmostEqual(a["always_J_accuracy"], 23 / 31)
        self.assertAlmostEqual(a["recurrence_accuracy"], 23.5 / 31)
        self.assertAlmostEqual(a["posthoc_smaller_shift_accuracy"], 18 / 31)
        self.assertEqual(summary["A_recurrence"]["posthoc_exclude_four"]["discordant"], 19)
        self.assertEqual(rows["local", "strict", "kept"]["n"], "218")
        self.assertEqual(rows["local", "official", "kept"]["n"], "221")
        self.assertEqual(rows["local", "official", "changed"]["n"], "15")
        self.assertEqual(rows["u_main", "official", "changed"]["n"], "7")
        self.assertNotIn(("U", "official", "changed"), rows)
        change = rows["u_local", "official", "failed"]
        self.assertEqual((change["success_left"], change["success_right"]), ("13", "13"))
        self.assertAlmostEqual(float(change["delta_ds"]), -0.01420454545)
        self.assertEqual(rows["U", "official", "all"]["left_only"], "9")

    def test_held_order_excluded(self):
        data = np.array([[1], [-1], [0]])
        before, _ = recurrence(["a"], data, np.zeros_like(data))
        data[0, 0] = -1
        after, _ = recurrence(["a"], data, np.ones_like(data))
        self.assertEqual(before[0]["predicted_sign"], -1)
        self.assertEqual(before[0]["predicted_sign"], after[0]["predicted_sign"])
        self.assertEqual(before[2]["predicted_sign"], 0)
        self.assertEqual(after[2]["predicted_sign"], -1)

    def test_no_discordance(self):
        blank = np.zeros((3, 1), int)
        _, scores = recurrence(["c084"], blank, blank)
        self.assertIsNone(scores["all_kept"]["recurrence_accuracy"])
        self.assertIsNone(scores["posthoc_exclude_four"]["always_J_accuracy"])
