"""Consistency checks that consume only anonymous data, without fitting models."""

import json
import unittest

from research.h2h3.stage1.recompute import ROOT, ARMS, fixed_checks, read
from research.h2h3.design import SOURCE, strict


class StageOne(unittest.TestCase):
    def test_freeze(self):
        fixed_checks()
        for a, b in [("G00", "G01"), ("G10", "G11")]:
            changed = {row["case"] for row in read(ROOT / "design/choices.csv") if row[a] != row[b]}
            self.assertEqual(changed, set(SOURCE))

    def test_cells(self):
        roster = {row["case"] for row in read(ROOT / "design/cases.csv")}
        schedule = json.loads((ROOT / "frozen_predictions/schedule.json").read_text())
        self.assertEqual(len(roster), 280)
        self.assertEqual(len(set(schedule["repeat"])), 41)
        for table, names, ids in [
            ("fresh", ("G01", "G10"), roster),
            ("repeats", ARMS, schedule["repeat"]),
        ]:
            rows = read(ROOT / f"scores/{table}.csv")
            self.assertEqual(len(rows), len(names) * len(ids))
            self.assertEqual(
                {(r["case"], r["plan"]) for r in rows}, {(c, a) for a in names for c in ids}
            )
            for row in rows:
                self.assertEqual(int(row["strict"]), int(strict(row)))
                self.assertEqual(row["train_seed"], "" if row["plan"] == "root" else "1222240")

    def test_paired_truth(self):
        base = read(ROOT / "scores/paired.csv")
        self.assertEqual(len(base), 280)
        for r in read(ROOT / "scores/fresh.csv"):
            one = next(s for s in base if s["case"] == r["case"])
            for k in ["success", "strict", "termination", "ds", "contacts"]:
                self.assertEqual(r[k], one[r["plan"] + "_" + k])
        details = read(ROOT / "diagnostics/replay_delta.csv")
        self.assertEqual(len(details), 205)
        for r in details:
            one = next(s for s in base if s["case"] == r["case"])
            self.assertEqual(r["first_strict"], one[r["plan"] + "_strict"])
            self.assertEqual(int(r["strict_flip"]), int(r["first_strict"] != r["repeat_strict"]))


if __name__ == "__main__":
    unittest.main()
