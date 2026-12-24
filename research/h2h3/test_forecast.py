"""Synthetic arrays and held-out result panels. No estimator performance is implied."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.h2h3 import assemble, assess, design, forecast


class ForecastTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        choices = design.plans()
        keys = sorted({pair for g in choices.values() for pair in g.items()}, reverse=True)
        self.assertEqual(len(keys), 61)
        q = np.zeros((len(keys), 2))
        # Exactly one cell per factor, 46 per-branch grams plus the identity prior.
        q[keys.index(("c051", 2))] = [47, 0]
        q[keys.index(("c031", 15))] = [0, 47]
        self.z = dict(
            **design.BANK,
            B=np.eye(2),
            H=np.tile(np.eye(2), (len(keys), 1, 1)),
            q=q,
            branch_case=[k for k, i in keys],
            candidate=[i for k, i in keys],
            scene=["good", "bad", "good"],
            base=[1.0, 1.0, 4.0],
            units=[1.0, 1.0, 1.0],
            slope=[[1.0, 0.0], [-1.0, 0.5], [0.0, 0.0]],
            gram_scene=["bad", "good"],
            control_gram=np.tile(np.eye(2), (2, 1, 1)),
        )
        self.src = self.root / "data.npz"
        self.pred = self.root / "pred"
        np.savez(self.src, **self.z)

    def test_design(self):
        design.build(self.root / "plan")
        self.assertEqual(len(design.read(self.root / "plan/jobs.csv")), 12)
        records = design.read(self.root / "plan/probes.csv")
        cal = [r["drive"] for r in records if r["split"] == "calibrate"]
        audit = [r["drive"] for r in records if r["split"] == "audit32"]
        self.assertEqual((len(cal), len(audit)), (32, 32))
        self.assertFalse(
            set(cal) & {r["drive"] for r in records if r["split"] not in {"calibrate", "reserve"}}
        )
        names = design.plans()
        for a, b, size in (
            ("G00", "G01", 5),
            ("G10", "G11", 5),
            ("G00", "G10", 10),
            ("G00", "G11", 15),
        ):
            self.assertEqual(sum(names[a][c] != v for c, v in names[b].items()), size)

    def test_solution_and_validation(self):
        forecast.run(self.src, self.pred)
        with np.load(self.pred / "response.npz") as z:
            np.testing.assert_allclose(z["w"], [[0, 0], [1, 0], [0, 1], [1, 1]])
        for change in (
            dict(parent_sha256="other"),
            dict(q=self.z["q"][:-1]),
            dict(units=[0.0, 1.0, 1.0]),
            dict(control_gram=-self.z["control_gram"]),
        ):
            np.savez(self.src, **(self.z | change))
            with self.assertRaises(ValueError):
                forecast.run(self.src, self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())

    def synthetic(self, path, reverse):
        rows = []
        for c in ("good", "bad", "repair"):
            for arm in ("parent", "A", "B"):
                group = "source" if c == "repair" else "keep"
                ok = (
                    arm != "parent"
                    if c == "repair"
                    else arm == "parent" or (((c == "good") == (arm == "B")) != reverse)
                )
                rows.append(
                    dict(
                        case=c,
                        drive=c,
                        group=group,
                        arm=arm,
                        train_seed="" if arm == "parent" else "1",
                        eval_repeat="0",
                        success=int(ok),
                        termination="goal_reached" if ok else "off_drivable",
                        contacts=0,
                        ds=100 if ok else 55,
                    )
                )
        design.write(path, rows)

    def test_end_to_end(self):
        forecast.run(self.src, self.pred)
        paths = [self.root / f"bg{i}.csv" for i in range(2)]
        for i, p in enumerate(paths):
            self.synthetic(p, bool(i))
        z = assess.run(self.pred, *paths, self.root / "metrics")
        self.assertEqual(z["bg0"]["all_keep"]["skill"]["signed"]["balanced_accuracy"], 1)
        self.assertEqual(z["bg1"]["all_keep"]["skill"]["signed"]["conditional_accuracy"], 0)
        self.assertEqual(z["interaction"]["observed_strict_reversals"], 2)
        with (self.pred / "forecast.csv").open("a") as f:
            f.write("\n")
        with self.assertRaises(ValueError):
            assess.run(self.pred, *paths, self.root / "bad")

    def test_complete_bank_trial_synthetic_hybrids(self):
        design.build(self.root / "plan")
        roster = design.read(self.root / "plan/cases.csv")
        keep = [r["case"] for r in roster if r["group"] == "keep"]
        count = len(keep)
        self.assertEqual(count, 218)
        self.z.update(
            scene=keep,
            gram_scene=keep,
            base=np.ones(count),
            units=np.ones(count),
            slope=np.ones((count, 2)),
            control_gram=np.tile(np.eye(2), (count, 1, 1)),
        )
        np.savez(self.src, **self.z)
        forecast.run(self.src, self.pred)
        new = self.root / "new.csv"
        jobs = design.plans()
        design.write(
            new,
            [
                dict(
                    case=r["case"],
                    plan=k,
                    train_seed=1222240,
                    head_sha256=t * 64,
                    assignment_digest=design.digest(jobs[k]),
                    success=1,
                    termination="goal_reached",
                    contacts=0,
                    ds=100,
                )
                for k, t in [("G01", "a"), ("G10", "b")]
                for r in roster
            ],
        )
        p = self.root / "paired"
        assemble.assemble(p, new, [1222240])
        report = assess.run(self.pred, p / "bg0.csv", p / "bg1.csv", self.root / "scored")
        for group in ("bg0", "bg1"):
            self.assertEqual(report[group]["all_keep"]["cases"], 218)
            self.assertEqual(report[group]["outside_calibration_drives"]["cases"], 184)
            self.assertEqual(report[group]["without_four"]["cases"], 214)
            self.assertFalse(report[group]["all_keep"]["direction_event_screen"])

    def test_no_events(self):
        y = np.zeros((3, 2, 1))
        self.assertIsNone(assess.skill(np.ones(3), y)["conditional_accuracy"])
        self.assertIsNone(assess.ap(np.ones(3), y))
        y[0] = 1
        self.assertAlmostEqual(assess.ap(np.ones(3), y), 1 / 3)
        self.assertIsNone(assess.skill(np.ones(3), y)["balanced_accuracy"])
