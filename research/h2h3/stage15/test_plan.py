"""Synthetic native result fields only exercise ingestion and sign conventions."""

import tempfile
import unittest
from pathlib import Path

from research.h2h3.design import read, write
from research.h2h3.stage15 import cached, plan, replay


class Stage15Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_plan(self):
        folder = self.tmp / "plan"
        plan.prepare(folder)
        jobs = read(folder / "a_jobs.csv")
        self.assertEqual(len(jobs), 112)
        self.assertEqual(len({r["job"] for r in jobs}), 112)
        self.assertEqual({r["case"] for r in jobs}, set(plan.SOURCE) | set(plan.EVENTS))
        self.assertEqual(len(read(folder / "c_contrasts.csv")), 18)
        self.assertEqual(
            sum(v["split"].startswith("audit") for v in read(folder / "b_probes.csv")), 368
        )
        self.assertEqual(read(folder / "a_template.csv"), [])
        with self.assertRaises(FileExistsError):
            plan.prepare(folder)

    def synthetic(self):
        jobs, panel = plan.inputs()
        return [
            dict(
                **r,
                run_id="execution-" + r["job"],
                fallback="0",
                episode_sha="a" * 64,
                trajectory_sha="b" * 64,
                **{
                    k: panel[r["case"]][r["plan"] + "_" + k]
                    for k in ("ds", "success", "termination", "contacts")
                },
            )
            for r in jobs
        ]

    def score(self, rows, idx):
        path = self.tmp / str(idx)
        write(path, rows)
        return replay.analyze(path, self.tmp / (str(idx) + "-out"))

    def test_replay(self):
        jobs = self.synthetic()
        r = self.score(list(reversed(jobs)), 0)
        self.assertEqual(r["bg0"]["both_new_same_as_initial"], 8)
        self.assertEqual(r["bg1"]["both_new_same_as_initial"], 4)
        self.assertTrue(r["c239_reversal_in_original_direction_both_times"])
        self.assertEqual(r["groups"]["source"]["per_plan_denominator"], 10)
        row = next(r for r in jobs if r["job"] == "r2-c239-G10")
        row["contacts"] = "1"
        r = self.score(jobs, 1)
        self.assertFalse(r["c239_reversal_in_original_direction_both_times"])
        self.assertEqual(r["groups"]["keep"]["repeat_disagreements"], 1)

    def test_reject(self):
        jobs = self.synthetic()
        for i, rows in enumerate(
            [jobs[:-1], jobs + [jobs[0]]]
            + [
                [jobs[0] | {key: bad}] + jobs[1:]
                for key, bad in (
                    ("head_sha256", "0" * 64),
                    ("run_id", jobs[1]["run_id"]),
                    ("fallback", "1"),
                    ("ds", "nan"),
                    ("eval_seed", "1"),
                    ("episode_sha", ""),
                    ("assignment_digest", "0" * 64),
                )
            ]
        ):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.score(rows, i)
            self.assertFalse((self.tmp / (str(i) + "-out")).exists())

    def test_cache(self):
        rows = cached.run(self.tmp / "cache")
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(r["cases"], 32)
        for row, pair in zip(rows[2:], [(0.4043, 0.5455), (0.6608, 0.5914)]):
            for key, v in zip(("fit0", "fit1"), pair):
                self.assertAlmostEqual(row[key], v, places=4)
