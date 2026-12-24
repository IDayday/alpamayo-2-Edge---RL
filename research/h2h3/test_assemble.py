"""Join checks using synthetic fresh rows and the published bank A tables."""

import tempfile
import unittest
from pathlib import Path

from research.h2h3.assemble import assemble
from research.h2h3.design import SOURCE, digest, plans, read, write
from research.h2h3.outcomes import panel


class AssembleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "ret"
        self.new = Path(tmp.name) / "pilot.csv"

    def synthetic(self):
        p = plans()
        return [
            dict(
                case=f"c{i:03d}",
                plan=k,
                train_seed=1222240,
                success=1,
                termination="goal_reached",
                contacts=0,
                ds=99,
                head_sha256=t * 64,
                assignment_digest=digest(p[k]),
            )
            for k, t in [("G01", "a"), ("G10", "b")]
            for i in range(1, 281)
        ]

    def test_pilot(self):
        write(self.new, self.synthetic())
        assemble(self.out, self.new, [1222240])
        for g, arm in (("bg0", "B"), ("bg1", "A")):
            f = self.out / (g + ".csv")
            rows = read(f)
            self.assertEqual(len(rows), 840)
            self.assertEqual({r["case"] for r in rows if r["group"] == "source"}, set(SOURCE))
            self.assertEqual({r["ds"] for r in rows if r["arm"] == arm}, {"99"})
            self.assertEqual(panel(f)[2], ["1222240"])

    def test_historical(self):
        assemble(self.out)
        _, labels, orders, _, _, _, _ = panel(self.out / "retrospective.csv")
        self.assertEqual(len(orders), 3)
        self.assertEqual(sum(g == "source" for d, g in labels.values()), 15)
        self.assertEqual(sum(g == "keep" for d, g in labels.values()), 218)
        self.assertFalse((self.out / "bg0.csv").exists())
        with self.assertRaises(FileExistsError):
            assemble(self.out)

    def test_invalid(self):
        rows = self.synthetic()
        for data in [
            rows[:-1],
            rows + [rows[0]],
            [r | dict(head_sha256="a" * 64) for r in rows],
        ] + [
            [rows[0] | change] + rows[1:]
            for change in (
                dict(assignment_digest="bad"),
                dict(head_sha256="b" * 64),
                dict(ds="nan"),
                dict(plan="G00"),
            )
        ]:
            self.new.unlink(missing_ok=True)
            write(self.new, data)
            with self.assertRaises(ValueError):
                assemble(self.out, self.new, [1222240])
            self.assertFalse(self.out.exists())
