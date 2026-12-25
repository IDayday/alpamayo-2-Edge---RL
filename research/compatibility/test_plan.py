"""Synthetic inputs exercise allocation only. They must never be used for experiments."""

import collections
import json
import tempfile
import unittest
from pathlib import Path

from research.compatibility import plan


def example(edge):
    return dict(key=edge["key"], status="ok", aa=1, xx=1, yy=1, ax=0.1, ay=-0.2)


class TestPlan(unittest.TestCase):
    def test_panel(self):
        teachers, edges, keep = plan.inputs()
        self.assertEqual((len(teachers), sum(r["core"] for r in teachers)), (562, 61))
        self.assertEqual((len(edges), len({e["key"] for e in edges})), (652, 652))
        self.assertEqual(len({e["a"] for e in edges}), 31)
        self.assertEqual(len({e["db"] for e in edges}), 22)
        self.assertEqual(len({r["drive"] for r in keep}), 12)
        self.assertTrue(all(e["da"] != e["db"] for e in edges))

    def test_seals_and_budgets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prep, f, queue = root / "prep", root / "root.csv", root / "q"
            plan.prepare(prep)
            with self.assertRaises(FileExistsError):
                plan.prepare(prep)
            edges = plan.read(prep / "edges.csv")
            rows = [example(e) for e in edges]
            plan.write(f, rows)
            plan.freeze(prep, f, queue)
            lock = json.loads((queue / "lock.json").read_text())
            self.assertEqual(lock["p1_root"], plan.sha(f))
            self.assertTrue(all(plan.sha(queue / k) == v for k, v in lock["files"].items()))
            with self.assertRaises(FileExistsError):
                plan.freeze(prep, f, queue)
            groups = plan.read(queue / "triples.csv")
            self.assertEqual([g["sign_criterion"] for g in groups], ["1", "1", "0"])
            self.assertEqual(len({g[d] for g in groups for d in ("da", "db")}), 6)
            self.assertEqual(plan.select(edges, rows), plan.select(edges[::-1], rows[::-1]))
            chosen = {r["key"] for r in groups}
            self.assertTrue(all(e["y"] in {g["ib"] for g in groups if g["key"] == e["key"]}
                                for e in edges if e["key"] in chosen))
            jobs = plan.read(queue / "train.csv")
            self.assertEqual(len({r["head"] for r in jobs}), 30)
            for r in jobs:
                self.assertEqual(int(r["active_a"]), int("A" in r["arm"]))
                self.assertEqual(int(r["active_b"]), int("B" in r["arm"]))
            self.assertEqual(len(plan.read(queue / "p2.csv")), 10)
            evals = plan.read(queue / "eval.csv")
            self.assertEqual(len({(r["head"], r["case"], r["rep"]) for r in evals}), 84)
            self.assertEqual(sum(r["head"] == "root" for r in evals), 12)
            self.assertEqual(len(plan.read(queue / "slots.csv")), 4800)
            with (prep / "edges.csv").open("a") as w:
                w.write("changed")
            with self.assertRaisesRegex(ValueError, "Plan changed"):
                plan.freeze(prep, f, root / "other")

    def test_sparse_drive_allocation(self):
        edges = [dict(key=a+b, a=a, b=b, da=a, db=b, ia="0", x="1", y="2")
                 for a, b in ("12", "13", "24", "56")]
        rows = [example(e) for e in edges]
        rows[0]["ay"] = -0.9
        groups = plan.select(edges, rows)
        self.assertEqual({g["key"] for g in groups}, {"13", "24", "56"})
        with self.assertRaisesRegex(ValueError, "six drives"):
            plan.select(edges[:-1], rows[:-1])

    def test_slot_exposure(self):
        slots = list(plan.slots("wide1", 1222240))
        counts = collections.Counter((s["role"], s["step"] % 10) for s in slots)
        self.assertEqual(len({(r["step"], r["rank"], r["slot"]) for r in slots}), 800)
        self.assertEqual(len({s["draw_hex"] for s in slots}), 800)
        for phase in range(10):
            self.assertEqual([counts[c, phase] for c in "ABK"], [25, 25, 30])
        self.assertNotEqual(slots, list(plan.slots("wide1", 1222241)))

    def test_bad_or_incomplete_gram(self):
        _, edges, _ = plan.inputs()
        good = [example(e) for e in edges]
        for bad in (good[:-1], good + good[:1], [dict(r, status="missing") for r in good],
                    [dict(r, ax=1.2) for r in good], [dict(r, aa=float("nan")) for r in good],
                    [dict(r, xx=10) for r in good], [dict(good[0], aa=4)] + good[1:]):
            with self.assertRaises(ValueError):
                plan.select(edges, bad)


if __name__ == "__main__":
    unittest.main()
