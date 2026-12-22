"""CPU checks. No downloaded weights, simulator episodes or GPUs are required."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from alpamayo2_edge.action_space import UnicycleAccelCurvatureCourseActionSpace
from shapely.geometry import box

from common import js, put, sha
from rc102.bootstrap import augment, budget, proposal_noise, select
from rc102.curriculum import expand
from rc102.encode import inverse, local_truth, pack_geometry
from rc102.loss import WindowStore, denoising_loss, objective, safety_loss, tracking_loss
from rc102.plan import inventory
from rc102.schedule import DEFAULTS, EXPERT, rate, schedule, settings
from rc102.teacher.branches import branches, quality, same_actions
from rc102.teacher.mine import hints, keep_frames, starts
from rcsd_rules import Scene


class TrainingPlanTests(unittest.TestCase):
    def test_archive_sequence_from_anonymous_ranks(self):
        # Compare the exact ordered (training rank, decision) draws, not only the totals.
        cfg = settings()
        ref = js(DEFAULTS.with_name("rc102_curriculum.json"))
        names = [f"{i:016x}" for i in range(280)]
        with self.assertRaisesRegex(ValueError, "Roster"):
            expand(names, ref)
        ref["catalog_sha256"] = hashlib.sha256("".join(names).encode()).hexdigest()
        early, pool = expand(names[::-1], ref)
        initial = {names[i]: pool[names[i]] for i in ref["initial_order"]}
        warm = {
            names[i]: dict(pool[names[i]], frames=pool[names[i]]["frames"][:n])
            for i, n in ref["warm_prefix"]
        }
        self.assertEqual((len(early), len(warm), len(initial), len(pool)), (34, 55, 102, 133))
        expected = {
            "fast360": "eaefee7a85273962dc2c80bd62531c685de90c85d789485737ba457e4279c789",
            "warm": "8ed6c454570e227e6ef6ea5c7adde2001c2620e6bfb541f618e99a65d8f8560b",
            "full": "5c9fc1d2589d6f22cc474636ced340e7ae30c493d7deb8797884207d95c09bee",
            "long": "0237ab7a5f9115eb753e79180bdbaff11ed899027f03d3274fc8e53e5efc0b70",
        }
        for phase, data in [("fast360", early), ("warm", warm), ("full", initial), ("long", pool)]:
            batches = schedule(phase, data, cfg, pool if phase == "full" else None)
            rank_rows = [[[int(t, 16), f] for t, f in b] for b in batches]
            digest = hashlib.sha256(
                json.dumps(rank_rows, separators=(",", ":")).encode()
            ).hexdigest()
            self.assertEqual(digest, expected[phase])
            self.assertEqual(len(batches), cfg[phase]["steps"])
        counts = Counter((t, f) for b in batches for t, f in b)
        self.assertEqual(len(counts), 1198)
        demos = {t for t, x in pool.items() if x["group"] in EXPERT}
        self.assertEqual(len(demos), 34)
        self.assertEqual(sum(t in demos for t, _ in counts), 873)
        self.assertEqual(sum(counts[t, f] for t, f in counts if t in demos), 50000)
        self.assertEqual({counts[t, min(pool[t]["frames"])] for t in demos}, {191})

    def test_learning_rates(self):
        cfg = settings()
        for k, lr in [(1, 3e-8), (100, 3e-6), (7000, 3e-6), (10000, 6e-7)]:
            self.assertAlmostEqual(rate("long", k, cfg), lr, places=13)
        self.assertAlmostEqual(rate("full", 480, cfg), 6e-7, places=13)
        self.assertAlmostEqual(rate("warm", 6, cfg), 1.5e-6, places=13)
        self.assertAlmostEqual(rate("fast360", 360, cfg), 7e-6, places=13)
        with self.assertRaises(ValueError):
            rate("long", 0, cfg)

    def test_bad_inputs(self):
        cfg = settings()
        with self.assertRaisesRegex(ValueError, "distinct"):
            schedule("long", {"t": dict(frames=[8], group="tree")}, cfg)
        with self.assertRaisesRegex(ValueError, "2 Hz"):
            schedule("warm", {"t": dict(frames=[9], group="pdm")}, cfg)

    def test_inventory_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for t in ["one", "two"]:
                d = root / t
                d.mkdir()
                (d / "map.npz").write_bytes(b"geometry")
                (d / "8.pt").write_bytes(b"invalid")
                put(
                    d / "index.json",
                    dict(
                        token=t,
                        group="keep",
                        proof="f" * 64,
                        map_sha256=sha(d / "map.npz"),
                        files={"8": "0" * 64},
                        frames=[8],
                        source=("a" if t == "one" else "b") * 64,
                    ),
                )
            with self.assertRaisesRegex(ValueError, "Different collection"):
                inventory(root)
            put(root / "roster.json", {"one": [8]})
            x = inventory(root, root / "roster.json")
            with self.assertRaisesRegex(ValueError, "Damaged window"):
                WindowStore(root, x, "a" * 64).read("one", 8)
            put(root / "roster.json", {"one": [13]})
            with self.assertRaisesRegex(ValueError, "missing"):
                inventory(root, root / "roster.json")


class SupervisionTests(unittest.TestCase):
    def test_packed_geometry_matches_live_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp)
            b = a / "new"
            b.mkdir()
            road = box(-2, -2, 5, 5)
            n = 50
            np.savez(
                a / "map.npz",
                ref=np.zeros((n, 2)),
                actors=np.ones((n, 1, 5)),
                valid=np.ones(n, dtype=bool),
                road=np.frombuffer(road.wkb, np.uint8),
            )
            np.save(
                a / "live_8.npy", np.array([[2.0, 1.0, 0.1, 3.0, 2.0], [3.0, 4.0, 0.1, 6.0, 1.5]])
            )
            np.save(a / "live_9.npy", np.empty((0, 5)))
            pack_geometry(a, ["live_8.npy", "live_9.npy"], b / "map.npz")
            x = Scene(a / "map.npz", "cpu")
            y = Scene(b / "map.npz", "cpu")
            np.testing.assert_array_equal(x.boxes, y.boxes)
            self.assertEqual(y.boxes[8, 1, 0], 3.0)
            self.assertEqual(y.boxes[9, 0, 0], 1e4)

    def test_alignment_and_inverse(self):
        xy = np.column_stack([np.arange(100) * 0.5, np.zeros(100)])
        truth = local_truth(xy, 8, [3.5, 0.0, 0.0])
        self.assertAlmostEqual(float(truth[0, 0]), 0.5)
        self.assertEqual(len(truth), 64)
        with self.assertRaises(ValueError):
            local_truth(xy, 8, [4.0, 0.0, 0.0])
        hist = torch.zeros(1, 20, 3)
        hist[0, :, 0] = torch.arange(-19, 1) * 0.5
        rot = torch.eye(3).view(1, 1, 3, 3).repeat(1, 20, 1, 1)
        space = UnicycleAccelCurvatureCourseActionSpace()
        actions, err = inverse(space, [hist, rot], truth[:40])
        self.assertEqual(actions.shape, (1, 64, 2))
        self.assertLess(err, 0.01)
        torch.testing.assert_close(
            actions[:, 39:].expand(-1, 25, -1), actions[:, 39:40].expand(-1, 25, -1)
        )

    def test_local_projection_and_tail_mask(self):
        cfg = settings()["loss"]
        native = torch.zeros(1, 64, 2)
        target = torch.ones_like(native) * 0.3
        v = torch.ones(10, 64, 2, requires_grad=True)
        val, u = denoising_loss(v, torch.zeros_like(v), native, target, 40, cfg)
        torch.testing.assert_close(u, torch.ones_like(native))
        val.backward()
        self.assertEqual(float(v.grad[:, 40:].abs().sum()), 0)
        self.assertAlmostEqual(float(v.grad[0, 0, 0] / v.grad[0, 25, 0]), 5)
        self.assertAlmostEqual(float(v.grad[0, 6, 0] / v.grad[0, 25, 0]), 2)
        self.assertEqual(float(tracking_loss(target[0], target[0], cfg)), 0.0)

    def test_safety_cap_and_gradient(self):
        cfg = settings()["loss"]
        ref = torch.tensor([[0.1, 0.8], [1.0, 0.8]], requires_grad=True)
        slack = torch.tensor([[0.1, 0.2], [0.3, 0.25]], requires_grad=True)
        loss = safety_loss(slack, ref, cfg)
        self.assertAlmostEqual(float(loss.detach()), 0.0375, places=6)
        loss.backward()
        self.assertIsNone(ref.grad)
        self.assertEqual(float(slack.grad[0, 0]), 0)
        self.assertLess(float(slack.grad[1, 0]), 0)

    def test_replay_anchors_native_instead_of_executed_future(self):
        class Identity:
            def action_to_traj(self, x, *history):
                return (x,)

        w = torch.tensor(0.0, requires_grad=True)
        model = SimpleNamespace(action_space=Identity())
        actor = SimpleNamespace(batch_velocity=lambda m, d, x, t: x * 0 + w)
        p = SimpleNamespace(master=w, m=model, actor=actor)
        raw = dict(
            h=40,
            hist=[],
            native=torch.zeros(1, 64, 2),
            target=torch.zeros(1, 64, 2),
            xs=torch.zeros(10, 64, 2),
            vs=torch.zeros(10, 64, 2),
            truth=torch.ones(40, 2),
        )
        with (
            patch("rc102.loss.context", return_value={}),
            patch("rc102.loss.clearance_pair", return_value=None),
        ):

            def value(group, phase="long"):
                return objective(p, raw, group, None, phase, settings())[0]

            self.assertEqual(value("keep").item(), 0.0)
            self.assertGreater(value("tree").item(), 0.0)
            w.data.fill_(0.25)
            torch.testing.assert_close(value("risk"), value("keep") * 1.5)
            torch.testing.assert_close(value("regressed", "fast360"), value("keep") * 2)
            value("tree").backward()
            self.assertTrue(torch.isfinite(w.grad))


class SearchTests(unittest.TestCase):
    def test_strata_and_adaptive_budget(self):
        rows = {}
        for j, reason in enumerate(
            ["off_drivable", "contact_at_fault", "contact_not_at_fault", "goal_reached"]
        ):
            for i in range(12):
                rows[str(j * 12 + i)] = dict(
                    metrics=dict(success=j == 3),
                    termination=dict(reason=reason),
                    frames=dict(scored=i),
                )
        visits = select(rows)
        self.assertEqual(len(set(visits)), 24)
        self.assertTrue(all(rows[t]["metrics"]["success"] for t in visits[8:16]))
        self.assertEqual([budget(x) for x in range(9)], [8, 8, 8, 8, 16, 16, 32, 32, 64])
        self.assertTrue(torch.equal(proposal_noise(7, 1, "cpu"), proposal_noise(7, 1, "cpu")))
        bad = torch.ones(8, dtype=torch.bool)
        rep = torch.zeros_like(bad)
        rep[0] = True
        base = dict(target=torch.zeros(8, 64, 2), dest=list(range(8)))
        y = augment(base, bad, rep, None, [torch.ones(64, 2)], 1)
        self.assertEqual(y["dest"][0], 0)
        self.assertEqual(float(y["target"][0].sum()), 0.0)
        self.assertEqual(y["dest"][1:], [-1] * 7)
        self.assertEqual(float(base["target"].sum()), 0.0)

    def test_entry_and_cooperation(self):
        self.assertEqual(starts(87), [53, 8])
        self.assertEqual(starts(18), [8])
        choices, order = branches(53, dict(reason="deadlock", end=201, contacts=0))
        self.assertEqual(order, ["S", "long", "delay"])
        self.assertEqual(choices["S"], [(53, "S"), (133, "P")])
        self.assertTrue(same_actions([(53, "S"), (128, "S")], choices["long"]))
        self.assertFalse(same_actions([(53, "S"), (133, "P")], choices["long"]))
        self.assertEqual(
            branches(8, dict(reason="contact_at_fault", end=19, contacts=1))[1][0], "R"
        )
        with self.assertRaises(ValueError):
            hints([[0, "D"], [4, "P"]])
        self.assertEqual(
            keep_frames(
                dict(
                    predictions=[dict(frame=f, is_warmup=False) for f in [8, 13, 18]],
                    executed=[None] * 54,
                ),
                {},
            ),
            [8, 13],
        )

    def test_quality_gates(self):
        r = dict(
            success=True,
            contacts=0,
            ds=100.0,
            reason="goal_reached",
            steps=48,
            comfort=0.8,
            fallbacks=[],
            schedule=[[8, "P"]],
        )
        self.assertTrue(quality(r, 8))
        for k, v in [
            ("success", False),
            ("ds", 79.9),
            ("comfort", 0.79),
            ("steps", 47),
            ("contacts", 1),
            ("fallbacks", [8]),
        ]:
            self.assertFalse(quality(dict(r, **{k: v}), 8))
        self.assertTrue(quality(dict(r, comfort=0.7), 8, dict(pdm_only=True, before=20.0)))


if __name__ == "__main__":
    unittest.main()
