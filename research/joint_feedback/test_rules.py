"""Synthetic boundary checks plus a read-only calculation on published G tables."""
import copy
import unittest
from collections import Counter

import rules


def effect(ds=1, success=1, strict=0, fault=0):
    row = dict(ds=ds, success=success, strict=strict, fault=fault)
    return dict(mean=row.copy(), orders={o: row.copy() for o in rules.ORDERS},
                interval=[.01, 2.], delete_one=[.001, 2.])


class RulesTest(unittest.TestCase):
    def test_public_preview(self):
        p = rules.preview()
        self.assertEqual((p["M"], p["S"], p["R"]), (46, 29, 5))
        self.assertEqual(p["original_decision_bounds"], [287, 330])
        self.assertEqual(p["nominal_opportunities"], {10: 46, 20: 46})
        self.assertEqual(p["raw_first_failures_expected"], 33)

    def test_matching(self):
        self.assertEqual(rules.short_ticks(8, 1, {8}), (8,))
        self.assertEqual(rules.short_ticks(8, 3, {8, 13, 18}), (8, 13, 18))
        with self.assertRaises(ValueError):
            rules.short_ticks(8, 3, {8, 13, 23})
        self.assertEqual(rules.clocks(8, 48, {18, 23, 28, 38}),
                         [(18, (18, 23, 28)), (28, (28, 38))])
        self.assertEqual(rules.clocks(8, 37, {18}), [])

    def test_no_original_decision_dropped(self):
        seq = list("abacabababababa") + ["a"] * 14
        plan = rules.joint_slots(seq, 3)
        kept = [x for x, i in zip(seq, plan) if i is None]
        self.assertEqual(set(kept), set(seq))
        k = [x for x in plan if x is not None]
        self.assertEqual(k, [i % 3 for i in range(sum(n // 4 for n in Counter(seq).values()))])
        self.assertLessEqual(len(k) / len(seq), .25)
        with self.assertRaises(ValueError):
            rules.joint_slots(["a", "b", "c"], 1)

    def test_novelty_requires_two_changes(self):
        z = [0.] * 5
        a = [.02] * 5
        self.assertFalse(rules.novelty(.15, 0, 0, z, z, z)[2])
        self.assertFalse(rules.novelty(0, 0, 0, a, z, z)[2])
        self.assertTrue(rules.novelty(.10, 0, 0, a, z, z)[2])
        with self.assertRaises(ValueError):
            rules.novelty(.10, 0, 0, a[:-1], z, z)

    def test_no_pooling(self):
        old = dict(enumerate("aaabb"))
        new = dict(enumerate("aabbcd"))
        self.assertFalse(rules.confirmed(old, old))
        self.assertFalse(rules.confirmed(new, [0, 1, 2, 3]))
        self.assertEqual(rules.route(new, [0, 2, 3, 4], {}), "feedback")
        self.assertEqual(rules.route(new, [0, 2, 4], new), "single_diagnostic")
        self.assertEqual(rules.route({}, [], {}), "compression_only")
        with self.assertRaises(ValueError):
            rules.route(new, [42], new)

    def test_maximum_and_alias_free_budget(self):
        for tag, heads, episodes in (("compression_only", 2, 1680),
                                     ("single_diagnostic", 6, 2800), ("feedback", 6, 2800)):
            b = rules.budget(tag)
            self.assertEqual((b["heads"], b["updates"], b["episodes"]),
                             (heads, heads * 3000, episodes))

    def test_separate_risk_veto(self):
        z = {k: effect() for k in ["full", "U", "K", "target"]}
        base = rules.decision(z)
        self.assertTrue(base["local"] and base["use"] and not base["veto"])
        for key in z:
            a = copy.deepcopy(z)
            a[key]["mean"]["fault"] = .5
            self.assertTrue(rules.decision(a)["veto"])
        z["K"]["orders"][rules.ORDERS[0]]["success"] = -1
        self.assertTrue(rules.decision(z)["k_risk"])
        z["U"]["orders"][rules.ORDERS[0]]["success"] = -1
        self.assertFalse(rules.decision(z)["use"])
        self.assertTrue(rules.decision(z)["veto"])

    def test_strict_boundary(self):
        for field in ("interval", "delete_one"):
            a = effect()
            a[field][0] = 0
            self.assertFalse(rules.stable(a))
        self.assertFalse(rules.local(effect(success=0)))


if __name__ == "__main__":
    unittest.main()
