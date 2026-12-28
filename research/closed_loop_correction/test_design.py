"""Design-only checks, no dispatch and no model dependency."""
import unittest

import design


class DesignTest(unittest.TestCase):
    def test_existing_panel(self):
        panel, meta = design.anchors()
        self.assertEqual([meta[k] for k in ("total", "sources", "K", "M", "M_sources", "branches", "earlier")],
                         [280, 43, 221, 46, 23, 562, 28])
        self.assertEqual(len({r["case"] for r in panel}), 46)
        self.assertTrue(all(r["x"] != r["y"] for r in panel))

    def test_first_grid(self):
        self.assertEqual(design.first_menu(8), ((8, 5), (23, 5), (8, 15), (23, 15)))
        self.assertEqual(design.first_menu(23)[1], (8, 5))
        with self.assertRaises(ValueError):
            design.first_menu(10)

    def test_second_clock(self):
        self.assertEqual(design.second_times(13, 37), ())
        self.assertEqual(design.second_times(13, 38), (18,))
        self.assertEqual(design.second_times(13, 60), (38, 23))
        for end in range(13, 150):
            ts = design.second_times(13, end)
            self.assertEqual(ts, tuple(sorted(set(ts), reverse=True)))
            self.assertTrue(all(t >= 18 and t + 20 <= end and (t - 8) % 5 == 0 for t in ts))

    def test_validation(self):
        p = dict(enumerate("aabbcd"))
        self.assertTrue(design.replicated(p, [0, 2, 4, 5]))
        self.assertFalse(design.replicated(p, [0, 1, 2, 3]))
        self.assertFalse(design.replicated(p, [0, 2, 4, 4]))
        self.assertFalse(design.covered(dict(enumerate("aaabbbccc"))))
        with self.assertRaises(ValueError):
            design.replicated(p, [6])

    def test_dagger_coverage(self):
        p = dict(enumerate("aabbcdefg"))
        self.assertTrue(design.b_covered(p, range(6)))
        self.assertFalse(design.b_covered(p, range(5)))
        p[9] = "h"
        self.assertFalse(design.b_covered(p, range(6)))
        with self.assertRaises(ValueError):
            design.b_covered(p, [10])

    def test_routes(self):
        self.assertEqual(design.route(True, True, True), "repeat_b")
        self.assertEqual(design.route(True, False, False), "repeat")
        self.assertEqual(design.route(False, True, False), "single")
        self.assertEqual(design.route(False, False, False), "stop")
        for key, heads, count in (("repeat_b", 6, 2240), ("repeat", 4, 1680),
                                  ("single", 2, 1120), ("stop", 0, 0)):
            b = design.train_budget(key)
            self.assertEqual((b["new_heads"], b["updates"], b["episodes"]),
                             (heads, 3000 * heads, count))


if __name__ == "__main__":
    unittest.main()
