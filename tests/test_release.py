"""Tests for the public configuration, scene discovery and native evaluation loader."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from common import CFG, put, sha
from evaluate import install_head
from rcsd_online import BLOCKS_PER_SWEEP, N, rate, roster


class ReleaseTests(unittest.TestCase):
    def test_original_schedule(self):
        self.assertEqual((N, BLOCKS_PER_SWEEP, CFG["world"] * CFG["lanes"]), (60, 20, 16))
        self.assertEqual((CFG["passes"], CFG["batch"], CFG["group"]), (10, 16, 8))
        self.assertAlmostEqual(rate(0), 1e-5 / 3)
        self.assertAlmostEqual(rate(2), 1e-5)
        self.assertAlmostEqual(rate(59), 1e-6)

    def test_roster_uses_complete_bundles(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NAVSAFE_DATA_ROOT=tmp):
            for n in (2, 1, 0):
                folder = Path(tmp) / "full_test" / str(n)
                folder.mkdir(parents=True)
                if n:
                    (folder / "manifest.json").touch()
            with self.assertRaises(ValueError):
                roster()
            with patch.dict(CFG, scenes=2):
                self.assertEqual(roster(), ["1", "2"])

    def test_native_head_and_digest(self):
        model = SimpleNamespace(expert=torch.nn.Linear(2, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edge_0040.pt"
            state = torch.nn.Linear(2, 3).state_dict()
            torch.save(state, path)
            digest = sha(path)
            put(path.with_suffix(".json"), {"sha256": digest})
            self.assertEqual(install_head(model, path), digest)
            self.assertTrue(torch.equal(model.expert.weight, state["weight"]))
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "digest"):
                install_head(model, path)
