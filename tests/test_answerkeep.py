# SPDX-License-Identifier: AGPL-3.0-only
"""Kept model answers (answerkeep.py), with a fake client: no call is ever made.

    python -m unittest discover -s tests -t tests -p test_answerkeep.py   (from the repository's top)
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from palimpsest import answerkeep as A

MODEL = "claude-haiku-5-5"


class Fake:
    """A client that counts its calls and answers with a fixed usage."""
    def __init__(self, usage=None):
        self.calls = 0
        self.usage = usage or {"input_tokens": 1500, "output_tokens": 200}

    def __call__(self):
        self.calls += 1
        return {"regions": [{"cls": "dialogue", "box": [0, 0, 10, 10], "framed": True}]}, self.usage


class Kept(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.dir.name)
        self.frame = np.zeros((224, 256, 3), np.uint8)

    def tearDown(self):
        self.dir.cleanup()

    def test_twice_costs_nothing(self):
        keep, fake = A.Keep(self.folder, budget=0.01), Fake()
        most = keep.dearest(MODEL, 1500, 4000)
        a = keep.ask(self.frame, MODEL, "prompt", fake, most)
        b = keep.ask(self.frame.copy(), MODEL, "prompt", fake, most)
        self.assertEqual(a, b)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(keep.stats, {"kept": 1, "asked": 1, "refused": 0})
        self.assertAlmostEqual(keep.spent, (1500 * 0.10 + 200 * 0.50) / 1e6)
        ledger = keep.ledger()
        self.assertEqual(len(ledger["calls"]), 1)
        self.assertAlmostEqual(ledger["total"], keep.spent, places=6)
        record = keep.kept(self.frame, MODEL, "prompt")
        self.assertEqual(record["usage"], fake.usage)
        self.assertEqual(record["model"], MODEL)

    def test_keyed_by_frame_model_and_prompt(self):
        keep, fake = A.Keep(self.folder, budget=1.0), Fake()
        other = self.frame.copy()
        other[0, 0] = 1
        for frame, model, prompt in ((self.frame, MODEL, "p"), (other, MODEL, "p"), (self.frame, "claude-sonnet-5-5", "p"),
                                     (self.frame, MODEL, "p2"), (self.frame, MODEL, {"text": "p"})):
            keep.ask(frame, model, prompt, fake, 0.1)
        self.assertEqual(fake.calls, 5)
        self.assertEqual(len(list(self.folder.rglob("*.json"))), 6)  # five answers and the ledger

    def test_replay_makes_no_call(self):
        A.Keep(self.folder, budget=1.0).ask(self.frame, MODEL, "p", Fake(), 0.1)
        bench, fake = A.Keep(self.folder, replay=True), Fake()
        self.assertTrue(bench.ask(self.frame, MODEL, "p", fake, 0.1))
        with self.assertRaises(A.NotKept):
            bench.ask(self.frame, MODEL, "another prompt", fake, 0.1)
        self.assertEqual(fake.calls, 0)

    def test_budget_refuses_before_calling(self):
        keep, fake = A.Keep(self.folder, budget=0.0005), Fake()
        most = keep.dearest(MODEL, 1500, 800)  # 0.00055
        with self.assertRaises(A.OverBudget) as e:
            keep.ask(self.frame, MODEL, "p", fake, most)
        self.assertIn("refused", str(e.exception))
        self.assertEqual(fake.calls, 0)
        self.assertEqual(keep.stats["refused"], 1)
        keep = A.Keep(self.folder, budget=0.0006)
        keep.ask(self.frame, MODEL, "p", fake, most)  # within it
        with self.assertRaises(A.OverBudget):  # the next could pass it
            keep.ask(self.frame + 1, MODEL, "p", fake, most)
        self.assertEqual(fake.calls, 1)
        self.assertFalse((self.folder / "ledger.json").read_text() == "")
        self.assertEqual(len(json.loads((self.folder / "ledger.json").read_text())["calls"]), 1)

    def test_unknown_model_is_refused(self):
        with self.assertRaises(A.OverBudget):
            A.Keep(self.folder, budget=10).ask(self.frame, "some-model", "p", Fake(), 0.0)


if __name__ == "__main__":
    unittest.main()
