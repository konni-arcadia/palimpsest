# SPDX-License-Identifier: AGPL-3.0-only
"""The `both` provider (regions_both.py) with fakes: no model call, no weights needed.

    python -m unittest discover -s tests -t tests -p test_both.py   (from the repository's top)
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from palimpsest import answerkeep
from palimpsest import regions as R
from palimpsest import regionsource
from palimpsest import regions_both as B
from palimpsest import regions_taught as T

ROOT = Path(__file__).resolve().parents[1]
W, H = 256, 224


class Fixed(regionsource.Provider):
    """Answers the regions it is given (None for nothing), counts its calls."""

    def __init__(self, regions=None, source="fake"):
        self.given, self.source, self.calls, self.on_error, self.closed = regions, source, 0, None, False

    def regions(self, frame, game=None, memory=None):
        self.calls += 1
        if self.given is None:
            return None
        return R.screen((W, H), [R.region(r, c, True, 0.9, self.source) for r, c in self.given], self.source, ms=1.0)

    def close(self):
        self.closed = True


FRAME = np.zeros((H, W, 3), np.uint8)
DIALOGUE = [8, 150, 248, 216]


class Mix(unittest.TestCase):
    def test_known_kind_taught_wins(self):
        taught = Fixed([(DIALOGUE, "dialogue")], "taught")
        det = Fixed([(DIALOGUE, "menu_list"), ([10, 10, 60, 30], "panel")], "detector")
        got = B.Both(taught=taught, detector=det).regions(FRAME, "game", None)
        R.check(got)
        self.assertEqual(got["source"], "both")
        self.assertEqual([(r["cls"], r["source"]) for r in got["regions"]], [("dialogue", "taught")])
        self.assertEqual(det.calls, 0)  # the detector is not run on a known kind

    def test_first_sight_detector_with_class(self):
        det = Fixed([(DIALOGUE, "menu_list")], "detector")
        p = B.Both(taught=Fixed(None), detector=det, kind="class")
        got = p.regions(FRAME, "game", None)  # the class kept
        self.assertEqual([(r["cls"], r["source"]) for r in got["regions"]], [("menu_list", "detector")])
        self.assertNotIn("kind_from", got["regions"][0])
        self.assertEqual(p.stats, {"taught": 0, "detector": 1, "none": 0})

    def test_first_sight_box_only(self):
        det = Fixed([(DIALOGUE, "menu_list")], "detector")
        got = B.Both(taught=Fixed(None), detector=det).regions(FRAME, "game", None)  # the default: box only
        self.assertEqual(got["regions"][0]["kind_from"], "lines")
        # Its kind is then decided from its lines: three long lines are running text ...
        long = [{"index": i, "box": [20, 160 + 12 * i, 200, 8]} for i in range(3)]
        [w] = R.windows_for(got["regions"], long)
        self.assertEqual(w["role"], "dialogue")
        self.assertIn("slots", w)
        # ... three short ones a list, written cell by cell.
        short = [{"index": i, "box": [20, 160 + 12 * i, 40, 8]} for i in range(3)]
        [w] = R.windows_for(got["regions"], short)
        self.assertEqual(w["role"], "menu")

    def test_nothing_found_is_rules(self):
        p = B.Both(taught=Fixed(None), detector=Fixed(None))
        self.assertIsNone(p.regions(FRAME, "game", None))
        self.assertEqual(p.stats["none"], 1)

    def test_taught_without_windows_falls_back(self):
        taught = Fixed([([200, 4, 240, 14], "label_keep")], "taught")  # an answer with no window
        det = Fixed([(DIALOGUE, "dialogue")], "detector")
        got = B.Both(taught=taught, detector=det).regions(FRAME, "game", None)
        self.assertEqual([r["source"] for r in got["regions"]], ["detector"])

    def test_detector_keep_marks_not_given(self):
        det = Fixed([(DIALOGUE, "dialogue"), ([200, 4, 240, 14], "label_keep")], "detector")
        got = B.Both(taught=Fixed(None), detector=det).regions(FRAME, "game", None)
        self.assertEqual([r["cls"] for r in got["regions"]], ["dialogue"])

    def test_errors_and_close(self):
        taught, det = Fixed(None), Fixed(None)
        p = B.Both(taught=taught, detector=det)
        told = []
        p.on_error = told.append
        taught.on_error(RuntimeError("over budget"))
        self.assertEqual([str(e) for e in told], ["over budget"])
        p.close()
        self.assertTrue(taught.closed and det.closed)

    def test_bad_kind(self):
        with self.assertRaises(ValueError):
            B.Both(taught=Fixed(None), detector=Fixed(None), kind="colour")

    def test_registry_and_signature(self):
        import inspect
        self.assertIn("both", regionsource.names())
        self.assertEqual(inspect.signature(B.Both.regions), inspect.signature(regionsource.Provider.regions))
        try:
            self.assertEqual(regionsource.get("both", replay=True).name, "both")
        except regionsource.NotBuilt:
            pass  # no weights on this machine: refused when made, never another error


class InPlay(unittest.TestCase):
    """With the real taught provider and its fake client:
    the first sight is the detector's, the next sights of the kind the taught windows."""

    def test_first_then_second_sight(self):
        if not (Path(__file__).resolve().parents[1] / "spikes" / "region-taught").is_dir():
            self.skipTest("a measure kept in a private spike")
        sys.path.insert(0, str(ROOT / "spikes" / "region-taught"))
        import test_taught as TT
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fake = TT.FakeClient([TT.answer_for()])
            taught = T.Taught(keep=answerkeep.Keep(d / "answers", budget=0.05), client=fake, wait=True, ask="flat", model="claude-haiku-5-5")
            det = Fixed([([6, 148, 250, 218], "menu_list")], "detector")
            p = B.Both(taught=taught, detector=det)
            first = p.regions(TT.screen(1), "game", d / "seed")
            self.assertEqual([(r["cls"], r["source"], r["kind_from"]) for r in first["regions"]],
                             [("menu_list", "detector", "lines")])
            self.assertEqual(fake.calls, 1)  # the teaching started on the first sight
            second = p.regions(TT.screen(2), "game", d / "seed")  # another text, another scene
            self.assertEqual([(r["cls"], r["rect"], r["source"]) for r in second["regions"]],
                             [("dialogue", [8.0, 150.0, 248.0, 216.0], "taught")])
            self.assertEqual(det.calls, 1)
            self.assertEqual(fake.calls, 1)
            self.assertTrue((d / "seed" / T.FILE).exists())  # what to remove to forget


class Markup(unittest.TestCase):
    """With the markup question both answers a screen's document, a known kind's or the detector's."""

    class Doc(Fixed):
        asks = "markup"

        def regions(self, frame, game=None, memory=None):
            self.calls += 1
            if self.given is None:
                return None
            from palimpsest import screendoc as D
            rows = [D.row([16, 160, 240, 170], [([16, 160, 100, 170], "text")])]
            return D.document((W, H), [D.window("w1", "menu_list", DIALOGUE, True, 0.9, "taught", rows=rows)], "taught")

    def test_known_kind_is_a_document(self):
        det = Fixed([(DIALOGUE, "menu_list")], "detector")
        got = B.Both(taught=self.Doc([1]), detector=det).regions(FRAME, "game", None)
        self.assertEqual((got["version"], got["source"], len(got["windows"][0]["rows"])), (2, "both", 1))
        self.assertEqual(det.calls, 0)

    def test_first_sight_is_the_detectors_as_a_document(self):
        det = Fixed([(DIALOGUE, "dialogue")], "detector")
        got = B.Both(taught=self.Doc(None), detector=det).regions(FRAME, "game", None)
        self.assertEqual(got["version"], 2)
        [w] = got["windows"]
        self.assertEqual((w["source"], w["more"]["kind_from"], "rows" in w), ("detector", "lines", False))


if __name__ == "__main__":
    unittest.main()
