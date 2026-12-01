# SPDX-License-Identifier: AGPL-3.0-only
"""The regions' format, the providers and the hook at stage 3 (regions.py, regionsource.py,
Pipeline.group with regions).

    python -m unittest discover -s tests -t tests -p test_regions.py   (from the repository's top)
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from palimpsest import regions as R
from palimpsest import regionsource

ROOT = Path(__file__).resolve().parents[1]


def line(i, x, y, w=40, h=8, text="あいう"):
    return {"index": i, "box": [x, y, w, h], "meiki": text, "paddle": text, "vision": text, "chars": []}


class Format(unittest.TestCase):
    def test_round_trip(self):
        s = R.screen((256, 224), [R.region([8, 150, 248, 216], "dialogue", True, 0.9, "detector"),
                                  R.region([10, 10, 40, 20], "label_keep", source="detector")], "detector", ms=12.345)
        with tempfile.TemporaryDirectory() as d:
            R.write(Path(d) / "s.json", s)
            back = R.read(Path(d) / "s.json")
        self.assertEqual(back, s)
        self.assertEqual(back["ms"], 12.35)
        self.assertEqual([r["cls"] for r in R.windows(back)], ["dialogue"])
        self.assertEqual([r["cls"] for r in R.left(back)], ["label_keep"])

    def test_validation(self):
        good = R.screen((100, 100), [R.region([0, 0, 10, 10], "panel")], "rules")
        for bad, why in [
            (dict(good, version=2), "version"),
            (dict(good, size=[100]), "size"),
            (dict(good, regions=[dict(good["regions"][0], cls="window")]), "class"),
            (dict(good, regions=[dict(good["regions"][0], rect=[5, 5, 5, 9])]), "empty"),
            (dict(good, regions=[dict(good["regions"][0], rect=[0, 0, 101, 10])]), "outside"),
            (dict(good, regions=[dict(good["regions"][0], confidence=1.5)]), "confidence"),
            (dict(good, regions=[dict(good["regions"][0], framed="yes")]), "framed"),
            (dict(good, source=""), "source"),
        ]:
            with self.subTest(why), self.assertRaises(ValueError):
                R.check(bad)
        with self.assertRaises(ValueError):
            R.loads('{"version": 1}')

    def test_vocabularies(self):
        if not (Path(__file__).resolve().parents[1] / "spikes" / "region-labels").is_dir():
            self.skipTest("a measure kept in a private spike")
        self.assertEqual(R.cls_of("item-list", "layout"), "menu_list")
        self.assertEqual(R.cls_of("name-plate", "layout"), "name_plate")
        self.assertIsNone(R.cls_of("other", "layout"))
        self.assertEqual(R.cls_of("narration", "annotation"), "dialogue")
        self.assertEqual(R.cls_of("hud", "annotation"), "panel")
        self.assertIsNone(R.cls_of("scene", "annotation"))
        self.assertEqual(R.cls_of("label_keep", "step1"), "label_keep")
        with self.assertRaises(KeyError):
            R.cls_of("sprite", "layout")
        # The yardstick of step 1 has the same classes.
        spec = __import__("importlib.util").util.spec_from_file_location(
            "region_yardstick", ROOT / "spikes" / "region-labels" / "regions.py")
        y = __import__("importlib.util").util.module_from_spec(spec)
        spec.loader.exec_module(y)
        self.assertEqual(tuple(y.CLASSES), R.CLASSES)
        self.assertEqual({k: v for k, v in y.ROLE.items()}, R.VOCABULARIES["layout"])


class Windows(unittest.TestCase):
    def test_room_keeps_the_margins(self):
        lines = [line(0, 20, 160), line(1, 20, 172, 60)]
        regions = [R.region([8, 150, 248, 216], "dialogue", True)]
        [w] = R.windows_for(regions, lines)
        s = w["slots"][0]
        self.assertEqual(w["frame"], [8, 150, 248, 216])
        self.assertEqual(w["role"], "dialogue")
        self.assertEqual(s["rect"], [20, 160, 236, 206])  # from the text's start, the same margins on the far sides
        self.assertEqual(s["align"], "left")
        self.assertIsNone(s["lines"])

    def test_plate_and_empty_window(self):
        lines = [line(0, 12, 140, 30, 8)]
        regions = [R.region([8, 150, 248, 216], "dialogue", True), R.region([10, 138, 44, 150], "name_plate", True)]
        ws = R.windows_for(regions, lines)
        self.assertEqual(len(ws), 1)  # the dialogue box has no line in it
        self.assertEqual(ws[0]["slots"][0]["role"], "tag")
        self.assertEqual(ws[0]["slots"][0]["align"], "center")
        self.assertEqual(ws[0]["slots"][0]["rect"], [10, 138, 44, 150])
        left = R.windows_for([R.region([0, 138, 80, 150], "name_plate", True)], [line(0, 3, 140, 25, 8)])
        self.assertEqual(left[0]["slots"][0]["align"], "left")
        self.assertEqual(left[0]["slots"][0]["rect"][0], 3)

    def test_centred_caption_and_kept_lines(self):
        lines = [line(0, 100, 50, 56), line(1, 20, 10, 20)]
        regions = [R.region([60, 40, 196, 70], "caption"), R.region([18, 8, 44, 20], "label_keep")]
        self.assertEqual(R.windows_for(regions, lines)[0]["slots"][0]["align"], "center")
        self.assertEqual(R.kept_lines(regions, lines), {1})


class Decided(unittest.TestCase):
    def test_rules_decision_in_the_format(self):
        info = [{"block": 0, "role": "box", "region": [10, 150, 200, 180], "box": [4, 146, 250, 220], "fits": True},
                {"block": 1, "role": "box", "region": [10, 10, 60, 20], "box": None, "fits": True},
                {"block": 2, "role": "box", "region": [70, 10, 90, 20], "box": None},  # not written
                {"block": 2001, "role": "box", "region": [100, 30, 140, 40], "cell": 5, "fits": True},
                {"block": 2002, "role": "box", "region": [100, 42, 150, 52], "cell": 5, "fits": True}]
        groups = [{"block": 0, "lines": [0]}, {"block": 1, "lines": [1]}, {"block": 5, "lines": [2, 3]}]
        lines = [line(0, 12, 152), line(1, 12, 12), line(2, 100, 30), line(3, 100, 42), line(4, 220, 4, 20, 8, "HP")]
        s = R.decided(info, groups, [], lines, (256, 224), 2000, 1000)
        got = sorted((r["cls"], r["rect"], r["framed"]) for r in s["regions"])
        self.assertEqual(got, [("dialogue", [4.0, 146.0, 250.0, 220.0], True),
                               ("dialogue", [10.0, 10.0, 60.0, 20.0], False),
                               ("label_keep", [220.0, 4.0, 240.0, 12.0], False),
                               ("menu_list", [100.0, 30.0, 150.0, 52.0], False)])
        self.assertEqual(s["source"], "rules")


class Providers(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(regionsource.get().name, "rules")
        self.assertIsNone(regionsource.get("rules").regions(np.zeros((8, 8, 3), np.uint8)))
        for name in ("detector", "taught"):
            # A slot gives a provider of its name once built, and NotBuilt (saying what is
            # missing: weights, a key) when it cannot work; never another error.
            with self.subTest(name):
                try:
                    self.assertEqual(regionsource.get(name).name, name)
                except regionsource.NotBuilt:
                    pass
        with self.assertRaises(ValueError):
            regionsource.get("oracle")

    def test_register(self):
        class Fixed(regionsource.Provider):
            def regions(self, frame, game=None, memory=None):
                return R.screen((frame.shape[1], frame.shape[0]), [], "fixed")
        regionsource.register("fixed-test", Fixed)
        try:
            self.assertEqual(regionsource.get("fixed-test").name, "fixed-test")
        finally:
            regionsource.PROVIDERS.pop("fixed-test")

    def test_signatures(self):
        """The two empty slots keep the interface's signature."""
        import inspect
        from palimpsest import regions_detector
        from palimpsest import regions_taught
        want = inspect.signature(regionsource.Provider.regions)
        for cls in (regions_detector.Detector, regions_taught.Taught):
            self.assertEqual(inspect.signature(cls.regions), want)
            self.assertTrue(issubclass(cls, regionsource.Provider))


class Hook(unittest.TestCase):
    """Pipeline.group with a provider's regions (no OCR, no frame: the static grouping)."""

    @classmethod
    def setUpClass(cls):
        from palimpsest import pipeline
        cls.pipeline = pipeline

    def lines(self):
        return [line(0, 20, 160, 120), line(1, 20, 172, 100), line(2, 20, 184, 80),  # a dialogue box
                line(3, 200, 8, 30, 8, "ＨＰ１２")]  # a status label, Japanese full-width letters

    def test_without_regions_nothing_changes(self):
        a = self.pipeline.Pipeline.group(self.lines(), japanese=False)
        b = self.pipeline.Pipeline.group(self.lines(), japanese=False, regions=None, seen=[])
        self.assertEqual(a, b)

    def test_regions_give_window_room_and_kind(self):
        regions = R.screen((256, 224), [R.region([8, 150, 248, 216], "dialogue", True, source="truth"),
                                        R.region([196, 4, 240, 20], "label_keep", source="truth")], "truth")
        seen = []
        groups = self.pipeline.Pipeline.group(self.lines(), japanese=False, regions=regions, seen=seen)
        self.assertEqual(len(groups), 1)  # the label is left as drawn
        g = groups[0]
        self.assertEqual(g["lines"], [0, 1, 2])
        self.assertEqual(g["slot"]["kind"], "dialogue")
        self.assertEqual(g["slot"]["rect"], [20, 160, 236, 206])
        self.assertEqual([w["frame"] for w in seen], [[8, 150, 248, 216]])

    def test_menu_has_no_slot(self):
        regions = R.screen((256, 224), [R.region([8, 150, 248, 216], "menu_list", True)], "truth")
        [g] = self.pipeline.Pipeline.group(self.lines()[:3], japanese=False, regions=regions)
        self.assertNotIn("slot", g)  # a menu is written cell by cell (templates.apply), kept whole
        self.assertTrue(g["window"].startswith("regions:menu_list@"))


class Truth(unittest.TestCase):
    def test_truth_provider(self):
        if not (Path(__file__).resolve().parents[1] / "spikes" / "regression-bench").is_dir():
            self.skipTest("a measure kept in a private spike")
        sys.path.insert(0, str(ROOT / "spikes" / "regression-bench"))
        import region_truth
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "layout-bench" / "truth").mkdir(parents=True)
            (d / "layout-bench" / "screens" / "fc" / "g").mkdir(parents=True)
            frame = np.zeros((24, 32, 3), np.uint8)
            frame[2:5, 2:5] = 255
            from PIL import Image
            Image.fromarray(frame).save(d / "layout-bench" / "screens" / "fc" / "g" / "000.png")
            (d / "layout-bench" / "truth" / "fc__g.json").write_text(json.dumps({"screens": {"000.png": {"boxes": [
                {"rect": [1, 1, 20, 10], "role": "item-list", "drawn": True},
                {"rect": [0, 12, 40, 30], "role": "other", "drawn": False}]}}}))
            p = region_truth.Truth(data=d)
            got = p.regions(frame)
            self.assertEqual([(r["cls"], r["rect"], r["framed"]) for r in got["regions"]],
                             [("menu_list", [1.0, 1.0, 20.0, 10.0], True), ("panel", [0.0, 12.0, 32.0, 24.0], False)])
            self.assertIsNone(p.regions(np.zeros((24, 32, 3), np.uint8)))


if __name__ == "__main__":
    unittest.main()
