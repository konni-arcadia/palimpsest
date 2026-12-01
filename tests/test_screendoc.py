# SPDX-License-Identifier: AGPL-3.0-only
"""The screen's document (screendoc.py): the two forms and their round
trip, the validation, version 1 read as a document and back, a model's markup read leniently,
and the measures on made-up lines.

    python -m unittest discover -s tests -t tests -p test_screendoc.py   (from the repository's top)
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from palimpsest import regions as R
from palimpsest import screendoc as D


def sample():
    """A menu with rows (a cursor, an item, a figure), a name plate naming a dialogue, a submenu
    belonging to the menu, and a mark."""
    menu = D.window("w1", "menu_list", [8, 8, 120, 96], True, source="taught", rows=[
        D.row([16, 14, 112, 24], [([16, 14, 22, 24], "cursor"), ([24, 14, 80, 24], "text"), ([90, 14, 112, 24], "value")]),
        D.row([16, 26, 112, 36], [([24, 26, 80, 36], "name"), ([90, 26, 112, 36], "keep")])],
        style={"font-size": 8, "line-height": 12, "padding": [6, 8, 6, 8], "text-align": "left", "columns": [24, 90]})
    sub = D.window("w2", "menu_list", [100, 40, 160, 80], True, 0.8, "detector",
                   rows=[D.row([104, 44, 156, 54], [([104, 44, 156, 54], "text")])], of="w1")
    plate = D.window("w3", "name_plate", [8, 120, 60, 134], True, source="taught", text=[[12, 123, 56, 131]], **{"for": "w4"})
    talk = D.window("w4", "dialogue", [8, 136, 248, 216], True, source="taught", text=[[16, 144, 240, 208]],
                    style={"font-size": 12, "text-align": "center"})
    talk["more"] = {"snapped": [1, 2]}
    mark = {"rect": [200, 4, 250, 12], "cls": "label_keep", "framed": False, "confidence": 1.0, "source": "taught"}
    return D.document((256, 224), [menu, sub, plate, talk], "taught", [mark])


class Forms(unittest.TestCase):
    def test_json_round_trip(self):
        d = sample()
        with tempfile.TemporaryDirectory() as t:
            D.write(Path(t) / "d.json", d)
            self.assertEqual(D.read(Path(t) / "d.json"), d)
        self.assertEqual(D.loads(D.dumps(d)), d)

    def test_markup_round_trip(self):
        d = sample()
        text = D.html(d)
        self.assertEqual(D.parse(text), d)
        self.assertEqual(D.html(D.parse(text)), text)  # the markup has one normal form
        self.assertIn('class="menu_list"', text)
        self.assertIn("font-size: 8px; line-height: 12px; padding: 6px 8px 6px 8px; text-align: left; columns: 24px 90px", text)
        self.assertIn('for="w4"', text)
        self.assertIn('of="w1"', text)
        self.assertIn('source="detector"', text)       # only where it differs from the screen's
        self.assertIn('confidence="0.8"', text)
        self.assertNotIn('confidence="1"', text)

    def test_no_text_kept(self):
        """A document never holds the screen's words: the markup's contents are placeholders."""
        d = sample()
        text = D.html(d).replace(D.PLACEHOLDER, "あいうえお")
        self.assertEqual(D.parse(text), d)
        self.assertNotIn("あ", D.dumps(D.parse(text)))

    def test_css_shorthands(self):
        self.assertEqual(D.style_from_text("padding: 4px"), {"padding": [4, 4, 4, 4]})
        self.assertEqual(D.style_from_text("padding: 4px 6px"), {"padding": [4, 6, 4, 6]})
        self.assertEqual(D.style_from_text("padding: 1px 2px 3px"), {"padding": [1, 2, 3, 2]})
        with self.assertRaises(ValueError):
            D.style_from_text("color: red")


class Validation(unittest.TestCase):
    def bad(self, change, why):
        d = copy.deepcopy(sample())
        change(d)
        with self.subTest(why), self.assertRaises(ValueError):
            D.check(d)

    def test_rejects(self):
        w = lambda d, k: d["windows"][k]  # noqa: E731
        self.bad(lambda d: d.update(version=1), "version")
        self.bad(lambda d: w(d, 0).update(role="window"), "role")
        self.bad(lambda d: w(d, 0).update(rect=[8, 8, 300, 96]), "outside the frame")
        self.bad(lambda d: w(d, 0).update(rect=[8, 8, 8, 96]), "empty")
        self.bad(lambda d: w(d, 1).update(id="w1"), "ids")
        self.bad(lambda d: w(d, 3).update(rows=[D.row([16, 150, 60, 160], [([16, 150, 60, 160], "text")])]), "text and rows")
        self.bad(lambda d: w(d, 0)["rows"][0]["cells"][0].update(role="icon"), "cell role")
        self.bad(lambda d: w(d, 0)["rows"][0]["cells"][0].update(rect=[200, 150, 210, 160]), "cell outside its row")
        self.bad(lambda d: w(d, 0)["rows"][0].update(rect=[150, 150, 250, 220]), "row outside its window")
        self.bad(lambda d: w(d, 0)["rows"][0].update(cells=[]), "empty row")
        self.bad(lambda d: w(d, 2).update({"for": "w9"}), "a link to nothing")
        self.bad(lambda d: w(d, 3).update({"for": "w1"}), "for from a dialogue")
        self.bad(lambda d: w(d, 0).update(of="w2"), "a loop of of")
        self.bad(lambda d: w(d, 0)["style"].update(color="red"), "unknown style")
        self.bad(lambda d: w(d, 0)["style"].update({"text-align": "justify"}), "align")
        self.bad(lambda d: w(d, 0)["style"].update(columns=[90, 24]), "columns in order")
        self.bad(lambda d: w(d, 0)["style"].update(padding=[1, 2]), "padding")
        self.bad(lambda d: w(d, 0)["style"].update({"font-size": 0}), "font-size")
        self.bad(lambda d: d["marks"][0].update(cls="dialogue"), "a mark's class")
        self.bad(lambda d: d.update(extra=1), "unknown key")
        with self.assertRaises(ValueError):
            D.parse(D.html(sample()).replace('class="cursor"', 'class="arrow"'))  # strict markup
        with self.assertRaises(ValueError):
            D.parse("<window></window>")


class VersionOne(unittest.TestCase):
    def test_v1_as_a_document_and_back(self):
        s = R.screen((256, 224), [R.region([10, 10, 40, 20], "label_keep", source="detector"),
                                  R.region([8, 150, 248, 216], "dialogue", True, 0.9, "detector", kind_from="lines"),
                                  R.region([8, 8, 100, 60], "menu_list", True, 1.0, "detector")], "detector", ms=3.2)
        d = D.from_regions(s)
        self.assertEqual([w["role"] for w in d["windows"]], ["dialogue", "menu_list"])
        self.assertEqual(d["windows"][0]["more"], {"kind_from": "lines"})
        self.assertEqual([m["cls"] for m in d["marks"]], ["label_keep"])
        back = D.to_regions(d)
        key = lambda r: json.dumps(r, sort_keys=True)  # noqa: E731
        self.assertEqual(sorted(map(key, back["regions"])), sorted(map(key, s["regions"])))
        self.assertEqual(back["ms"], 3.2)
        self.assertEqual(D.loads(R.dumps(s)), d)          # a version 1 file reads as a document
        self.assertEqual(D.parse(D.html(d)), d)

    def test_cells_left_as_drawn_reach_the_hook(self):
        back = D.to_regions(sample())
        kept = [r for r in back["regions"] if r.get("from") == "cell"]
        self.assertEqual(len(kept), 3)                    # the cursor, the figure, the kept label
        self.assertTrue(all(r["cls"] == "label_keep" for r in kept))
        lines = [{"index": 0, "box": [91, 15, 20, 8]}, {"index": 1, "box": [25, 15, 50, 8]}]
        self.assertEqual(R.kept_lines(back["regions"], lines), {0})


class ModelAnswers(unittest.TestCase):
    def test_lenient_reading(self):
        answer = """Here it is:
<screen width="768" height="672">
<window class="menu_list" rect="24 24 360 288" framed>
  <tr rect="48 42 336 72"><td class="text" rect="72 42 240 72">…</td><td class="figure" rect="270 42 336 72">12</td>
  <tr rect="48 78 336 108"><td class="text" rect="72 78 240 108">…</td></tr>
</window>
<window class="dialogue" rect="0 450 800 672"><p rect="30 470 740 650">…</p></window>
<window class="name_plate" rect="20 400 200 440" for="w9"></window>
<window class="balloon" rect="500 10 700 60"></window>
<mark class="label_keep" rect="400 10 460 40"></mark>
</screen>"""
        d, notes = D.parse(answer, strict=False, scale=1 / 3, size=(256, 224), source="claude-haiku-5-5")
        self.assertEqual([w["role"] for w in d["windows"]], ["menu_list", "dialogue", "name_plate", "panel"])
        self.assertEqual(len(d["windows"][0]["rows"]), 2)        # a <tr> closes the one before
        self.assertEqual(d["windows"][0]["rows"][0]["cells"][1]["role"], "text")  # an unknown role read as text
        self.assertEqual(d["windows"][0]["rect"], [8, 8, 120, 96])
        self.assertEqual(d["windows"][1]["rect"][2], 256)          # clipped to the frame
        self.assertNotIn("for", d["windows"][2])                   # a link to no window dropped
        self.assertTrue(any("figure" in n for n in notes) and any("for" in n for n in notes))
        self.assertEqual(D.parse(D.html(d)), d)

    def test_latin_places(self):
        # Stage 5's question (docgroup.content): what the Latin letters are, word, name or code.
        answer = """<screen width="768" height="672">
<window class="menu_list" rect="24 24 360 288" framed><tr rect="48 42 336 72"><td class="keep" rect="72 42 240 72"></td></tr></window>
<latin class="word" rect="72 42 240 72"></latin>
<latin class="name" rect="300 600 600 630"></latin>
<latin class="brand" rect="0 0 30 30"></latin>
</screen>"""
        d, notes = D.parse(answer, strict=False, scale=1 / 3, size=(256, 224), source="taught")
        self.assertEqual(d["latin"], [{"cls": "word", "rect": [24, 14, 80, 24]}, {"cls": "name", "rect": [100, 200, 200, 210]}])
        self.assertTrue(any("brand" in n for n in notes))
        self.assertEqual(D.parse(D.html(d)), d)
        self.assertEqual(D.scaled(d, 2, (512, 448))["latin"][0]["rect"], [48, 28, 160, 48])
        with self.assertRaises(ValueError):
            D.check(dict(d, latin=[{"cls": "word", "rect": [0, 0, 0, 0]}]))

    def test_the_question_asks_about_latin_letters(self):
        import numpy as np
        from palimpsest import regions_taught as T
        frame = np.zeros((224, 256, 3), np.uint8)
        self.assertEqual(T.markup_question(frame)[0]["prompt"], T.MARKUP)  # the default: v2
        T.ASK_LATIN = True
        self.addCleanup(setattr, T, "ASK_LATIN", False)
        self.assertEqual(T.markup_question(frame)[0]["variant"], "v3")
        self.assertIn("latin, inside or outside a window", T.markup_question(frame)[0]["prompt"])

    def test_the_question_carries_the_owners_rule(self):
        import numpy as np
        from palimpsest import regions_taught as T
        frame = np.zeros((224, 256, 3), np.uint8)
        T.ASK_RULE = True
        self.addCleanup(setattr, T, "ASK_RULE", False)
        q = T.markup_question(frame)[0]
        self.assertEqual((q["variant"], q["prompt"]), ("v4", T.MARKUP_RULE))
        self.assertIn("transcribe: kana", q["prompt"])
        answer = {"text": '<screen width="768" height="672"><window id="w1" class="menu_list" rect="24 24 360 288" framed>'
                          '<tr rect="48 42 336 72"><td class="transcribe" rect="48 42 336 72">…</td></tr></window></screen>',
                  "stop_reason": "end_turn"}
        doc = T.doc_of(answer, 3, 256, 224, variant="v4")
        self.assertEqual(doc["question"], "rule")
        self.assertEqual(doc["windows"][0]["rows"][0]["cells"][0]["role"], "transcribe")
        D.check(doc)
        self.assertNotIn("question", T.doc_of(answer, 3, 256, 224, variant="v2"))

    def test_an_answer_kept_under_the_older_question_still_answers(self):
        import numpy as np
        from palimpsest import regions_taught as T

        class Kept:
            def __init__(self):
                self.asked = []

            def kept(self, frame, model, prompt):
                self.asked.append(prompt["variant"])
                if prompt["variant"] != "v2":
                    return None
                return {"answer": {"text": '<screen width="768" height="672"></screen>', "stop_reason": "end_turn"}}
        T.ASK_RULE = True
        self.addCleanup(setattr, T, "ASK_RULE", False)
        t = T.Taught.__new__(T.Taught)
        t.asks, t.model, t.keep = "markup", T.MODEL, Kept()
        doc = t.answer_for(np.zeros((224, 256, 3), np.uint8))
        self.assertEqual(t.keep.asked, ["v4", "v2"])
        self.assertNotIn("question", doc)  # an older answer: stage 5 reads Latin letters without its word


class Measures(unittest.TestCase):
    def test_a_list(self):
        w = {"role": "menu_list", "rect": [8, 8, 128, 80], "rows": [
            {"rect": [16, 12 + 12 * k, 120, 22 + 12 * k],
             "cells": [{"rect": [16, 12 + 12 * k, 60, 22 + 12 * k], "role": "text"},
                       {"rect": [80, 12 + 12 * k, 120, 22 + 12 * k], "role": "value"}]} for k in range(4)]}
        lines = [{"box": [16, 12 + 12 * k, 40, 9], "glyph": 8} for k in range(4)] + \
                [{"box": [80, 12 + 12 * k, 30, 9], "glyph": 8} for k in range(4)]
        s = D.measure(w, lines)
        self.assertEqual(s["font-size"], 8)
        self.assertEqual(s["line-height"], 12)
        self.assertEqual(s["padding"], [4, 18, 80 - (48 + 9), 8])  # lines 12 to 57 down, 16 to 110 across
        self.assertEqual(s["text-align"], "left")
        self.assertEqual(s["columns"], [16, 80])
        D.check_style(s)

    def test_a_row_drawn_on_two_lines(self):
        """The pitch of a list whose items take two lines each (a move's name, its inputs) is the
        step from one item to the next, not from one line to the next."""
        w = {"role": "menu_list", "rect": [0, 0, 200, 100], "rows": [
            {"rect": [10, 4 + 24 * k, 190, 24 + 24 * k], "cells": [{"rect": [10, 4 + 24 * k, 190, 24 + 24 * k], "role": "name"}]}
            for k in range(4)]}
        lines = [{"box": [10, 4 + 24 * k, 80, 8]} for k in range(4)] + [{"box": [10, 14 + 24 * k, 40, 8]} for k in range(4)]
        self.assertEqual(D.measure(w, lines)["line-height"], 24)
        self.assertEqual(D.measure(dict(w, rows=[]), lines)["line-height"], 10)  # without rows: line to line

    def test_a_gap_is_no_pitch_and_centred_lines(self):
        w = {"role": "panel", "rect": [0, 0, 200, 120]}
        lines = [{"box": [10, 10, 60, 8]}, {"box": [10, 18, 60, 8]}, {"box": [10, 90, 60, 8]}]
        self.assertEqual(D.measure(w, lines)["line-height"], 8)       # not the median of 8 and 72
        balloon = [{"box": [80, 10, 47, 12]}, {"box": [45, 26, 129, 12]}, {"box": [32, 42, 148, 12]}]
        self.assertEqual(D.measure({"role": "dialogue", "rect": [0, 0, 212, 60]}, balloon)["text-align"], "center")

    def test_centred_and_right(self):
        w = {"role": "caption", "rect": [0, 0, 200, 40]}
        s = D.measure(w, [{"box": [70, 10, 60, 10], "glyph": 9}])
        self.assertEqual(s["text-align"], "center")
        self.assertNotIn("line-height", s)
        w = {"role": "panel", "rect": [0, 0, 200, 60]}
        s = D.measure(w, [{"box": [150, 5, 40, 8]}, {"box": [110, 20, 80, 8]}, {"box": [130, 35, 60, 8]}])
        self.assertEqual(s["text-align"], "right")
        self.assertEqual(s["font-size"], 8)                         # the box's height when no glyph is given
        self.assertEqual(D.measure(w, [{"box": [300, 300, 4, 4]}]), {})


if __name__ == "__main__":
    unittest.main()
