# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of one version per scrolling line, the passage's polish and the re-check after a glossary
change (memory.Lines, polish.py). No model call: the polish's ask is a stand-in.

    python -m unittest discover -s tests -t tests -p test_polish.py   (from the repository's top)
"""

import json
import tempfile
import types
import unittest
from pathlib import Path

from palimpsest import glossary as terms
from palimpsest import polish
from palimpsest.memory import FINAL, PROVISIONAL, Lines, Memory, final


def passage():
    """Six lines of a scrolling text, 32 pixels apart, the way Lines keeps them."""
    texts = ["かつて、世界がまだ", "暗黒に閉ざされていた頃、", "マナの女神は、", "世界を滅びに導く", "8つの災厄の化身である",
             "「神獣」を"]
    return [{"w": 120, "h": 14, "japanese": t, "slot": [f"line {n}"]} for n, t in enumerate(texts)]


def kept(folder):
    """A memory of lines with the passage kept from a first scroll, keys k0..k5."""
    lines = Lines(Path(folder) / "lines.fr.json")
    lines.put([(f"k{n}", (40, 100 + 32 * n)) for n in range(6)], passage())
    lines.save()
    return lines


class OneVersion(unittest.TestCase):
    def test_new_lines_provisional(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            self.assertTrue(all(e["state"] == PROVISIONAL and e["by"] == "play" for e in lines.entries))
            self.assertFalse(any(final(e) for e in lines.entries))

    def test_identify_by_text_with_an_anchor(self):
        # The scroll caught elsewhere: one line known by its key places the others, read again
        # (another key) under another reading of their dots and marks.
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            seen = [("k2", (40, 20), "マナの女神は、", lines.get("k2")),
                    ("x3", (41, 52), "世界を滅びに導く", None),
                    ("x4", (40, 84), "8つの災厄の化身である", None)]
            got = lines.identify(seen)
            self.assertIs(got[1], lines.entries[3])
            self.assertIs(got[2], lines.entries[4])

    def test_identify_by_text_alone(self):
        # No key known: the passage whose lines match most at one shift.
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            seen = [("y0", (40, 5), "暗黒に閉ざされていた頃...", None), ("y1", (40, 37), "マナの女神は", None),
                    (None, (40, 69), "", None)]
            got = lines.identify(seen)
            self.assertEqual({n: lines.index(e) for n, e in got.items()}, {0: 1, 1: 2})
            lines.alias("y0", got[0])
            self.assertIs(lines.get("y0"), lines.entries[1])

    def test_identify_not_at_its_place(self):
        # The same words elsewhere in the passage than the anchor puts them are not that line.
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            seen = [("k0", (40, 0), "かつて、世界がまだ", lines.get("k0")),
                    ("z", (40, 32 * 4), "マナの女神は、", None)]  # the anchor puts line 2 at 64
            self.assertEqual(lines.identify(seen), {})

    def test_put_after_alias_keeps_the_passage(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            lines.alias("y2", lines.entries[2])
            number = lines.put([("y2", (40, 10)), ("new", (40, 42))],
                               [{}, {"w": 100, "h": 14, "japanese": "「マナの剣」によって", "slot": ["by the sword"]}])
            self.assertEqual(number, 0)
            self.assertEqual(lines.get("new")["offset"], [40, 100 + 32 * 3])
            self.assertEqual(lines.scrolls, 1)

    def test_fold_a_passage_kept_twice(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            # Kept again as a passage of its own (no known line was on screen), another version.
            lines.put([("j3", (40, 5)), ("j4", (40, 37))],
                      [{"w": 120, "h": 14, "japanese": "世界を滅びに導く", "slot": ["other 3"]},
                       {"w": 120, "h": 14, "japanese": "8つの災厄の化身である", "slot": ["other 4"]}])
            lines.save()
            again = Lines(lines.path)
            self.assertIs(again.get("j3"), again.entries[3])
            self.assertEqual(again.get("j4")["slot"], ["line 4"])
            self.assertIn(["other 4"], [v["slot"] for v in again.entries[4]["was"]])
            self.assertEqual(len(again.live()), 6)
            self.assertEqual([e["japanese"] for e in again.passage(0)][3:5], ["世界を滅びに導く", "8つの災厄の化身である"])

    def test_revise(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            e = lines.entries[0]
            self.assertTrue(lines.revise(e, ["revised"]))
            self.assertEqual(e["was"][-1]["slot"], ["line 0"])
            self.assertTrue(lines.revise(e, ["polished"], by="polish", state=FINAL))
            self.assertFalse(lines.revise(e, ["again in play"]))  # final: never revised in play
            self.assertEqual(e["slot"], ["polished"])
            owner = lines.entries[1]
            owner["by"] = "owner"
            self.assertFalse(lines.revise(owner, ["polished"], by="polish", state=FINAL))
            self.assertEqual(owner["slot"], ["line 1"])

    def test_mark(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            self.assertEqual(lines.mark(["マナの女神", "神獣"]), 2)
            self.assertEqual(lines.entries[2]["recheck"], ["マナの女神"])
            self.assertEqual(lines.entries[5]["recheck"], ["神獣"])


class Glossary:
    def __init__(self, entries):
        self.terms = entries

    on_screen = terms.Glossary.on_screen


def session_with(lines, glossary=None, history=()):
    return types.SimpleNamespace(lines=lines, glossary=glossary, history=list(history), seed=None, label="game",
                                 story=None, game=None)


def fake_pipeline(answer, calls):
    def ask(client, system, parts, schema, **kw):
        calls.append({"system": system, "parts": parts})
        return answer(parts), {"seconds": 1.0, "model": "stand-in"}
    p = types.SimpleNamespace(client="stand-in", target="fr", on_call=None, story=False)
    return p, ask


class Polish(unittest.TestCase):
    def test_polish_makes_lines_final(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            lines.entries[1]["by"] = "owner"
            lines.set_room(0, 40, 1)
            calls = []
            p, ask = fake_pipeline(lambda parts: {"lines": [{"line": n, "translation_lines": [f"polished {n}"]}
                                                            for n in range(6)]}, calls)
            records = []
            p.on_call = records.append
            self.assertTrue(polish.due(lines, 0))
            rec = polish.run(p, session_with(lines, history=[{"japanese": "前", "translation": "before"}]), 0,
                             ask=ask, log=lambda *a, **k: None)
            self.assertEqual(len(calls), 1)
            text = "\n".join(x["text"] for x in calls[0]["parts"])
            self.assertIn("前 → before", text)
            self.assertIn("Line 1: 暗黒に閉ざされていた頃、 → line 1 (the player's own", text)
            self.assertIn("40 characters", calls[0]["system"])
            self.assertEqual(rec["kind"], "polish")
            self.assertEqual(records, [rec])
            self.assertEqual(lines.entries[0]["slot"], ["polished 0"])
            self.assertEqual(lines.entries[0]["state"], FINAL)
            self.assertEqual(lines.entries[0]["was"][-1]["slot"], ["line 0"])
            self.assertEqual(lines.entries[1]["slot"], ["line 1"])  # the owner's
            self.assertFalse(polish.due(lines, 0))
            saved = json.loads(lines.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["lines"][2]["state"], FINAL)

    def test_polish_names_as_glossary(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            g = Glossary({"マナ": {"translation": "Mana", "by": "names"},
                          "神獣": {"translation": "Bêtes divines", "by": "names"}})
            calls = []
            p, ask = fake_pipeline(lambda parts: {"lines": [{"line": 2, "translation_lines": ["la déesse Manna,"]}]},
                                   calls)
            polish.run(p, session_with(lines, g), 0, ask=ask, log=lambda *a, **k: None)
            text = "\n".join(x["text"] for x in calls[0]["parts"])
            self.assertIn("マナ → Mana", text)
            self.assertIn("神獣 → Bêtes divines", text)
            self.assertEqual(lines.entries[2]["slot"], ["la déesse Mana,"])  # near spelling corrected
            self.assertTrue(polish.due(lines, 0))  # the lines not answered stay provisional

    def test_polish_error_raises_for_the_indicator(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)

            def ask(*a, **k):
                raise ConnectionError("down")
            p = types.SimpleNamespace(client="stand-in", target="fr", on_call=None, story=False)
            with self.assertRaises(RuntimeError):
                polish.run(p, session_with(lines), 0, ask=ask, log=lambda *a, **k: None)
            self.assertTrue(all(e["state"] == PROVISIONAL for e in lines.entries))

    def test_start_reports_errors(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            got = []

            def ask(*a, **k):
                raise ConnectionError("down")
            p = types.SimpleNamespace(client="stand-in", target="fr", on_call=None, story=False)
            th = polish.start(p, session_with(lines), 0, on_error=got.append, ask=ask, log=lambda *a, **k: None)
            th.join(5)
            self.assertEqual(len(got), 1)
            self.assertIn("down", str(got[0]))


class Recheck(unittest.TestCase):
    def test_changed_terms(self):
        old = {"マナの女神": {"translation": "déesse de Mana"}, "神獣": {"translation": "Bêtes divines"}}
        new = {"マナの女神": {"translation": "Déesse Mana"}, "神獣": {"translation": "Bêtes divines"},
               "マナの剣": {"translation": "Épée Mana"}}
        self.assertEqual(polish.changed_terms(old, new), ["マナの剣", "マナの女神"])

    def test_mark_and_ask_again(self):
        with tempfile.TemporaryDirectory() as d:
            lines = kept(d)
            mem = Memory(Path(d) / "memory.fr.json")
            mem.put("b1", {"keep": False, "japanese": "マナの女神よ", "speaker": "", "translation_lines": ["old"]})
            mem.put("b2", {"keep": False, "japanese": "マナの女神よ", "speaker": "", "translation_lines": ["old"]})
            mem.save()
            self.assertEqual(polish.mark(["マナの女神"], lines, mem), (1, 1))
            self.assertEqual(Memory(mem.path).get("b1")["recheck"], ["マナの女神"])
            # Asked again: every key of the text takes the new words, the old kept.
            fresh = {"keep": False, "japanese": "マナの女神よ", "speaker": "", "translation_lines": ["new"]}
            self.assertEqual(mem.first(fresh)["translation_lines"], ["new"])
            mem.put("b1", fresh)
            self.assertEqual(mem.get("b2")["translation_lines"], ["new"])
            self.assertNotIn("recheck", mem.get("b2"))
            self.assertEqual(mem.get("b1")["was"][-1]["translation_lines"], ["old"])
            self.assertTrue(polish.due(lines, 0))


if __name__ == "__main__":
    unittest.main()
