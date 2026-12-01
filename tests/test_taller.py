# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of the ladder's taller fonts: which are tried in a window (Writer.above), a window
keeping the tallest its texts fit in (Writer.styled), what the seed keeps of it
(templates.set_under). No model call.

    python -m unittest discover -s tests -t tests -p test_taller.py   (from the repository's top)
"""

import unittest

from PIL import Image, ImageDraw

from palimpsest import pipeline
from palimpsest import templates
from palimpsest.languages import FONTS
from palimpsest.draw.write import Writer

PRESS = (str(FONTS / "PressStart2P-Regular.ttf"), 8)
ARK10 = (str(FONTS / "ark-pixel-10px-proportional-latin.ttf"), 10)
ARK12 = (str(FONTS / "ark-pixel-12px-proportional-latin.ttf"), 12)
MICRO = (str(FONTS / "Micro5-Regular.ttf"), 10)
G9, G11, DOT = pipeline.taller_fonts([])


def writer():
    return Writer(PRESS[0], 8, ladder=[PRESS, ARK10, ARK12, MICRO], taller=[G9, G11, DOT])


class Above(unittest.TestCase):
    def test_by_glyph_height(self):
        w = writer()
        self.assertEqual(w.above(w.pick(7), 7), [])  # an 8 pixel game: its own font
        self.assertEqual(w.above(w.pick(9), 9), [G9])
        self.assertEqual(w.above(w.pick(12), 12), [G11])
        self.assertEqual(w.above(w.pick(15), 15), [DOT, G11])

    def test_under_what_the_window_does_not_hold(self):
        w = writer()
        self.assertEqual(w.above(ARK12, 15, under=13), [G11])
        self.assertEqual(w.above(ARK12, 15, under=11), [])

    def test_at_a_pitch(self):
        w = writer()
        self.assertEqual(w.above(ARK12, 12, pitch=16), [G11])
        self.assertEqual(w.above(ARK12, 12, pitch=14), [])  # its drawn letters would touch
        self.assertEqual(w.above(ARK12, 10, pitch=16), [])  # capitals taller than the glyphs

    def test_no_ladder_no_taller(self):
        self.assertEqual(Writer(PRESS[0], 8, taller=[G11]).taller, [])


class Styled(unittest.TestCase):
    def setUp(self):
        self.w = writer()
        self.draw = ImageDraw.Draw(Image.new("L", (1, 1)))
        self.kind = {"kind": "text", "glyph": 12, "narrow": False, "font": ARK12, "picked": ARK12,
                     "leading": None, "hang": None, "above": self.w.above(ARK12, 12)}

    def font_of(self, text, width=104, height=30):
        i = {}
        font, _, _, fits = self.w.styled(self.draw, [text], width, height, None, i, self.kind)
        return (font.path, font.size), fits, i

    def test_the_tallest_that_fits_then_one_font(self):
        self.assertEqual(self.font_of("Bonjour.")[0], G11)
        # Fits the window's own font and not the taller one: the window's font from now on.
        long = "Le pouvoir appelé magie disparut."
        font, fits, i = self.font_of(long)
        self.assertEqual((font, fits, i["under"]["cap"]), (ARK12, True, 11))
        self.assertEqual(len(i["under"]["text"]), 12)  # which text showed it (Session.proven)
        self.assertEqual(self.font_of("Bonjour.")[0], ARK12)

    def test_a_text_too_long_for_every_font_drops_nothing(self):
        font, fits, i = self.font_of("Le pouvoir appelé magie disparut de ce monde. " * 4)
        self.assertNotIn("under", i)
        self.assertEqual(self.kind["above"], [G11])
        self.assertEqual(self.font_of("Bonjour.")[0], G11)

    def test_own_spacing_fixed_by_the_first_screen(self):
        self.font_of("Bonjour.")
        self.assertIsNotNone(self.kind["leading"])


class Known(unittest.TestCase):
    """What the game's earlier sessions saw a window type not to hold (the seed's)."""

    def test_a_type_starts_under_it(self):
        w = writer()
        block = {"role": "box", "region": [0, 0, 200, 40], "lines": [{"glyph": 12, "height": 12}]}
        self.assertEqual(w.kind(block, {}, 200)["above"], [G11])
        memory = {"under": [{"kind": "text", "narrow": False, "glyph": 11, "cap": 11}]}
        self.assertEqual(w.kind(block, memory, 200)["above"], [])


class Proven(unittest.TestCase):
    """The seed keeps a drop only once distinct texts showed it (Session.proven)."""

    def under(self, cap, text, glyph=12):
        return {"cap": cap, "kind": "text", "narrow": False, "glyph": glyph, "text": text}

    def test_one_long_text_is_not_kept(self):
        session = pipeline.Session("game")
        where = {"kind": "text", "narrow": False, "glyph": 12}
        self.assertIsNone(session.proven(where, self.under(13, "a")))
        self.assertIsNone(session.proven(where, self.under(13, "a")))  # the same text again
        # Another window type's text is no evidence for this one.
        self.assertIsNone(session.proven({"kind": "text", "narrow": False, "glyph": 16}, self.under(11, "b", 16)))
        # A second text: dropped at the higher of the two (both missed it).
        self.assertEqual(session.proven(where, self.under(11, "c")), 13)
        self.assertEqual(session.proven(where, self.under(11, "d")), 11)

    def test_a_slot_per_resolution(self):
        session = pipeline.Session("game")
        at = lambda size: {"slot": "text-0/text", "size": size}  # noqa: E731
        self.assertIsNone(session.proven(at("256x224"), self.under(11, "a")))
        self.assertIsNone(session.proven(at("320x240"), self.under(11, "b")))
        self.assertEqual(session.proven(at("256x224"), self.under(11, "b")), 11)

    def test_not_shown_yet_dropped_for_the_session(self):
        session = pipeline.Session("game")
        session.templates = []
        session.slot_fonts([{"under": self.under(11, "a")}])
        self.assertEqual([(u["cap"], u.get("session")) for u in session.style["under"]], [(11, True)])
        # A window type of that height starts under it for the rest of the session.
        w = writer()
        block = {"role": "box", "region": [0, 0, 200, 40], "lines": [{"glyph": 12, "height": 12}]}
        self.assertEqual(w.kind(block, {"under": session.style["under"]}, 200)["above"], [])

    def test_without_a_text_as_before(self):
        self.assertEqual(pipeline.Session("game").proven({"kind": "text", "narrow": False, "glyph": 12},
                                                         {"cap": 11, "kind": "text", "narrow": False, "glyph": 12}), 11)


class Since(unittest.TestCase):
    """What was seen not to hold after a window type was made applies to it too."""

    def test_a_type_made_before(self):
        w = writer()
        block = {"role": "box", "region": [0, 0, 200, 40], "lines": [{"glyph": 15, "height": 15}]}
        memory = {}
        self.assertEqual(w.kind(block, memory, 200)["above"], [DOT, G11])
        # The same box measured a pixel taller on another screen dropped DotGothic16.
        memory["under"] = [{"kind": "text", "narrow": False, "glyph": 16, "cap": 13, "session": True}]
        self.assertEqual(w.kind(block, memory, 200)["above"], [G11])


class Under(unittest.TestCase):
    def test_only_lowered(self):
        windows = [{"name": "text-0", "place": [0, 0, 1, 1], "slots": [{"name": "text", "rect": [0, 0, 1, 1]}]}]
        size = (256, 224)
        self.assertTrue(templates.set_under(windows, "text-0", "text", 13, size))
        self.assertFalse(templates.set_under(windows, "text-0", "text", 13, size))
        self.assertTrue(templates.set_under(windows, "text-0", "text", 11, size))
        self.assertFalse(templates.set_under(windows, "text-0", "text", 13, size))
        self.assertEqual(templates.at(windows[0], size)["slots"][0]["under"], 11)
        self.assertIsNone(templates.at(windows[0], (320, 240))["slots"][0]["under"])

    def test_kept_when_the_window_is_stored_again(self):
        # What play learns of a window later (its room, its form) stores it again from its pixels.
        windows = [{"name": "text-0", "place": [0.1, 0.6, 0.9, 0.9],
                    "slots": [{"name": "text", "rect": [0.05, 0.1, 0.95, 0.9], "anchors": [[0.05, 0.1, 0.2]]}]}]
        size = (256, 224)
        templates.set_under(windows, "text-0", "text", 11, size)
        templates.set_under(windows, "text-0", "text", 13, (320, 240))
        again = templates.stored(templates.at(windows[0], size), size, old=windows[0])
        self.assertEqual(again["slots"][0]["under"], {"256x224": 11, "320x240": 13})
        self.assertEqual(templates.at(again, size)["slots"][0]["under"], 11)
        # A window proposed anew in its place (no `under` of its own) is learnt again here.
        fresh = templates.at(windows[0], size)
        for s in fresh["slots"]:
            del s["under"]
        self.assertEqual(templates.stored(fresh, size, old=windows[0])["slots"][0]["under"], {"320x240": 13})

    def test_kept_by_the_player(self):
        windows = [{"name": "text-0", "place": [0, 0, 1, 1], "kept": True, "slots": [{"name": "text", "rect": [0, 0, 1, 1]}]}]
        self.assertFalse(templates.set_under(windows, "text-0", "text", 11, (256, 224)))


if __name__ == "__main__":
    unittest.main()
