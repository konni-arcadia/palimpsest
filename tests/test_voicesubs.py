# SPDX-License-Identifier: AGPL-3.0-only
"""The voice subtitles' layer of the overlay: the screen's translation first, the subtitle under it."""

import os
import struct
import tempfile
import unittest

import numpy as np

from palimpsest import voicesubs
from palimpsest.overlay import HEADER


def visible(path):
    """(visible, width) of the overlay on file."""
    with open(path, "rb") as f:
        h = HEADER.unpack(f.read(HEADER.size))
    return h[4], h[2]


class SubtitledOverlayTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "overlay")
        self.o = voicesubs.SubtitledOverlay(self.path, animate=False)
        self.screen = np.zeros((8, 10, 4), np.uint8)   # 10 wide: the screen's translation
        self.sub = np.zeros((8, 12, 4), np.uint8)      # 12 wide: the subtitle

    def tearDown(self):
        self.dir.cleanup()

    def test_subtitle_alone(self):
        self.o.subtitle(self.sub, [(0, 0, 12, 8)])
        self.assertEqual(visible(self.path), (1, 12))
        self.o.unsubtitle()
        self.assertEqual(visible(self.path)[0], 0)

    def test_screen_first(self):
        self.o.show(self.screen)
        self.o.subtitle(self.sub, [])
        self.assertEqual(visible(self.path), (1, 10))  # the subtitle waits under the translation
        self.o.hide()
        self.assertEqual(visible(self.path), (1, 12))  # and comes back once it is taken down
        self.o.unsubtitle()
        self.assertEqual(visible(self.path)[0], 0)

    def test_screen_replaces_subtitle(self):
        self.o.subtitle(self.sub, [])
        self.o.show(self.screen)
        self.assertEqual(visible(self.path), (1, 10))
        self.o.unsubtitle()  # the subtitle ends under the translation: the translation stays
        self.assertEqual(visible(self.path), (1, 10))

    def test_idle_hide_keeps_subtitle(self):
        self.o.subtitle(self.sub, [])
        self.o.hide()  # the screen pipeline's hide while it shows nothing of its own
        self.assertEqual(visible(self.path), (1, 12))

    def test_indicator_bits_kept(self):
        self.o.subtitle(self.sub, [])
        self.o.tell(9)
        with open(self.path, "rb") as f:
            word = struct.unpack_from("<I", f.read(HEADER.size), HEADER.size - 4)[0]
        self.assertNotEqual(word, 0)


class FontsTest(unittest.TestCase):
    def test_largest_first(self):
        ladder = ["a.ttf:8", "b.ttf:10", "c.ttf:12", "d.ttf:10"]
        self.assertEqual(voicesubs.fonts_from(ladder, "m.ttf"), ["c.ttf:12", "b.ttf:10"])
        self.assertEqual(voicesubs.fonts_from([], "m.ttf"), ["m.ttf:12"])


class RightToLeftTest(unittest.TestCase):
    """An Arabic subtitle is drawn joined and right to left, as the screen's translation is."""

    def test_arabic_is_drawn_in_display_order(self):
        from PIL import Image, ImageDraw
        from palimpsest.draw import scripts
        from palimpsest.voice import subtitles
        from palimpsest.languages import FONTS
        font = subtitles.fonts([(str(FONTS / "NotoSansArabic-Regular.ttf"), 14)])[0]
        text = "مرحبا بالعالم"
        rgba, boxes = subtitles.subtitle(320, 240, text, font)
        shown = rgba[..., 3] > 0
        self.assertTrue(shown.any())
        # the same line drawn as the writer shows it (joined, reversed): the same white pixels
        img = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
        line = scripts.display(text)
        x0, y0, x1, y1 = boxes[0]
        x = (320 - font.getlength(line)) / 2
        ImageDraw.Draw(img).text((x, y0 + subtitles.PAD), line, font=font, fill=(255, 255, 255, 255))
        white = np.asarray(img)[..., 3] == 255  # the letters' solid pixels
        drawn = (rgba[..., 0] == 255) & (rgba[..., 1] == 255)
        self.assertGreater((white & drawn).sum() / max(1, white.sum()), 0.9)
        self.assertNotEqual(line, text)


class SeedLanguagesTest(unittest.TestCase):
    """A line the seed knows in one language, heard again while playing in another, keeps this
    one's translation too: next time it comes from the seed in both."""

    def test_a_known_line_learns_the_new_language(self):
        import threading
        from types import SimpleNamespace
        from palimpsest.voice import live, voiceseed
        lv = object.__new__(live.Live)
        lv.args = SimpleNamespace(target="es", learn=True)
        lv.seed = {"lines": [{"id": 0, "duration": 2.0, "japanese": "しょうがない子ねぇ",
                              "translations": {"fr": "Quel enfant impossible…"}, "prints": []}]}
        lv.lock, lv.seed_path = threading.Lock(), "seed.json"
        lv.kept_base, lv.kept = 0, np.random.default_rng(0).standard_normal(8 * voiceseed.RATE).astype(np.float32)
        notes = []
        lv.note, lv.save_seed = (lambda **kw: notes.append(kw)), (lambda: None)
        lv.learn({"start": 3.0, "end": 5.0, "japanese": "しょうがない子ねぇ", "text": "しょうがない子ねぇ",
                  "translation": "¡Qué niño imposible…!"})
        self.assertEqual(notes[-1]["event"], "learnt_again")
        self.assertEqual(lv.seed["lines"][0]["translations"],
                         {"fr": "Quel enfant impossible…", "es": "¡Qué niño imposible…!"})


if __name__ == "__main__":
    unittest.main()
