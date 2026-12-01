# SPDX-License-Identifier: AGPL-3.0-only
"""Tests that a scrolling line keeps every row of its shaped ink: the marks HarfBuzz places
above the line (Thai tone marks, the Devanagari vowel signs over the headline) or below it are
drawn whole, not cut at the top of a capital or the bottom of a descender of the slot's strip
(Pipeline.write_lines). No model call.

    python -m unittest discover -s tests -t tests -p test_marks_kept.py   (from the repository's top)
"""

import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from palimpsest import pipeline
from palimpsest.draw import scripts
from palimpsest.draw.write import Writer
from palimpsest.languages import DESTINATIONS, FONTS, families, is_font, letters

PRESS = (str(FONTS / "PressStart2P-Regular.ttf"), 8)
ARK10 = (str(FONTS / "ark-pixel-10px-proportional-latin.ttf"), 10)
ARK12 = (str(FONTS / "ark-pixel-12px-proportional-latin.ttf"), 12)
MICRO = (str(FONTS / "Micro5-Regular.ttf"), 10)

# Lines with marks over and under their letters, in the scripts that have them.
LINES = {
    "th": "พ่ายแพ้ ที่นี่ ปู่ น้ำ",
    "hi": "आपदाओं के अवतार की",
    "vi": "Người Việt ổ ữ Ỗ Ặ",
    "lo": "ທີ່ ເອີ້ນ ນ້ຳ",
    "km": "អំណាចដែលហៅថា ស្ត្រី",
    "my": "မှော်ဟုခေါ်သော",
    "bo": "སྔགས་ཞེས་པའི་ནུས་པ་",
    "bn": "জাদু নামের শক্তি",
}
FRAME = (256, 224)  # width, height
ROOM = 200  # width a test line may take, so that it stays on one line of the slot


def white_rows(img, fill):
    """Rows of `img` holding a pixel of `fill`."""
    return np.flatnonzero((np.asarray(img)[:, :, :3] == fill).all(axis=2).any(axis=1))


def one_line(w, ft, text):
    """`text` cut to the words that fit in ROOM pixels of `ft`, or to its letters when its first
    word alone does not (a language written without spaces)."""
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    fits = lambda t: measure.textlength(w.drawable(t, ft), font=ft) <= ROOM  # noqa: E731
    while not fits(text) and " " in text.strip():
        text = text.strip().rsplit(" ", 1)[0]
    while not fits(text):
        text = text[:-1]
    return text


def drawn_rows(code, font, text=None):
    """Rows of ink of a line of `code` (`text`, else its line in LINES) written as a scrolling
    line in `font`, and rows of the same line drawn on its own, with all the room it needs."""
    w = Writer(*font, ladder=[font])
    w.fallback(families(code, FONTS), letters(code))
    fake = SimpleNamespace(writer=w)
    fake.scroll_font = lambda boxes: pipeline.Pipeline.scroll_font(fake, boxes)
    fake.slot_lines = lambda f, step: pipeline.Pipeline.slot_lines(fake, f, step)
    text = one_line(w, w.font(*font), (text or LINES[code]).replace("\u200b", ""))
    fill = (255, 255, 255)
    frame = np.zeros((FRAME[1], FRAME[0], 3), np.uint8)
    placed = [({"w": 200, "h": font[1], "slot": [text]}, (28, 100))]
    out = pipeline.Pipeline.write_lines(fake, frame, frame.copy(), placed, SimpleNamespace(lines=None),
                                        [{"fill": fill}])[0]
    ft = w.font(*font)
    alone = Image.new("RGB", (400, 80))
    d = ImageDraw.Draw(alone)
    d.fontmode = "1"
    d.text((10, 30), w.drawable(text, ft), font=ft, fill=fill)
    return white_rows(out, fill), white_rows(alone, fill)


class MarksKept(unittest.TestCase):
    def check(self, code, fonts=(PRESS, ARK10, MICRO, ARK12), text=None):
        for font in fonts:
            with self.subTest(code=code, font=font):
                got, alone = drawn_rows(code, font, text)
                self.assertTrue(len(alone))
                self.assertEqual(len(got), len(alone), "rows of ink lost")
                self.assertEqual(got[-1] - got[0], alone[-1] - alone[0])

    @unittest.skipUnless(scripts.hb and is_font(FONTS / "NotoSansThai-Regular.ttf"), "needs HarfBuzz and Noto Sans Thai")
    def test_thai(self):
        self.check("th")

    @unittest.skipUnless(scripts.hb and is_font(FONTS / "NotoSansDevanagari-Regular.ttf"),
                         "needs HarfBuzz and Noto Sans Devanagari")
    def test_devanagari(self):
        self.check("hi")

    def test_vietnamese(self):
        self.check("vi")

    @unittest.skipUnless(scripts.hb, "needs HarfBuzz")
    def test_other_scripts_with_marks(self):
        for code in ("lo", "km", "my", "bo", "bn"):
            self.check(code)

    def test_every_destination(self):
        """Each destination language's sample sentence, in the fonts its letters are drawn in
        here (a script whose font is missing is drawn by the fallbacks that are present)."""
        for code in sorted(DESTINATIONS):
            self.check(code, text=DESTINATIONS[code]["sample"])


if __name__ == "__main__":
    unittest.main()
