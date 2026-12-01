# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of what makes the machines read and draw alike: MeikiOCR's resizes made bit-exact
(readers.exact_resize, failing loudly on a library it does not know), and every font the
product draws with loaded with the basic layout asked by name (textlayout). No model call.

    python -m unittest discover -s tests -t tests -p test_agree.py   (from the repository's top)
"""

import importlib.util
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from palimpsest import pipeline  # noqa: F401
from palimpsest.read import readers
from palimpsest import runrecord
from palimpsest.draw import scripts
from palimpsest.draw import textlayout
from palimpsest.languages import FONTS
from palimpsest.draw.write import Writer

ARK10 = str(FONTS / "ark-pixel-10px-proportional-latin.ttf")
MICRO = str(FONTS / "Micro5-Regular.ttf")
SENTENCE = "Captain, we have a problem with the AVA wave."


def made_up(source):
    """A module made from `source`, as the library's would be (inspect can read its file)."""
    folder = tempfile.mkdtemp()
    path = Path(folder) / "made_up_ocr.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("made_up_ocr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AS_SHIPPED = """
    import cv2

    def detect(image):
        return cv2.resize(image, (8, 8), interpolation=cv2.INTER_LINEAR)

    def line(crop):
        return cv2.resize(crop, (6, 4), interpolation=cv2.INTER_LINEAR)

    def column(crop):
        return cv2.resize(crop, (4, 6), interpolation=cv2.INTER_LINEAR)
"""


class ExactResize(unittest.TestCase):
    def test_the_library_as_locked_is_known(self):
        from meikiocr import ocr as m
        real = m.cv2
        try:
            readers.exact_resize(m)
            self.assertIsInstance(m.cv2, readers.ExactResize)
            readers.exact_resize(m)  # twice: once
            self.assertIs(m.cv2.cv, real)
        finally:
            m.cv2 = real

    def test_resizes_are_the_exact_ones(self):
        m = made_up(AS_SHIPPED)
        readers.exact_resize(m)
        image = np.random.default_rng(7).integers(0, 256, (37, 53, 3), dtype=np.uint8)
        exact = cv2.resize(image, (8, 8), interpolation=cv2.INTER_LINEAR_EXACT)
        self.assertTrue(np.array_equal(m.detect(image), exact))
        self.assertTrue(np.array_equal(m.line(image), cv2.resize(image, (6, 4), interpolation=cv2.INTER_LINEAR_EXACT)))

    def test_a_library_that_changed_fails_loudly(self):
        for source in (
            AS_SHIPPED.replace("    def column(crop):\n        return cv2.resize(crop, (4, 6), interpolation=cv2.INTER_LINEAR)\n", ""),
            AS_SHIPPED.replace("cv2.INTER_LINEAR)\n\n    def line", "cv2.INTER_AREA)\n\n    def line"),
            AS_SHIPPED + "\n    def blur(x):\n        return cv2.GaussianBlur(x, (3, 3), 0)\n",
        ):
            m = made_up(source)
            with self.assertRaisesRegex(RuntimeError, "no longer knows its code"):
                readers.exact_resize(m)
            self.assertIs(m.cv2, cv2)  # left as it was

    def test_anything_else_is_refused(self):
        exact = readers.ExactResize(cv2)
        with self.assertRaises(RuntimeError):
            exact.resize(np.zeros((4, 4, 3), np.uint8), (2, 2), interpolation=cv2.INTER_NEAREST)
        with self.assertRaises(AttributeError):
            exact.cvtColor  # noqa: B018

    def test_the_reader_is_built_exact(self):
        from meikiocr import ocr as m
        real = m.cv2
        try:
            with mock.patch("meikiocr.MeikiOCR"):
                readers.Meiki(scale=3)
            self.assertIsInstance(m.cv2, readers.ExactResize)
        finally:
            m.cv2 = real


class Layout(unittest.TestCase):
    def test_the_layout_is_named(self):
        self.assertEqual(textlayout.font(ARK10, 10).layout_engine, ImageFont.Layout.BASIC)
        self.assertEqual(textlayout.NAME, "basic")

    def test_even_where_pillow_has_raqm(self):
        # What a Linux wheel does: raqm chosen when nothing is asked. The helper asks.
        with mock.patch.object(ImageFont.core, "HAVE_RAQM", True):
            self.assertEqual(ImageFont.truetype(ARK10, 10).layout_engine, ImageFont.Layout.RAQM)
            self.assertEqual(textlayout.font(ARK10, 10).layout_engine, ImageFont.Layout.BASIC)
            self.assertEqual(textlayout.default().layout_engine, ImageFont.Layout.BASIC)

    def test_the_writer_and_its_fallbacks(self):
        w = Writer(ARK10, 10, ladder=[(ARK10, 10), (MICRO, 10)])
        with mock.patch.object(ImageFont.core, "HAVE_RAQM", True):
            w.cache.clear()
            main = w.plain_font(MICRO, 10)
            both = scripts.Fallback(main, [textlayout.font(ARK10, 10)], has=lambda f, ch: True)
        self.assertEqual(main.layout_engine, ImageFont.Layout.BASIC)
        self.assertEqual(both.layout_engine, ImageFont.Layout.BASIC)

    def test_the_subtitles(self):
        from palimpsest.voice import subtitles
        with mock.patch.object(ImageFont.core, "HAVE_RAQM", True):
            fonts = subtitles.fonts([(ARK10, 10), (MICRO, 10)])
        self.assertEqual({f.layout_engine for f in fonts}, {ImageFont.Layout.BASIC})

    def test_drawn_as_pillow_draws_it_without_raqm(self):
        # On a machine without raqm (this test's own, or any) the helper changes no pixel.
        f, g = textlayout.font(ARK10, 10), ImageFont.truetype(ARK10, 10, layout_engine=ImageFont.Layout.BASIC)
        self.assertEqual(f.getlength(SENTENCE), g.getlength(SENTENCE))
        images = []
        for font in (f, g):
            im = Image.new("L", (300, 16))
            ImageDraw.Draw(im).text((1, 1), SENTENCE, font=font, fill=255)
            images.append(im.tobytes())
        self.assertEqual(images[0], images[1])

    def test_the_run_record_says_it(self):
        tools = runrecord.tools(models=[])
        self.assertEqual(tools["text_layout"], "basic")
        self.assertIn("pillow_raqm", tools)


if __name__ == "__main__":
    unittest.main()
