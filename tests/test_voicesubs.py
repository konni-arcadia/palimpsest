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


if __name__ == "__main__":
    unittest.main()
