# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of scrolling text kept steady across the follow's redraws: the lines placed on the ink of
the lines placed last time (Pipeline.ink_base), a row read in pieces drawn as one line (one_row),
the colour snapped to the game's palette (Lines.ink), and an overlay of the same lines not sent
again (Handler.redraw). No model call, no core.

    python -m unittest discover -s tests -t tests -p test_scroll_steady.py   (from the repository's top)
"""

import threading
import types
import unittest

import numpy as np

from palimpsest import pipeline
from palimpsest import server

H, W = 224, 256
ROWS = (0, 32, 64)  # the passage's lines' offsets, down


def entries():
    return [{"scroll": 1, "offset": [0, y], "w": 120, "h": 12} for y in ROWS]


def frame_at(top, seed=0):
    """Black, with three lines of white specks (letters) whose first starts at row `top`."""
    rng = np.random.default_rng(seed)
    f = np.zeros((H, W, 3), np.uint8)
    for y in ROWS:
        ink = rng.random((12, 120)) < 0.3
        f[top + y:top + y + 12, 40:160][ink] = 255
    return f


def placed(es, x, y):
    return [(e, (x + e["offset"][0], y + e["offset"][1])) for e in es]


class InkBase(unittest.TestCase):
    def test_first_time_as_read(self):
        session, es = types.SimpleNamespace(line_base=None), entries()
        where = pipeline.Pipeline.ink_base(None, frame_at(50), session, placed(es, 40, 51))
        self.assertEqual([p for _, p in where], [(40, 51), (40, 83), (40, 115)])
        self.assertEqual(session.line_base[1], (40, 51))

    def test_next_time_on_the_ink(self):
        # The boxes read put the passage a pixel off at the second look: the lines go where the
        # ink of the first ones went (5 rows up), not where the boxes say.
        session, es = types.SimpleNamespace(line_base=None), entries()
        pipeline.Pipeline.ink_base(None, frame_at(50), session, placed(es, 40, 50))
        where = pipeline.Pipeline.ink_base(None, frame_at(45), session, placed(es, 40, 46))
        self.assertEqual([p for _, p in where], [(40, 45), (40, 77), (40, 109)])

    def test_not_past_read_off(self):
        # Ink that moved further than READ_OFF from where the boxes put it: the boxes hold.
        session, es = types.SimpleNamespace(line_base=None), entries()
        pipeline.Pipeline.ink_base(None, frame_at(50), session, placed(es, 40, 50))
        off = pipeline.READ_OFF + 2
        where = pipeline.Pipeline.ink_base(None, frame_at(45), session, placed(es, 40, 45 + off))
        self.assertEqual(where[0][1], (40, 45 + off))

    def test_another_passage(self):
        session, es = types.SimpleNamespace(line_base=None), entries()
        pipeline.Pipeline.ink_base(None, frame_at(50), session, placed(es, 40, 50))
        other = [dict(e, scroll=2) for e in es]
        where = pipeline.Pipeline.ink_base(None, frame_at(45), session, placed(other, 40, 46))
        self.assertEqual(where[0][1], (40, 46))


def entry(japanese, w, slot):
    return {"scroll": 8, "japanese": japanese, "w": w, "h": 11, "slot": [slot]}


class OneRow(unittest.TestCase):
    def test_a_piece_inside_the_whole_row_left_out(self):
        whole, piece = entry("父も久しぶりに会えた", 159, "Mon père aussi"), entry("孫たちと", 39, "ses petits-enfants")
        out = pipeline.one_row([(whole, (46, 66)), (piece, (166, 66))])
        self.assertEqual([e["slot"] for e, _ in out], [["Mon père aussi"]])

    def test_pieces_side_by_side_drawn_as_one_line(self):
        a, b = entry("父も", 25, "Papa,"), entry("久しぶりに会えた", 80, "heureux de les revoir")
        out = pipeline.one_row([(b, (76, 66)), (a, (46, 67))])
        self.assertEqual(len(out), 1)
        e, (x, y) = out[0]
        self.assertEqual((x, y, e["w"]), (46, 66, 110))
        self.assertEqual(e["slot"], ["Papa, heureux de les revoir"])
        self.assertIs(pipeline.Pipeline.entry_of(e), a)

    def test_other_rows_kept(self):
        a, b = entry("一", 50, "one"), entry("二", 50, "two")
        self.assertEqual(len(pipeline.one_row([(a, (46, 50)), (b, (46, 66))])), 2)


class Ink(unittest.TestCase):
    def test_a_look_reading_the_shadow_snapped_to_the_palette(self):
        import tempfile
        from palimpsest import memory
        lines = memory.Lines(tempfile.mkdtemp() + "/lines.fr.json")
        for _ in range(3):
            self.assertEqual(lines.ink("scroll", (255, 255, 255)), (255, 255, 255))
        self.assertEqual(lines.ink("scroll", (0, 0, 8)), (255, 255, 255))  # over a light map
        self.assertEqual(lines.ink("scroll", (250, 252, 255)), (255, 255, 255))
        self.assertEqual(len(lines.inks["scroll"]), 2)


class Redraw(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.saved = (server.Handler.shown, server.Handler.shown_lines, server.Handler.overlay, server.frames.read,
                      server.Handler.working)
        frame = np.zeros((H, W, 3), np.uint8)
        server.frames.read = lambda *a, **k: {1: frame}
        server.Handler.overlay = types.SimpleNamespace(show=lambda *a, **k: self.sent.append(k))
        server.Handler.working = threading.Event()
        h = object.__new__(server.Handler)
        h.auto, h.pipeline = False, types.SimpleNamespace(frost=4.0)
        h.game_gone = lambda ring, now: False
        self.said = {1: ("line one",), 2: ("line two",)}
        rgba, roles = np.zeros((H, W, 4), np.uint8), np.zeros((H, W), np.uint8)
        h.placed_now = lambda *a, **k: (frame, frame, rgba, roles, [], None, None, dict(self.said))
        self.h = h
        server.Handler.shown = (frame, frame, None, True)

    def tearDown(self):
        (server.Handler.shown, server.Handler.shown_lines, server.Handler.overlay, server.frames.read,
         server.Handler.working) = self.saved

    def test_same_lines_not_sent_again(self):
        shown = self.h.redraw("game", server.Handler.shown, now=10.0)
        self.assertEqual(len(self.sent), 1)
        again = self.h.redraw("game", shown, now=10.5)
        self.assertIs(again, shown)
        self.assertEqual(len(self.sent), 1)

    def test_a_line_gone_not_sent_again(self):
        shown = self.h.redraw("game", server.Handler.shown, now=10.0)
        del self.said[1]  # it left the screen: the core takes it down itself
        self.h.redraw("game", shown, now=10.5)
        self.assertEqual(len(self.sent), 1)

    def test_new_or_revised_line_sent(self):
        shown = self.h.redraw("game", server.Handler.shown, now=10.0)
        self.said[3] = ("line three",)
        shown = self.h.redraw("game", shown, now=10.5)
        self.assertEqual(len(self.sent), 2)
        self.said[2] = ("line two, revised",)
        self.h.redraw("game", shown, now=11.0)
        self.assertEqual(len(self.sent), 3)

    def test_sent_again_after_a_while(self):
        shown = self.h.redraw("game", server.Handler.shown, now=10.0)
        self.h.redraw("game", shown, now=10.0 + server.RESEND_SECONDS + 0.1)
        self.assertEqual(len(self.sent), 2)


if __name__ == "__main__":
    unittest.main()
