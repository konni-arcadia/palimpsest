# SPDX-License-Identifier: AGPL-3.0-only
"""One style a window ("Step 3: one style a window"): the glyph height
without voicing marks drawn apart (style.glyph_body), the line step and the links by geometry
(docgroup.line_step, leader, styles), the writer's one font for a family of windows
(Writer.window_fonts and its use in write), and a kind's style kept in the game's memory
(regions_taught.Memory.keep_style, kind_doc). No OCR, no model call.

    python -m unittest discover -s tests -t tests -p test_docstyle.py   (from the repository's top)
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from palimpsest import docgroup as G
from palimpsest import pipeline  # noqa: F401  (puts the writer's folder on the path)
from palimpsest import regions_taught as T
from palimpsest import screendoc as D
from palimpsest.draw import style
from palimpsest.languages import FONTS
from palimpsest.draw.write import Writer

PRESS = (str(FONTS / "PressStart2P-Regular.ttf"), 8)
ARK10 = (str(FONTS / "ark-pixel-10px-proportional-latin.ttf"), 10)
ARK12 = (str(FONTS / "ark-pixel-12px-proportional-latin.ttf"), 12)
MICRO = (str(FONTS / "Micro5-Regular.ttf"), 10)
WHITE = (248, 248, 248)


def writer():
    return Writer(PRESS[0], 8, ladder=[PRESS, ARK10, ARK12, MICRO])


class GlyphBody(unittest.TestCase):
    def frame(self):
        return np.zeros((40, 40, 3), np.uint8)

    def test_a_voicing_mark_drawn_a_tile_above_is_not_the_glyph(self):
        f = self.frame()
        f[12:19, 2:9] = WHITE          # the kana, 7 rows
        f[9:11, 6:8] = WHITE           # its two strokes, 2 rows, an empty row below them
        chars = [{"char": "ハ", "box": [2, 9, 8, 10]}]
        self.assertEqual(style.glyph_height(f, [2, 9, 8, 10], chars, WHITE), 10)  # the default's measure
        self.assertEqual(style.glyph_body(f, [2, 9, 8, 10], chars, WHITE), 7)

    def test_a_wide_stroke_apart_is_the_glyph(self):
        f = self.frame()
        f[10, 2:9] = WHITE             # ニ: two wide strokes, rows apart
        f[16, 1:10] = WHITE
        chars = [{"char": "ニ", "box": [1, 10, 9, 7]}]
        self.assertEqual(style.glyph_body(f, [1, 10, 9, 7], chars, WHITE), 7)

    def test_a_mark_touching_the_glyph_stays(self):
        f = self.frame()
        f[10:17, 2:9] = WHITE
        f[9:11, 8:10] = WHITE          # no empty row between: part of the glyph's cell
        chars = [{"char": "ガ", "box": [2, 9, 8, 8]}]
        self.assertEqual(style.glyph_body(f, [2, 9, 8, 8], chars, WHITE), 8)


class Measure(unittest.TestCase):
    def test_a_step_shorter_than_a_glyph_is_no_pitch(self):
        lines = [{"box": [10, 10, 40, 8], "glyph": 8}, {"box": [12, 15, 40, 9], "glyph": 8},
                 {"box": [10, 40, 40, 8], "glyph": 8}]
        self.assertNotIn("line-height", D.measure({"rect": [0, 0, 100, 60]}, lines[:2]))
        self.assertEqual(D.measure({"rect": [0, 0, 100, 60]}, lines[1:])["line-height"], 25)


def gg_boxes():
    """A move list: a name every 16 pixels, a qualifier 8 below one of them."""
    boxes = [[30, 15 + 16 * k, 80, 8] for k in range(6)]
    return boxes + [[30, 23 + 16 * 2, 80, 8]]


class LineStep(unittest.TestCase):
    def test_the_tightest_regular_step(self):
        self.assertEqual(G.line_step(gg_boxes(), 7), 8)
        self.assertEqual(D.measure({"rect": [0, 0, 200, 140]}, [{"box": b, "glyph": 7} for b in gg_boxes()])
                         ["line-height"], 16)  # the window's commonest step stays the items'

    def test_columns_are_apart(self):
        boxes = [[x, 20 + 8 * k, 50, 8] for x in (10, 80) for k in range(5)]
        self.assertEqual(G.line_step(boxes, 7), 8)

    def test_one_line_no_step(self):
        self.assertIsNone(G.line_step([[0, 0, 40, 8]], 7))


def about(id_, role, rect, **more):
    return dict({"id": id_, "role": role, "rect": rect}, **more)


class Leader(unittest.TestCase):
    def test_a_plate_on_its_box(self):
        box = dict(about("w2", "dialogue", [0, 118, 240, 160]), name="box")
        plate = about("w1", "name_plate", [0, 104, 56, 118])
        self.assertEqual(G.leader(plate, [box])["name"], "box")
        self.assertIsNone(G.leader(about("w1", "name_plate", [0, 60, 56, 74]), [box]))  # far from it

    def test_a_plate_the_document_links(self):
        box = dict(about("w2", "dialogue", [0, 140, 240, 180]), name="box")
        plate = about("w1", "name_plate", [0, 60, 56, 74], **{"for": "w2"})
        self.assertEqual(G.leader(plate, [box])["name"], "box")

    def test_a_submenu_beside_its_menu(self):
        menu = dict(about("w1", "menu_list", [8, 8, 168, 104]), name="menu")
        sub = about("w2", "menu_list", [170, 8, 248, 40])
        self.assertEqual(G.leader(sub, [menu])["name"], "menu")
        self.assertIsNone(G.leader(menu, [dict(sub, name="sub")]))  # the larger one leads

    def test_a_dialogue_beside_a_list_leads_itself(self):
        lst = dict(about("w1", "menu_list", [112, 20, 311, 203]), name="list")
        self.assertIsNone(G.leader(about("w2", "dialogue", [19, 32, 117, 136]), [lst]))


def block(n, window, doc, lines, rect, cell="text", step_lines=None):
    """An erased block's info and its group, as Pipeline.prepare has them."""
    readings = [{"box": b} for b in lines]
    styles = [{"glyph": 9, "body": 7, "height": b[3], "text": "あいう", "x": b[0], "colour": WHITE, "runs": [],
               "inks": [WHITE], "others": []} for b in lines]
    slot = {"name": f"cell{n}", "role": "text", "rect": rect, "window": window, "doc": doc, "lines": len(lines),
            "align": "left", "by": "start", **({"cell": cell} if cell else {})}
    i = {"block": n, "role": "box", "slot": slot, "lines": styles, "centred": False, "region": list(rect),
         "space": list(rect), "text_colour": WHITE, "framed": [False] * 4}
    return i, {"block": n, "readings": readings}


class Styles(unittest.TestCase):
    def test_a_window_and_its_submenu_share_the_menus_measures(self):
        menu = about("w1", "menu_list", [8, 8, 168, 104], kind="k1")
        sub = about("w2", "menu_list", [170, 8, 248, 40])
        info, groups = [], []
        for n in range(4):
            i, g = block(n, "doc:menu", menu, [[24, 16 + 16 * n, 60, 8]], [24, 14 + 16 * n, 160, 26 + 16 * n])
            info.append(i)
            groups.append(g)
        i, g = block(4, "doc:sub", sub, [[180, 16, 40, 10]], [180, 14, 240, 28])
        info.append(i)
        groups.append(g)
        got = G.styles(info, groups, D.measure)
        self.assertEqual(got["doc:menu"]["family"], "doc:menu")
        self.assertEqual(got["doc:sub"]["family"], "doc:menu")
        self.assertEqual(got["doc:sub"]["follows"], "doc:menu")
        self.assertEqual((got["doc:sub"]["glyph"], got["doc:sub"]["pitch"], got["doc:sub"]["step"]), (7, 16, 16))
        self.assertEqual(got["doc:menu"]["key"], "k1/w1")   # a known kind's window: kept under the kind
        self.assertEqual(got["doc:sub"]["key"], "k1/w1")
        self.assertIs(info[4]["doc_style"], got["doc:sub"])

    def test_a_block_of_two_lines_keeps_their_step(self):
        w = about("w1", "menu_list", [8, 8, 200, 140])
        i, g = block(0, "doc:moves", w, [[30, 63, 80, 8], [30, 72, 80, 8]], [30, 63, 130, 80])
        G.styles([i], [g], D.measure)
        self.assertEqual(i["doc_step"], 9)

    def test_other_blocks_are_left_alone(self):
        i = {"block": 0, "slot": {"window": "game:box", "name": "text"}, "lines": []}
        self.assertEqual(G.styles([i], [{"block": 0, "readings": []}], D.measure), {})
        self.assertNotIn("doc_style", i)


class WindowFont(unittest.TestCase):
    def setUp(self):
        self.w = writer()
        self.draw = ImageDraw.Draw(Image.new("L", (1, 1)))

    def st(self, **more):
        return dict({"window": "doc:list", "family": "doc:list", "glyph": 7, "pitch": 8, "step": 8, "key": "doc:list"},
                    **more)

    def items(self, texts, width=62, st=None, cell="text"):
        st = st or self.st()
        out = []
        for n, t in enumerate(texts):
            i = {"block": n, "doc_style": st, "slot": {"lines": 1, **({"cell": cell} if cell else {})}}
            out.append((i, [t], (0, 8 * n, width, 8 * n + 8), None, False))
        return out

    def test_the_ladder_at_a_pitch(self):
        self.assertEqual(self.w.window_ladder(7, 8), [PRESS, MICRO])  # 8 pixels apart: an 8-pixel font, then the narrow one
        self.assertEqual(self.w.window_ladder(7, 16)[0], ARK10)   # capitals of 7 for glyphs of 7
        self.assertEqual(self.w.window_ladder(9, 16)[0], ARK12)
        self.assertEqual(self.w.window_ladder(12, None)[0], ARK12)

    def test_short_items_take_the_font_called_for(self):
        items = self.items(["Epee", "Arc", "Herbe"])
        self.assertEqual(self.w.window_fonts(self.draw, items, {}), PRESS)
        self.assertEqual({tuple(i["window_font"]) for i, *_ in items}, {PRESS})

    def test_one_long_item_takes_the_whole_window_down(self):
        items = self.items(["Epee", "Arc", "Herbe de soin"])
        self.assertEqual(self.w.window_fonts(self.draw, items, {}), MICRO)
        self.assertEqual({tuple(i["window_font"]) for i, *_ in items}, {MICRO})

    def test_none_fits_every_item_still_one_font(self):
        items = self.items(["Epee", "Arc", "Une herbe qui soigne les blessures du corps"])
        self.assertEqual(self.w.window_fonts(self.draw, items, {}), PRESS)  # two of three fit, in either font
        self.assertEqual({tuple(i["window_font"]) for i, *_ in items}, {PRESS})

    def test_running_text_keeps_the_font_called_for(self):
        st = self.st(step=None, pitch=None, glyph=12)
        items = self.items(["Herbe de soin"], width=62, st=st, cell=None)
        self.assertEqual(self.w.window_fonts(self.draw, items, {}), ARK12)   # asked shorter, not smaller
        items[0][0]["window_asked"] = True     # asked shorter already and still too long: the ladder
        self.assertNotEqual(self.w.window_fonts(self.draw, items, {}), ARK12)

    def test_the_kind_keeps_its_font(self):
        memory = {}
        self.w.window_fonts(self.draw, self.items(["Epee", "Arc", "Herbe de soin"]), memory)
        self.assertEqual(memory["windows"]["doc:list"]["font"], "Micro5-Regular:10")
        items = self.items(["Epee", "Arc"])     # the second sight: short items, the first sight's font
        self.assertEqual(self.w.window_fonts(self.draw, items, memory), MICRO)
        self.assertTrue(items[0][0]["window_kept"])

    def test_a_window_kept_by_name_only_with_other_glyphs_is_another(self):
        memory = {"windows": {"doc:list": {"font": "Micro5-Regular:10", "glyph": 12, "pitch": 16}}}
        self.assertEqual(self.w.window_fonts(self.draw, self.items(["Epee"]), memory), PRESS)

    def test_the_games_memory_gives_the_font(self):
        st = self.st(key="k1/w1", kept={"font": "Micro5-Regular:10", "glyph": 7, "pitch": 8})
        self.assertEqual(self.w.window_font(st, {}), MICRO)
        self.assertEqual(self.w.window_fonts(self.draw, self.items(["Epee"], st=st), {}), MICRO)


class Write(unittest.TestCase):
    """write() with a document's window: every block in its family's font; one that does not fit
    is asked shorter in that font, never drawn in a second one."""

    def run_write(self, texts, width=62):
        w = writer()
        w.inks = False
        st = {"window": "doc:list", "family": "doc:list", "glyph": 7, "pitch": 8, "step": 8, "key": "doc:list"}
        info, blocks = [], []
        for n, t in enumerate(texts):
            y = 10 + 8 * n
            slot = {"name": f"cell{n}", "role": "text", "rect": [10, y, 10 + width, y + 8], "window": "doc:list",
                    "align": "left", "by": "start", "lines": 1, "cell": "text", "doc": {"id": "w1"}}
            info.append({"block": n, "role": "box", "slot": slot, "centred": False, "region": [10, y, 10 + width, y + 8],
                         "space": [10, y, 10 + width, y + 8], "text_colour": WHITE, "framed": [False] * 4,
                         "doc_style": st, "lines": [{"glyph": 7, "body": 7, "height": 8, "text": "あいう", "x": 10,
                                                     "colour": WHITE, "runs": [], "inks": [WHITE], "others": [], "starts": []}]})
            blocks.append({"block": n, "translation_lines": [t], "speaker": ""})
        w.write(np.zeros((120, 200, 3), np.uint8), info, blocks, {})
        return info

    def test_one_font_for_the_window(self):
        info = self.run_write(["Epee", "Arc", "Herbe de soin"])
        self.assertEqual({tuple(i["style"]["font"]) for i in info}, {MICRO})
        self.assertTrue(all(i["fits"] for i in info))
        self.assertFalse(any("shorter" in i for i in info))

    def test_what_does_not_fit_is_asked_shorter_in_the_windows_font(self):
        info = self.run_write(["Epee", "Arc", "Une herbe qui soigne les blessures du corps"])
        self.assertEqual({tuple(i["style"]["font"]) for i in info}, {PRESS})
        self.assertNotIn("shrunk", info[2]["style"])
        self.assertIn("shorter", info[2])
        self.assertEqual(info[2]["shorter"]["max_lines"], 1)

    def test_a_cell_read_on_two_lines_keeps_them(self):
        w = writer()
        w.inks = False
        st = {"window": "doc:moves", "family": "doc:moves", "glyph": 7, "pitch": 16, "step": 9, "key": "doc:moves"}
        slot = {"name": "cell0", "role": "text", "rect": [10, 10, 190, 28], "window": "doc:moves", "align": "left",
                "by": "start", "lines": 2, "cell": "text", "doc": {"id": "w1"}}
        line = {"glyph": 7, "body": 7, "height": 8, "text": "あいうえおかきくけこさし。", "x": 10, "colour": WHITE,
                "runs": [], "inks": [WHITE], "others": [], "starts": []}
        i = {"block": 0, "role": "box", "slot": slot, "centred": False, "region": [10, 10, 190, 28],
             "space": [10, 10, 190, 28], "text_colour": WHITE, "framed": [False] * 4, "doc_style": st, "doc_step": 9,
             "lines": [line, dict(line, text="（くうちゅうか）")]}
        w.write(np.zeros((60, 200, 3), np.uint8), [i], [{"block": 0, "translation_lines": ["Coup", "en l'air"],
                                                         "speaker": ""}], {})
        self.assertEqual(len(i["drawn"]), 2)  # "Coup" and "en l'air" on their own lines, not one re-flowed line


class KindMemory(unittest.TestCase):
    def test_a_kinds_style_is_kept_once_and_given_back(self):
        with tempfile.TemporaryDirectory() as d:
            m = T.Memory(d)
            m.data["kinds"].append({"id": "k1", "size": [256, 224], "windows": [
                {"cls": "menu_list", "rect": [8, 8, 168, 104], "framed": True},
                {"cls": "menu_list", "rect": [170, 8, 248, 40], "framed": True}], "keep": []})
            self.assertTrue(m.keep_style("k1", 0, {"font": "PressStart2P-Regular:8", "glyph": 7, "pitch": 8}))
            self.assertFalse(m.keep_style("k1", 0, {"font": "Micro5-Regular:10", "glyph": 7, "pitch": 8}))
            self.assertFalse(m.keep_style("k9", 0, {"font": "Micro5-Regular:10"}))
            kept = json.loads((Path(d) / T.FILE).read_text())["kinds"][0]["windows"]
            self.assertEqual(kept[0]["style"]["font"], "PressStart2P-Regular:8")
            self.assertNotIn("style", kept[1])
            doc = T.kind_doc(m.data["kinds"][0], (256, 224))
            self.assertEqual(doc["windows"][0]["more"]["style"]["font"], "PressStart2P-Regular:8")
            self.assertNotIn("style", doc["windows"][1]["more"])
            self.assertEqual(G.about(doc["windows"][0])["kept"]["font"], "PressStart2P-Regular:8")
            self.assertEqual(G.about(doc["windows"][0])["kind"], "k1")


if __name__ == "__main__":
    unittest.main()
