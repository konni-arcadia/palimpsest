# SPDX-License-Identifier: AGPL-3.0-only
"""Menus and panels laid out in cells: what a block's lines hold, cell by cell.

A block whose lines sit side by side in columns (a status panel, a shop's items and prices,
options to choose from on one row), or a list of three short items or more, is a table. Its
OCR lines are cut into cells at wide gaps and where figures start or stop; a cursor at the
start of a line (a triangle pointing right) is not part of its cell. The translator gives one
line per cell to translate, and the writer draws each in its cell's place: the columns keep
their x, figures keep their pixels, the cursor stays as it is. A cell with no Japanese in it
(HP, LV, a label in Latin letters) is kept as drawn like the figures.
"""

import re

import numpy as np

PROSE = set("。．！？!?…‥「」『』")  # running text ends sentences: a block with any of these is no table
FIGURE = re.compile(r"^[0-9０-９/／×x:：%+\-.．,]+$")  # what a cell of figures holds
DIGIT = re.compile(r"[0-9０-９]")
NEUTRAL = set("/／×x:：%+-.．,")  # goes with the characters before it, figures or text
JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")
GAP = 1.8     # a gap this many glyphs wide between two characters ends a cell
KANJI = re.compile(r"[㐀-鿿]")
COUNTER = set("個人匹本枚頭円年月日時分秒歳度番階倍第章話部巻幕")  # kanji a figure runs into (3人, 第2, 第1章)
ROW = 0.5     # share of the shorter of two cells' heights they must share to sit on one row
LIST = 3      # lines a block of short lines needs, with no columns, to be a list
SHORT = 8     # characters a list item, or a line with a comma (、), has at most
LONG = 14     # characters a cell of text has at most: a longer one is running text
NEAR = 6      # glyph heights at most between two cells of a row in different blocks
INK = 48      # colour distance from the background that marks ink (erase.TEXT_DIST)
GHOST = set("、。")  # what MeikiOCR reads in a blank between two words or columns (no ink there)
ZERO = {"ロ", "口"}  # a 0 read as katakana or kanji, alone in its cell


def ink(frame, box):
    """The ink in box (x, y, w, h): pixels far from the box's most common colour."""
    x, y, w, h = box
    crop = frame[max(0, y):y + h, max(0, x):x + w].astype(np.int16)
    if not crop.size:
        return np.zeros((0, 0), bool)
    flat = crop.reshape(-1, 3)
    values, counts = np.unique(flat // 8, axis=0, return_counts=True)
    bg = values[counts.argmax()] * 8 + 4
    return np.abs(crop - bg).sum(axis=2) > INK


def cursor(frame, box):
    """Width in pixels, from the box's left edge, of a cursor drawn there: a triangle pointing
    right (▶ filled or ▷ hollow), the first shape of ink, apart from what follows. Each column of
    it spans no more than the one before and stays centred on it, down to a point. None when
    the first shape is not one."""
    m = ink(frame, box)
    cols = [np.nonzero(m[:, c])[0] for c in range(m.shape[1])]
    start = next((c for c, rows in enumerate(cols) if len(rows)), None)
    if start is None:
        return None
    end = start
    while end < len(cols) and len(cols[end]):
        end += 1
    if end - start == 1 and len(cols[start]) >= 0.9 * m.shape[0]:
        # A window's border the line's box took in: the cursor is the next shape.
        start = next((c for c in range(end, len(cols)) if len(cols[c])), None)
        if start is None:
            return None
        end = start
        while end < len(cols) and len(cols[end]):
            end += 1
    if end >= len(cols) or end - start < 2:
        return None
    spans = [(rows[0], rows[-1]) for rows in cols[start:end]]
    tall = spans[0][1] - spans[0][0] + 1
    if tall < 4 or tall > 0.9 * m.shape[0] + 1 or max(b - a + 1 for a, b in spans) > tall:
        return None
    mid = (spans[0][0] + spans[0][1]) / 2
    for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
        if a1 < a0 or b1 > b0 or abs((a1 + b1) / 2 - mid) > max(0.5, tall / 8):
            return None
    last = spans[-1][1] - spans[-1][0] + 1
    if last > max(2, tall / 2) or (end - start) < tall / 3 or end - start > tall:
        return None
    # As tall as half the line at least: not a speck of the scene (a star).
    if tall < m.shape[0] / 2:
        return None
    return end


def kind(text):
    """What a cell holds: figures, or anything else with no Japanese in it, kept as drawn
    ("figures"), or text to translate."""
    t = text.strip()
    return "figures" if FIGURE.match(t) or t in ZERO or not JAPANESE.search(t) else "text"


def cut(frame, reading):
    """A line's cells, [{box, text, kind, cursor, chars}], from MeikiOCR's characters: cut where two
    characters are GAP glyphs apart (and three times the line's usual gap) and where figures
    start or stop. A cursor at the line's start is left out of the first cell (cursor: its
    box)."""
    # A comma or a full stop over a blank (no ink in its box) is the gap between two columns.
    chars = [c for c in reading.get("chars") or [] if c["box"][2] > 0
             and not (c["char"] in GHOST and not ink(frame, c["box"]).any())]
    x, y, w, h = reading["box"]
    if not chars:
        return [{"box": list(reading["box"]), "text": reading["text"] or "", "kind": kind(reading["text"] or ""),
                 "cursor": None, "chars": []}]
    pointer = None
    # A mark the pipeline found at the line's start (pipeline.markers: a cursor of any shape).
    reach = reading.get("marker") or cursor(frame, (x, y, min(w, chars[0]["box"][0] + chars[0]["box"][2] - x + 2), h))
    if reach is not None and len(chars) > 1:
        # The cursor was read as a character (ト, ル, い): it goes, and the cell starts after it.
        pointer = [x, y, reach, h]
        chars = chars[1:]
    glyph = float(np.median([c["box"][2] for c in chars]))
    figure = []
    for c in chars:
        figure.append(bool(DIGIT.match(c["char"])) if c["char"] not in NEUTRAL or not figure else figure[-1])
    gaps = [b["box"][0] - (a["box"][0] + a["box"][2]) for a, b in zip(chars, chars[1:])]
    # Letters spaced wide (credits) are one cell: a cell ends at a gap far wider than the usual.
    wide = max(GAP * glyph, 3 * float(np.median(gaps))) if gaps else 0
    groups = [[chars[0]]]
    for k, (a, b) in enumerate(zip(chars, chars[1:])):
        gap = gaps[k]
        # Figures stand apart from text in a panel (命中 94, even glued to a kanji label: 命中108,
        # 10必殺) or follow a Latin label (HP18/18); a figure set in a sentence (8つの, ドライブ2に,
        # 3人, 第2) stays in it.
        word = b if figure[k] else a
        glued = bool(KANJI.match(word["char"])) and word["char"] not in COUNTER
        if gap >= wide or figure[k] != figure[k + 1] and \
                (gap >= glyph / 2 or not JAPANESE.search(word["char"]) or glued):
            groups.append([b])
        else:
            groups[-1].append(b)
    out = []
    for g in groups:
        x0 = min(c["box"][0] for c in g)
        x1 = max(c["box"][0] + c["box"][2] for c in g)
        text = "".join(c["char"] for c in g)
        out.append({"box": [x0, y, x1 - x0, h], "text": text, "kind": kind(text), "cursor": None, "chars": g})
    # The line's box reaches the ink the characters' boxes may miss at its ends.
    if pointer is None and x < out[0]["box"][0]:
        out[0]["box"] = [x, y, out[0]["box"][0] + out[0]["box"][2] - x, h]
    if x + w > out[-1]["box"][0] + out[-1]["box"][2]:
        out[-1]["box"][2] = x + w - out[-1]["box"][0]
    out[0]["cursor"] = pointer
    return out


def same_row(a, b):
    ay0, ay1 = a[1], a[1] + a[3]
    by0, by1 = b[1], b[1] + b[3]
    return min(ay1, by1) - max(ay0, by0) >= ROW * min(a[3], b[3])


def apart(a, b):
    """Pixels between two boxes side by side (0 when they overlap across)."""
    return max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))


def tables(frame, groups):
    """{block: its cells in reading order (rows top to bottom, each left to right)} for the
    blocks laid out as a table. A table has no punctuation that ends a sentence (nor a comma in
    a line longer than SHORT), no cell of text longer than LONG unless a cursor points at it, a
    cell of Japanese text, and either cells side by side on a row (its own, or another block's
    NEAR glyphs away at most: the grouping may put two columns in two blocks), figures next to
    text, LIST lines of at most SHORT characters, or a cursor. A block of one cell is one when it has a cursor or sits on a row with
    another block's cell (one option of several side by side)."""
    lines = {g["block"]: [cut(frame, r) for r in g["readings"]] for g in groups}
    cut_up = {b: [c for cs in ls for c in cs] for b, ls in lines.items()}
    out = {}
    for g in groups:
        # Each line's text as its cells read it: without the blanks read as commas.
        texts = ["".join(c["text"] for c in cs) for cs in lines[g["block"]]]
        cells = cut_up[g["block"]]
        if any(PROSE & set(t) or "..." in t or "、" in t and len(t) > SHORT for t in texts) or \
                not any(c["kind"] == "text" and JAPANESE.search(c["text"]) for c in cells):
            continue
        pointed = any(c["cursor"] for c in cells)  # a menu: its cursor stays where it is
        if not pointed and any(c["kind"] == "text" and len(c["text"]) > LONG for c in cells):
            continue
        others = [c for b, cs in cut_up.items() if b != g["block"] for c in cs]
        side = any(same_row(a["box"], b["box"]) for i, a in enumerate(cells) for b in cells[i + 1:]) or \
            any(same_row(a["box"], b["box"]) and apart(a["box"], b["box"]) <= NEAR * min(a["box"][3], b["box"][3])
                for a in cells for b in others)
        mixed = {c["kind"] for c in cells} == {"figures", "text"}
        listed = len(g["readings"]) >= LIST and all(len(t) <= SHORT for t in texts)
        if not (side or mixed or listed or pointed):
            continue
        rows = []
        for c in sorted(cells, key=lambda c: c["box"][1]):
            row = next((r for r in rows if same_row(r[0]["box"], c["box"])), None)
            if row:
                row.append(c)
            else:
                rows.append([c])
        out[g["block"]] = [c for r in rows for c in sorted(r, key=lambda c: c["box"][0])]
    return out
