# SPDX-License-Identifier: AGPL-3.0-only
"""How exact layer 1's rectangles are: each detector rectangle against the ink it holds.

    PALIMPSEST_DATA=<data> nice -n 19 <py> tighten.py IDS...   # where/ID/layer1.json gains "tight"

The ink is measure.py's own rule, with no game knowledge: the background of the rectangle grown
by MARGIN pixels (`_bg_kind`: flat when one colour fills half of it, else a gradient or a
translucent scene), then `_ink_mask`: off the flat colour, or, on anything else, brighter or
darker than the local background by a morphological top-hat; of that ink, only colours found inside
the detector's rectangle (INK_COLOUR_MIN pixels or more), so scenery of another colour touching
the glyphs is not taken in, while a word in another colour within the line is. The ink is then
split into the glyphs' bodies and what only lies against them (body.py: a drop shadow, an
outline); the rectangle is on the bodies, and what lies against them is recorded beside it, so
rows whose shadows touch the row below stay apart. Body pieces (8-connected) are kept
when at least half of their pixels lie inside the detector's rectangle and no other rectangle
of the screen holds more of them, so a glyph cut by the rectangle counts whole and a
neighbouring line's glyph does not, even where the two rectangles overlap. The tight rectangle
is the bounds of the kept pieces; "with_shadow" adds what lies against them.

Per side, the gap is signed in native pixels: positive when the detector's edge stands outside
the ink (loose), negative when it cuts into the ink. The ink is unsure where the background is
not flat (text on the scene, gradients), and where the kept ink runs on to the edge of the grown
rectangle (scenery touching the text): such rectangles say so ("sure": false).

    "tight": {"rect": [x0, y0, x1, y1] | null, "gap": [left, top, right, bottom] | null,
              "background": "flat" | "gradient" | "translucent", "sure": bool,
              "shadow": "shadow" | "outline" | null, "with_shadow": [x0, y0, x1, y1] | null}

Rectangles are exclusive (x1, y1 past the last pixel), like layer 1's.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

from palimpsest.finder import body as B
from palimpsest.finder import measure as M

MARGIN = 4             # native pixels around the detector's rectangle where the ink may go on
INK_COLOUR_MIN = 4     # pixels of a colour inside the detector's rectangle for it to be the text's


def _share(lab, n, W, r):
    """Per ink piece, how many of its pixels lie inside rectangle r (exclusive, picture pixels)."""
    m = np.zeros(lab.shape, bool)
    m[max(0, r[1] - W[1]):max(0, r[3] - W[1]), max(0, r[0] - W[0]):max(0, r[2] - W[0])] = True
    return np.bincount(lab[m], minlength=n)


def tight(a, rect, others=()):
    """The ink's bounds for one detector rectangle (exclusive), its signed gaps, the background.
    others: the screen's other detector rectangles."""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = rect
    W = [max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(w, x1 + MARGIN), min(h, y1 + MARGIN)]
    inc = [W[0], W[1], W[2] - 1, W[3] - 1]               # measure.py's rectangles are inclusive
    bg = M._bg_kind(a, inc)
    ink, _ = M._ink_mask(a, inc, bg)
    out = {"rect": None, "gap": None, "background": bg["kind"], "sure": bg["kind"] == "flat",
           "shadow": None, "with_shadow": None}
    if not ink.any():
        return out
    # only colours found inside the detector's rectangle; scenery of other colours touching the
    # glyphs is left out
    ids = M._ids(a[W[1]:W[3], W[0]:W[2]])
    inner = np.zeros_like(ink)
    inner[y0 - W[1]:y1 - W[1], x0 - W[0]:x1 - W[0]] = True
    u, c = np.unique(ids[ink & inner], return_counts=True)
    if c.size:
        ink &= np.isin(ids, u[c >= INK_COLOUR_MIN])
    if not ink.any():
        return out
    body, against, kind = B.split(ids, ink)
    out["shadow"] = kind
    if not body.any():
        return out
    n, lab = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    tot = np.bincount(lab.ravel(), minlength=n)
    ins = _share(lab, n, W, rect)
    keep = ins * 2 >= tot
    for o in others:
        keep &= _share(lab, n, W, o) <= ins
    keep[0] = False
    m = keep[lab]
    if not m.any():
        return out
    ys, xs = np.nonzero(m)
    t = [int(xs.min()) + W[0], int(ys.min()) + W[1], int(xs.max()) + 1 + W[0], int(ys.max()) + 1 + W[1]]
    out["rect"] = t
    s = against & cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ys, xs = np.nonzero(m | s)
    out["with_shadow"] = [int(xs.min()) + W[0], int(ys.min()) + W[1], int(xs.max()) + 1 + W[0], int(ys.max()) + 1 + W[1]]
    # ink running on to the grown rectangle's edge (not the picture's) is likely not the text
    if any(t[k] == W[k] and W[k] != lim for k, lim in enumerate((0, 0, w, h))):
        out["sure"] = False
    out["gap"] = [t[0] - x0, t[1] - y0, x1 - t[2], y1 - t[3]]
    return out
