# SPDX-License-Identifier: AGPL-3.0-only
"""A net for text the detector missed: ink in no rectangle that looks like text.

    PALIMPSEST_DATA=<data> nice -n 19 <py> net.py IDS...    # where/ID/layer1.json gains "net"

Plain code, no game knowledge, run after the detector (layer1.py). Colour, never grey: text
whose lightness is close to its background's (red on blue) differs from it in colour.

- pieces: for each colour of the screen (measure.py's 3-bit colour ids), its 8-connected
  pieces no taller than a line and no wider than two glyphs; a piece whose centre lies in a
  detector rectangle is the detector's;
- ground: the pixels around a piece (two pixels out, those touching it left aside) that are
  neither its colour nor a colour lying against it (a shadow, an outline) must be mostly one
  colour, far from the piece's: text is drawn on a ground, scenery on more scenery; a piece that
  itself lies against another colour is that glyph's shadow or outline, not a glyph;
- lines: pieces of one colour on one ground, overlapping in height, close side by side, joined;
- on its ground: inside the line's box, nothing but the text's colour, its ground and colours
  lying only against the glyphs (a shadow, an outline), but for a few pixels; scenery mixes
  more colours;
- apart: lines of text do not overlap one another, bands of one drawing do;
- not a pattern: scenery repeats one drawing (tiles, windows, bricks); a line whose pieces are
  mostly copies of one another is left out;
- kept: a line of three pieces or more, about the height of the detector's lines (or of its
  own kind when the detector found none), neither a solid bar nor a speck; a line of one or two
  pieces only when a detector line beside it on the same row holds ink of the same colour and
  height (a lone digit beside its label).

Each kept line is a rectangle {"id": "N<n>", "rect", "found_by": "net", "text": ""}: the net
says where, it does not read.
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
from palimpsest.finder import tighten as T

GROUND_SHARE = 0.6     # share of a piece's surroundings in its ground's one colour
MAX_COLOURS = 256      # colours looked at, the most used first (the background aside)
MAX_PIECES = 4000      # pieces of one colour beyond which the colour is scenery
STRAY = 0.05          # share of a line's box allowed in colours that are neither text, ground nor shadow
DISTINCT = 0.6         # share of a line's pieces that must differ in shape from one another


def _inside(r, x, y):
    return r[0] <= x < r[2] and r[1] <= y < r[3]


def _ground(ids, lab, i, x0, y0, x1, y1, cid):
    """The one colour around a piece (two pixels out of its box), its share, or (None, 0).
    Pixels touching the piece itself are left out, and so is any colour lying against the
    piece (a shadow, an outline, body.py): what is drawn with the glyph is not its ground."""
    h, w = ids.shape
    X0, Y0, X1, Y1 = max(0, x0 - 2), max(0, y0 - 2), min(w, x1 + 2), min(h, y1 + 2)
    box = ids[Y0:Y1, X0:X1]
    pm = lab[Y0:Y1, X0:X1] == i
    near = cv2.dilate(pm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ring = np.ones(box.shape, bool)
    ring[y0 - Y0:y0 - Y0 + (y1 - y0), x0 - X0:x0 - X0 + (x1 - x0)] = False
    v = box[ring & ~near]
    v = v[v != cid]
    # colours lying against the piece are drawn with it (never the box's most common colour
    # around the piece, its likely ground)
    rest = box[~pm]
    rest = rest[rest != cid]
    if not rest.size:
        return None, 0.0
    ru, rc = np.unique(rest, return_counts=True)
    g0 = ru[np.argmax(rc)]
    drawn = []
    for o in np.unique(box[near & ~pm]):
        om = (box == o) & ~pm
        if o != cid and o != g0 and (om & near).sum() >= 0.5 * om.sum() and om.sum() >= 2:
            v = v[v != o]
            drawn.append(om)
    if v.size < 4:
        return None, 0.0
    u, c = np.unique(v, return_counts=True)
    k = int(np.argmax(c))
    g = int(u[k])
    share = c[k] / float(v.size)
    # the piece itself lying against another colour (it is a shadow or an outline, body.py)
    gm = box == g
    for om in drawn:
        if B._touch(pm, om) >= B.AGAINST:
            gp, go = B._touch(pm, gm), B._touch(om, gm)
            dr = B._down_right(pm, om)
            rev = B._down_right(om, pm)
            if dr >= B.DIRECTION or (dr < B.DIRECTION and rev < B.DIRECTION and gp > go + B.TIE):
                return None, 0.0
    return g, share


def _colour(cid):
    return np.array([(cid >> 10) & 31, (cid >> 5) & 31, cid & 31]) * 8 + 4


def _far(c1, c2):
    return int(np.abs(_colour(c1) - _colour(c2)).sum()) > M.FLAT_TOL


def net(a, lines, skip=()):
    """Rectangles for text the detector missed. lines: layer 1's detector lines; skip: areas
    where another finder decides (cells on a measured grid)."""
    h, w = a.shape[:2]
    ids = M._ids(a)
    rects = [l["rect"] for l in lines]
    hs = [r[3] - r[1] for r in rects]
    href = float(np.median(hs)) if hs else None
    top = 1.8 * href if href else 40
    u, c = np.unique(ids, return_counts=True)
    order = np.argsort(c)[::-1]
    bgc = int(u[order[0]])
    pieces = []
    for k in order[1:MAX_COLOURS + 1]:
        cid = int(u[k])
        if c[k] < 2:
            break
        n, lab, st, cen = cv2.connectedComponentsWithStats((ids == cid).astype(np.uint8), connectivity=8)
        if n - 1 > MAX_PIECES:
            continue
        for i in range(1, n):
            x, y, pw, ph, area = st[i]
            if ph > top or pw > 2 * top or area < 2:
                continue
            if any(_inside(r, cen[i][0], cen[i][1]) for r in rects):
                continue
            g, share = _ground(ids, lab, i, x, y, x + pw, y + ph, cid)
            if g is None or share < GROUND_SHARE or not _far(g, cid):
                continue
            shape = (lab[y:y + ph, x:x + pw] == i).tobytes() + bytes([pw, ph])
            pieces.append({"c": cid, "g": g, "r": [int(x), int(y), int(x + pw), int(y + ph)], "a": int(area),
                           "s": hash(shape)})
    # lines: one colour, one ground, overlapping in height, close side by side
    groups = {}
    for p in pieces:
        groups.setdefault((p["c"], p["g"]), []).append(p)
    found = []
    for (cid, g), ps in groups.items():
        ps.sort(key=lambda p: p["r"][0])
        par = list(range(len(ps)))

        def root(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for i, p in enumerate(ps):
            for j in range(i + 1, len(ps)):
                q = ps[j]
                lh = max(p["r"][3] - p["r"][1], q["r"][3] - q["r"][1], href or 0)
                if q["r"][0] - p["r"][2] > 0.8 * lh:
                    break
                ov = min(p["r"][3], q["r"][3]) - max(p["r"][1], q["r"][1])
                if ov >= 0.5 * min(p["r"][3] - p["r"][1], q["r"][3] - q["r"][1]):
                    par[root(j)] = root(i)
        lines_ = {}
        for i, p in enumerate(ps):
            lines_.setdefault(root(i), []).append(p)
        boxes = [[min(p["r"][0] for p in grp), min(p["r"][1] for p in grp),
                  max(p["r"][2] for p in grp), max(p["r"][3] for p in grp)] for grp in lines_.values()]
        for grp, r in zip(lines_.values(), boxes):
            lw, lh = r[2] - r[0], r[3] - r[1]
            # lines of text do not overlap one another; bands of one drawing do
            if any(o is not r and M._overlap([r[0], r[1], r[2] - 1, r[3] - 1], [o[0], o[1], o[2] - 1, o[3] - 1])
                   for o in boxes):
                continue
            fill = sum(p["a"] for p in grp) / float(lw * lh)
            if lh < 5 or fill > 0.7 or fill < 0.12:
                continue
            if href and not 0.6 * href <= lh <= 1.6 * href:
                continue
            if len(grp) >= 3 and lw >= 1.5 * lh:
                # scenery repeats one drawing (tiles, windows); a line of text rarely does
                if _stray(ids, r, cid, g) <= STRAY and len({p["s"] for p in grp}) >= DISTINCT * len(grp):
                    found.append(r)
            elif _beside(a, ids, r, cid, lines):
                found.append(r)
    # one rectangle per place: drop those mostly inside a detector's or a larger net rectangle
    found.sort(key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))
    keep = []
    for r in found:
        if any(_cover(r, s) > 0.5 for s in rects + keep):
            continue
        keep.append(r)
    keep = [r for r in keep if not any(_inside(s, (r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0) for s in skip)]
    keep.sort(key=lambda r: (r[1], r[0]))
    return [{"id": "N%d" % (i + 1), "rect": r, "found_by": "net", "text": ""} for i, r in enumerate(keep)]


def _stray(ids, r, cid, g):
    """Share of the line's box (one pixel out) that is neither the text's colour, nor its
    ground's, nor a colour lying only against the glyphs (a shadow, an outline)."""
    h, w = ids.shape
    box = ids[max(0, r[1] - 1):min(h, r[3] + 1), max(0, r[0] - 1):min(w, r[2] + 1)]
    tc = box == cid
    near = cv2.dilate(tc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    rest = ~tc & (box != g)
    stray = 0
    for o in np.unique(box[rest]):
        m = box == o
        if (m & near).sum() < 0.9 * m.sum():
            stray += int(m.sum())
    return stray / float(box.size)


def _cover(r, s):
    """Share of r inside s."""
    o = [max(r[0], s[0]), max(r[1], s[1]), min(r[2], s[2]), min(r[3], s[3])]
    if o[2] <= o[0] or o[3] <= o[1]:
        return 0.0
    return (o[2] - o[0]) * (o[3] - o[1]) / float((r[2] - r[0]) * (r[3] - r[1]))


def _beside(a, ids, r, cid, lines):
    """A detector line on the same row, near, holding ink of this colour and about this height."""
    lh = r[3] - r[1]
    for l in lines:
        s = l["rect"]
        sh = s[3] - s[1]
        ov = min(r[3], s[3]) - max(r[1], s[1])
        if ov < 0.5 * min(lh, sh) or not 0.7 * sh <= lh <= 1.4 * sh:
            continue
        if max(s[0] - r[2], r[0] - s[2]) > 4 * sh:
            continue
        if (ids[s[1]:s[3], s[0]:s[2]] == cid).sum() >= 4:
            return True
    return False
