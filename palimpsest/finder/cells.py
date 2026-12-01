# SPDX-License-Identifier: AGPL-3.0-only
"""Text drawn in fixed cells: the grid measured on the screen at hand, and the cells that hold a
glyph.

    grids, found = find(a, taken)

Never assumed: no machine or game says there is a grid. Per area of the screen (each window
measure.py finds, and the rest of the screen), on the glyph pieces of that area: ink off the
area's most common colour, split from its shadows and outlines by body.py, and of the bodies
only the pieces that can be glyph strokes (no larger than the largest cell, more than a speck,
and with the area's ground around them two pixels out: a portrait, a dither or a picture is not
on its ground):

- columns: for a cell width P (8, 6, 12, 16, the first that fits), the bodies' pixels counted
  by x modulo P; a grid when the nearly empty phases (LOW of the mean or less) are one run of one
  or two columns (the blank between two cells), every other phase well filled (FULL), the
  glyphs fill the cell's height (the taller quarter of the pieces at least FILLS of P: a period
  in scenery made of small pieces is not a grid of glyphs), and the area holds enough body;
- rows: the same by y; when the rows have no one phase (windows whose lines sit at different
  heights), each band of body rows between blank rows, about a cell high, is a row of cells;
- a cell holds a glyph when it holds a little body, no more than CELL_COLOURS colours of ink (a
  body colour and what lies against it), is not filled solid, none of its body pieces is
  larger than a cell (a portrait, a drawing), and not all of them are filled rectangles (lit
  windows, bricks: a glyph has strokes that turn);
- runs of glyph cells along a row, one empty cell allowed between, make rectangles on the bodies,
  unless the run's cells are mostly copies of one drawing (windows of a building, a tiled
  border: text rarely repeats one glyph cell after cell), or the run's box holds more than STRAY
  of ink that is neither a glyph stroke nor what lies against one (the walls around lit windows).

No grid seen in an area: nothing here; the detector and the net stand alone. Every run found is
returned, with "new" true when half its body or more lies in no detector rectangle (`taken`);
find.py decides which are kept.

    grids: [{"area": [x0, y0, x1, y1], "cell": [P, Py | null], "origin": [ox, oy | null]}]
    found: [{"id": "C<n>", "rect": [...], "found_by": "cells", "text": ""}]
"""

import cv2
import numpy as np

from palimpsest.finder import body as B
from palimpsest.finder import measure as M

SIZES = (8, 6, 12, 16)
FILLS = 0.5            # the taller quarter of the pieces at least this share of a cell's height
STRAY = 0.05           # share of a run's box in ink that is neither glyph stroke nor shadow
BLOCK = 0.85           # a body piece filling this share of its box is a block, not a stroke
CELL_COLOURS = 4       # a glyph cell: a body colour and what lies against it (shadow, outline)
DISTINCT = 0.6         # share of a run's cells (three or more) that must differ from one another
LOW = 0.3              # a phase this share of the mean or less is the blank between cells
FULL = 0.5             # every other phase at least this share of the mean
MIN_BODY = 150         # body pixels an area needs before a grid can be told
MAX_PIECES = 6000      # ink pieces beyond which an area is a picture
MAX_STROKES = 2000     # body pieces of stroke size beyond which an area is a picture
GROUND_AROUND = 0.5    # share of the ground two pixels around a body piece for it to be a stroke


def _phase(v, P):
    """The phase where a cell starts (just after its blank run), or None."""
    h = np.bincount(v % P, minlength=P).astype(float)
    low = h <= LOW * h.mean()
    if not low.any() or low.all() or (h[~low] < FULL * h.mean()).any():
        return None
    runs = [k for k in range(P) if low[k] and not low[k - 1]]       # starts of cyclic low runs
    if len(runs) != 1:
        return None
    k, n = runs[0], 0
    while low[(k + n) % P]:
        n += 1
    return (k + n) % P if n <= 2 else None


def _strokes(body, ink, mask, ids, against):
    """The body pieces that can be glyph strokes (see the module's note). Two pixels around a
    stroke lie the ground, what lies against glyphs, or more glyphs of its own colour (rows of
    text that touch); a speck of a picture has other colours around it."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    h, w = body.shape
    keep = np.zeros(n, bool)
    big = max(SIZES) + 1
    size_ok = (st[:, 2] <= big) & (st[:, 3] <= big) & (st[:, 4] >= 3)
    size_ok[0] = False
    if size_ok.sum() > MAX_STROKES:
        return np.zeros_like(body)
    for i in np.nonzero(size_ok)[0]:
        x, y, pw, ph, area = st[i]
        if pw > big or ph > big or area < 3:
            continue
        X0, Y0, X1, Y1 = max(0, x - 3), max(0, y - 3), min(w, x + pw + 3), min(h, y + ph + 3)
        pm = (lab[Y0:Y1, X0:X1] == i).astype(np.uint8)
        own = ids[Y0:Y1, X0:X1][pm.astype(bool)][0]
        far = cv2.dilate(pm, np.ones((7, 7), np.uint8)).astype(bool) & ~cv2.dilate(pm, np.ones((5, 5), np.uint8)).astype(bool)
        far &= mask[Y0:Y1, X0:X1]
        calm = ~ink[Y0:Y1, X0:X1] | against[Y0:Y1, X0:X1] | (ids[Y0:Y1, X0:X1] == own)
        if far.any() and (calm & far).sum() >= GROUND_AROUND * far.sum():
            keep[i] = True
    return keep[lab] & body


def _areas(a):
    h, w = a.shape[:2]
    out = []
    rest = np.ones((h, w), bool)
    for win in M.windows(a):
        x0, y0, x1, y1 = win["interior"]
        m = np.zeros((h, w), bool)
        m[y0:y1 + 1, x0:x1 + 1] = True
        out.append(([x0, y0, x1 + 1, y1 + 1], m))
        fx0, fy0, fx1, fy1 = win.get("frame", win["interior"])
        rest[max(0, fy0):fy1 + 1, max(0, fx0):fx1 + 1] = False
    out.append(([0, 0, w, h], rest))
    return out


def _rows(bm, P, oy, y0, y1):
    """Rows of cells: on the grid when its phase is known, else bands of body rows."""
    if oy is not None:
        start = y0 + ((oy - y0) % P)
        return [(max(y0, y), min(y1, y + P)) for y in range(start - P, y1, P) if min(y1, y + P) > max(y0, y)]
    prof = bm[y0:y1].any(1)
    out = []
    for s, e in M._runs(prof):
        hgt = e - s + 1
        if 0.5 * P <= hgt <= 1.5 * P:
            out.append((y0 + s, y0 + e + 1))
    return out


def find(a, taken=()):
    h, w = a.shape[:2]
    ids = M._ids(a)
    grids, found = [], []
    for area, mask in _areas(a):
        u, c = np.unique(ids[mask], return_counts=True)
        if not len(u):
            continue
        g = u[np.argmax(c)]
        gc = a[mask & (ids == g)][0]
        ink = (M._dist(a, gc) > M.FLAT_TOL) & mask
        if cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] > MAX_PIECES:
            continue
        body, against, _ = B.split(ids, ink)
        strokes = _strokes(body, ink, mask, ids, against)
        loose = ink & ~strokes & ~against                  # ink that is neither stroke nor shadow
        body = strokes
        ys, xs = np.nonzero(body)
        if len(xs) < MIN_BODY:
            continue
        grid = None
        hs = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)[2][1:, 3]
        tall = float(np.percentile(hs, 75)) if len(hs) else 0.0
        for P in SIZES:
            k = _phase(xs, P)
            if k is not None and tall >= FILLS * P:
                grid = (P, k)
                break
        if grid is None:
            continue
        P, ox = grid
        oy = _phase(ys, P)
        grids.append({"area": area, "cell": [P, P if oy is not None else None], "origin": [ox, oy]})
        n, lab, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = (st[1:, 2] > P + 1) | (st[1:, 3] > 1.5 * P)          # larger than a cell
        block = np.zeros(n, bool)                                      # a filled rectangle
        block[1:] = st[1:, 4] >= BLOCK * st[1:, 2] * st[1:, 3]
        tk = np.zeros((h, w), bool)
        for r in taken:
            tk[r[1]:r[3], r[0]:r[2]] = True
        x0, y0, x1, y1 = area
        cx0 = x0 + ((ox - x0) % P) - P
        for ra, rb in _rows(body & mask, P, oy, y0, y1):
            cells = []
            for c0 in range(cx0, x1, P):
                cx, ce = max(x0, c0), min(x1, c0 + P)
                cb = body[ra:rb, cx:ce]
                ok = cb.sum() >= 3 and cb.mean() <= 0.8
                if ok:
                    labs = np.unique(lab[ra:rb, cx:ce][cb])
                    ok = not big[labs].any() and not block[labs].all()
                if ok:
                    ok = len(np.unique(ids[ra:rb, cx:ce][ink[ra:rb, cx:ce]])) <= CELL_COLOURS
                cells.append(((cx, ce), ok))
            run = []
            for i, (cx, ok) in enumerate(cells + [(None, False), (None, False)]):
                if ok:
                    run.append(cx)
                    continue
                nxt = cells[i + 1][1] if i + 1 < len(cells) else False
                if run and nxt and cx is not None:
                    continue                            # one empty cell inside a run
                if run:
                    shapes = [body[ra:rb, c0:c1].tobytes() for c0, c1 in run]
                    if len(run) >= 3 and len(set(shapes)) < DISTINCT * len(run):
                        run = []
                        continue
                    rx0, rx1 = run[0][0], run[-1][1]
                    if loose[ra:rb, rx0:rx1].mean() > STRAY:
                        run = []
                        continue
                    rb_ = body[ra:rb, rx0:rx1]
                    yy, xx = np.nonzero(rb_)
                    if len(xx):
                        new = (rb_ & ~tk[ra:rb, rx0:rx1]).sum() * 2 >= rb_.sum()
                        r = [rx0 + int(xx.min()), ra + int(yy.min()), rx0 + int(xx.max()) + 1, ra + int(yy.max()) + 1]
                        sh = against[r[1]:min(h, r[3] + 2), r[0]:min(w, r[2] + 2)] & cv2.dilate(
                            body[r[1]:min(h, r[3] + 2), r[0]:min(w, r[2] + 2)].astype(np.uint8),
                            np.ones((3, 3), np.uint8)).astype(bool)
                        sy, sx = np.nonzero(sh)
                        ws = r if not len(sx) else [r[0], r[1], max(r[2], r[0] + int(sx.max()) + 1),
                                                    max(r[3], r[1] + int(sy.max()) + 1)]
                        found.append((r, new, ws, "shadow" if len(sx) else None))
                    run = []
    seen, uniq = set(), []                              # areas overlap: one run once
    for f in found:
        if tuple(f[0]) not in seen:
            seen.add(tuple(f[0]))
            uniq.append(f)
    found = sorted(uniq, key=lambda f: (f[0][1], f[0][0]))
    return grids, [{"id": "C%d" % (i + 1), "rect": r, "found_by": "cells", "text": "", "new": new,
                    "with_shadow": ws, "shadow": sk} for i, (r, new, ws, sk) in enumerate(found)]
