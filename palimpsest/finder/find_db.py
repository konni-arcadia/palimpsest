# SPDX-License-Identifier: AGPL-3.0-only
"""Layer 1 with DBNet finding the text and the tightening on glyph bodies making it pixel-true.

    PALIMPSEST_DATA=<data> OMP_NUM_THREADS=2 nice -n 19 <py> find_db.py [--parts P,..] [--name N]
        [--set thresh=T,box=B,min_size=M,unclip=U,sides=S1+S2] [--once] [IDS]

--set: DBNet's own settings (dbnet.Detector's arguments; rapidocr's defaults otherwise).
--once: one timed run per screen instead of the median of REPEAT (for sweeps).

Writes where/ID/det_N.json (N: "db" by default): {"rects", "items", "ms", "parts"}, items as
layer 1's lines ({"rect", "found_by", "tight": {"rect", "with_shadow"}}), so cases.py and
detscore.py read it as a column. MeikiOCR is not used: what the text says is not read here.

Steps, the same on every screen (no rule per game, machine or kind of content):

1. DBNet (dbnet.py): its boxes, rapidocr's defaults, through onnxruntime alone.
2. On a ground that is not one colour (FLAT of a thin ring just outside the box), the ink is
   unsure: DBNet's box is kept ("as_found"), steps 3 to 5 leave it alone, and it is tightened
   at the end only inward, and only when the ink found keeps KEEP_WIDTH of the box's width.
   Elsewhere, lines apart: in each box, the glyph bodies (the ink of the box's own colours,
   shadows and outlines set aside by body.py) whose rows overlap by half the smaller height make
   one row; a piece much taller than the box's usual glyph (two rows' glyphs touching) makes no
   row; a row of only low pieces (under LINE_BAND of the tallest) is no line (a mark joins its
   line in "marks"; the cut-off part of a neighbouring row's glyph does not).
3. Each line tightened on its bodies (tighten.py).
4. Along the row: body pieces of the line's colours that lie within the line's rows and no
   farther than GAP line heights from it join it, one after another (a glyph DBNet left out at
   either end, a full stop, an opening bracket); then lines on one row closer than that are
   one line.
Every step after DBNet is a part that can be left out (--parts, a comma list; DEFAULT is what
paid on the twenty screens for its time; see DEFAULT for each one's share):
5. Other parts:
   - "marks": small body pieces (no larger than MARK of the line's height) just above or below a
     line, within its columns, join it (detached strokes, dots);
   - "cells": cells.py's runs of glyph cells where a grid is measured, where no line lies; and,
     as in find.py, a line over more than one row of cells gives way to the runs it covers;
   - "net": net.py's finds where no line lies.
"""

import json
import sys
import time

import cv2
import numpy as np
from PIL import Image

from palimpsest.finder import body as B
from palimpsest.finder import dbnet as D
from palimpsest.finder import measure as M
from palimpsest.finder import tighten as T

JOINED = 1.6          # a piece this many times the box's usual glyph height (upper quartile, at most the box's height) is two rows touching
LINE_BAND = 0.5        # a band of rows this share of the tallest band or more is a line of its own
GAP = 0.75             # line heights between a line and a piece that joins it along its row
ROW = 0.7              # share of a piece's rows within the line's rows for it to be on the row
OUT = 0.25             # a joining piece sticks out of the line's rows by at most this many glyph heights
TALL = 1.3             # a piece taller than this many line heights is not a glyph of the line
MARK = 0.5             # a detached mark no larger than this share of the line's height
MARK_GAP = 2           # pixels between a mark and its line
KEEP_WIDTH = 0.9       # on an unsure ground, tightening that loses more width than this is not trusted
SPACE = 1.5            # glyph heights: two lines of one row this close are one line (a full-width space
                       # between words is a glyph's cell; labels and figures of a panel lie farther apart)
SAME_SIZE = 0.7        # ... when their glyphs are of a height (the smaller at least this share of the other)
TONE = 0.25            # a box holding more distinct colours than this share of its pixels is continuous
                       # tone (compressed video, a painting: 0.40 to 0.67 measured), not a palette's
                       # (0.16 at most on the thirty screens)
TONES = 4              # its colours grouped into this many before the rules (ground, ink, shadow, edge)
REPEAT = 3
PARTS = ("split", "along", "marks", "cells", "net")
DEFAULT = ("split", "along", "marks", "cells")
# each paid on the twenty (cases passed of 61): all five 45; without cells 36, without marks 43,
# without split, along or the net 44. The net is left out all the same: one case for up to
# 0.6 s on a screen, against a second in all.


def _ink(a, W, colours_from=None):
    """Colour ids, ink, bodies and what lies against them, in window W (exclusive). With
    colours_from (a rectangle inside W), only the colours found there (INK_COLOUR_MIN or more)."""
    inc = [W[0], W[1], W[2] - 1, W[3] - 1]
    bg = M._bg_kind(a, inc)
    ink, _ = M._ink_mask(a, inc, bg)
    ids = M._ids(a[W[1]:W[3], W[0]:W[2]])
    if colours_from is not None and ink.any():
        r = colours_from
        inner = np.zeros_like(ink)
        inner[r[1] - W[1]:r[3] - W[1], r[0] - W[0]:r[2] - W[0]] = True
        u, c = np.unique(ids[ink & inner], return_counts=True)
        ink &= np.isin(ids, u[c >= T.INK_COLOUR_MIN])
    if not ink.any():
        z = np.zeros_like(ink)
        return ids, ink, z, z
    body, against, _ = B.split(ids, ink)
    return ids, ink, body, against


def _grow(r, by):
    return [r[0] - by, r[1] - by, r[2] + by, r[3] + by]


def _clip(r, w, h):
    return [max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3])]


def _pieces(a, box):
    """Body pieces (8-connected) of the box's own colours, half or more inside the box, as
    [x0, y0, x1, y1] on the screen."""
    h, w = a.shape[:2]
    W = _clip(_grow(box, T.MARGIN), w, h)
    _, _, body, _ = _ink(a, W, box)
    n, lab, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    inner = np.zeros(body.shape, bool)
    inner[box[1] - W[1]:box[3] - W[1], box[0] - W[0]:box[2] - W[0]] = True
    ins = np.bincount(lab[inner], minlength=n)
    out = []
    for i in range(1, n):
        x, y, pw, ph = (int(v) for v in st[i, :4])
        cx, cy = x + W[0] + pw / 2.0, y + W[1] + ph / 2.0
        if ins[i] * 2 >= st[i, 4] and box[0] <= cx < box[2] and box[1] <= cy < box[3]:
            out.append([x + W[0], y + W[1], x + pw + W[0], y + ph + W[1]])
    return out


def split_lines(a, box):
    """The lines inside one DBNet box, as (rect, glyph height, core rows: the row's own rows,
    marks aside). Pieces whose rows overlap by half
    the smaller height or more are one row (rows whose shadows or a stroke touch stay apart; a
    box DBNet drew down a column of a grid becomes its rows); a row of pieces all lower than
    LINE_BAND of the tallest is not a line."""
    ps = sorted(_pieces(a, box), key=lambda p: p[1])
    if not ps:
        return []
    med = min(float(np.percentile([p[3] - p[1] for p in ps], 75)), float(box[3] - box[1]))
    # a piece much taller than the box's usual glyph is two glyphs of touching rows: it does not
    # make rows (tightening still takes it in where it belongs)
    rows = []
    for p in ps:
        if p[3] - p[1] > JOINED * med:
            continue
        ph = p[3] - p[1]
        for r in rows:
            o = min(p[3], r["y1"]) - max(p[1], r["y0"])
            if o >= 0.5 * min(ph, r["gh"]):
                r["p"].append(p)
                r["y0"], r["y1"] = min(r["y0"], p[1]), max(r["y1"], p[3])
                r["gh"] = max(r["gh"], ph)
                break
        else:
            rows.append({"p": [p], "y0": p[1], "y1": p[3], "gh": ph})
    if not rows:
        return []
    tall = max(r["gh"] for r in rows)
    lines = [r for r in rows if r["gh"] >= LINE_BAND * tall]
    # a row of only low pieces is left out here: a mark of a line joins it later ("marks"), and
    # the cut-off part of a neighbouring row's glyph, inside a box drawn down a column, does not
    out = []
    for l in lines:
        hs = sorted(p[3] - p[1] for p in l["p"])
        out.append(([min(p[0] for p in l["p"]), min(p[1] for p in l["p"]),
                      max(p[2] for p in l["p"]), max(p[3] for p in l["p"])], hs[(3 * len(hs)) // 4],
                     (l["y0"], l["y1"])))
    return out


SMALL = 0.6            # a piece lower than this share of the glyph height is small (a dot, a stop)
SMALL_RUN = 2          # at most this many small pieces join at one end (more is a line of its own)
DOT = 0.35             # ... unless they are no larger than this share of it (an ellipsis, a stop)
WIDE = 1.5             # a piece wider than this many glyph heights is a rule or a frame, not a glyph


def along(a, t, gh, others):
    """Grow tight line t along its row: pieces of its colours within its rows and no farther
    than GAP glyph heights, glyphs first (no wider than WIDE glyph heights: a rule or a frame is
    not one), then at each end a short run of small pieces, or any run of dots."""
    h, w = a.shape[:2]
    reach = int(np.ceil(4 * gh))
    W = _clip([t[0] - reach, t[1] - 2, t[2] + reach, t[3] + 2], w, h)
    _, _, body, _ = _ink(a, W, t)
    if not body.any():
        return t
    n, lab, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    big, small = [], []
    for i in range(1, n):
        px, py, pw, ph = (int(v) for v in st[i, :4])
        gy0, gy1 = py + W[1], py + ph + W[1]
        inrow = max(0, min(gy1, t[3] + 1) - max(gy0, t[1] - 1)) / float(ph)
        if inrow < ROW or ph > TALL * gh or pw > WIDE * gh:
            continue
        if gy0 < t[1] - OUT * gh or gy1 > t[3] + OUT * gh:
            continue                                    # sticks out of the line's rows
        gx0, gx1 = px + W[0], px + pw + W[0]
        if any(o[0] <= (gx0 + gx1) / 2.0 < o[2] and o[1] <= (gy0 + gy1) / 2.0 < o[3] for o in others):
            continue                                    # another line's glyph
        (big if ph >= SMALL * gh else small).append((gx0, gx1, gy0, gy1))
    x0, y0, x1, y1 = t
    g = GAP * gh
    grew = True
    while grew:
        grew = False
        for c in big:
            if c[0] >= x0 and c[1] <= x1:
                continue
            if max(c[0] - x1, x0 - c[1]) <= g:
                x0, x1 = min(x0, c[0]), max(x1, c[1])
                grew = True
    for side in (1, -1):                                # right end, then left end
        run, edge = [], x1 if side > 0 else x0
        for c in sorted(small, key=lambda c: side * c[0]):
            gap = c[0] - edge if side > 0 else edge - c[1]
            if gap < -1:
                continue                                # already within the line
            if gap > g:
                break
            run.append(c)
            edge = c[1] if side > 0 else c[0]
        dots = all(max(c[1] - c[0], c[3] - c[2]) <= DOT * gh for c in run)
        if run and (len(run) <= SMALL_RUN or dots):
            for c in run:
                x0, x1 = min(x0, c[0]), max(x1, c[1])
    # the line keeps its rows (one pixel more at most): what joins along a row makes it longer,
    # never taller, so a line never reaches into the next one
    ys = [c[2] for c in big + small if x0 <= c[0] and c[1] <= x1] + [y0]
    ye = [c[3] for c in big + small if x0 <= c[0] and c[1] <= x1] + [y1]
    return [x0, max(t[1] - 1, min(ys)), x1, min(t[3] + 1, max(ye))]


def marks(a, t, others):
    """Small detached pieces just above or below line t, within its columns, join it."""
    h, w = a.shape[:2]
    lh = t[3] - t[1]
    W = _clip([t[0], t[1] - lh, t[2], t[3] + lh], w, h)
    _, _, body, _ = _ink(a, W, t)
    n, lab, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    out = list(t)
    for i in range(1, n):
        px, py, pw, ph, _ = st[i]
        gx0, gy0, gx1, gy1 = px + W[0], py + W[1], px + pw + W[0], py + ph + W[1]
        if max(pw, ph) > MARK * lh or gx0 < t[0] or gx1 > t[2]:
            continue
        if any(o[0] <= (gx0 + gx1) / 2.0 < o[2] and o[1] <= (gy0 + gy1) / 2.0 < o[3] for o in others):
            continue
        if 0 <= t[1] - gy1 <= MARK_GAP or 0 <= gy0 - t[3] <= MARK_GAP:
            out = [min(out[0], gx0), min(out[1], gy0), max(out[2], gx1), max(out[3], gy1)]
    return out


RING = 2               # pixels around a box where its ground is looked at
FLAT = 0.5             # share of that ring in one colour for the ground to be one colour


def _flat_ground(a, b):
    """The ground around box b is one colour: the ring RING pixels wide just outside it (dense
    text inside a box hides its ground from a test on the inside)."""
    h, w = a.shape[:2]
    o = _clip(_grow(b, RING), w, h)
    m = np.ones((o[3] - o[1], o[2] - o[0]), bool)
    m[b[1] - o[1]:b[3] - o[1], b[0] - o[0]:b[2] - o[0]] = False
    ids = M._ids(a[o[1]:o[3], o[0]:o[2]])[m]
    if not ids.size:
        return False
    return np.bincount(ids.ravel() - ids.min()).max() >= FLAT * ids.size


def _same_row(r, s):
    o = min(r[3], s[3]) - max(r[1], s[1])
    return o >= 0.6 * min(r[3] - r[1], s[3] - s[1])


def merge_rows(rects, cores, flags=None):
    """Lines on one row (their core rows overlapping, marks aside) closer than GAP glyph heights,
    or of glyphs of a height and closer than SPACE (a full-width space between words), or one
    mostly inside the other, are one line. `flags` (one per line, or None): what each line
    carries (a box kept as found); a merged line carries either's (any true)."""
    rects = [list(r) for r in rects]
    cores = [list(c) for c in cores]
    flags = [bool(f) for f in flags] if flags is not None else [False] * len(rects)
    changed = True
    while changed:
        changed = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                r, s = rects[i], rects[j]
                cr, cs = cores[i], cores[j]
                lh = min(cr[1] - cr[0], cs[1] - cs[0])
                gap = max(s[0] - r[2], r[0] - s[2])
                overlap = min(r[2], s[2]) > max(r[0], s[0]) and min(r[3], s[3]) > max(r[1], s[1])
                size = min(cr[1] - cr[0], cs[1] - cs[0]) >= SAME_SIZE * max(cr[1] - cr[0], cs[1] - cs[0])
                if flags[i] or flags[j]:
                    # a box kept as found joins only a line of its glyphs' height a space away (no
                    # mark, no smaller line beside it: those stood apart before and still do)
                    near = size and gap <= SPACE * lh
                else:
                    near = gap <= GAP * lh or (size and gap <= SPACE * lh) or (overlap and _inside(r, s))
                if _same_row([0, cr[0], 0, cr[1]], [0, cs[0], 0, cs[1]]) and near:
                    rects[i] = [min(r[0], s[0]), min(r[1], s[1]), max(r[2], s[2]), max(r[3], s[3])]
                    cores[i] = [min(cr[0], cs[0]), max(cr[1], cs[1])]
                    flags[i] = flags[i] or flags[j]
                    del rects[j]
                    del cores[j]
                    del flags[j]
                    changed = True
                    break
            if changed:
                break
    return rects, flags


def _inside(r, s, share=0.8):
    """One of the two lies mostly inside the other."""
    o = (min(r[2], s[2]) - max(r[0], s[0])) * (min(r[3], s[3]) - max(r[1], s[1]))
    return o >= share * min((r[2] - r[0]) * (r[3] - r[1]), (s[2] - s[0]) * (s[3] - s[1]))


def toned(a, boxes):
    """The frame with the colours of each continuous-tone box (TONE), in its window, grouped into TONES
    (k-means, the same seed every time): the rules below tell glyphs by their exact colours, which
    compressed video does not have (a line of it holds hundreds of colours, and its glyphs fall
    apart into pieces a pixel high). A palette's boxes are left as they are."""
    out = None
    h, w = a.shape[:2]
    for b in boxes:
        inner = a[b[1]:b[3], b[0]:b[2]].reshape(-1, 3)
        if inner.shape[0] < TONES or len(np.unique(inner, axis=0)) <= TONE * inner.shape[0]:
            continue
        W = _clip(_grow(b, T.MARGIN + 2), w, h)
        sub = a[W[1]:W[3], W[0]:W[2]].reshape(-1, 3)
        cv2.setRNGSeed(1)
        _, lab, cen = cv2.kmeans(sub.astype(np.float32), TONES, None,
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
        if out is None:
            out = a.copy()
        out[W[1]:W[3], W[0]:W[2]] = np.round(cen[lab.ravel()]).astype(np.uint8).reshape(W[3] - W[1], W[2] - W[0], 3)
    return a if out is None else out


def run(a, det, parts=DEFAULT):
    t0 = time.perf_counter()
    _, boxes, _ = det(a)
    t1 = time.perf_counter()
    a = toned(a, boxes)
    h, w = a.shape[:2]
    lines, kept = [], []
    for b in boxes:
        # on a ground that is not one colour the ink is unsure: DBNet's box stands as it is
        if not _flat_ground(a, b):
            kept.append(b)
        elif "split" in parts:
            lines += split_lines(a, b)
        else:
            ps = _pieces(a, b)
            lines.append((b, max([p[3] - p[1] for p in ps] or [b[3] - b[1]]), (b[1], b[3])))
    rs = [l[0] for l in lines] + kept
    tight = []
    for r, gh, core in lines:
        t = T.tight(a, r, [o for o in rs if o is not r]).get("rect")
        if t:
            tight.append((t, gh, core))
    ts = [t for t, _, _ in tight] + kept
    grown = [along(a, t, gh, [o for o in ts if o is not t]) if "along" in parts else t for t, gh, _ in tight]
    if "marks" in parts:
        grown = [marks(a, t, [o for o in grown if o is not t]) for t in grown]
    # the boxes kept as found (an unsure ground) are on their rows too: words DBNet drew apart there
    # (their rows: the ink's, tightened inward as at the end; DBNet's margin would join rows apart)
    kept_rows = []
    for b in kept:
        t = T.tight(a, b, [o for o in ts if o is not b]).get("rect")
        y0, y1 = (max(t[1], b[1]), min(t[3], b[3])) if t else (b[1], b[3])
        kept_rows.append((y0, y1) if y1 > y0 else (b[1], b[3]))
    rects, found = merge_rows(grown + [list(b) for b in kept], [c for _, _, c in tight] + kept_rows,
                              [False] * len(grown) + [True] * len(kept))
    items = [dict({"rect": r, "found_by": "dbnet"}, **({"as_found": True} if f else {})) for r, f in zip(rects, found)]
    if "cells" in parts:
        # as in find.py: where a grid's rows were measured, a line over more than one row of
        # cells gives way to the cell runs it covers; cells add what no line holds
        from palimpsest.finder import cells as C
        from palimpsest.finder import find as Fd
        grids, runs = C.find(a, rects)
        keep, add = [], [c for c in runs if c["new"]]
        for i in items:
            r = i["rect"]
            g = next((g for g in grids if g["cell"][1] and Fd._within(r, g["area"])), None)
            cover = [c for c in runs if not c["new"] and Fd._overlaps(c["rect"], r)] if g else []
            if g and r[3] - r[1] > 1.5 * g["cell"][1] and cover:
                add += [c for c in cover if c not in add]
                continue
            keep.append(i)
        items = keep + [{"rect": c["rect"], "found_by": "cells", "with_shadow": c["with_shadow"]} for c in add]
    if "net" in parts:
        from palimpsest.finder import net as N
        found = N.net(a, [{"rect": i["rect"], "id": "L%d" % k} for k, i in enumerate(items)])
        items += [{"rect": f["rect"], "found_by": "net"} for f in found
                  if not any(_inside(f["rect"], i["rect"], 0.5) for i in items)]
    every = [i["rect"] for i in items]
    for i in items:
        if i.get("as_found"):
            # tightened only inward, and only when the ink keeps nearly the box's width
            b = i["rect"]
            t = T.tight(a, b, [o for o in every if o is not b]).get("rect")
            if t:
                t = [max(t[0], b[0]), max(t[1], b[1]), min(t[2], b[2]), min(t[3], b[3])]
            if not t or t[2] - t[0] < KEEP_WIDTH * (b[2] - b[0]) or t[3] <= t[1]:
                t = b
            i["tight"] = {"rect": t, "with_shadow": t}
            continue
        if i["found_by"] == "cells":
            i["tight"] = {"rect": i["rect"], "with_shadow": i.pop("with_shadow")}
            continue
        t = T.tight(a, i["rect"], [o for o in every if o is not i["rect"]])
        i["tight"] = {"rect": t.get("rect") or i["rect"], "with_shadow": t.get("with_shadow") or t.get("rect") or i["rect"]}
    t2 = time.perf_counter()
    return items, [round(1000 * (t1 - t0), 1), round(1000 * (t2 - t1), 1)]
