# SPDX-License-Identifier: AGPL-3.0-only
"""Layer 1 from three finders, tightened on the glyph bodies.

    PALIMPSEST_DATA=<data> nice -n 19 <py> find.py IDS...    # where/ID/layer1.json

After the detector (layer1.py, whose lines are kept as they are):

1. cells (cells.py): per area, the cell grid measured on the screen at hand; where one is seen,
   runs of glyph cells that no detector rectangle already holds;
2. the net (net.py): ink in no rectangle that looks like text;
3. every detector and net rectangle tightened on the glyph bodies (tighten.py), shadows recorded
   beside; a cells rectangle is already on the bodies, measured on its area's ground.

What decides where finders meet: the detector's rectangle stands, unless it lies in an area
whose cell rows were measured and, tightened, spans more than one row of cells (rows touching,
a line read across two): then it yields to the runs of cells it covers. Cells otherwise add
only what no detector rectangle holds. Where a cell run lies, the net's rectangle over it gives
way; elsewhere the net adds what neither holds.

layer1.json keeps the detector's lines under "detected"; "lines" are those that stand, and it
gains "cells", "grids", "net", "yielded" (detector lines that gave way to cells) and the times
"cells_ms", "net_ms", "tight_ms".
"""

import json
import sys
import time

import numpy as np
from PIL import Image

from palimpsest.finder import cells as C
from palimpsest.finder import net as N
from palimpsest.finder import tighten as T


def _within(r, area):
    cx, cy = (r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0
    return area[0] <= cx < area[2] and area[1] <= cy < area[3]


def _overlaps(r, s):
    return min(r[2], s[2]) > max(r[0], s[0]) and min(r[3], s[3]) > max(r[1], s[1])


def run(a, lines):
    t0 = time.perf_counter()
    taken = [l["rect"] for l in lines]
    grids, runs = C.find(a, taken)
    t1 = time.perf_counter()
    net = N.net(a, lines)
    t2 = time.perf_counter()
    for l in lines:
        l["tight"] = T.tight(a, l["rect"], [o["rect"] for o in lines if o is not l])
    keep, cells = [], [r for r in runs if r["new"]]
    for l in lines:
        t = l["tight"].get("rect") or l["rect"]
        g = next((g for g in grids if g["cell"][1] and _within(t, g["area"])), None)
        if g and t[3] - t[1] > 1.5 * g["cell"][1]:
            cover = [r for r in runs if not r["new"] and _overlaps(r["rect"], t)]
            if cover:
                l["yields_to_cells"] = True
                cells += [r for r in cover if r not in cells]
                continue
        keep.append(l)
    lines = keep
    for i, r in enumerate(sorted(cells, key=lambda r: (r["rect"][1], r["rect"][0])), 1):
        r["id"] = "C%d" % i
        r.pop("new", None)
    net = [n for n in net if not any(_overlaps(n["rect"], c["rect"]) for c in cells)]
    every = lines + net + cells
    for l in lines + net:
        l["tight"] = T.tight(a, l["rect"], [o["rect"] for o in every if o is not l])
    for l in cells:                                     # already on the bodies, measured on the area's ground
        l["tight"] = {"rect": l["rect"], "gap": [0, 0, 0, 0], "background": "flat", "sure": True,
                      "shadow": l.pop("shadow", None), "with_shadow": l.pop("with_shadow", l["rect"])}
    t3 = time.perf_counter()
    ms = [round(1000 * v, 1) for v in (t1 - t0, t2 - t1, t3 - t2)]
    return grids, lines, cells, net, ms
