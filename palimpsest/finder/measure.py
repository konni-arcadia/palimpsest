# SPDX-License-Identifier: AGPL-3.0-only
"""Measure a screen's typographic structure from one capture, with plain code.

    from measure import measure
    doc = measure(rgb)            # rgb: H x W x 3 uint8 array; nothing else is given

One method for every screen: no game, no machine, no memory, no model. Every value comes with a
confidence, and a value the code cannot read is None with a reason ("why") rather than a guess.
All coordinates are in the capture's pixels; rectangles are [x0, y0, x1, y1], inclusive.

The steps, each on the pixels in front of it:

1. the pixel grid: the capture's integer upscale on each axis (2 on y for doubled lines), then
   the work is done on the native pixels;
2. the tile grid: 8 x 8 blocks repeat exactly at one phase on a tile-based screen, and at none
   on a bitmap or 3D one;
3. windows, two ways merged: flat interiors (a region of one colour that fills its rectangle
   once its holes, the text, are filled), and frames (rings of straight lines of one colour);
   the frame is then read outward from the interior band by band, the background kind from the
   interior, and which window lies on top where two overlap;
4. per window, the ink (pixels off the background), its colours (body, shadow, outline), the
   text lines (body top and bottom from the glyphs' own tops and bottoms, a row of dakuten
   above), the line pitch, the cell (a fixed advance is a column grid where every cell boundary
   is blank), runs and columns, and the alignment the runs show;
5. marks that are not text (filled triangles: cursors, arrows), and text outside any window
   (strong thin strokes on the scene, grouped in lines of glyph-sized marks).
"""

import time

import cv2
import numpy as np

TILE_SIZES = (8,)
MIN_WIN_W, MIN_WIN_H = 16, 8          # native pixels
MAX_FRAME = 8                         # widest frame band stack read, native pixels
FLAT_TOL = 24                         # sum of absolute channel differences still "the same colour"


def unknown(why):
    return {"value": None, "why": why}


# ------------------------------------------------------------------ 1. pixel grid

def _axis_scale(diff):
    """diff[i]: the line i differs from line i + 1. Largest k (and phase) such that lines repeat
    in blocks of k. Returns (k, phase, confidence)."""
    n = len(diff)
    if n < 8 or not diff.any():
        return 1, 0, 0.0
    best = (1, 0, 1.0)
    for k in (8, 7, 6, 5, 4, 3, 2):
        for p in range(k):
            # inside a block: pairs (i, i + 1) with (i - p + 1) % k != 0 must be equal
            idx = np.arange(n)
            inside = ((idx - p + 1) % k) != 0
            if inside.sum() < 4:
                continue
            equal = 1.0 - diff[inside].mean()
            across = diff[~inside].mean() if (~inside).any() else 0.0
            if equal >= 0.985 and across > 0.02:
                return k, p, round(float(equal), 3)
    return best


def pixel_grid(a):
    f = a.astype(np.int16)
    dx = (np.abs(f[:, 1:] - f[:, :-1]).sum(2) > 6).mean(0) > 0.0   # column i differs from i+1
    dy = (np.abs(f[1:] - f[:-1]).sum(2) > 6).mean(1) > 0.0
    sx, px, cx = _axis_scale(dx)
    sy, py, cy = _axis_scale(dy)
    return sx, sy, px, py, min(cx, cy) if (sx > 1 or sy > 1) else 1.0


# ------------------------------------------------------------------ helpers

def _ids(a):
    """Colour of each pixel as one int (quantised by 3 bits per channel)."""
    q = (a >> 3).astype(np.int32)
    return (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]


def _rgb(c):
    return [int(v) for v in c]


def _dist(a, c):
    return np.abs(a.astype(np.int16) - np.asarray(c, np.int16)).sum(-1)


def _runs(mask):
    """[(start, end)] of True runs in a 1-D bool array (end inclusive)."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0] - 1
    return list(zip(s.tolist(), e.tolist()))


def _mode(vals):
    vals = list(vals)
    if not vals:
        return None
    u, c = np.unique(np.asarray(vals), return_counts=True)
    return int(u[np.argmax(c)])


# ------------------------------------------------------------------ 2. tile grid

def tile_grid(a):
    """A tile-based screen is built from a small set of t x t tiles laid on a grid: cut at the
    grid's phase, the screen holds few distinct non-uniform blocks; cut at any other phase, each
    pair of neighbouring tiles makes new blocks. The ratio of the typical count to the smallest
    says whether there is such a phase. Periodic textures and straight lines repeat at every
    phase alike and do not move the ratio."""
    h, w = a.shape[:2]
    ids = _ids(a).astype(np.int64)
    rng = np.random.default_rng(7)
    out = None
    for t in TILE_SIZES:
        if h < 4 * t or w < 4 * t:
            continue
        weights = rng.integers(1, 2 ** 61, size=(t * t,), dtype=np.int64)
        distinct = np.zeros((t, t))
        for py in range(t):
            for px in range(t):
                ny, nx = (h - py) // t, (w - px) // t
                blk = ids[py:py + ny * t, px:px + nx * t].reshape(ny, t, nx, t).transpose(0, 2, 1, 3)
                blk = blk.reshape(-1, t * t)
                b = blk[~(blk == blk[:, :1]).all(1)]
                distinct[py, px] = len(np.unique((b * weights).sum(1))) if len(b) else 0
        if distinct.max() < 16:
            continue
        best = np.unravel_index(np.argmin(distinct), distinct.shape)
        ratio = float(np.median(distinct) / max(1.0, distinct[best]))
        res = {"size": t, "phase": [int(best[1]), int(best[0])], "distinct": int(distinct[best]),
               "typical": float(np.median(distinct)), "ratio": round(ratio, 2)}
        if ratio >= 1.3:
            res["conf"] = round(min(0.95, 0.5 + (ratio - 1.3)), 2)
            return res
        if ratio <= 1.1:
            res.update(size=None, conf=round(min(0.9, 0.5 + (1.1 - ratio) * 4), 2),
                       why="no phase where the screen is made of fewer blocks: not tile-based")
        else:
            res.update(size=None, conf=0.0,
                       why="cannot tell: one phase holds slightly fewer distinct blocks (ratio %.2f)" % ratio)
        out = out or res
    return out or {"size": None, "conf": 0.0, "why": "cannot tell: too little drawn"}


# ------------------------------------------------------------------ 3. windows

def _flat_interiors(a, ids):
    """Regions of one colour that fill their rectangle once holes are filled."""
    h, w = ids.shape
    u, cnt = np.unique(ids, return_counts=True)
    order = np.argsort(cnt)[::-1]
    found = []
    for k in order[:24]:
        if cnt[k] < MIN_WIN_W * MIN_WIN_H:
            break
        mask = (ids == u[k]).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, n):
            x, y, ww, hh, area = st[i]
            if ww < MIN_WIN_W or hh < MIN_WIN_H or area < 0.3 * ww * hh:
                continue
            if x == 0 and y == 0 and ww == w and hh == h:
                continue
            comp = (lab[y:y + hh, x:x + ww] == i).astype(np.uint8)
            # trim sparse edge rows and columns (a notch or a gap that lets the colour leak out)
            for _ in range(6):
                cut = False
                if comp.shape[0] > MIN_WIN_H and comp[0].mean() < 0.3:
                    comp, y, hh, cut = comp[1:], y + 1, hh - 1, True
                if comp.shape[0] > MIN_WIN_H and comp[-1].mean() < 0.3:
                    comp, hh, cut = comp[:-1], hh - 1, True
                if comp.shape[1] > MIN_WIN_W and comp[:, 0].mean() < 0.3:
                    comp, x, ww, cut = comp[:, 1:], x + 1, ww - 1, True
                if comp.shape[1] > MIN_WIN_W and comp[:, -1].mean() < 0.3:
                    comp, ww, cut = comp[:, :-1], ww - 1, True
                if not cut:
                    break
            # pixels outside the component reachable from the bbox's border
            pad = np.pad(1 - comp, 1, constant_values=1)
            m2, l2 = cv2.connectedComponents(pad, connectivity=4)
            outside = (l2 == l2[0, 0])[1:-1, 1:-1] & (comp == 0)
            fill = 1.0 - outside.sum() / float(ww * hh)
            if fill < 0.93:
                continue
            # rows/columns at the edges must be mostly the region's colour (a rectangle, not a blob)
            edge = sorted([comp[0].mean(), comp[-1].mean(), comp[:, 0].mean(), comp[:, -1].mean()])
            if edge[0] < 0.3 or edge[1] < 0.6:
                continue       # one side may be cut by a window lying on top
            x1, y1 = x + ww - 1, y + hh - 1
            touches = (x == 0) + (y == 0) + (x1 == w - 1) + (y1 == h - 1)
            if touches >= 2:
                continue       # a background, not a window's interior
            # enclosure: just outside each side, the colour changes
            col = a[lab == i][0]
            sides = []
            for (ys, xs) in ((slice(y, y1 + 1), x - 1), (slice(y, y1 + 1), x1 + 1)):
                if 0 <= xs < w:
                    sides.append((_dist(a[ys, xs], col) > FLAT_TOL).mean())
            for (ys, xs) in ((y - 1, slice(x, x1 + 1)), (y1 + 1, slice(x, x1 + 1))):
                if 0 <= ys < h:
                    sides.append((_dist(a[ys, xs], col) > FLAT_TOL).mean())
            sides.sort()
            if len(sides) < 2 or sides[0] < 0.25 or sides[1] < 0.5:
                continue       # one side may run under a window lying on top
            found.append({"interior": [int(x), int(y), int(x1), int(y1)], "bg_colour": _rgb(col),
                          "fill": round(float(fill), 3), "source": "flat"})
    return found


def _line_runs(a, axis, min_len):
    """Straight runs of one colour with an edge along them (a frame's line).
    axis 0: horizontal runs (per row); returns [(fixed, start, end, colour)]."""
    f = a.astype(np.int16)
    if axis == 1:
        f = f.transpose(1, 0, 2)
    n, m = f.shape[:2]
    same = np.abs(f[:, 1:] - f[:, :-1]).sum(2) <= 6
    up = np.ones((n, m), bool)
    dn = np.ones((n, m), bool)
    up[1:] = np.abs(f[1:] - f[:-1]).sum(2) > FLAT_TOL
    dn[:-1] = np.abs(f[:-1] - f[1:]).sum(2) > FLAT_TOL
    out = []
    for r in range(n):
        for s, e in _runs(same[r]):
            e = e + 1
            if e - s + 1 < min_len:
                continue
            if up[r, s:e + 1].mean() < 0.8 and dn[r, s:e + 1].mean() < 0.8:
                continue
            out.append((r, s, e, tuple(int(v) for v in f[r, s])))
    return out


def _frame_rings(a):
    h, w = a.shape[:2]
    L = max(16, min(w, h) // 10)
    hor = _line_runs(a, 0, L)
    ver = _line_runs(a, 1, max(8, L // 2))
    if len(hor) > 4000 or len(ver) > 4000:
        return []
    vidx = {}
    for (x, y0, y1, c) in ver:
        vidx.setdefault(x, []).append((y0, y1, c))
    rings = []
    hor.sort()
    for i, (ya, xa0, xa1, ca) in enumerate(hor):
        for (yb, xb0, xb1, cb) in hor[i + 1:]:
            if yb - ya < 6:
                continue
            if abs(xa0 - xb0) > 3 or abs(xa1 - xb1) > 3:
                continue
            if sum(abs(p - q) for p, q in zip(ca, cb)) > FLAT_TOL:
                continue
            x0, x1 = min(xa0, xb0), max(xa1, xb1)
            ok = []
            for side in (0, 1):
                xs = range(x0 - 4, x0 + 2) if side == 0 else range(x1 - 1, x1 + 5)
                got = False
                for x in xs:
                    for (v0, v1, cv) in vidx.get(x, []):
                        cover = (min(v1, yb - 2) - max(v0, ya + 2) + 1) / float(max(1, yb - ya - 3))
                        if cover >= 0.8 and sum(abs(p - q) for p, q in zip(cv, ca)) <= FLAT_TOL:
                            got = x
                            break
                    if got is not False:
                        break
                ok.append(got)
            if ok[0] is False or ok[1] is False:
                continue
            rings.append({"rect": [int(ok[0]), int(ya), int(ok[1]), int(yb)], "colour": list(ca)})
            break   # the nearest matching bottom closes this top line
    return rings


def _group_rings(rings):
    """Nested rings a few pixels apart are one window's frame."""
    groups = []
    for r in sorted(rings, key=lambda r: -(r["rect"][2] - r["rect"][0]) * (r["rect"][3] - r["rect"][1])):
        x0, y0, x1, y1 = r["rect"]
        for g in groups:
            X0, Y0, X1, Y1 = g["outer"]
            if abs(x0 - X0) <= 8 and abs(y0 - Y0) <= 8 and abs(x1 - X1) <= 8 and abs(y1 - Y1) <= 8:
                g["rings"].append(r)
                g["outer"] = [min(X0, x0), min(Y0, y0), max(X1, x1), max(Y1, y1)]
                break
        else:
            groups.append({"outer": list(r["rect"]), "rings": [r]})
    for g in groups:
        ins = [r["rect"] for r in g["rings"]]
        g["inner"] = [max(r[0] for r in ins) + 1, max(r[1] for r in ins) + 1,
                      min(r[2] for r in ins) - 1, min(r[3] for r in ins) - 1]
    return groups


def _band_colour(px):
    """A frame band's colour: one colour over most of it, or None."""
    if len(px) == 0:
        return None
    ids = _ids(px[None])[0]
    u, c = np.unique(ids, return_counts=True)
    k = np.argmax(c)
    if c[k] / float(len(ids)) >= 0.7:
        return px[ids == u[k]][0]
    # a two-colour dither (the colours alternate pixel by pixel) counts as one band
    if len(u) >= 2 and len(ids) >= 4:
        top2 = np.sort(c)[::-1][:2].sum() / float(len(ids))
        if top2 >= 0.9 and (ids[1:] != ids[:-1]).mean() >= 0.8:
            return px.mean(0)
    return None


def _walk_frame(a, interior, bg):
    """From the interior outward, band by band, while bands are frame-like (one colour or a
    dither, not the interior's colour) and not the start of a wide surrounding area."""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = interior
    out = []
    widths = []
    for side in range(4):
        cols, raw, dith = [], [], []
        for d in range(1, MAX_FRAME + 2):
            if side == 0:
                x = x0 - d
                if x < 0:
                    break
                band = a[y0:y1 + 1, x]
            elif side == 1:
                y = y0 - d
                if y < 0:
                    break
                band = a[y, x0:x1 + 1]
            elif side == 2:
                x = x1 + d
                if x >= w:
                    break
                band = a[y0:y1 + 1, x]
            else:
                y = y1 + d
                if y >= h:
                    break
                band = a[y, x0:x1 + 1]
            # trim the corners (rounded) and the overlap with other windows: middle 80%
            n = len(band)
            band = band[n // 10: n - n // 10] if n > 10 else band
            c = _band_colour(band)
            cols.append(c)
            raw.append(_ids(band[None])[0])
            dith.append(c is not None and len(np.unique(raw[-1])) >= 2 and (raw[-1][1:] != raw[-1][:-1]).mean() >= 0.8)
            if c is None:
                break
        # frame bands: leading frame-like bands; stop where a colour then runs 4+ bands on
        width = 0
        for i, c in enumerate(cols):
            if c is None:
                break
            if bg is not None and np.abs(np.asarray(c, float) - bg).sum() <= FLAT_TOL:
                break      # the interior's colour again: another window's interior, or the inside
            run = 1
            for j in range(i + 1, len(cols)):
                same = (np.array_equal(raw[j], raw[i]) if dith[i] or dith[j] else
                        cols[j] is not None and np.abs(np.asarray(cols[j], float) - np.asarray(c, float)).sum() <= FLAT_TOL)
                if cols[j] is not None and same:
                    run += 1
                else:
                    break
            if run >= 4 and i + run >= len(cols):
                break      # a wide area of one colour around the window, not a frame band
            if run >= 5:
                break
            width = i + 1
        widths.append(min(width, MAX_FRAME))
    # a frame is drawn alike on its four sides (a bottom may be a pixel or two thicker): a side
    # much wider than the others has walked on into a neighbouring window's frame
    # (opposite sides compared: pixels may not be square)
    widths = [min(wd, widths[(k + 2) % 4] + 1) if widths[(k + 2) % 4] > 0 else wd
              for k, wd in enumerate(widths)]
    fx0, fy0, fx1, fy1 = x0 - widths[0], y0 - widths[1], x1 + widths[2], y1 + widths[3]
    return [fx0, fy0, fx1, fy1], widths


def _bg_kind(a, interior):
    x0, y0, x1, y1 = interior
    sub = a[y0:y1 + 1, x0:x1 + 1]
    ids = _ids(sub)
    u, c = np.unique(ids, return_counts=True)
    k = np.argmax(c)
    top = c[k] / float(ids.size)
    colour = sub[ids == u[k]][0]
    if top >= 0.5:
        return {"kind": "flat", "colour": _rgb(colour), "conf": round(float(min(1.0, top + 0.2)), 2)}
    # gradient: each row nearly one colour, rows differ
    rows = []
    for r in range(sub.shape[0]):
        ur, cr = np.unique(ids[r], return_counts=True)
        rows.append(cr.max() / float(ids.shape[1]))
    rows = np.array(rows)
    if np.median(rows) >= 0.6:
        return {"kind": "gradient", "colour": _rgb(np.median(sub.reshape(-1, 3), 0)), "conf": 0.6}
    return {"kind": "translucent", "colour": _rgb(np.median(sub.reshape(-1, 3), 0)),
            "conf": round(float(min(0.9, 1.0 - top)), 2)}


def _overlap(r, s):
    x0, y0 = max(r[0], s[0]), max(r[1], s[1])
    x1, y1 = min(r[2], s[2]), min(r[3], s[3])
    return None if x1 < x0 or y1 < y0 else [x0, y0, x1, y1]


def _area(r):
    return max(0, r[2] - r[0] + 1) * max(0, r[3] - r[1] + 1)


def windows(a):
    ids = _ids(a)
    flats = _flat_interiors(a, ids)
    groups = _group_rings(_frame_rings(a))
    wins = []
    used = set()
    for f in flats:
        inter = f["interior"]
        match = None
        for gi, g in enumerate(groups):
            gi_in = g["inner"]
            if all(abs(p - q) <= 4 for p, q in zip(inter, gi_in)) or (
                    _overlap(inter, gi_in) == inter and _area(inter) >= 0.8 * _area(gi_in)):
                match = gi
                break
        bg = np.asarray(f["bg_colour"], float)
        frame, widths = _walk_frame(a, inter, bg)
        win = {"interior": inter, "bg": {"kind": "flat", "colour": f["bg_colour"],
                                          "conf": round(min(1.0, f["fill"]), 2)}}
        if match is not None:
            used.add(match)
            g = groups[match]
            frame = [min(frame[0], g["outer"][0]), min(frame[1], g["outer"][1]),
                     max(frame[2], g["outer"][2]), max(frame[3], g["outer"][3])]
            win["frame_conf"] = 0.9
        else:
            win["frame_conf"] = 0.7 if min(widths) > 0 else 0.4
        if min(widths) == 0 and match is None:
            # some side has no band: a panel with no drawn frame on that side
            win["frame_note"] = "no frame band on %d side(s)" % sum(1 for x in widths if x == 0)
        win["frame"] = frame
        win["widths"] = widths
        wins.append(win)
    for gi, g in enumerate(groups):
        if gi in used:
            continue
        inner = g["inner"]
        if inner[2] - inner[0] < MIN_WIN_W or inner[3] - inner[1] < MIN_WIN_H:
            continue
        # skip rings inside an already found interior that are only text underlines etc.
        if any(_overlap(inner, w["interior"]) == inner for w in wins):
            continue
        bgk = _bg_kind(a, inner)
        # a ring around a flat interior that the flat finder refused (too much text) is still a window
        wins.append({"interior": inner, "frame": g["outer"], "frame_conf": 0.8, "bg": bgk})
    # drop windows nested wholly inside another window's interior with the same background
    # (inner panels are kept: they have a frame of their own)
    keep = []
    for i, w in enumerate(wins):
        dup = False
        for j, v in enumerate(wins):
            if i != j and _overlap(w["frame"], v["frame"]) == w["frame"] and w["frame"] != v["frame"] \
                    and w["bg"]["colour"] == v["bg"]["colour"] and _overlap(w["frame"], v["interior"]) == w["frame"] \
                    and w.get("frame_conf", 0) < 0.6:
                dup = True
        if not dup:
            keep.append(w)
    wins = keep
    # which lies on top where two overlap: the one whose outer frame line stays drawn inside the other
    for i, w in enumerate(wins):
        w["above"] = []
    for i, w in enumerate(wins):
        for j, v in enumerate(wins):
            if j <= i:
                continue
            ov = _overlap(w["frame"], v["frame"])
            if ov is None or ov == w["frame"] or ov == v["frame"]:
                continue
            sw = _edge_visible(a, w, v)
            sv = _edge_visible(a, v, w)
            if sw is None and sv is None:
                continue
            sw = 0.0 if sw is None else sw     # no frame line of w crosses v: nothing of w shows there
            sv = 0.0 if sv is None else sv
            if abs(sw - sv) < 0.2:
                continue
            if sw > sv:
                w["above"].append(j)
            else:
                v["above"].append(i)
    # a side with no frame band that runs under a window lying on top: hidden, not missing; it
    # is taken as wide as the other sides
    for j, v in enumerate(wins):
        wd = v.get("widths")
        if not wd or max(wd) == 0:
            continue
        x0, y0, x1, y1 = v["interior"]
        strips = [[x0 - 2, y0, x0 - 1, y1], [x0, y0 - 2, x1, y0 - 1], [x1 + 1, y0, x1 + 2, y1], [x0, y1 + 1, x1, y1 + 2]]
        others = sorted(x for x in wd if x > 0)
        for side in range(4):
            if wd[side] == 0 and any(j in w["above"] and _overlap(w["frame"], strips[side]) for w in wins):
                wd[side] = others[len(others) // 2]
        v["frame"] = [x0 - wd[0], y0 - wd[1], x1 + wd[2], y1 + wd[3]] if not v.get("frame_conf", 0) >= 0.9 \
            else [min(v["frame"][0], x0 - wd[0]), min(v["frame"][1], y0 - wd[1]),
                  max(v["frame"][2], x1 + wd[2]), max(v["frame"][3], y1 + wd[3])]
    return wins


def _hidden_by(wins, i):
    """Frames of the windows lying on top of window i (or, when the order is not known, of the
    smaller windows overlapping it)."""
    w = wins[i]
    out = []
    for j, v in enumerate(wins):
        if j == i or _overlap(v["frame"], w["interior"]) is None:
            continue
        if _overlap(w["frame"], v["frame"]) == w["frame"]:
            continue       # v holds w
        if i in v["above"] or (j not in w["above"] and _area(v["frame"]) < _area(w["frame"])):
            out.append(v["frame"])
    return out


def _edge_visible(a, w, v):
    """Fraction of w's innermost frame line (just outside its interior) that keeps the frame's
    colour inside v's frame rectangle."""
    x0, y0, x1, y1 = w["interior"]
    fr = w["frame"]
    pts = []
    if fr[0] < x0:
        pts += [(y, x0 - 1) for y in range(y0, y1 + 1)]
    if fr[2] > x1:
        pts += [(y, x1 + 1) for y in range(y0, y1 + 1)]
    if fr[1] < y0:
        pts += [(y0 - 1, x) for x in range(x0, x1 + 1)]
    if fr[3] > y1:
        pts += [(y1 + 1, x) for x in range(x0, x1 + 1)]
    if not pts:
        return None
    vf = v["frame"]
    inside = [p for p in pts if vf[0] <= p[1] <= vf[2] and vf[1] <= p[0] <= vf[3]]
    outside = [p for p in pts if not (vf[0] <= p[1] <= vf[2] and vf[1] <= p[0] <= vf[3])]
    if len(inside) < 3 or len(outside) < 3:
        return None
    ref = np.median(np.array([a[p] for p in outside]), 0)
    vals = np.array([a[p] for p in inside]).astype(float)
    return float((np.abs(vals - ref).sum(1) <= FLAT_TOL).mean())


# ------------------------------------------------------------------ 4. ink and text

def _ink_mask(a, rect, bg):
    x0, y0, x1, y1 = rect
    sub = a[y0:y1 + 1, x0:x1 + 1]
    if bg["kind"] == "flat":
        return _dist(sub, bg["colour"]) > FLAT_TOL, "off the flat background"
    L = sub.astype(np.float32).mean(2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    top = L - cv2.morphologyEx(L, cv2.MORPH_OPEN, k)
    black = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k) - L
    med = float(np.median(L))
    bright, dark = int((L > med + 60).sum()), int((L < med - 60).sum())
    # the text is the minority far from the typical level of the interior
    # the scene seen through the window has contrast too, weaker than the drawn text's
    if bright >= dark:
        thr = max(60.0, 0.6 * float(np.percentile(top, 99.5)))
        return top > thr, "brighter than the local background"
    thr = max(60.0, 0.6 * float(np.percentile(black, 99.5)))
    return black > thr, "darker than the local background"


def _ink_colours(sub, ink):
    """Body colour, and a shadow (a colour sitting down-right of the body) or an outline."""
    if ink.sum() < 6:
        return {"body": None, "shadow": None, "outline": None, "conf": 0.0}
    ids = _ids(sub)
    u, c = np.unique(ids[ink], return_counts=True)
    order = np.argsort(c)[::-1]
    cols = [(int(u[k]), int(c[k])) for k in order[:4]]
    body = cols[0][0]
    shadow = outline = None
    if len(cols) >= 2:
        for cand, n in cols[1:3]:
            if n < 0.08 * ink.sum():
                continue
            m_c = ids == cand
            for b, s in ((cols[0][0], cand), (cand, cols[0][0])):
                mb, ms = ids == b, ids == s
                sh = np.zeros_like(mb)
                sh[1:, 1:] |= mb[:-1, :-1]
                sh[1:, :] |= mb[:-1, :]
                sh[:, 1:] |= mb[:, :-1]
                frac = (ms & sh).sum() / float(max(1, ms.sum()))
                # a shadow is darker and lies down/right of the body
                if frac >= 0.75:
                    bc = sub[mb][0].astype(int).sum()
                    sc = sub[ms][0].astype(int).sum()
                    if sc < bc:
                        body, shadow = b, s
                        break
            if shadow is not None:
                break
            # outline: the candidate surrounds the body on every side
            mb = ids == cols[0][0]
            around = np.zeros_like(mb)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                around |= np.roll(np.roll(mb, dy, 0), dx, 1)
            if (m_c & around).sum() / float(max(1, m_c.sum())) >= 0.9 and n >= 0.3 * cols[0][1]:
                outline = cand
    if shadow is None and outline is None:
        # a shadow outside the ink mask (text on a textured background): the pixels down-right of
        # the body that are not ink share one colour, where a scene would show many
        mb = ids == body
        sh = np.zeros_like(mb)
        sh[1:, 1:] = mb[:-1, :-1]
        sh &= ~ink
        if sh.sum() >= 10:
            uu, cc = np.unique(ids[sh], return_counts=True)
            k = int(np.argmax(cc))
            if cc[k] >= 0.5 * sh.sum() and sub[ids == uu[k]][0].astype(int).sum() < sub[mb][0].astype(int).sum():
                shadow = int(uu[k])

    def rgb(i):
        return None if i is None else _rgb(sub[ids == i][0])
    conf = cols[0][1] / float(ink.sum())
    return {"body": rgb(body), "shadow": rgb(shadow), "outline": rgb(outline),
            "conf": round(float(min(1.0, 0.4 + conf)), 2)}


def _is_triangle(comp):
    """A filled isosceles triangle (cursor, arrow): seen along its axis, each line of pixels is
    one run, centred on the axis, shrinking by a steady step from a wide base to a tip."""
    h, w = comp.shape
    if not (3 <= h <= 16 and 3 <= w <= 16):
        return None
    for name, m in (("down", comp), ("right", comp.T)):
        spans = []
        for row in m:
            r = _runs(row)
            if len(r) != 1:
                spans = None
                break
            spans.append(r[0])
        if not spans or len(spans) < 3:
            continue
        lens = np.array([e - s + 1 for s, e in spans])
        mids = np.array([(s + e) / 2.0 for s, e in spans])
        if np.ptp(mids) > 1.5:
            continue
        d = np.diff(lens)
        for sign, nm in ((-1, name), (1, {"down": "up", "right": "left"}[name])):
            dd = d * -sign if sign == 1 else d
            if (dd < 0).all() and np.ptp(dd) <= 2 and lens.max() >= 5 and lens.min() <= 2:
                return nm
    return None


def _text(a, rect, bg, aspect=1.0, hide=()):
    """Lines, runs, grid and alignment of the ink inside rect (native pixels). aspect: a native
    pixel's height over its width, so that a glyph body (rows) reads as a width (columns)."""
    x0, y0, x1, y1 = rect
    sub = a[y0:y1 + 1, x0:x1 + 1]
    ink, how = _ink_mask(a, rect, bg)
    ink = ink.copy()
    for hx0, hy0, hx1, hy1 in hide:
        ink[max(0, hy0 - y0):max(0, hy1 - y0 + 1), max(0, hx0 - x0):max(0, hx1 - x0 + 1)] = False
    # a 1-px margin inside the interior often holds the frame's corner ornaments
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    marks = []
    H, Wd = ink.shape
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        comp = lab[y:y + hh, x:x + ww] == i
        tri = _is_triangle(comp)
        if tri:
            # a mark stands apart: no other ink within 2 px around it
            ya, yb, xa, xb = max(0, y - 2), min(H, y + hh + 2), max(0, x - 2), min(Wd, x + ww + 2)
            if (ink[ya:yb, xa:xb] & (lab[ya:yb, xa:xb] != i)).any():
                tri = None
            # nor sits inside a run of glyphs (ink close on both sides in its rows)
            band = ink[y:y + hh]
            if tri and band[:, max(0, x - 5):x].any() and band[:, x + ww:x + ww + 5].any():
                tri = None
        touches = x == 0 or y == 0 or x + ww == Wd or y + hh == H
        if tri:
            marks.append({"kind": "triangle " + tri, "box": [int(x + x0), int(y + y0),
                                                             int(x + x0 + ww - 1), int(y + y0 + hh - 1)],
                          "conf": 0.7})
            ink[lab == i] = False
        elif touches and (ww <= 3 or hh <= 3) and (ww > 2 * hh or hh > 2 * ww or area <= 6):
            ink[lab == i] = False       # corner ornaments, frame bleed
    colours = _ink_colours(sub, ink)
    prof = ink.sum(1)
    bands = [(s, e) for s, e in _runs(prof > 0)]
    # glyph components with their tops and bottoms
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    comps = [tuple(int(v) for v in st[i]) for i in range(1, n)]
    # merge a thin band with the band just below it (dakuten, furigana-free accents)
    merged = []
    for s, e in bands:
        if merged and s - merged[-1][1] <= 2 and (merged[-1][1] - merged[-1][0] + 1) <= 3:
            ps, pe, _ = merged[-1]
            merged[-1] = (ps, e, True)
        else:
            merged.append((s, e, False))
    lines = []
    for s, e, dak in merged:
        hh = e - s + 1
        if hh < 3:
            continue
        cs = [c for c in comps if c[1] >= s and c[1] + c[3] - 1 <= e]
        # the glyph body: the rows that carry a fair share of the line's ink (a dakuten row or a
        # few kanji rising above the kana carry little)
        lo = s if not dak else next((b0 for b0, b1 in bands if b0 > s and b1 <= e), s)
        # per row, how many glyphs (column segments) it touches
        segs = _runs(ink[lo:e + 1].any(0))
        pr = np.zeros(e - lo + 1)
        for g0, g1 in segs:
            pr += ink[lo:e + 1, g0:g1 + 1].any(1)
        rows = np.where(pr >= 0.4 * pr.max())[0]
        top, bot = lo + int(rows[0]), lo + int(rows[-1])
        # dakuten: small separate marks (two strokes or a ring) standing above the body
        n_dak = len([c for c in cs if c[1] + c[3] - 1 < top and c[3] <= 4 and c[2] <= 4])
        cols = ink[s:e + 1].any(0)
        body_cols = ink[top:bot + 1].any(0)
        lines.append({"band": [s, e], "top": top, "bottom": bot, "dakuten": bool(dak or n_dak >= 1),
                      "cols": cols, "body_cols": body_cols, "runs": _runs(cols), "ncomp": len(cs)})
    # drop lines that are only a stray dot or two
    lines = [l for l in lines if l["ncomp"] >= 2 or (l["bottom"] - l["top"]) >= 5]
    res = {"ink_how": how, "ink": colours, "marks": marks}
    if not lines:
        res["lines"] = []
        return res
    bodies = [l["bottom"] - l["top"] + 1 for l in lines]
    body = int(np.median(bodies))
    # line pitch from bottoms (the baseline is steadier than tops)
    bots = [l["bottom"] for l in lines]
    if len(bots) >= 2:
        d = np.diff(bots)
        p0 = int(min(d))
        if p0 >= body and all(abs(x - round(x / p0) * p0) <= 1 for x in d):
            pitch = {"value": p0, "conf": 0.9 if (np.abs(d - p0) <= 1).all() else 0.6}
        else:
            pitch = unknown("lines are not on one pitch (gaps %s)" % d.tolist())
    else:
        pitch = unknown("one line only")
    wbody = max(3, int(round(body * aspect)))
    # runs: split each line at gaps wider than about one and a half glyph bodies, and at gutters
    # (columns blank in every line of a list of three lines or more)
    gap = max(int(round(1.6 * wbody)), 6)
    gutter = np.zeros(ink.shape[1], bool)
    if len(lines) >= 3:
        anyink = np.zeros(ink.shape[1], bool)
        for l in lines:
            anyink |= l["cols"]
        xs = np.where(anyink)[0]
        for g0, g1 in _runs(~anyink):
            if g0 > xs.min() and g1 < xs.max() and g1 - g0 + 1 >= max(3, wbody // 2):
                gutter[g0:g1 + 1] = True
    for l in lines:
        rr = []
        for s0, e0 in l["runs"]:
            if rr and s0 - rr[-1][1] - 1 < gap and not gutter[rr[-1][1] + 1:s0].any():
                rr[-1] = (rr[-1][0], e0)
            else:
                rr.append((s0, e0))
        l["runs"] = rr
    # cell: a fixed advance is a column grid whose boundaries are blank inside every run
    cell = _cell(lines, wbody)
    out_lines = [{"top": l["top"], "bottom": l["bottom"], "dakuten": l["dakuten"],
                  "runs": [[int(s0), int(e0)] for s0, e0 in l["runs"]]} for l in lines]
    cols_, align = _columns_align(out_lines, cell, wbody, sub.shape[1])
    res.update(lines=out_lines, body={"value": body, "conf": 0.8 if len(set(bodies)) == 1 else 0.6},
               pitch=pitch, cell=cell, columns=cols_, align=align)
    return res


def _cell(lines, body):
    """A fixed advance: a column grid whose boundaries fall on blank columns of the glyph bodies
    (dakuten rows left out) in nearly every line, with most cells inked. The smallest such
    advance wins; none means proportional text or glyphs that touch."""
    prep = []
    for l in lines:
        cols = l["body_cols"]
        cum = np.concatenate([[0], np.cumsum(cols)])
        for r0, r1 in l["runs"]:
            xs = np.where(cols[r0:r1 + 1])[0]
            if len(xs) == 0:
                continue
            prep.append((cols, cum, r0 + xs.min(), r0 + xs.max()))
    total = sum(int(c[lo:hi + 1].sum()) for c, _, lo, hi in prep)
    lo_p, hi_p = max(4, int(body * 0.5)), max(6, int(body * 2.2)) + 1
    # every column strictly inside a run, and whether it is blank
    X = np.concatenate([np.arange(lo + 1, hi) for _, _, lo, hi in prep] or [np.zeros(0, int)])
    B = np.concatenate([~c[lo + 1:hi] for c, _, lo, hi in prep] or [np.zeros(0, bool)]).astype(float)
    score = {}
    for p in range(lo_p - 1, hi_p + 2):
        ph = X % p
        tot = np.bincount(ph, minlength=p)
        hit = np.bincount(ph, weights=B, minlength=p)
        frac = np.where(tot >= 6, hit / np.maximum(tot, 1), 0.0)
        k = int(np.argmax(frac))
        score[p] = (float(frac[k]), k)
    # the advance stands out: its boundaries are blank far more often than at other pitches
    med = float(np.median([v[0] for v in score.values()])) if score else 0.0
    best = None
    for p in range(lo_p, hi_p):
        sc, ph = score[p]
        side = max(score[p - 1][0], score[p + 1][0])
        if sc >= 0.5 and sc - med >= 0.3 and sc - side >= 0.2:
            best = (p, sc, ph)
            break
    if best is None:
        weak = [p for p in range(lo_p, hi_p) if score[p][0] - med >= 0.2 and score[p][0] >= 0.45]
        if weak:
            return unknown("a pitch of %d stands out only weakly (glyphs may touch their cell edges)" % weak[0])
    if best:
        p, score, ph = best
        return {"value": int(p), "origin_mod": int((ph + 1) % p), "conf": round(float(min(0.95, score)), 2)}
    if total > 6 * body:
        return {"value": 0, "conf": 0.5, "why": "no column grid with blank boundaries: proportional or touching glyphs"}
    return unknown("too little text to tell a column grid")


def _cluster(vals, tol):
    vals = sorted(vals)
    out = []
    for v in vals:
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def _columns_align(lines, cell, body, width):
    """Column starts (left edges shared by runs) and the alignment the runs show: each run votes
    for the edge (left, right) or centre it shares with the most other runs; equal votes for left
    and right (runs of one length) are settled by the margins in a single column, else left
    unsaid."""
    runs = [(r[0], r[1]) for l in lines for r in l["runs"]]
    c = cell.get("value") or 0
    cl = _cluster([r[0] for r in runs], 2)
    columns = [int(round(np.median(g))) for g in cl]
    tol = max(2, c // 4)
    tol_c = max(2, (c or body) // 3)

    def groups(vals, t):
        lab = {}
        for g in _cluster(sorted(set(vals)), t):
            for v in g:
                lab[v] = g[0]
        cnt = {}
        for v in vals:
            cnt[lab[v]] = cnt.get(lab[v], 0) + 1
        return [cnt[lab[v]] for v in vals]

    gl = groups([r[0] for r in runs], tol)
    gr = groups([r[1] for r in runs], tol)
    gc = groups([(r[0] + r[1]) // 2 for r in runs], tol_c)
    votes = {"left": 0, "right": 0, "centre": 0, "tie": 0}
    for a_, b_, c_ in zip(gl, gr, gc):
        m = max(a_, b_, c_)
        if m < 2:
            continue
        if a_ == m and b_ == m:
            votes["tie"] += 1
        elif a_ == m:
            votes["left"] += 1
        elif b_ == m:
            votes["right"] += 1
        else:
            votes["centre"] += 1
    best = max(("left", "right", "centre"), key=lambda k: votes[k])
    n = sum(votes.values())
    if n == 0:
        # no two runs share an edge: the margins of the text block to the interior
        align = _align_single((min(r[0] for r in runs), max(r[1] for r in runs)), width, body, c)
    elif votes[best] > votes["tie"] and votes[best] > 0:
        others = max(v for k, v in votes.items() if k not in (best, "tie"))
        if votes[best] == others:
            align = unknown("runs split between alignments")
        else:
            align = {"value": best, "conf": round(min(0.9, 0.4 + 0.1 * votes[best]), 2), "runs": votes[best]}
    elif len(columns) == 1:
        # one column of runs of one length: the margins to the interior say which edge is held
        align = _align_single((min(r[0] for r in runs), max(r[1] for r in runs)), width, body, c)
        if align.get("value") is None:
            align = unknown("runs share both edges (equal lengths): left or right cannot be told")
    else:
        align = unknown("runs share both edges (equal lengths): left or right cannot be told")
    if c and align.get("value"):
        on = [((r[0] - cell["origin_mod"]) % c) <= 1 for r in runs]
        align["on_cell_grid"] = bool(all(on))
    return columns, align


def _align_single(run, width, body, c):
    ml = run[0]
    mr = width - 1 - run[1]
    unit = max(c, body, 4)
    if abs(ml - mr) <= 2 and ml > 1.5 * unit:
        return {"value": "centre", "conf": 0.5, "runs": 1}
    if ml <= 1.5 * unit and mr > ml + unit:
        return {"value": "left", "conf": 0.5, "runs": 1}
    if mr <= 1.5 * unit and ml > mr + unit:
        return {"value": "right", "conf": 0.5, "runs": 1}
    return unknown("one run, margins do not say")


# ------------------------------------------------------------------ 5. text outside windows

def _free_text(a, wins):
    h, w = a.shape[:2]
    covered = np.zeros((h, w), bool)
    for win in wins:
        x0, y0, x1, y1 = win["frame"]
        covered[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
    L = a.astype(np.float32).mean(2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    top = L - cv2.morphologyEx(L, cv2.MORPH_OPEN, k)
    ink = (top > 90) & ~covered
    # text strokes are thin and bright, sitting on darker surroundings; group by rows
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    glyphs = [tuple(int(v) for v in st[i]) for i in range(1, n) if 3 <= st[i][3] <= 24 and st[i][2] <= 24
              and st[i][4] >= 4]
    if len(glyphs) < 4:
        return []
    prof = np.zeros(h, int)
    for x, y, ww, hh, _ in glyphs:
        prof[y:y + hh] += 1
    bands = _runs(prof > 0)
    blocks = []
    for s, e in bands:
        g = [c for c in glyphs if c[1] >= s and c[1] + c[3] - 1 <= e]
        hh = e - s + 1
        if len(g) < 4 or hh < 6 or hh > 30:
            continue
        xs = sorted(c[0] for c in g)
        span = xs[-1] - xs[0]
        if span < 3 * hh:
            continue
        blocks.append((s, e))
    if not blocks:
        return []
    x0 = 0
    rect = [0, max(0, blocks[0][0] - 2), w - 1, min(h - 1, blocks[-1][1] + 2)]
    m = (ink & ~covered)
    sub_ink = np.zeros_like(m)
    for s, e in blocks:
        sub_ink[s:e + 1] = m[s:e + 1]
    return [{"rect": rect, "mask": sub_ink}]


# ------------------------------------------------------------------ the whole

def _scale_rect(r, sx, sy, px, py):
    return [r[0] * sx + px, r[1] * sy + py, r[2] * sx + px + sx - 1, r[3] * sy + py + sy - 1]


def _text_out(t, rect, sx, sy, px, py):
    """Text measures from native pixels relative to rect to capture coordinates."""
    x0, y0 = rect[0], rect[1]
    X = lambda x: (x + x0) * sx + px
    Y = lambda y: (y + y0) * sy + py
    out = {"ink": t["ink"], "ink_how": t["ink_how"],
           "marks": [dict(m, box=_scale_rect(m["box"], sx, sy, px, py)) for m in t["marks"]]}
    if not t["lines"]:
        out["lines"] = []
        for k in ("body", "pitch", "cell", "align"):
            out[k] = unknown("no text")
        out["columns"] = []
        return out
    out["lines"] = [{"top": Y(l["top"]), "bottom": Y(l["bottom"]) + sy - 1, "dakuten": l["dakuten"],
                     "runs": [[X(s), X(e) + sx - 1] for s, e in l["runs"]]} for l in t["lines"]]
    b = dict(t["body"]); b["value"] = b["value"] * sy
    out["body"] = b
    p = dict(t["pitch"])
    if p.get("value") is not None:
        p["value"] *= sy
    out["pitch"] = p
    c = dict(t["cell"])
    if c.get("value"):
        c["value"] *= sx
        c["origin_mod"] = int(((c["origin_mod"] + x0) * sx + px) % c["value"])
    out["cell"] = c
    out["columns"] = [X(v) for v in t["columns"]]
    out["align"] = t["align"]
    return out


def measure(rgb):
    t0 = time.perf_counter()
    a0 = np.ascontiguousarray(np.asarray(rgb)[..., :3]).astype(np.uint8)
    H0, W0 = a0.shape[:2]
    sx, sy, px, py, pconf = pixel_grid(a0)
    a = a0[py::sy, px::sx]
    a = a[: (H0 - py) // sy, : (W0 - px) // sx]
    doc = {"size": [W0, H0],
           "pixel": {"scale": [sx, sy], "phase": [px, py], "native": [a.shape[1], a.shape[0]],
                     "conf": pconf}}
    tg = tile_grid(a)
    if tg.get("size"):
        tg = dict(tg, size_px=[tg["size"] * sx, tg["size"] * sy],
                  phase_px=[tg["phase"][0] * sx + px, tg["phase"][1] * sy + py])
    doc["tiles"] = tg
    wins = windows(a)
    out_w = []
    all_marks = []
    for i, w in enumerate(wins):
        t = _text(a, w["interior"], w["bg"], sy / float(sx), _hidden_by(wins, i))
        tw = _text_out(t, w["interior"], sx, sy, px, py)
        all_marks += tw["marks"]
        out_w.append({"frame": _scale_rect(w["frame"], sx, sy, px, py),
                      "interior": _scale_rect(w["interior"], sx, sy, px, py),
                      "frame_conf": w.get("frame_conf"), "frame_note": w.get("frame_note"),
                      "bg": w["bg"], "above": w["above"], **{k: v for k, v in tw.items() if k != "marks"}})
    free = []
    for blk in _free_text(a, wins):
        rect = blk["rect"]
        bg = {"kind": "none"}
        # reuse the text measure with the mask given
        x0, y0, x1, y1 = rect
        t = _text_masked(a, rect, blk["mask"][y0:y1 + 1, x0:x1 + 1], sy / float(sx))
        tw = _text_out(t, rect, sx, sy, px, py)
        free.append({"rect": _scale_rect(rect, sx, sy, px, py), "bg": {"kind": "none", "conf": 0.4},
                     **{k: v for k, v in tw.items() if k != "marks"}})
    doc["windows"] = out_w
    doc["free_text"] = free
    doc["marks"] = all_marks
    doc["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return doc


def _text_masked(a, rect, mask, aspect=1.0):
    """_text with a given ink mask (text on the scene)."""
    global _ink_mask
    keep = _ink_mask
    try:
        _ink_mask = lambda a_, r_, b_: (mask, "bright thin strokes on the scene")
        return _text(a, rect, {"kind": "none"}, aspect)
    finally:
        _ink_mask = keep


if __name__ == "__main__":
    import json
    import sys

    from PIL import Image

    for path in sys.argv[1:]:
        doc = measure(np.asarray(Image.open(path).convert("RGB")))
        print(json.dumps(doc, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
