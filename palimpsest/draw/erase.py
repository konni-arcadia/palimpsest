# SPDX-License-Identifier: AGPL-3.0-only
"""Erase the original text of a game screen with classic image processing.

For each text block (a rectangle around OCR lines), the background is estimated from a ring
of pixels just outside the block:
  flat      most of the ring is one colour: fill with it
  gradient  each row has one colour (vertical gradient, translucent box): fill row by row
  inner     the ring is artwork but one colour fills the block (a label): fill with it
  textured  neither: fill the text pixels with OpenCV's inpainting (Telea, no model)
Text pixels are those far from the estimated background, grown by one pixel to catch
outlines and shadows. The text's own colour is kept to write the translation with.
"""

from collections import Counter

import cv2
import numpy as np

from palimpsest.draw import blur
from palimpsest.draw import colours

PAD = 2            # pixels kept around the OCR boxes
RING = 3           # width of the ring the background is read from
TEXT_DIST = 48     # colour distance from the background that marks a text pixel
FLAT_SHARE = 0.7   # share of the ring within FLAT_DIST of its median for a flat background
FLAT_DIST = 20
OVERLAY_DIST = 72  # colour distance from the text's colour that marks text over artwork
BORDER = 0.95      # share of a row or column of the region's margin inked for it to be a window's frame
THICK = 3          # pixels a window's frame is thick at most
CROSSED = 0.7      # share of a textured window's frame line in its colour (a cursor may cross it)
DITHER_SHARE = 0.6  # share of a dithered region its two colours make together
DITHER_EACH = 0.2   # share each of them makes
DITHER_FIT = 0.85   # share of their pixels where the pattern puts them (text and its shadow break it)


def dist(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(axis=-1)


def region(block, shape):
    h, w = shape[:2]
    x0, y0 = max(0, block["x0"] - PAD), max(0, block["y0"] - PAD)
    x1, y1 = min(w, block["x1"] + PAD), min(h, block["y1"] + PAD)
    return x0, y0, x1, y1


def ring_pixels(frame, x0, y0, x1, y1):
    h, w = frame.shape[:2]
    ox0, oy0, ox1, oy1 = max(0, x0 - RING), max(0, y0 - RING), min(w, x1 + RING), min(h, y1 + RING)
    outer = frame[oy0:oy1, ox0:ox1].reshape(-1, 3)
    keep = np.ones((oy1 - oy0, ox1 - ox0), bool)
    keep[y0 - oy0: y1 - oy0, x0 - ox0: x1 - ox0] = False
    return outer[keep.reshape(-1)]


def background(frame, x0, y0, x1, y1):
    """(kind, model): model is an array the size of the region with the background colour."""
    if min(x0, y0) < 0 or x1 > frame.shape[1] or y1 > frame.shape[0] or x1 <= x0 or y1 <= y0:
        return "textured", None  # a region off the frame (a line stretched past its edge)
    ring = ring_pixels(frame, x0, y0, x1, y1)
    med = np.median(ring, axis=0).astype(np.uint8)
    if (dist(ring, med) <= FLAT_DIST).mean() >= FLAT_SHARE:
        return "flat", np.broadcast_to(med, (y1 - y0, x1 - x0, 3)).copy()
    # Vertical gradient: each row has one background colour, read from the row's pixels that
    # are not text (text is a minority of any row), then checked against the whole row.
    crop = frame[y0:y1, x0:x1]
    rows = np.median(crop, axis=1)
    for _ in range(2):
        keep = dist(crop, rows[:, None, :].astype(np.uint8)) <= TEXT_DIST
        rows = np.array([np.median(crop[i][keep[i]], axis=0) if keep[i].any() else rows[i]
                         for i in range(len(rows))])
    model = np.broadcast_to(rows[:, None, :].astype(np.uint8), crop.shape).copy()
    near = dist(crop, model) <= FLAT_DIST
    if near.mean() >= FLAT_SHARE - 0.1:
        return "gradient", model
    # A label or small box drawn over artwork: the ring is the artwork, but one colour fills
    # most of the inside.
    flat = crop.reshape(-1, 3)
    values, counts = np.unique((flat // 8) * 8, axis=0, return_counts=True)
    top = values[counts.argmax()]
    if (dist(flat, top.astype(np.uint8)) <= FLAT_DIST).mean() >= 0.45:
        inside = flat[dist(flat, top.astype(np.uint8)) <= FLAT_DIST]
        return "inner", np.broadcast_to(np.median(inside, axis=0).astype(np.uint8), crop.shape).copy()
    return "textured", None


def dithered(crop):
    """The two colours of a dithered background (a window filled with every other pixel in one
    colour, as on 16-colour computers), or None: two colours make most of the region, each a
    good part of it, and alternate pixel by pixel along columns, rows or a checkerboard. Its
    one colour is neither of them: the median takes one, and the other is then taken for text."""
    flat = crop.reshape(-1, 3)
    values, counts = np.unique(flat, axis=0, return_counts=True)
    if len(values) < 2:
        return None
    top = np.argsort(counts)[::-1][:2]
    shares = counts[top] / len(flat)
    if shares.sum() < DITHER_SHARE or shares.min() < DITHER_EACH:
        return None
    a, b = values[top[0]], values[top[1]]
    is_a, is_b = (flat == a).all(1).reshape(crop.shape[:2]), (flat == b).all(1).reshape(crop.shape[:2])
    ys, xs = np.indices(crop.shape[:2])
    either = is_a | is_b
    for parity in (xs % 2, ys % 2, (xs + ys) % 2):
        fits = max((is_a & (parity == 0) | is_b & (parity == 1))[either].mean(),
                   (is_b & (parity == 0) | is_a & (parity == 1))[either].mean())
        if fits >= DITHER_FIT:
            return a, b
    return None


def reach(frame, x0, y0, x1, y1, ink, gap=6, crop=None):
    """Widen [x0, x1) while pixels of the text's colour lie within `gap` columns of either end.
    A column inked over most of its height is a window's border, not text. With `crop` (the
    line over artwork), a column mostly of one colour far from what the line is drawn on is a
    frame too (a panel's edge), nothing past it is taken, and only one mark each side."""
    ink = np.asarray(ink, np.uint8)
    mid = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8) if crop is not None else None
    def inked(x):
        if not 0 <= x < frame.shape[1]:
            return False
        near = dist(frame[y0:y1, x], ink) <= FLAT_DIST + 10
        return near.any() and near.mean() < 0.6
    def framed(x, step):
        if mid is None or not 0 <= x < frame.shape[1]:
            return mid is not None
        col = frame[y0:y1, x]
        top = np.median(col, axis=0).astype(np.uint8)
        if (dist(col, top) <= FLAT_DIST + 10).mean() < 0.7 or dist(top[None], mid[None])[0] <= 60:
            return False
        # A frame is thin: two columns further out are not its colour (a dark part of the scene
        # seen through a translucent box is as wide as it is).
        far = x + 2 * step
        return 0 <= far < frame.shape[1] and (dist(frame[y0:y1, far], top) <= FLAT_DIST + 10).mean() < 0.5
    def ahead(xs, step):
        for x in xs:
            if framed(x, step):
                return None
            if inked(x):
                if crop is None:
                    return x
                # Over artwork only one mark is taken (a bracket, a full stop): a quarter of the
                # line wide at most, with nothing more inked within half a line past it (an icon,
                # the scene).
                half, thin = (y1 - y0) // 2, max(3, (y1 - y0) // 4)
                run = 0
                while inked(x + run * step) and run <= thin:
                    run += 1
                end = x + (run - 1) * step
                if run > thin or any(inked(end + k * step) for k in range(2, half + 1)):
                    return None
                return end
        return None
    while True:
        left = ahead(range(x0 - 1, x0 - 1 - gap, -1), -1)
        if left is None:
            break
        x0 = max(0, left - PAD)
        if crop is not None:
            break
    while True:
        right = ahead(range(x1, x1 + gap), 1)
        if right is None:
            break
        x1 = min(frame.shape[1], right + 1 + PAD)
        if crop is not None:
            break
    return x0, x1


def trim(frame, rect, model, inner):
    """The region less the rows and columns of its margin (outside `inner`, the text's own box)
    that are a window's frame: a thin line (THICK pixels at most) in one colour across BORDER of
    their length, against the background of the text's edge. Frosted glass over a frame blurs
    it; artwork crossing the margin, or a band of colour (a horizon), is not a frame."""
    x0, y0, x1, y1 = rect
    ix0, iy0, ix1, iy1 = max(inner[0], x0), max(inner[1], y0), min(inner[2], x1), min(inner[3], y1)
    h, w = frame.shape[:2]

    def framed(at, out, rows, ref):
        line = lambda k: frame[k, x0:x1] if rows else frame[y0:y1, k]
        pixels = line(at)
        far = dist(pixels, ref) > TEXT_DIST
        if far.mean() < BORDER:
            return False
        colour = np.median(pixels[far], axis=0).astype(np.uint8)
        if (dist(pixels[far], colour) <= FLAT_DIST).mean() < BORDER:
            return False
        beyond = [at + out * k for k in range(1, THICK + 1)]
        return not all(0 <= k < (h if rows else w) and (dist(line(k), colour) <= FLAT_DIST).mean() >= BORDER
                       for k in beyond)

    # From the text outwards, the first frame line met: the region stops just inside it (the
    # region may reach past the screen's edge; the scan stops there).
    bottom = next((y for y in range(iy1, min(y1, h)) if framed(y, 1, True, model[iy1 - 1 - rect[1], :])), y1)
    top = next((y for y in range(iy0 - 1, max(y0, 0) - 1, -1) if framed(y, -1, True, model[iy0 - rect[1], :])), y0 - 1)
    y0, y1 = top + 1, bottom
    model = model[y0 - rect[1]:y1 - rect[1]]
    right = next((x for x in range(ix1, min(x1, w)) if framed(x, 1, False, model[:, ix1 - 1 - rect[0]])), x1)
    left = next((x for x in range(ix0 - 1, max(x0, 0) - 1, -1) if framed(x, -1, False, model[:, ix0 - rect[0]])), x0 - 1)
    x0, x1 = left + 1, right
    return (x0, y0, x1, y1), model[:, x0 - rect[0]:x1 - rect[0]]


def window(frame, rect, reach=96, partial=False):
    """The inside (x0, y0, x1, y1) of a window drawn over a textured background (a patterned
    panel on a map), or None: from the text outwards, within `reach` pixels on each of the four
    sides, the first thin row or column across the text in one colour (CROSSED of it) and far
    from every colour the window's own pattern is made of (those around the text). Artwork has
    no such line on all four sides. With `partial`, a side with no frame line found stays at
    the text's edge, and None only when no side has one."""
    x0, y0, x1, y1 = rect
    h, w = frame.shape[:2]
    ring = ring_pixels(frame, x0, y0, x1, y1)
    if not len(ring):
        return None
    values, counts = np.unique((ring // 8) * 8 + 4, axis=0, return_counts=True)
    palette = values[counts >= 0.15 * len(ring)].astype(np.uint8)
    if not len(palette):
        return None

    def first(strip, start, stop, out):
        """The first frame line from `start` towards `stop` (excluded) along the second axis of
        `strip` (columns of the text's rows, or rows of its columns, as columns), or None: one
        colour across CROSSED of it, far from the palette, not going on THICK lines beyond. All
        lines at once: a loop line by line took most of the reading time on a slow CPU."""
        at = np.arange(start, stop, out)
        if not len(at):
            return None
        pixels = strip[:, at]
        mid = np.median(pixels, axis=0).astype(np.uint8)
        hit = ((dist(pixels, mid[None]) <= FLAT_DIST).mean(axis=0) >= CROSSED) & \
            (dist(palette[:, None], mid[None]).min(axis=0) > TEXT_DIST)
        # Thin: a lake or a wall goes on in the same colour, a frame does not.
        goes_on = np.ones(len(at), bool)
        for k in range(1, THICK + 1):
            j = at + out * k
            inside = (j >= 0) & (j < strip.shape[1])
            same = np.zeros(len(at), bool)
            same[inside] = (dist(strip[:, j[inside]], mid[inside][None]) <= FLAT_DIST).mean(axis=0) >= CROSSED
            goes_on &= same
        found = np.flatnonzero(hit & ~goes_on)
        return int(at[found[0]]) if len(found) else None

    columns, rows = frame[y0:y1], frame[:, x0:x1].transpose(1, 0, 2)
    right = first(columns, x1, min(w, x1 + reach), 1)
    left = first(columns, x0 - 1, max(-1, x0 - 1 - reach), -1)
    bottom = first(rows, y1, min(h, y1 + reach), 1)
    top = first(rows, y0 - 1, max(-1, y0 - 1 - reach), -1)
    if partial and (left, top, right, bottom) != (None,) * 4:
        left, top = x0 - 1 if left is None else left, y0 - 1 if top is None else top
        right, bottom = x1 if right is None else right, y1 if bottom is None else bottom
    if None in (left, top, right, bottom):
        return None
    return left + 1, top + 1, right, bottom


def text_colour(pixels, bg):
    """The text's colour: among the frequent colours of the text pixels, the one farthest from
    the background (outlines and anti-aliasing sit between the two)."""
    if not len(pixels):
        return (255, 255, 255)
    quant = (pixels // 16) * 16 + 8
    common = [np.array(c) for c, _ in Counter(map(tuple, quant)).most_common(4)]
    best = max(common, key=lambda c: dist(c[None], np.asarray(bg, np.uint8)[None])[0])
    return tuple(int(v) for v in best)


def available(frame, x0, y0, x1, y1, model):
    """Grow the block right and down over the same background, up to the box's edge, so the
    translation can use the whole text window and not only the original lines."""
    h, w = frame.shape[:2]
    last = model[-1, 0]
    def same(pixels, ref):
        return (dist(pixels, ref) <= FLAT_DIST + 10).mean() >= 0.9
    rx = x1
    while rx < w - 1 and same(frame[y0:y1, rx], model[:, 0]):
        rx += 1
    by = y1
    while by < h - 1 and same(frame[by, x0:rx], last[None]):
        by += 1
    return x0, y0, max(x1, rx - PAD), max(y1, by - PAD)


NAME = 0.8  # a first line this much shorter than the block's others is a name on its plate


def panes(block, region):
    """Where a block's frosted glass goes: its region, or, for a name on its plate read with its
    speech as one block (no layout parted them: a first line shorter than the others), the name's
    line and the speech's lines apart, so the plate does not get a band of glass as wide as the
    speech. Each pane stays inside the region."""
    x0, y0, x1, y1 = region
    boxes = sorted((r["box"] for r in block.get("readings") or []), key=lambda b: b[1])
    if len(boxes) < 2 or boxes[0][3] >= NAME * float(np.median([b[3] for b in boxes[1:]])):
        return [tuple(region)]
    nx, ny, nw, nh = boxes[0]
    name = (max(x0, nx - PAD), max(y0, ny - PAD), min(x1, nx + nw + PAD), min(y1, ny + nh + PAD))
    top = min(b[1] for b in boxes[1:]) - PAD
    speech = (x0, max(y0, min(top, name[3])), x1, y1)
    return [p for p in (name, speech) if p[2] > p[0] and p[3] > p[1]]


def meets(a, b):
    """Whether two rectangles (x0, y0, x1, y1) share pixels."""
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def kept_off(pane, want, obstacles, gap=PAD):
    """`want` (a pane grown) cut back so that it meets none of the `obstacles` it did not meet as
    `pane`, `gap` pixels off each, and grows no further onto those it met: for each obstacle in
    the way, the side facing it stops short, the side that keeps the most of it (never inside
    the pane)."""
    g = list(want)
    for o in obstacles:
        if meets(pane, o):
            # Met already (regions that overlap): no growth further onto it, on any side.
            for side, strip in ((0, (g[0], g[1], pane[0], g[3])), (2, (pane[2], g[1], g[2], g[3])),
                                (1, (g[0], g[1], g[2], pane[1])), (3, (g[0], pane[3], g[2], g[3]))):
                if meets(strip, o):
                    g[side] = pane[side]
            continue
        o = (o[0] - gap, o[1] - gap, o[2] + gap, o[3] + gap)
        if not meets(g, o):
            continue
        cuts = []
        if o[0] >= pane[2]:
            cuts.append((0, 2, max(pane[2], o[0])))
        if o[2] <= pane[0]:
            cuts.append((1, 0, min(pane[0], o[2])))
        if o[1] >= pane[3]:
            cuts.append((0, 3, max(pane[3], o[1])))
        if o[3] <= pane[1]:
            cuts.append((1, 1, min(pane[1], o[3])))
        if not cuts:  # the gap reaches the pane: no growth towards it at all
            cuts = [(0, 2, pane[2]) if o[0] >= pane[0] else (1, 0, pane[0])]

        def area(cut):
            c = list(g)
            c[cut[1]] = cut[2]
            return max(0, c[2] - c[0]) * max(0, c[3] - c[1])
        _, side, at = max(cuts, key=area)
        g[side] = at
    return tuple(g)


def cover(frame, erased, written, info, holes, sigma, avoid=()):
    """Each block's frosted glass grown over its translation where the translation reaches past
    it (wider or taller than the original): every pane covers its original and the lines drawn
    in it (`drawn`, Writer.write), with the margin of the original's (PAD). A pane does not grow
    onto another block's glass, region or translation, onto the rectangles `avoid` (text left as
    it is, the in-game indicator), over a window's frame its region stopped at, or past the
    screen. The grown part is frosted from the frame into `erased`, the
    translation kept over it in `written`; the core recomputes it from every frame like the
    rest. Returns (erased, written); `info` is changed in place (its panes)."""
    if not sigma:
        return erased, written
    h, w = frame.shape[:2]
    text = np.any(written != erased, axis=2)
    out = erased
    for i in info:
        drawn, panes_ = i.get("drawn"), i.get("glass")
        if not drawn or not panes_ or i["block"] not in holes:
            continue
        # Another block's glass, region and translation are in the way.
        others = [tuple(p) for o in info if o is not i for p in (o.get("glass") or []) + [o["region"]]
                  + (o.get("drawn") or [])] + [tuple(a) for a in avoid]
        # Each drawn line goes with the pane its rows meet most (a name's own pane, the speech's).
        reach = [list(p) for p in panes_]
        for r in drawn:
            k = max(range(len(panes_)), key=lambda k: (min(r[3], panes_[k][3]) - max(r[1], panes_[k][1]),
                                                       -abs((r[1] + r[3]) - (panes_[k][1] + panes_[k][3]))))
            g = reach[k]
            reach[k] = [min(g[0], r[0] - PAD), min(g[1], r[1] - PAD), max(g[2], r[2] + PAD), max(g[3], r[3] + PAD)]
        grown = []
        framed, r = i.get("framed") or [False] * 4, i["region"]
        for p, want in zip(panes_, reach):
            want = [max(0, want[0]), max(0, want[1]), min(w, want[2]), min(h, want[3])]
            for k in range(4):  # a side stopped at a window's frame stays there: the frame stays sharp
                if framed[k] and p[k] == r[k]:
                    want[k] = p[k]
            g = kept_off(tuple(p), want, others)
            grown.append([int(v) for v in g])
            if tuple(g) == tuple(p):
                continue
            if out is erased:
                out = erased.copy()
            # Only the part no glass covered yet: the rest is frosted already.
            new = np.zeros((h, w), bool)
            new[g[1]:g[3], g[0]:g[2]] = True
            for q in panes_:
                new[q[1]:q[3], q[0]:q[2]] = False
            fresh = blur.frost(frame, holes[i["block"]], g, sigma)
            out[new] = fresh[new]
        if grown != [list(map(int, p)) for p in panes_]:
            i["glass"] = grown
    if out is erased:
        return erased, written
    return out, np.where(text[..., None], written, out)


def solid(mask):
    """Share of a mask's pixels whose four neighbours are in it too: low for a glyph's thin
    strokes, high for an area of colour (a box's inside)."""
    if not mask.any():
        return 1.0
    inner = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    return inner.sum() / mask.sum()


def overlay_text_mask(crop):
    """Text over artwork or a translucent box: no background colour to compare with, so take
    the text's colour instead (the most common colour among the pixels that stand out most from
    the region's median) and mark what is close to it, grown by two pixels for the outline."""
    flat = crop.reshape(-1, 3)
    contrast = dist(flat, np.median(flat, axis=0).astype(np.uint8))
    standout = flat[contrast >= np.percentile(contrast, 94)]
    quant = (standout // 16) * 16 + 8
    colour = np.array(Counter(map(tuple, quant)).most_common(1)[0][0], np.uint8)
    mask = dist(crop, colour) <= OVERLAY_DIST
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return mask, tuple(int(v) for v in colour)


def erase(frame, blocks, inpainter=None, frost=None, holes=None):
    """Return the erased frame and, per block, its region, background kind and text colour.
    Text over artwork goes to `inpainter` (a model, one call per frame) when given, else to
    OpenCV's Telea inpainting. With `frost` (a blur radius in pixels), every block is instead
    blurred over its whole region, without its text pixels, whatever its background. A block
    that carries its OCR lines (`readings`, with per-character boxes) also gets the colour and
    height of each line, for the writer. With `holes` (a dict), each block's text mask over the
    whole frame is put there under its block number: what frosted glass leaves out."""
    from palimpsest.draw import style  # style builds on this module's helpers

    out = frame.copy()
    info = []
    overlay = np.zeros(frame.shape[:2], bool)
    for b in blocks:
        x0, y0, x1, y1 = region(b, frame.shape)
        if x1 <= x0 or y1 <= y0:
            continue
        kind, model = background(frame, x0, y0, x1, y1)
        # A dithered window: its colour from inside the region (the ring may take in the
        # window's frame), the mean of its two colours, as the eye and the glass see it; text is
        # what is neither of them.
        pair = dithered(frame[y0:y1, x0:x1])
        if pair is not None:
            kind, model = "dither", np.broadcast_to(np.mean(pair, axis=0).astype(np.uint8),
                                                    (y1 - y0, x1 - x0, 3)).copy()
        framed = [False] * 4  # the region's edges (left, top, right, bottom) stopped at a frame
        rows = [(r["box"][0] - PAD, max(y0, r["box"][1] - PAD), r["box"][0] + r["box"][2] + PAD,
                 min(y1, r["box"][1] + r["box"][3] + PAD)) for r in b.get("readings") or []]
        if len(b.get("lines", [])) == 1 or not rows:
            rows = [(x0, y0, x1, y1)]
        if model is not None:
            # OCR boxes can stop short of a line (a leading dot, a closing mark): take in the
            # pixels of the text's colour just beyond either end of each line, on its rows. A
            # mark left out would stay visible, and stop the free space measured to its right.
            crop = frame[y0:y1, x0:x1]
            ink = text_colour(crop[dist(crop, model) > TEXT_DIST], model[0, 0])
            ends = [reach(frame, lx0, ly0, lx1, ly1, ink) for lx0, ly0, lx1, ly1 in rows]
            nx0, nx1 = min([x0] + [e[0] for e in ends]), max([x1] + [e[1] for e in ends])
            if b.get("limit"):  # a cell of a table: not into the cells beside it
                nx0, nx1 = max(nx0, b["limit"][0]), min(nx1, b["limit"][1])
            if (nx0, nx1) != (x0, x1):
                k, m = background(frame, nx0, y0, nx1, y1)
                if k == kind:
                    x0, x1, model = nx0, nx1, m
            # The margin around the text stops at a window's frame.
            before = (x0, y0, x1, y1)
            (x0, y0, x1, y1), model = trim(frame, before, model, (b["x0"], b["y0"], b["x1"], b["y1"]))
            framed = [a != c for a, c in zip(before, (x0, y0, x1, y1))]
        elif not b.get("limit"):
            # Not for a table's cell (an item's icon beside it reads as a mark).
            # Over artwork (a translucent box) too: a closing mark or full stop past a line's OCR
            # box, each line's colour read on the line, by a character at most each side, a mark
            # past a full-width space (the scene behind can hold that colour).
            ends = []
            lines = [(max(0, lx0), ly0, min(frame.shape[1], lx1), ly1) for lx0, ly0, lx1, ly1 in rows]
            lines = [r for r in lines if r[2] - r[0] >= 2 and r[3] - r[1] >= 2]
            # Each line's colour as overlay_text_mask reads it; a line over a dark part of the scene
            # can give the box's own grey, so each line takes the colour, among all lines', that is
            # text on it: a part of its pixels, not most of them, in strokes rather than areas.
            inks = {overlay_text_mask(frame[ly0:ly1, lx0:lx1])[1] for lx0, ly0, lx1, ly1 in lines}
            for lx0, ly0, lx1, ly1 in lines:
                crop = frame[ly0:ly1, lx0:lx1]
                shares = {c: (dist(crop, np.asarray(c, np.uint8)) <= FLAT_DIST + 10).mean() for c in inks}
                text = [c for c, v in shares.items() if 0.01 <= v < 0.5]
                if not text:
                    continue
                ink = min(text, key=lambda c: solid(dist(crop, np.asarray(c, np.uint8)) <= FLAT_DIST + 10))
                # A full-width space can stand before a closing mark: a character's width of gap.
                most = ly1 - ly0
                ex0, ex1 = reach(frame, lx0, ly0, lx1, ly1, ink, gap=most, crop=crop)
                ends.append((max(ex0, lx0 - most), min(ex1, lx1 + most)))
            x0, x1 = min([x0] + [e[0] for e in ends]), max([x1] + [e[1] for e in ends])
        crop = frame[y0:y1, x0:x1]
        if pair is not None:
            mask = (dist(crop, pair[0]) > TEXT_DIST) & (dist(crop, pair[1]) > TEXT_DIST)
        elif model is not None:
            mask = dist(crop, model) > TEXT_DIST
            if kind == "inner":
                # One colour fills most of the region, but it may be artwork seen through a
                # translucent box (a character's coat): what is not that colour is not all text
                # (the scene beside the coat). Text is what is near the text's colour, grown for
                # its outline, as over artwork; else frosted glass is filled with the coat alone.
                ink = np.asarray(text_colour(crop[mask], model[0, 0]), np.uint8)
                near = cv2.dilate((dist(crop, ink) <= OVERLAY_DIST).astype(np.uint8), np.ones((5, 5), np.uint8))
                mask &= near.astype(bool)
        else:
            med = np.median(ring_pixels(frame, x0, y0, x1, y1), axis=0)
            mask = dist(crop, med.astype(np.uint8)) > TEXT_DIST
        core = mask.copy() if pair is not None else \
            dist(crop, model if model is not None else
                 np.median(ring_pixels(frame, x0, y0, x1, y1), axis=0).astype(np.uint8)) > TEXT_DIST
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        bg_ref = model[core] if model is not None else crop[~mask]
        colour = text_colour(crop[core], np.median(bg_ref, axis=0) if len(bg_ref) else np.zeros(3))
        space = (available(frame, x0, y0, x1, y1, model) if kind in ("flat", "gradient")
                 else (x0, y0, x1, y1))
        # Centred text: centred on the screen and narrower than a text window (narration,
        # titles), with equal margins in its own box (buttons, menu entries), or lines of
        # different lengths centred on one another. Lines of different lengths that start at
        # one left edge are left-aligned, however their block sits on the screen.
        bounds = style.box(frame, (x0, y0, x1, y1), model)
        if model is None:
            # A window over a textured background: its pattern has no one colour, but its frame
            # does. The space and the box are its inside, as for a plain window.
            bounds = window(frame, (x0, y0, x1, y1))
            if bounds:
                space = (x0, y0, max(x1, bounds[2] - PAD), max(y1, bounds[3] - PAD))
        elif bounds and len(b.get("readings") or []) == 1:
            # A name in a tag whose inside is dithered or shaded across: the box grown over
            # one colour stops short of the tag's frame on the right, which is what bounds it.
            frame_line = window(frame, (x0, y0, x1, y1), partial=True)
            if frame_line:
                bounds = (bounds[0], bounds[1], max(bounds[2], frame_line[2]), bounds[3])
        boxes = [r["box"] for r in b.get("readings") or []]
        centred = ((abs((b["x0"] + b["x1"]) / 2 - frame.shape[1] / 2) <= 6
                    and b["x1"] - b["x0"] < 0.8 * frame.shape[1]) or style.centred_in((x0, y0, x1, y1), bounds, len(boxes) == 1)
                   or style.lines_centred(boxes)) and not style.lines_left(boxes)
        bg = model[0, 0] if model is not None else np.median(ring_pixels(frame, x0, y0, x1, y1), axis=0)
        if model is None:
            mask, colour = overlay_text_mask(crop)
        # What the translation is written in: the original's fill and edge (colours.py).
        # `colour` stays what the erase and the live layers take for the text's pixels.
        if model is None:
            # Over artwork a name plate's text is also read inside its line's box: the margin
            # around it takes in the plate's frame, then read as the text's fill or edge
            # (Hoshi no Saiban's name plate read brown or grey, screen by screen).
            inner, text = colour, crop
            boxes = [r["box"] for r in b.get("readings") or []]
            plate = b.get("role") == "tag" or (b.get("slot") or {}).get("role") == "tag"
            if boxes and plate:
                ix0, iy0 = max(x0, min(bx for bx, _, _, _ in boxes)), max(y0, min(by for _, by, _, _ in boxes))
                ix1 = min(x1, max(bx + bw for bx, _, bw, _ in boxes))
                iy1 = min(y1, max(by + bh for _, by, _, bh in boxes))
                if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                    text = frame[iy0:iy1, ix0:ix1]
            # Both readings, in the colour read over the region and in the one read inside the
            # boxes, the one whose edge sets its fill apart most kept: inside the boxes can cut off
            # an outline drawn around them (Fire Emblem's white text in brown).
            inks = {inner} | ({overlay_text_mask(text)[1]} if text is not crop else set())
            looks = [(c, l) for c in inks for l in (colours.read_art(crop, c, bg), colours.read_art(text, c, bg)) if l]

            def stroke(fill):  # how much the fill's pixels inside the boxes are an area, not strokes
                m = dist(text, np.asarray(fill, np.uint8)) <= FLAT_DIST + 10
                return solid(m) if 0.01 <= m.mean() < 0.5 else 1.0
            # A reading whose fill is not the colour asked for turned the inks round; of the
            # others, the one whose edge sets the fill apart most, then whose fill is in strokes.
            fair = [l for c, l in looks if dist(np.asarray(l["fill"], np.uint8)[None],
                                                np.asarray(c, np.uint8)[None])[0] <= colours.SPLIT] or [l for _, l in looks]
            fair = [l for l in fair if stroke(l["fill"]) < 1.0] or fair  # a fill that is the plate itself is not text
            look = max(fair, key=lambda l: (colours.contrast(l["fill"], l["edge"]) if l.get("edge") else 1.0,
                                            -stroke(l["fill"])), default=None)
        else:
            look = colours.read(crop, core, model)
        area = (b.get("slot") or {}).get("area")
        if model is None and area and not (look and look.get("edge")):
            # A template's slot over artwork (palimpsest/templates.py): its text alone may be too
            # little to tell the text's outline from its fill; read the inks over the slot's
            # whole window (a dialogue box with its name plate), as when they were one block.
            # Each word's colour (style.lines) is read off that outline.
            ax0, ay0 = max(0, area[0] - PAD), max(0, area[1] - PAD)
            ax1, ay1 = min(frame.shape[1], area[2] + PAD), min(frame.shape[0], area[3] + PAD)
            wide = frame[ay0:ay1, ax0:ax1]
            _, wide_colour = overlay_text_mask(wide)
            whole = colours.read_art(wide, wide_colour, np.median(ring_pixels(frame, ax0, ay0, ax1, ay1), axis=0))
            if whole and whole.get("edge"):
                look = {**(look or whole), **{k: whole.get(k) for k in ("edge", "kind", "offset", "kernel")}}
        rect = (b.get("slot") or {}).get("rect")
        if model is None and rect:
            # The slot's own rectangle lies inside its window: the colour most of it is drawn
            # in, the text's fill and outline left out, is the box's inside, a truer background to tell each word's colour by than the
            # ring around the text (artwork behind a translucent box).
            inside = frame[max(0, rect[1]):rect[3], max(0, rect[0]):rect[2]].reshape(-1, 3)
            for ink in ((look or {}).get("edge"), (look or {}).get("fill")):  # not the text's own inks
                if ink is not None and len(inside):
                    inside = inside[dist(inside, np.asarray(ink, np.uint8)) > FLAT_DIST]
            if len(inside):
                values, counts = np.unique((inside // 8) * 8, axis=0, return_counts=True)
                top = values[counts.argmax()].astype(np.uint8)
                bg = np.median(inside[dist(inside, top) <= FLAT_DIST], axis=0)
        glass = panes(b, (x0, y0, x1, y1))
        if frost:
            m = np.zeros(frame.shape[:2], bool)
            m[y0:y1, x0:x1] = mask
            for pane in glass:
                out = blur.frost(out, m, pane, frost)
            if holes is not None:
                holes[b["block"]] = m
        elif model is not None:
            out[y0:y1, x0:x1][mask] = model[mask]
        else:
            overlay[y0:y1, x0:x1] |= mask
        info.append({"block": b["block"], "role": b.get("role", "box"),
                     **({"slot": b["slot"]} if b.get("slot") else {}),  # a template's slot (palimpsest/templates.py)
                     "region": [x0, y0, x1, y1], "glass": [list(p) for p in glass],
                     "space": list(space), "framed": framed,
                     "centred": bool(centred), "background": kind,
                     "box": list(map(int, bounds)) if bounds else None,
                     "text_colour": colour, "ink": look, "text_pixels": int(mask.sum()),
                     # What the original is read against: the pixels just around its strokes.
                     "ground": colours.ground(crop[cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
                                                   .astype(bool) & ~mask]),
                     **({"lines": style.lines(frame, b["readings"], bg, model, y0, look and look["edge"])} if b.get("readings") else {})})
    if overlay.any():
        if inpainter:
            out = inpainter(out, overlay)
        else:
            out = cv2.inpaint(out, overlay.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return out, info
