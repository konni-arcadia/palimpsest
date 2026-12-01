# SPDX-License-Identifier: AGPL-3.0-only
"""A glyph's body apart from what only lies against it (a drop shadow, an outline).

    body, against, kind = split(ids, ink)

ids: measure.py's colour ids of a window; ink: the pixels that are not the ground. Decided
locally, per piece of ink (8-connected), never per screen, window or line: two glyphs of
different body colours side by side are both bodies.

Inside a piece, a colour B lies against a colour A when almost all of B's pixels touch A
(AGAINST) and either B lies down and to the right of A far more than A of B (a drop shadow:
DIRECTION), or, with no such direction, B touches the ground more than A does (an outline wraps
the body on the ground's side, the body sits inside; on strokes one pixel thin both touch the
ground, which is why direction is asked first). Every colour not lying against another is body.
kind says what was found against the bodies: "shadow" (mostly down-right), "outline", or None.
"""

import cv2
import numpy as np

AGAINST = 0.85         # share of a colour's pixels touching the body for it to lie against it
TIE = 0.05             # ground-touch shares this close are a tie: no outline told
MAX_COLOURS = 8        # a piece of more colours is a picture, left whole
MAX_BOX = 64 * 64      # so is a piece whose box is larger than this
DIRECTION = 0.3        # how much more B lies down-right of A than A of B for a drop shadow

K8 = np.ones((3, 3), np.uint8)


def _touch(m, other):
    """Share of m's pixels with an 8-neighbour in other."""
    if not m.any():
        return 0.0
    near = cv2.dilate(other.astype(np.uint8), K8).astype(bool)
    return (m & near).sum() / float(m.sum())


def _shifted(other, dx, dy):
    o = np.zeros_like(other)
    o[dy:, dx:] = other[:other.shape[0] - dy, :other.shape[1] - dx]
    return o


def _down_right(m, other):
    """How much more m lies down-right of other than other of m, for the one offset (one pixel
    right, down, or both) where that is most so: a drop shadow is its body shifted. Rows whose
    shadows touch the row below give the lower row's glyphs some shadow above them, never the
    shadow's whole shape."""
    best = 0.0
    for dx, dy in ((1, 1), (1, 0), (0, 1)):
        a = (m & _shifted(other, dx, dy)).sum() / float(max(1, m.sum()))
        b = (other & _shifted(m, dx, dy)).sum() / float(max(1, other.sum()))
        best = max(best, a - b)
    return best


def split(ids, ink):
    """Body mask, against mask (shadow or outline) and what lies against: None, "shadow" or
    "outline"."""
    body = ink.copy()
    against = np.zeros_like(ink)
    ground = ~ink
    n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    kinds = []
    for i in range(1, n):
        p = lab == i
        ys, xs = np.nonzero(p)
        y0, y1, x0, x1 = ys.min(), ys.max() + 2, xs.min(), xs.max() + 2
        y0, x0 = max(0, y0 - 1), max(0, x0 - 1)
        P, I, G = p[y0:y1, x0:x1], ids[y0:y1, x0:x1], ground[y0:y1, x0:x1]
        cols, cnt = np.unique(I[P], return_counts=True)
        if len(cols) < 2 or len(cols) > MAX_COLOURS or P.size > MAX_BOX:
            continue                                    # one colour, or a picture: all body
        masks = {int(c): P & (I == c) for c in cols}
        gt = {c: _touch(m, G) for c, m in masks.items()}
        for b, mb in masks.items():
            best = None
            for a, ma in masks.items():
                if a == b:
                    continue
                t = _touch(mb, ma)
                if t >= AGAINST and (best is None or t > best[1]):
                    best = (a, t)
            if best is None:
                continue
            a = best[0]
            dr = _down_right(mb, masks[a])
            rev = _down_right(masks[a], mb)                  # A lies down-right of B: B is the body
            shadow = dr >= DIRECTION
            outline = dr < DIRECTION and rev < DIRECTION and gt[b] > gt[a] + TIE
            if shadow or outline:
                sub = np.zeros_like(ink)
                sub[y0:y1, x0:x1] = mb
                body &= ~sub
                against |= sub
                kinds.append("shadow" if shadow else "outline")
    kind = max(set(kinds), key=kinds.count) if kinds else None
    return body, against, kind
