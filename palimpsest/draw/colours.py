# SPDX-License-Identifier: AGPL-3.0-only
"""The colours the original text is drawn with, and the ones its translation is written in.

Game text has a fill and often an edge: an outline all around the strokes, or a shadow on one
side. Which of the two inks is the fill is told by where its pixels are, not by their colour
(on a light panel the dark outline stands out most, yet the fill is white): an outline is closed
loops holding the fill, which hardly touches the background; a shadow is the fill moved a pixel
down and/or right, and not up or left. One rule, the same everywhere: the translation keeps the original's fill, and its edge
when it has one; when it has none and the fill stands out too little from what the translation
is written on (luminance contrast, as WCAG measures it) and less than the original stands
out from its own ground, an outline is added, black or white, whichever stands out more from
the fill. An "edge" in the tone of the original's ground is that ground (a translucent box
showing the scene through it), not an edge.
"""

import cv2
import numpy as np

SPLIT = 90         # colour distance (sum over RGB) between two inks of a line
SECOND = 0.12      # share of the text pixels the second ink needs to count
OUTLINE = 0.6      # share of the fill's pixels inside closed loops of the other ink, for an outline
BULK = 1.5         # the fill has at most this many pixels per pixel of its outline
SHADOW = 0.7       # share of the pixels below and/or right of the fill it holds, for a shadow
ONE_SIDE = 0.4     # and that much less above and/or left of it
FAR = 48           # colour distance from the background of the pixels the inks are read from
SPREAD = 0.3       # share of the text's columns the fill is in at least
EDGE_CONTRAST = 2.0  # contrast an edge has with its fill at least
MIN_CONTRAST = 3.0  # below this contrast with what it is written on, the fill gets an outline
LESS = 0.8         # ... and below this share of the contrast the original has with its own ground
SHADOWS = (((1, 0),), ((0, 1),), ((1, 1),), ((1, 0), (0, 1)), ((1, 0), (0, 1), (1, 1)))
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
SQUARE = np.ones((3, 3), np.uint8)


def _dist(a, b):
    return np.abs(a.astype(np.int16) - np.asarray(b).astype(np.int16)).sum(axis=-1)


def luminance(colour):
    """Relative luminance of sRGB colours (WCAG 2), for one colour or an array of them."""
    c = np.asarray(colour, np.float64) / 255
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ np.array([0.2126, 0.7152, 0.0722])


def contrast(a, b):
    """WCAG contrast ratio, 1 (none) to 21 (black on white); b may be an array of colours."""
    la, lb = luminance(a), luminance(b)
    return (np.maximum(la, lb) + 0.05) / (np.minimum(la, lb) + 0.05)


def _mode(pixels):
    q = (pixels // 16) * 16
    values, counts = np.unique(q, axis=0, return_counts=True)
    return values, counts


def _main(pixels, away):
    """An ink's colour: among its frequent colours (a tenth of its pixels or more), the one
    farthest from `away` (anti-aliasing and blending sit between the two), as the median of
    the pixels of that colour."""
    values, counts = _mode(pixels)
    frequent = values[counts >= 0.1 * counts.max()]
    best = max(frequent, key=lambda v: _dist(v[None] + 8, away)[0])
    chosen = pixels[np.all((pixels // 16) * 16 == best, axis=1)]
    return tuple(int(v) for v in np.median(chosen, axis=0))


def _moved(mask, dx, dy):
    """`mask` moved by (dx, dy) pixels, either way."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        mask[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def _glyphs(a, b):
    """The pixels of a and b in connected pieces that hold both inks (a tenth of the piece
    each at least): the glyphs. A window's border or a speck of artwork has one ink only."""
    n, labels = cv2.connectedComponents((a | b).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for k in range(1, n):
        piece = labels == k
        na, nb = (a & piece).sum(), (b & piece).sum()
        keep[k] = min(na, nb) >= 0.1 * (na + nb)
    inside = keep[labels]
    return a & inside, b & inside


def read(crop, text, background):
    """The original text's inks, from its pixels (`text`, a mask over `crop`, which may hold
    some background: what is nearer to it than to either ink is left out) and its background
    (one colour, a few tones, or one colour per pixel of `crop`): {"fill", "edge", "kind",
    "offset", "kernel"}; kind is "outline", "shadow" or None (no edge); offset, for a shadow,
    the (dx, dy) it is moved by (up to three of them); kernel, for an outline, its shape. None
    when the text has too few pixels to tell."""
    none = {"edge": None, "kind": None, "offset": None, "kernel": None}
    background = np.asarray(background)
    if background.shape == crop.shape:  # one colour per pixel (a gradient)
        bg = np.median(background.reshape(-1, 3), axis=0).astype(np.uint8)
        d0 = _dist(crop, background)
    else:
        tones = background.astype(np.float64).reshape(-1, 3).astype(np.uint8)
        bg = tones[0]
        d0 = np.min([_dist(crop, t) for t in tones], axis=0)
    pixels = crop[text & (d0 > FAR)]
    if len(pixels) < 4:
        return None  # too little to tell
    values, counts = _mode(pixels)
    first = values[counts.argmax()] + 8
    far = _dist(pixels, first) > SPLIT
    if far.mean() < SECOND:
        return dict(none, fill=_main(pixels, bg))
    second = _mode(pixels[far])
    second = second[0][second[1].argmax()] + 8
    d1, d2 = _dist(crop, first), _dist(crop, second)
    # Each pixel goes to the nearer ink, unless the background is nearer still.
    a, b = text & (d1 <= d2) & (d1 < d0), text & (d2 < d1) & (d2 < d0)
    ga, gb = _glyphs(a, b)
    best = None  # (score, fill, edge, kind, offset or kernel)
    for fill, edge in ((ga, gb), (gb, ga)):
        if not fill.any() or not edge.any():
            continue
        # An outline: closed loops of the edge's ink that hold the fill's, and between the fill
        # and the background (the fill touches the background less than the edge does: a
        # glyph's counters are closed loops of the fill holding the edge). Strokes are thin: the
        # fill is not much bigger than the outline around it (a window's dark inside, held by
        # its frame and the glyphs, is not a fill).
        inside = fill & _holes(edge)
        score = inside.sum() / fill.sum()
        around = edge & cv2.dilate(inside.astype(np.uint8), SQUARE).astype(bool)
        if score >= OUTLINE and _exposure(fill, a | b) < _exposure(edge, a | b) and \
                inside.sum() <= BULK * around.sum() and (best is None or score > best[0]):
            ring = lambda k: cv2.dilate(inside.astype(np.uint8), k).astype(bool) & ~inside  # noqa: E731
            cross, square = _where(ring(CROSS), edge), _where(ring(SQUARE), edge)
            best = (score, inside, edge, "outline", "square" if square >= cross - 0.05 else "cross")
    if best is None:
        for fill, edge in ((ga, gb), (gb, ga)):
            if not fill.any() or edge.sum() > 1.5 * fill.sum():
                continue
            # A shadow: the same, with the fill moved down and/or right (about as big as it), and
            # not up and/or left (blur, or a band of colour behind the text, is on both sides).
            for offset in SHADOWS:
                moved, back = np.zeros_like(fill), np.zeros_like(fill)
                for dx, dy in offset:
                    moved |= _moved(fill, dx, dy)
                    back |= _moved(fill, -dx, -dy)
                score = _where(moved & ~fill, edge) - 0.02 * len(offset)  # the simplest of equals
                if score >= SHADOW and score - _where(back & ~fill, edge) >= ONE_SIDE and \
                        (best is None or score > best[0]):
                    best = (score, fill, edge, "shadow", [list(o) for o in offset])
    if best:
        _, fill, edge, kind, shape = best
        found = {"fill": _main(crop[fill], crop[edge].mean(axis=0)), "edge": _main(crop[edge], bg),
                 "kind": kind, "offset": shape if kind == "shadow" else None,
                 "kernel": shape if kind == "outline" else None}
        # An edge sets the fill apart (one close to it in luminance is blur or a tint), and the
        # fill runs along the text (not one icon among the glyphs).
        spread = fill.any(axis=0).sum() / max(1, (a | b).any(axis=0).sum())
        if contrast(found["fill"], found["edge"]) >= EDGE_CONTRAST and spread >= SPREAD:
            return found
    # Two inks with no edge between them (two-tone glyphs, artwork among the text): the fill is
    # the one farther from the background.
    main = a if not b.any() or a.any() and d0[a].mean() >= d0[b].mean() else b
    return dict(none, fill=_main(crop[main], bg))


def _exposure(mask, text):
    """Share of `mask`'s pixels with a 4-neighbour off the text (not the crop's edge: a glyph
    the region cuts)."""
    padded = np.pad(text, 1, constant_values=True)
    off = ~(padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    return off[mask].mean() if mask.any() else 1.0


def _holes(mask):
    """What `mask` encloses: the pixels off it that cannot be reached from the crop's edge
    without crossing it (4-neighbours)."""
    free = np.pad(~mask, 1, constant_values=True).astype(np.uint8)
    flood = free.copy()
    cv2.floodFill(flood, None, (0, 0), 2)
    return (flood[1:-1, 1:-1] == 1)


def _where(spots, edge):
    """Share of `spots` (where an edge would be) that the edge's ink holds."""
    return (spots & edge).sum() / spots.sum() if spots.any() else 0.0


def read_art(crop, colour, ring_colour, near=72):
    """read() for text over artwork, or a box the erase could not model: no background colour
    to tell the text by. The fill is what is close to `colour` (what stands out most from the
    region). The other ink is one of the commonest colours just around the fill, most common
    there against further away first: the first that read() finds an outline or a shadow in.
    The background is the region's commonest colours off both inks (a panel in one or two
    tones, artwork), else `ring_colour`, the colour around the region."""
    fill = _dist(crop, colour) <= near
    ring = cv2.dilate(fill.astype(np.uint8), SQUARE).astype(bool) & ~fill
    away = ~cv2.dilate(fill.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    candidates = []
    if ring.any():
        values, counts = _mode(crop[ring])
        for v, n in zip(values + 8, counts):
            if n < 0.1 * fill.sum() or _dist(v[None], colour)[0] <= SPLIT:
                continue
            on_ring = ring & (_dist(crop, v) <= 40)
            elsewhere = (_dist(crop[away], v) <= 40).mean() if away.any() else 0.0
            candidates.append((on_ring.sum() / ring.sum() / (elsewhere + 0.05), v, on_ring))
    for _, edge, on_ring in sorted(candidates, key=lambda c: -c[0])[:3]:
        # The glyphs and a pixel around them: read() sorts their pixels between the two inks
        # and the background (anti-aliasing between the inks included).
        text = cv2.dilate((fill | on_ring).astype(np.uint8), SQUARE).astype(bool)
        ink = read(crop, text, _tones(crop, (colour, edge), fill, ring_colour))
        if ink and ink["kind"]:
            return ink
    return read(crop, fill, _tones(crop, (colour,), fill, ring_colour))


def _tones(crop, inks, fill, ring_colour):
    """The background's colours: those covering a fifth of the region off the inks at least."""
    rest = crop[np.all([_dist(crop, c) > 40 for c in inks], axis=0) & ~fill]
    if len(rest) < 0.05 * fill.size:
        return np.asarray([ring_colour])
    values, counts = _mode(rest)
    tones = values[counts >= 0.2 * len(rest)] if (counts >= 0.2 * len(rest)).any() else values[[counts.argmax()]]
    return np.array([np.median(rest[np.all((rest // 16) * 16 == t, axis=1)], axis=0) for t in tones])


def ground(pixels):
    """What the original text is read against, kept small: {"lums": the luminances of `pixels`
    (those just around its strokes) at every tenth percentile, "tones": their colours covering a
    fifth of them or more}, or None when there are too few."""
    if len(pixels) < 8:
        return None
    values, counts = _mode(pixels)
    tones = [tuple(int(v) for v in np.median(pixels[np.all((pixels // 16) * 16 == t, axis=1)], axis=0))
             for t in values[counts >= 0.2 * len(pixels)]]
    return {"lums": [round(float(v), 5) for v in np.percentile(luminance(pixels), np.arange(0, 101, 10))],
            "tones": tones}


def _against(colour, lums):
    """contrast() of a colour with luminances: its 20th percentile."""
    la, lb = luminance(colour), np.asarray(lums)
    return float(np.percentile((np.maximum(la, lb) + 0.05) / (np.minimum(la, lb) + 0.05), 20))


def edge_for(ink, fills, behind, original=None):
    """How the translation is edged: (kind, colour, offset or kernel) or None. The original's
    edge when it has one, unless it is in a tone of what the original is drawn on (`original`,
    ground() of it): such an "edge" is that background, seen through a translucent box; else an outline when one of `fills` (the text's colour and those of its coloured words)
    stands out from fewer than four fifths of `behind` (the pixels the text is written on) by
    MIN_CONTRAST, and, when `original` is known, by less than the original stands out from its
    own ground (LESS): text the game draws with no outline at that contrast keeps none. The
    outline is black or white, whichever stands out more from the fill that stands out least."""
    if ink and ink.get("kind") in ("outline", "shadow") and \
            (original is None or all(_dist(np.asarray(t), ink["edge"]) > FAR for t in original["tones"])):
        return (ink["kind"], tuple(ink["edge"]), ink["kernel"] if ink["kind"] == "outline" else ink["offset"])
    if not len(behind):
        return None
    worst = {f: np.percentile(contrast(f, behind), 20) for f in fills}
    fill = min(worst, key=worst.get)
    if worst[fill] >= MIN_CONTRAST:
        return None
    if original is not None and worst[fill] >= LESS * _against(fill, original["lums"]):
        return None
    edge = (0, 0, 0) if contrast(fill, (0, 0, 0)) >= contrast(fill, (255, 255, 255)) else (255, 255, 255)
    return "outline", edge, "square"


def edged(alpha, edge):
    """The mask of the edge drawn around glyphs (`alpha`, a bool mask of their pixels)."""
    kind, _, shape = edge
    if kind == "shadow":
        moved = np.zeros_like(alpha)
        for dx, dy in shape:
            moved |= _moved(alpha, dx, dy)
        return moved & ~alpha
    k = CROSS if shape == "cross" else SQUARE
    return cv2.dilate(alpha.astype(np.uint8), k).astype(bool) & ~alpha
