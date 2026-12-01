# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 5, the game memory: the translation of every block already seen, keyed on its ink, kept
on disk per game and target language, from one session to the next.

A block's key is the shape of its ink around the lines MeikiOCR read, padded by two pixels, trimmed
to where it is, without its colours (so it holds through a fade). Which pixels are ink depends
on what is behind the text:
- on a window (five colours or fewer make up the eight pixels around the lines): every pixel
  but the commonest colour inside the lines, so that numbers or names drawn in another
  colour than the rest are part of the key;
- over art: only the text's colour (the one that sits most inside the lines), so the key holds
  over a moving background.
The same text gives the same key wherever it is drawn; a different text gives a different shape.
What can still change it: a cursor or an animated icon inside the lines, background pixels of
the text's colour touching them, or a capture at the very start of a fade-in; the screen then
goes to the API again. Over art, text in two colours keys on one of them only.
"""

import collections
import hashlib
import json
import re
import threading
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from palimpsest.frames import video


GROW = 12      # how far text may move between two frames 0.1 s apart, in pixels
KEEP = 0.5     # share of the frame's ink that must be in every frame for a key
STEADY = 0.97  # overlap (intersection over union) of a colour's shape from frame to frame
BLANK_SEEN = 2  # screens a block must be found empty on before the memory leaves it as drawn
REACH = 32     # how far past the lines over art the strokes connected to them are looked for
CANDIDATES = 12  # colours tried again, the most contrasted first, when none of the four best
                # scored holds (a see-through window's shades score above its text)
SHARP = 48      # levels from the lines' median brightness from which a colour stands out as text
SHADE = 16      # levels from the lines' median within which the best scored colour is their background shade
VIDEO_SAME = 0.5  # overlap of a card's ink over video with an earlier frame's for the text to be the same


def ink_key(frame, readings, earlier=(), figures=False):
    """The key of a block from its readings (each with a line box, frame pixels), or None if it
    has no ink to key on. With `earlier` frames (about 0.1 and 0.2 s before, from the wrapper
    core), only the ink found in every frame is kept: a background moving behind the text drops
    out. Nothing moved: the same key as from the frame alone. With
    `figures`, the figures MeikiOCR read are left out of the key (`drop`): a panel keeps its key
    whatever its figures."""
    skip = figure_boxes(readings) if figures else ()
    if earlier:
        ink = steady_ink(frame, readings, earlier)
        if ink is False:
            return None
        if ink is None:
            ink = moving_ink(frame, readings, earlier)
        if ink is not None and skip:
            ink = drop(ink, skip)
    else:
        ink = ink_mask(frame, readings, skip)
    return digest(trim(ink)) if ink is not None else None


FIGURES = re.compile("[0-9\uff10-\uff19]+")       # figures in a text, full-width ones too
DRAWN = re.compile("(?<![\u27e60-9])[0-9]+")        # figures in a translation, not a mark's ⟦n|


def figure_boxes(readings):
    """The boxes of the characters MeikiOCR read as figures in the lines."""
    return [c["box"] for r in readings for c in r.get("chars") or ()
            if FIGURES.fullmatch(c.get("char") or "")]


def drop(ink, boxes, x0=0, y0=0):
    """The ink without the strokes that lie mostly in `boxes` (frame boxes; the ink's array
    starting at x0, y0): a stroke goes whole or stays whole, so a box a pixel off from one
    reading to the next takes nothing from a neighbouring character."""
    inside = np.zeros(ink.shape, bool)
    for x, y, w, h in boxes:
        inside[max(0, y - y0):max(0, y - y0 + h), max(0, x - x0):max(0, x - x0 + w)] = True
    if not (ink & inside).any():
        return ink
    n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    total = np.bincount(lab[ink], minlength=n)
    within = np.bincount(lab[ink & inside], minlength=n)
    gone = within * 2 > total
    gone[0] = False
    return ink & ~gone[lab]


def glyph(frame, box):
    """The shape of the character drawn in a box MeikiOCR gave, as a short digest, or None:
    of the colours in the box, the one with most pixels inside it and fewest on the pixel ring
    around it (the background touches the ring, the character hardly), its strokes that lie
    mostly in the box, trimmed. The same digit drawn by the game gives the same digest wherever
    it is and whatever the box's jitter."""
    x, y, w, h = box
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    a = frame[y0:y1, x0:x1].astype(np.int32)
    flat = a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]
    inner = np.zeros(flat.shape, bool)
    inner[y - y0:y - y0 + h, x - x0:x - x0 + w] = True
    best, score = None, 0
    for c in np.unique(flat[inner]):
        m = flat == c
        s = int((m & inner).sum()) - 4 * int((m & ~inner).sum())
        if s > score:
            best, score = m, s
    if best is None or score < 4:
        return None
    m = drop(best, [box], x0, y0) ^ best  # the strokes mostly in the box
    m = trim(m)
    return digest(m) if m is not None else None


def figure_runs(text):
    """The figures of a text, in order, as ASCII digits."""
    return [unicodedata.normalize("NFKC", f) for f in FIGURES.findall(text or "")]


def within(a, b):
    """Whether the characters of a are found in b, in order."""
    rest = iter(b)
    return all(c in rest for c in a)


def fill(entry, kept, now, sure=True, whole=False, cells=False):
    """A memory entry with the figures read on screen now in place of those it was kept with, or None when they cannot be placed for sure. `kept`: the figures
    MeikiOCR read in the block when it was kept (None if not kept), `now`: those it reads now,
    `sure`: whether each digit read now is drawn as that digit was where the translator read it,
    `whole`: whether the block was found by its whole ink (the figures' too, in its colour),
    `cells`: whether it was drawn in cells when kept.

    Figures read when it was kept and none now: not served. Figures read now that are the
    Japanese text's: served as it is. A table's text and translation
    with no figures (drawn in cells: its figures keep their pixels) are served as they are too,
    no figure coming from the memory: found by the whole ink, or with digits read for sure (a
    kana MeikiOCR reads as a figure is out of the key without the figures). Otherwise the Japanese
    text's figures must be those MeikiOCR read when it was kept, one by one. If MeikiOCR read
    more then (a kana read as a figure, figures the translator left out of a table's text), the
    block is served only with the figures read then, and none is placed; if it missed some (a
    figure in another colour, out of the key), the block is not served: they may have changed
    unseen. Then the
    translation's figures must each be one of the Japanese text's (by value; in the same order
    when two are equal), and as many figures be read now: each is replaced by the one read now
    at its place. A Japanese text with figures its translation does not show as figures
    (written in words) is served only with the same figures."""
    japanese, lines = figure_runs(entry["japanese"]), entry["translation_lines"]
    drawn = [f for l in lines for f in DRAWN.findall(l)]
    if kept and not now:
        return None  # figures read then, none now: one may have changed out of MeikiOCR's sight
    if japanese == now:
        return entry
    if not japanese and not drawn:
        return entry if cells and (whole or sure) else None
    if kept != japanese:
        return entry if kept is not None and now == kept and within("".join(japanese), "".join(kept)) else None
    if len(now) != len(japanese) or not drawn or not sure:
        return None
    if len(set(japanese)) == len(japanese):
        if not all(f in japanese for f in drawn):
            return None
        at = [japanese.index(f) for f in drawn]
    elif drawn == japanese:
        at = list(range(len(drawn)))
    else:
        return None
    order = iter(at)
    out = [DRAWN.sub(lambda m: now[next(order)], l) for l in lines]
    order = iter(range(len(now)))
    return {**entry, "japanese": FIGURES.sub(lambda m: now[next(order)], entry["japanese"]), "translation_lines": out}


def digest(ink):
    if ink is None:
        return None
    return hashlib.blake2b(np.array(ink.shape, np.int32).tobytes() + np.packbits(ink).tobytes(),
                           digest_size=12).hexdigest()


def trim(m):
    rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    return m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] if len(rows) else None


def ink_full(frame, readings, grow=0, candidates=None):
    """`ink_mask` in the frame's own coordinates, untrimmed, its region around the lines grown
    by `grow` pixels. With a `candidates` list over art, every colour's shape is put there,
    best scored first, and None is returned."""
    h, w = frame.shape[:2]
    lx0, ly0 = min(r["box"][0] for r in readings), min(r["box"][1] for r in readings)
    lx1 = max(r["box"][0] + r["box"][2] for r in readings)
    ly1 = max(r["box"][1] + r["box"][3] for r in readings)
    x0, y0 = max(0, lx0 - 8 - grow), max(0, ly0 - 8 - grow)
    x1, y1 = min(w, lx1 + 8 + grow), min(h, ly1 + 8 + grow)
    crop = frame[y0:y1, x0:x1].astype(np.int32)
    flat = crop[..., 0] << 16 | crop[..., 1] << 8 | crop[..., 2]
    inside = padded(flat.shape, readings, x0, y0, 0)
    colours, counts = np.unique(flat[inside], return_counts=True)
    if not len(colours):
        return None

    def box(pad):
        m = np.zeros(flat.shape, bool)
        m[max(0, ly0 - y0 - pad):ly1 - y0 + pad, max(0, lx0 - x0 - pad):lx1 - x0 + pad] = True
        return m

    own, around, base = box(2), box(2 + grow), box(8)
    full = np.zeros((h, w), bool)
    if plain(flat[base & ~own]):
        full[y0:y1, x0:x1] = (flat != colours[counts.argmax()]) & around
        return full
    if video(counts):
        # Compressed video (a PC-FX game's title cards): the text's colour is spread over many
        # shades and no one of them is its ink; its ink is what stands out from the background.
        full[y0:y1, x0:x1] = contrast_ink(crop, inside) & around
        if candidates is not None:
            candidates.append(full)
            return None
        return full
    near = flat[own]
    scored = sorted(((n * n / (near == c).sum(), c) for c, n in zip(colours, counts) if n >= 20), reverse=True)
    if candidates is not None:
        for _, c in scored:
            m = np.zeros((h, w), bool)
            m[y0:y1, x0:x1] = (flat == c) & around
            candidates.append(m)
        return None
    if not scored:
        return None
    full[y0:y1, x0:x1] = (flat == stands_out(scored, crop, inside)) & around
    return full


def stands_out(scored, crop, inside):
    """Of the scored colours ((score, colour), best first), the text's: the best scored, unless
    it is the lines' background shade (SHADE levels at most from their median brightness) and
    another of the first CANDIDATES stands SHARP levels from it at least: a see-through window's
    shade scores above the text (a PC-FX game's dialogue: its green 12 levels at most from the
    median, its text 60 and more). Text that is itself near the median keeps its colour: a
    prologue's white letters over a light map, 23 levels and more from it, their black shadow
    200 (taken for them, the shadow would be what the scroll is followed by)."""
    y = crop[..., 0] * 0.299 + crop[..., 1] * 0.587 + crop[..., 2] * 0.114
    mid = float(np.median(y[inside]))

    def luma(c):
        return ((c >> 16) & 255) * 0.299 + ((c >> 8) & 255) * 0.587 + (c & 255) * 0.114
    best = scored[0][1]
    far = max(scored[:CANDIDATES], key=lambda sc: abs(luma(sc[1]) - mid))[1]
    off_best, off_far = abs(luma(best) - mid), abs(luma(far) - mid)
    return far if off_best <= SHADE and off_far >= SHARP else best


def steady_ink(frame, readings, earlier):
    """Over art: of the best-scored colours, the first whose shape holds in every earlier frame,
    and of it the ink in every frame. None on a window; False when no colour holds.

    The ink is looked for REACH pixels around the lines and only the strokes connected to them
    are kept: MeikiOCR's line box moves by 20 pixels or more from one reading to the next (a
    closing "…" in or out), the strokes do not. Through a fade, each earlier frame is first
    brought back to this frame's brightness, per channel (the wrapper core's tone the other way
    round), and its ink is the pixels within the rounding of the text's colour; a frame with no
    light carries nothing and is left out."""
    cands = []
    if ink_full(frame, readings, REACH, candidates=cands) is not None:
        return None
    if not cands:
        return False
    if video_lines(frame, readings, REACH):
        return video_ink(frame, readings, earlier)
    # Everything below works in the crop around the candidates, not the whole frame.
    ys, xs = np.nonzero(np.logical_or.reduce(cands[:8]))
    h, w = frame.shape[:2]
    y0, y1 = max(0, ys.min() - 8), min(h, ys.max() + 9)
    x0, x1 = max(0, xs.min() - 8), min(w, xs.max() + 9)
    crop = frame[y0:y1, x0:x1]
    region = dilate(np.logical_or.reduce([c[y0:y1, x0:x1] for c in cands[:8]]), 8)
    seed = np.zeros(crop.shape[:2], bool)
    seed[max(0, ly(readings, 0) - 2 - y0):ly(readings, 1) + 2 - y0,
         max(0, lx(readings, 0) - 2 - x0):lx(readings, 1) + 2 - x0] = True
    lit = []
    for f in earlier:
        g = gains(crop, f[y0:y1, x0:x1], region)
        if g.all():
            lit.append((f[y0:y1, x0:x1].astype(np.float32) * g, 2 + 8 * np.abs(g - 1)))
    for m0 in cands[:4]:
        m0 = m0[y0:y1, x0:x1]
        m0 = m0 & reach(seed, m0)
        if not m0.any():
            continue
        c = crop[m0][0].astype(np.float32)
        masks = [m0]
        for back, tol in lit:
            m = (np.abs(back - c) <= tol).all(axis=2)
            m = m & reach(m0, m)
            if iou(m, m0) < STEADY:
                break
            masks.append(m)
        else:
            ink = np.logical_and.reduce(masks)
            ink = ink & reach(seed, ink)
            full = np.zeros((h, w), bool)
            full[y0:y1, x0:x1] = ink
            return full
    return contrasted(crop, cands, seed, lit, (y0, y1, x0, x1), (h, w))


def contrasted(crop, cands, seed, lit, at, size):
    """steady_ink's second try, when none of the best-scored colours held: the colours by how far
    they stand from the lines' median brightness (text stands out, a see-through window's
    shades do not), each compared with the earlier frames at the same tolerance on both sides
    (the frame's pixels within it of the colour, not the colour alone: a window drawn in
    shades a level or two apart takes them all in either way). A PC-FX game's dialogue
    windows: their green shades score above the text, which then never had a key."""
    y0, y1, x0, x1 = at
    luma = crop.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    mid = float(np.median(luma[seed])) if seed.any() else 0.0
    tried = []
    for m in cands[:CANDIDATES]:
        m = m[y0:y1, x0:x1]
        m = m & reach(seed, m)
        if m.any():
            tried.append((-abs(float(luma[m][0]) - mid), len(tried), m))
    for _, _, m0 in sorted(tried, key=lambda t: t[:2]):
        c = crop[m0][0].astype(np.float32)
        masks = [m0]
        for back, tol in lit:
            here = (np.abs(crop.astype(np.float32) - c) <= tol).all(axis=2)
            here = here & reach(m0, here)
            m = (np.abs(back - c) <= tol).all(axis=2)
            m = m & reach(m0, m)
            if iou(m, here) < STEADY:
                break
            masks.append(m & here)
        else:
            ink = np.logical_and.reduce(masks)
            ink = ink & reach(seed, ink)
            full = np.zeros(size, bool)
            full[y0:y1, x0:x1] = ink
            return full
    return False


def stretched(frame, readings, most=24):
    """Over art, the readings with each line box grown sideways, by `most` pixels at most, to
    the strokes connected to the lines in its rows: MeikiOCR's box often leaves out a closing
    "…", which would then be neither erased nor covered."""
    cands = []
    if ink_full(frame, readings, REACH, candidates=cands) is not None:
        # On a window: erasing already takes in a mark beyond the box (in the window's
        # colours), and the window's border may touch the text, which would pull the box out.
        return readings
    ink = cands[0] if cands else None
    if ink is None or not ink.any():
        return readings
    seed = np.zeros(ink.shape, bool)
    seed[max(0, ly(readings, 0) - 2):ly(readings, 1) + 2, max(0, lx(readings, 0) - 2):lx(readings, 1) + 2] = True
    ink = ink & reach(seed, ink)
    out = []
    for r in readings:
        x, y, w, h = r["box"]
        cols = np.flatnonzero(ink[y:y + h].any(axis=0))
        if len(cols):
            x0, x1 = max(x - most, min(x, int(cols[0]))), min(x + w + most, max(x + w, int(cols[-1]) + 1))
            r = {**r, "box": [x0, y, x1 - x0, h]}
        out.append(r)
    return out


def lx(readings, end):
    return max(r["box"][0] + r["box"][2] for r in readings) if end else min(r["box"][0] for r in readings)


def ly(readings, end):
    return max(r["box"][1] + r["box"][3] for r in readings) if end else min(r["box"][1] for r in readings)


def gains(frame, other, region):
    """Per channel, how much brighter `frame` is than `other` over a region, from their
    brightest values; zero where `other` has no light."""
    hi = np.percentile(frame[region].reshape(-1, 3), 99, axis=0)
    lo = np.percentile(other[region].reshape(-1, 3), 99, axis=0)
    return np.where(lo > 8, hi / np.maximum(lo, 1), 0)


def reach(seed, m, r=3):
    """Where m's strokes connected to the seed are, strokes r pixels apart or less counting as
    connected."""
    near = dilate(m, r)
    _, lab = cv2.connectedComponents(near.astype(np.uint8), connectivity=8)
    hit = np.unique(lab[seed & near])
    return np.isin(lab, hit[hit > 0])


def dilate(m, r):
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def moving_ink(frame, readings, earlier):
    """On a window: the ink of every frame, each aligned on this frame's ink at the shift where
    they overlap most (text that scrolls), only what is in all of them; None when less than
    half of this frame's ink is left."""
    m0 = ink_full(frame, readings)
    if m0 is None or not m0.any():
        return None
    masks = [m0]
    for f in earlier:
        mi = ink_full(f, readings, GROW)
        if mi is None:
            return None
        masks.append(shifted(mi, *best_shift(m0, mi)))
    ink = np.logical_and.reduce(masks)
    return ink if ink.sum() >= KEEP * m0.sum() else None


def shifted(m, dy, dx):
    out = np.zeros_like(m)
    h, w = m.shape
    out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def best_shift(a, b):
    """The shift of b that overlaps a most, within GROW pixels; zero when zero does as well."""
    h, w = a.shape
    H, W = h + 2 * GROW, w + 2 * GROW
    fa, fb = np.fft.rfft2(a.astype(np.float32), (H, W)), np.fft.rfft2(b.astype(np.float32), (H, W))
    corr = np.rint(np.fft.irfft2(fa * np.conj(fb), (H, W)))
    dy, dx = np.unravel_index(int(corr.argmax()), corr.shape)
    dy, dx = (dy if dy <= H // 2 else dy - H), (dx if dx <= W // 2 else dx - W)
    if corr.max() <= corr[0, 0] or max(abs(dy), abs(dx)) > GROW:
        return 0, 0
    return int(dy), int(dx)


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def ink_mask(frame, readings, skip=()):
    """The block's ink the key is made of, as a boolean array, or None. Strokes mostly in the
    `skip` boxes are left out (`drop`)."""
    if not readings:
        return None
    h, w = frame.shape[:2]
    lx0, ly0 = min(r["box"][0] for r in readings), min(r["box"][1] for r in readings)
    lx1 = max(r["box"][0] + r["box"][2] for r in readings)
    ly1 = max(r["box"][1] + r["box"][3] for r in readings)
    x0 = max(0, min(r["box"][0] for r in readings) - 8)
    y0 = max(0, min(r["box"][1] for r in readings) - 8)
    x1 = min(w, max(r["box"][0] + r["box"][2] for r in readings) + 8)
    y1 = min(h, max(r["box"][1] + r["box"][3] for r in readings) + 8)
    crop = frame[y0:y1, x0:x1].astype(np.int32)
    flat = crop[..., 0] << 16 | crop[..., 1] << 8 | crop[..., 2]
    inside = padded(flat.shape, readings, x0, y0, 0)
    # The ink is taken in the rectangle around all the lines, padded by two pixels: the lines'
    # own boxes move by a pixel from one reading to the next, their outer edge much less.
    around = np.zeros(flat.shape, bool)
    around[max(0, ly0 - y0 - 2):ly1 - y0 + 2, max(0, lx0 - x0 - 2):lx1 - x0 + 2] = True
    colours, counts = np.unique(flat[inside], return_counts=True)
    if not len(colours):
        return None
    window = colours[counts.argmax()]
    if plain(flat[~around]):
        # On a plain window: all the ink but the window's colour, whatever its colours (numbers
        # are often drawn in another colour than their labels).
        ink = (flat != window) & around
        if skip:
            ink = drop(ink, skip, x0, y0)
        rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
        return ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] if len(rows) else None
    # Over art: the text's colour, many pixels inside the lines and few of them outside.
    near = flat[around]
    best, score = None, 0
    for c, n in zip(colours, counts):
        if n >= 20 and n * n / (near == c).sum() > score:
            best, score = c, n * n / (near == c).sum()
    if best is None:
        return None
    ink = (flat == best) & around
    if skip:
        ink = drop(ink, skip, x0, y0)
        if not ink.any():
            return None
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def contrast_ink(crop, inside):
    """The text's ink over video: the pixels of the lines (`inside`, a mask of `crop`) further
    from the background's brightness (the lines' median) than halfway to the text's (their
    2nd or 98th percentile, whichever is further: light or dark text). Its shape holds as the
    video's noise and a fade change the colours; none where the lines stand out by under 24
    levels (nothing but noise)."""
    y = crop[..., 0] * 0.299 + crop[..., 1] * 0.587 + crop[..., 2] * 0.114
    v = y[inside]
    mid, lo, hi = np.percentile(v, (50, 2, 98))
    if max(hi - mid, mid - lo) < 24:
        return np.zeros(inside.shape, bool)
    if hi - mid >= mid - lo:
        return y > (mid + hi) / 2
    return y < (mid + lo) / 2


def video_lines(frame, readings, grow=0):
    """Whether the lines are over compressed video (`ink_full`'s test, `frames.video`)."""
    h, w = frame.shape[:2]
    lx0, ly0 = min(r["box"][0] for r in readings), min(r["box"][1] for r in readings)
    lx1 = max(r["box"][0] + r["box"][2] for r in readings)
    ly1 = max(r["box"][1] + r["box"][3] for r in readings)
    x0, y0 = max(0, lx0 - 8 - grow), max(0, ly0 - 8 - grow)
    x1, y1 = min(w, lx1 + 8 + grow), min(h, ly1 + 8 + grow)
    crop = frame[y0:y1, x0:x1].astype(np.int32)
    flat = crop[..., 0] << 16 | crop[..., 1] << 8 | crop[..., 2]
    inside = padded(flat.shape, readings, x0, y0, 0)
    if not inside.any():
        return False
    ring = padded(flat.shape, readings, x0, y0, 8) & ~padded(flat.shape, readings, x0, y0, 2)
    if plain(flat[ring]):
        return False
    return video(np.unique(flat[inside], return_counts=True)[1])


def video_ink(frame, readings, earlier):
    """Over compressed video, the text's ink as a key is made from it: `contrast_ink` on the mean
    of this frame and the earlier ones, which halves the video's noise, near the lines (two
    pixels around them), only the strokes touching them. False when an earlier frame's ink is
    not this one's (the text moved or changed). The video's noise still changes a few specks
    from one showing to the next: the key is the same only by chance, and the block is found
    again by its ink (`Memory.near`, loose)."""
    h, w = frame.shape[:2]
    lx0, ly0 = min(r["box"][0] for r in readings), min(r["box"][1] for r in readings)
    lx1 = max(r["box"][0] + r["box"][2] for r in readings)
    ly1 = max(r["box"][1] + r["box"][3] for r in readings)
    x0, y0, x1, y1 = max(0, lx0 - 10), max(0, ly0 - 10), min(w, lx1 + 10), min(h, ly1 + 10)
    inside = padded((y1 - y0, x1 - x0), readings, x0, y0, 0)
    near = padded((y1 - y0, x1 - x0), readings, x0, y0, 2)
    crops = [f[y0:y1, x0:x1].astype(np.float32) for f in (frame, *earlier)]
    own = contrast_ink(crops[0], inside) & near
    if not own.any():
        return False
    for c in crops[1:]:
        if iou(contrast_ink(c, inside) & near, own) < VIDEO_SAME:
            return False
    ink = contrast_ink(np.mean(crops, axis=0), inside) & near
    ink = ink & reach(inside, ink, 1)
    if not ink.any():
        return False
    full = np.zeros((h, w), bool)
    full[y0:y1, x0:x1] = ink
    return full


def plain(ring, most=5):
    """Whether the pixels around the lines are a window: five colours or fewer make up 95% of
    them (a window and its border; art behind the text has many more)."""
    if not ring.size:
        return False
    _, n = np.unique(ring, return_counts=True)
    return int(np.searchsorted(np.cumsum(np.sort(n)[::-1]), 0.95 * ring.size)) + 1 <= most


def padded(shape, readings, x0, y0, pad):
    """The lines' boxes, grown by `pad` pixels, in a crop starting at (x0, y0)."""
    m = np.zeros(shape, bool)
    for r in readings:
        x, y, bw, bh = r["box"]
        m[max(0, y - y0 - pad):y - y0 + bh + pad, max(0, x - x0 - pad):x - x0 + bw + pad] = True
    return m


JAPANESE = re.compile("[\u3040-\u30ff\u4e00-\u9fff]")


def same(japanese):
    """A Japanese text as compared between translations: without spaces and line breaks, which
    the translator copies one way or another."""
    return re.sub(r"\s+", "", japanese or "")



# What the memory keeps of a block; with speech on (speech.py), how it is said too, so a screen
# drawn from the memory is spoken the same way.
KEPT = ("keep", "japanese", "speaker", "translation_lines")
SPOKEN = ("say", "tone")


def kept(block):
    return {k: block[k] for k in KEPT} | {k: block[k] for k in SPOKEN if block.get(k)}


class Memory:
    """Translations by ink key, in a JSON file: {key: {keep, japanese, speaker, translation_lines}}.

    Blocks the translator joined into one text (pipeline.JOIN) are kept apart, in a second file
    next to it: [{keys, japanese, speaker, keep, translation_lines, parts}], `keys` the blocks'
    keys in reading order and `parts` their own Japanese. A joined text is found again only when
    all its blocks are on the screen; a block seen alone keeps its own entry above, if it has
    one, so a text shown part by part (typed out line by line) finds each of its steps."""

    def __init__(self, path):
        self.path = Path(path)
        self.blocks = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.joins_path = self.path.with_suffix(".joins.json")
        self.joins = json.loads(self.joins_path.read_text(encoding="utf-8")) if self.joins_path.exists() else []
        # Translations the player marked bad (a chord on the gamepad), in a
        # file of their own: [{"japanese", "translation", "time", "label"}]. Never kept nor given
        # again, under whatever key their text comes: the text is asked anew.
        self.rejected_path = self.path.with_suffix(".rejected.json")
        self.reload_rejected()
        self.blocks = {k: b for k, b in self.blocks.items() if not self.refuses(b)}
        self.joins = [j for j in self.joins if not self.refuses(j)]
        # The first translation of each Japanese text: a text found under a new key (its ink
        # changed) or translated again gets the same words as before.
        self.texts = {}
        for b in self.blocks.values():
            if same(b["japanese"]):
                self.texts.setdefault(same(b["japanese"]), b)
        self.blocks = {k: self.texts.get(same(b["japanese"]), b) for k, b in self.blocks.items()}
        for j in self.joins:
            self.texts.setdefault(same(j["japanese"]), j)
        self.by_keys = {tuple(j["keys"]): j for j in self.joins}
        # What block memory and steady keys keep per key, in a third file:
        # - blank: blocks the API found no text in (a sprite, a cursor, our own translation read
        #   back), with how many screens it did; one found empty on BLANK_SEEN screens is left as
        #   drawn without asking again (once could be a slip);
        # - figures: the digits MeikiOCR read in the block when it was kept. Figures drawn in
        #   another colour than the text are not in the key over art or a patterned window (Fire
        #   Emblem's stats), so a block is known only with the same figures;
        # - shapes: the block's lines and size [lines, width, height] when it was kept. A key
        #   takes in ink connected to the lines (over art, REACH), so a block grouped otherwise
        #   (one line of a panel kept whole) may share it: known only in the same shape;
        # - inks: with steady keys, the block's ink and place (pack).
        self.side_path = self.path.with_suffix(".keys.json")
        side = json.loads(self.side_path.read_text(encoding="utf-8")) if self.side_path.exists() else {}
        self.blank, self.figures, self.inks = side.get("blank", {}), side.get("figures", {}), side.get("inks", {})
        self.shapes = side.get("shapes", {})
        # - runs, bare: with live figures, the figures MeikiOCR read in the block when it was
        #   kept, one by one (fill), and its shape without them (shapes_of in the pipeline).
        #   digits: each digit's shapes (glyph) where the translator read what MeikiOCR read;
        #   cells: the blocks drawn in cells when kept (their figures keep their pixels).
        self.runs, self.bare, self.digits = side.get("runs", {}), side.get("bare", {}), side.get("digits", {})
        self.cells = set(side.get("cells", []))
        self.places = {}
        for k, d in self.inks.items():
            self.places.setdefault((d["x"] // 16, d["y"] // 16), []).append(k)
        self.dirty = False

    @classmethod
    def of(cls, folder, label, target):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        return cls(Path(folder) / f"{name}.{target}.json")

    def get(self, key):
        return self.blocks.get(key)

    def reload_rejected(self):
        """The rejected file read again (the seed page undid a rejection: that text may be given
        again once it is translated again)."""
        try:
            self.rejected = json.loads(self.rejected_path.read_text(encoding="utf-8")) if self.rejected_path.exists() else []
        except ValueError:
            self.rejected = []
        self.refused = {(same(r.get("japanese")), r.get("translation")) for r in self.rejected}

    def refuses(self, block):
        """Whether the player marked this block's translation bad."""
        return bool(self.refused) and (same(block.get("japanese")), "\n".join(block.get("translation_lines") or ())) \
            in self.refused

    def forget(self, japanese):
        """Every translation of these Japanese texts left out, so that they are asked again."""
        gone = {same(j) for j in japanese if same(j)}
        if not gone:
            return 0
        n = len(self.blocks) + len(self.joins)
        self.blocks = {k: b for k, b in self.blocks.items() if same(b["japanese"]) not in gone}
        self.joins = [j for j in self.joins if same(j["japanese"]) not in gone]
        self.by_keys = {tuple(j["keys"]): j for j in self.joins}
        for t in gone:
            self.texts.pop(t, None)
        n -= len(self.blocks) + len(self.joins)
        if n:
            self.dirty = True
        return n

    def reject(self, blocks, label=None):
        """The player marked these blocks' translations bad ([{"japanese", "translation_lines"}]):
        written down, and the texts forgotten. Returns the records added."""
        added = []
        for b in blocks:
            if not same(b.get("japanese")) or self.refuses(b):
                continue
            r = {"japanese": b["japanese"], "translation": "\n".join(b.get("translation_lines") or ()),
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label}
            added.append(r)
            self.refused.add((same(r["japanese"]), r["translation"]))
        if added:
            self.rejected += added
            self.rejected_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.rejected_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rejected, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.rejected_path)
        self.forget([b["japanese"] for b in blocks])
        self.save()
        return added

    def first(self, block):
        """The block with the first translation kept of its Japanese text, if there is one (not
        one marked for a re-check: the glossary changed since)."""
        known = self.texts.get(same(block["japanese"]))
        if known is not None and known.get("recheck"):
            known = None
        return {**block, **{k: known[k] for k in ("keep", "japanese", "speaker", "translation_lines")}} if known else block

    def put(self, key, block):
        """Keeps the first translation of a block, and of its Japanese text: what is shown again
        stays the same."""
        # A block with no Japanese is our own translation read back (F10 pressed while it was
        # shown): keeping it would show it again over the Japanese text it shares a key with.
        if not key or not JAPANESE.search(block["japanese"] or "") or self.refuses(block):
            return
        old = self.blocks.get(key)
        if old is not None and old.get("recheck") and same(old["japanese"]) == same(block["japanese"]):
            # Asked again after the glossary changed: every key of the text takes the new words,
            # the old ones kept in `was`.
            self.recheck_done(old, block)
            return
        if old is None:
            block = self.first(block)
            self.blocks[key] = kept(block)
            if same(block["japanese"]):
                self.texts.setdefault(same(block["japanese"]), self.blocks[key])
            self.dirty = True

    def recheck_done(self, old, block):
        text = same(old["japanese"])
        for b in list(self.blocks.values()) + self.joins:
            if same(b["japanese"]) == text and b.get("recheck"):
                b["was"] = (b.get("was") or [])[-7:] + [{"translation_lines": b["translation_lines"],
                                                         "recheck": b["recheck"]}]
                b["translation_lines"] = list(block["translation_lines"])
                b["rechecked"] = sorted(set(b.get("rechecked") or ()) | set(b["recheck"]))
                b.pop("recheck", None)
                self.dirty = True
        if text:
            self.texts[text] = old

    def mark(self, changed):
        """Blocks and joined texts whose Japanese has one of the `changed` glossary terms,
        marked for a re-check: asked again the next time they show. Returns how many texts."""
        n = set()
        for b in list(self.blocks.values()) + self.joins:
            hit = sorted(t for t in changed if t and t in (b.get("japanese") or ""))
            if hit:
                b["recheck"] = sorted(set(b.get("recheck") or ()) | set(hit))
                if b.get("rechecked"):
                    b["rechecked"] = [t for t in b["rechecked"] if t not in hit]
                n.add(same(b["japanese"]))
                self.dirty = True
        return len(n)

    def is_blank(self, key):
        return self.blank.get(key, 0) >= BLANK_SEEN and key not in self.blocks

    def put_blank(self, keys):
        for k in keys:
            if k and k not in self.blocks and self.blank.get(k, 0) < BLANK_SEEN:
                self.blank[k] = self.blank.get(k, 0) + 1
                self.dirty = True

    def put_figures(self, figures):
        """Keeps the digits read in blocks the memory has a translation for ({key: digits})."""
        for k, d in figures.items():
            if k in self.blocks and k not in self.figures:
                self.figures[k] = d
                self.dirty = True

    def same_figures(self, key, digits):
        if key in self.figures:
            return self.figures[key] == digits
        # Kept before figures were: the figures of its text, if it has any, must be the ones read.
        entry = self.blocks.get(key)
        found = re.sub(r"\D", "", unicodedata.normalize("NFKC", (entry or {}).get("japanese") or ""))
        return not found or found == digits

    def put_runs(self, runs, bare):
        """Keeps the figures read in blocks the memory has a translation for, one by one, and
        their shape without them ({key: [figures]}, {key: [lines, w, h]})."""
        for k, r in runs.items():
            if k in self.blocks and k not in self.runs:
                self.runs[k], self.bare[k] = list(r), list(bare[k])
                self.dirty = True

    def confirm(self, key, block, runs):
        """Takes `block` as the key's entry when MeikiOCR read its figures exactly (`runs`) and
        did not read those of the entry kept: one figure missed then would keep `fill` from
        placing figures on every later screen."""
        entry = self.blocks.get(key)
        if entry and figure_runs(entry["japanese"]) != self.runs.get(key) and figure_runs(block["japanese"]) == list(runs) \
                and JAPANESE.search(block["japanese"] or ""):
            self.blocks[key] = kept(block)
            self.runs[key] = list(runs)
            self.figures[key] = "".join(runs)
            self.dirty = True

    def learn_digits(self, glyphs):
        """Keeps the digests of digits whose reading the translator confirmed ([(digit, digest)])."""
        for d, g in glyphs:
            if g and g not in self.digits.setdefault(d, []):
                self.digits[d].append(g)
                self.dirty = True

    def sure_digits(self, glyphs):
        """Whether every digit read ([(digit, digest)]) is drawn as that digit was when confirmed,
        and as no other digit was."""
        return all(g and g in self.digits.get(d, ()) and not any(g in v for o, v in self.digits.items() if o != d)
                   for d, g in glyphs)

    def put_cells(self, keys):
        """Keeps which blocks the memory has a translation for were drawn in cells."""
        new = {k for k in keys if k in self.blocks} - self.cells
        if new:
            self.cells |= new
            self.dirty = True

    def same_bare(self, key, shape):
        """same_shape, without the figures."""
        kept = self.bare.get(key)
        return kept is not None and kept[0] == shape[0] and abs(kept[1] - shape[1]) <= PLACE \
            and abs(kept[2] - shape[2]) <= PLACE

    def put_shapes(self, shapes):
        """Keeps the shape of blocks the memory has a translation for ({key: [lines, w, h]})."""
        for k, sh in shapes.items():
            if k in self.blocks and k not in self.shapes:
                self.shapes[k] = list(sh)
                self.dirty = True

    def same_shape(self, key, shape):
        kept = self.shapes.get(key)
        if kept is None:
            # Kept before shapes were: its text cannot have more lines than the block.
            entry = self.blocks.get(key)
            return not entry or sum(bool(l.strip()) for l in (entry["japanese"] or "").split("\n")) <= shape[0]
        return kept[0] == shape[0] and abs(kept[1] - shape[1]) <= PLACE and abs(kept[2] - shape[2]) <= PLACE

    def put_inks(self, sigs):
        """Keeps the ink of blocks the memory has a translation for ({key: signature})."""
        for k, sig in sigs.items():
            if k in self.blocks and k not in self.inks:
                self.inks[k] = pack(sig)
                self.places.setdefault((sig[1][0] // 16, sig[1][1] // 16), []).append(k)
                self.dirty = True

    def near(self, sig, lines, digits="", shape=None, loose=False):
        """The entry of the one text whose ink, kept at about the same place, is this block's but
        for specks, or of which this block is the start being typed out (`lines`: its line
        boxes); None when none or more than one text is. `loose`: the block is over compressed
        video, its specks are the video's noise (`steady`)."""
        x, y = sig[1]
        found = {}
        for cx in (x // 16 - 1, x // 16, x // 16 + 1):
            for cy in (y // 16 - 1, y // 16, y // 16 + 1):
                for k in self.places.get((cx, cy), ()):
                    c = compare(sig, unpack(self.inks[k]), lines)
                    if not c or not steady(c, loose):
                        continue
                    b = self.blocks[k]
                    if (c["moved"] or c["margin"]) and CURSORS.search(b["japanese"] or ""):
                        continue
                    if c["missing"] <= SPECK and not (self.same_figures(k, digits)
                                                       and (shape is None or self.same_shape(k, shape))):
                        continue
                    found[same(b["japanese"])] = b
        return next(iter(found.values())) if len(found) == 1 else None

    def joined(self, keys):
        """The joined texts all of whose blocks are among `keys` (block: key), longest first, no
        block in two: [(blocks in reading order, entry)]."""
        at = {k: b for b, k in keys.items() if k}
        found = [j for j in self.joins if all(k in at for k in j["keys"])]
        out, used = [], set()
        for j in sorted(found, key=lambda j: -len(j["keys"])):
            members = [at[k] for k in j["keys"]]
            if not used & set(members):
                out.append((members, j))
                used |= set(members)
        return out

    def put_joined(self, keys, block, parts):
        """Keeps blocks joined into one text: `keys` theirs in reading order, `block` the first
        block's answer (the whole text), `parts` each block's own Japanese. The first
        translation of a text is kept, as for a block."""
        if not keys or None in keys or len(set(keys)) < len(keys) or tuple(keys) in self.by_keys \
                or not JAPANESE.search(block["japanese"] or "") or self.refuses(block):
            return
        block = self.first(block)
        entry = {"keys": list(keys), **kept(block),
                 "parts": list(parts)}
        self.joins.append(entry)
        self.by_keys[tuple(keys)] = entry
        self.texts.setdefault(same(block["japanese"]), entry)
        self.dirty = True

    def revise(self, block):
        """Gives every key of a block's Japanese text a new translation (asked again, shorter, to
        fit its window's font), so that it is not asked again the next time: marked `shortened`,
        it is drawn as it is from then on, even when still too long."""
        text = same(block["japanese"])
        if not text:
            return
        for b in self.blocks.values():
            if same(b["japanese"]) == text:
                b["translation_lines"] = block["translation_lines"]
                b["shortened"] = True
                self.dirty = True

    def save(self):
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.blocks, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.replace(self.path)
        if self.joins or self.joins_path.exists():  # emptied by `forget`: written empty
            tmp = self.joins_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.joins, ensure_ascii=False, indent=0), encoding="utf-8")
            tmp.replace(self.joins_path)
        if self.blank or self.figures or self.inks or self.shapes or self.runs:
            tmp = self.side_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"blank": self.blank, "figures": self.figures, "shapes": self.shapes,
                                       "inks": self.inks} | ({"runs": self.runs, "bare": self.bare, "digits": self.digits, "cells": sorted(self.cells)}
                                                  if self.runs else {})),
                           encoding="utf-8")
            tmp.replace(self.side_path)
        self.dirty = False


# Scrolling text. A block whose text moved between the earlier frames and
# the frame read, in any direction, scrolls: each of its lines is keyed on its own, on the
# earlier frames moved by the text's shift, and kept with its place in the scrolling text, so a
# screen is known when its lines are, whatever lines came with them and wherever they are. A
# "line" may be a column (vertical Japanese) and the text may scroll any way. A block whose
# text stayed keeps the block key above, unchanged.

SHIFT_REACH = 16  # how far text may scroll between the frame read and the frame 0.2 s before
PEAKS = 5         # shifts of the ink's correlation checked colour for colour
HOLD = 0.6        # share of the ink that must come back exactly at a shift for it to count
BETTER = 0.15     # and by how much more than with no shift
EDGE = 2          # a line this close to an edge of the screen is cut: it gets no key
INK_SPLIT = 90    # colour distance (sum over RGB) within which a fill read is a colour of the palette
SAME_PLACE = 4    # pixels within which two keys at one place in a text are one line


def flat(img):
    a = img.astype(np.int32)
    return a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]


def text_ink(frame, boxes):
    """The ink of lines (x, y, w, h) in a frame: per line, ink_full's (the text's colour over
    art, all but the window's colour on a window)."""
    m = np.zeros(frame.shape[:2], bool)
    for b in boxes:
        ink = ink_full(frame, [{"box": b}])
        if ink is not None:
            m |= ink
    return m


def text_shift(frame, other, boxes, ink=None):
    """(dy, dx, held, held at zero): the shift such that frame[y, x] == other[y + dy, x + dx] on
    the most of the lines' ink, the share held at that shift and at no shift. The candidates are
    the strongest peaks, within SHIFT_REACH pixels any way, of the correlation of the ink with
    the other frame's pixels of the ink's colours; each is checked colour for colour."""
    if ink is None:
        ink = text_ink(frame, boxes)
    ys, xs = np.nonzero(ink)
    if not len(ys):
        return 0, 0, 0.0, 0.0
    h, w = frame.shape[:2]
    a, fo = flat(frame)[ys, xs], flat(other)
    r = SHIFT_REACH
    y0, y1 = max(0, ys.min() - r), min(h, ys.max() + r + 1)
    x0, x1 = max(0, xs.min() - r), min(w, xs.max() + r + 1)
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    m[ys - y0, xs - x0] = 1
    o = np.isin(fo[y0:y1, x0:x1], np.unique(a)).astype(np.float32)
    H, W = m.shape[0] + r, m.shape[1] + r
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(m, (H, W))) * np.fft.rfft2(o, (H, W)), (H, W))
    dys, dxs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    dys, dxs = np.where(dys > H // 2, dys - H, dys), np.where(dxs > W // 2, dxs - W, dxs)
    corr[(np.abs(dys) > r) | (np.abs(dxs) > r)] = -1

    def held(dy, dx):
        y, x = ys + dy, xs + dx
        ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        return float((fo[y[ok], x[ok]] == a[ok]).sum()) / len(ys)

    zero = held(0, 0)
    best = (0, 0, zero)
    for t in np.argsort(corr, axis=None)[::-1][:PEAKS]:
        dy, dx = int(dys.flat[t]), int(dxs.flat[t])
        if (dy, dx) != (0, 0) and held(dy, dx) > best[2]:
            best = (dy, dx, held(dy, dx))
    return best[0], best[1], best[2], zero


def scroll_shifts(frame, readings, earlier):
    """The text's shift to each earlier frame when a block scrolls (it came back elsewhere, and
    much better than where it was, in every earlier frame), else None."""
    if not earlier:
        return None
    boxes = [r["box"] for r in readings]
    ink = text_ink(frame, boxes)
    shifts = [text_shift(frame, e, boxes, ink) for e in earlier]
    # A shift at the edge of the search is no motion found, but the best of a wrong guess.
    if all(s[:2] != (0, 0) and max(map(abs, s[:2])) < SHIFT_REACH and s[2] >= HOLD and s[2] >= s[3] + BETTER
           for s in shifts):
        return [s[:2] for s in shifts]
    return None


def moved(img, dy, dx):
    """img[y + dy, x + dx] at (y, x): an earlier frame brought onto the frame read."""
    out = np.zeros_like(img)
    h, w = img.shape[:2]
    out[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = \
        img[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
    return out


def cut(box, shape):
    """Whether a line (x, y, w, h) touches an edge of a frame of this (height, width)."""
    return (box[0] <= EDGE or box[1] <= EDGE or box[0] + box[2] >= shape[1] - EDGE
            or box[1] + box[3] >= shape[0] - EDGE)


def line_keys(frame, readings, earlier, shifts):
    """Each line of a scrolling block keyed on its own, on the earlier frames moved by the
    text's shift; None for a line cut by an edge (its shape changes every frame)."""
    aligned = [moved(e, dy, dx) for e, (dy, dx) in zip(earlier, shifts)]
    return [None if cut(r["box"], frame.shape) else ink_key(frame, [r], aligned) for r in readings]


def _bare(text):
    return re.sub(r"\s+", "", text or "")


# What a line's text is matched on, apart from its key: the reading with spaces, punctuation and
# dots left out (MeikiOCR reads 「…」 as "..." on one screen and "……" on the next).
_PUNCT = re.compile(r"[\s、。，,．.・…‥「」『』（）()！!？?〜~ー—\-]+")


def line_text(text):
    return _PUNCT.sub("", unicodedata.normalize("NFKC", text or ""))


SAME_TEXT = 0.8     # likeness two readings of a line need to be one line (a kana read otherwise)
TEXT_MIN = 3        # characters a line's text needs to be matched on it
PLACE_TEXT = 24     # pixels within which a line matched on its text must be where its passage puts it
PROVISIONAL, FINAL = "provisional", "final"
WAS = 8             # earlier versions kept in a line's entry


def same_text(a, b):
    a, b = line_text(a), line_text(b)
    if min(len(a), len(b)) < TEXT_MIN:
        return False
    return a == b or SequenceMatcher(None, a, b, autojunk=False).ratio() >= SAME_TEXT


def final(e):
    """Whether a line's translation is definitive: polished with its whole passage, or the
    owner's. Entries kept before the marker are provisional."""
    return e.get("by") == "owner" or e.get("state") == FINAL


class Lines:
    """Translations of scrolling text, per line, in a JSON file next to the blocks' memory:
    {"lines": [{scroll, offset, w, h, japanese, slot, state, by, t, was, recheck, merged_into}],
     "keys": {key: index}, "scrolls": n, "fonts": {scroll: [path, size]},
     "rooms": {scroll: {chars, slot_lines}}, "inks": {kind: [{fill, n}]}}.

    `scroll` numbers the scrolling text (a passage) a line belongs to; `offset` is the line's
    place (x, y) in that text, from the first line kept, so that lines seen with known ones can
    be placed however the text scrolls; `slot` is the target lines drawn on the line. `fonts`
    keeps the font each scrolling text is drawn in, so that all its lines look the same,
    `rooms` what a slot holds in it, for the passage's polish, and `inks` the game's palette of
    a kind of text (scrolling text): the fills read, each with how many looks read it (`ink`).

    One version per line: a line is found by its key, or else by its text where its passage
    puts it (`identify`), so that a scroll caught at another place gives the same line again.
    `state` is "provisional" while the line was translated as it came (it may be revised while
    it is on screen) and "final" once its whole passage was polished (polish.py); `by` says who
    wrote the slot (play, polish, owner: an owner's slot is never replaced). `was` keeps the
    earlier versions, newest last; `recheck` the glossary terms changed since the line was
    translated. A passage kept twice (a scroll caught where no known line was on screen, before
    lines were matched on their text) is folded into the first: its entries get `merged_into`,
    their keys the first's entries."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.load()

    def load(self):
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.entries = data.get("lines", [])
        self.keys = data.get("keys", {})
        self.scrolls = data.get("scrolls", 0)
        self.fonts = data.get("fonts", {})
        self.rooms = data.get("rooms", {})
        self.inks = data.get("inks", {})
        self.dirty = False
        self.fold()

    def reload(self):
        """The file read again (the seed page undid a polish, the seed sync merged a copy)."""
        with self.lock:
            self.load()

    @classmethod
    def of(cls, folder, label, target):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        return cls(Path(folder) / f"{name}.{target}.lines.json")

    def get(self, key):
        if key not in self.keys:
            return None
        e = self.entries[self.keys[key]]
        return self.entries[e["merged_into"]] if "merged_into" in e else e

    def index(self, entry):
        return next((i for i, o in enumerate(self.entries) if o is entry), None)

    def alias(self, key, entry):
        """`key` is another view of `entry`'s line (found by its text)."""
        i = self.index(entry)
        if key and i is not None and self.keys.get(key) != i:
            self.keys[key] = i
            self.dirty = True

    def live(self, scroll=None):
        return [e for e in self.entries if "merged_into" not in e and (scroll is None or e["scroll"] == scroll)]

    def passage(self, scroll):
        """A scrolling text's lines in reading order."""
        return sorted(self.live(scroll), key=lambda e: (e["offset"][1], e["offset"][0]))

    def identify(self, seen):
        """The lines read on a screen of scrolling text that the memory knows by their text:
        `seen` is [(key or None, (x, y), text, entry or None)], the entry the key found if any.
        A line known by its key places its passage; with none, the passage whose lines match
        most of the screen's at one shift. Each line not known by its key whose text is a line of
        that passage where it puts it is that line. Returns {position in seen: entry}."""
        known = [(e, p) for _, p, _, e in seen if e is not None]
        scroll, base = None, None
        if known:
            scroll = collections.Counter(e["scroll"] for e, _ in known).most_common(1)[0][0]
            ds = [(e["offset"][0] - p[0], e["offset"][1] - p[1]) for e, p in known if e["scroll"] == scroll]
            base = (int(np.median([d[0] for d in ds])), int(np.median([d[1] for d in ds])))
        else:
            # Each passage with a line of this text, at the shift most of them agree on.
            votes = collections.Counter()
            for _, p, text, e in seen:
                for o in self.live():
                    if same_text(o["japanese"], text):
                        votes[(o["scroll"], (o["offset"][1] - p[1]) // PLACE_TEXT)] += 1
            if not votes:
                return {}
            (scroll, _), _ = votes.most_common(1)[0]
            ds = [(o["offset"][0] - p[0], o["offset"][1] - p[1]) for _, p, text, _ in seen for o in self.live(scroll)
                  if same_text(o["japanese"], text)]
            dy = collections.Counter(d[1] // PLACE_TEXT for d in ds).most_common(1)[0][0]
            ds = [d for d in ds if d[1] // PLACE_TEXT == dy]
            base = (int(np.median([d[0] for d in ds])), int(np.median([d[1] for d in ds])))
        out = {}
        for n, (_, p, text, e) in enumerate(seen):
            if e is not None or not text:
                continue
            at = (p[0] + base[0], p[1] + base[1])
            near = [(abs(o["offset"][1] - at[1]) + abs(o["offset"][0] - at[0]) / 4, i, o)
                    for i, o in enumerate(self.live(scroll))
                    if same_text(o["japanese"], text) and abs(o["offset"][1] - at[1]) <= PLACE_TEXT]
            if near:
                out[n] = min(near, key=lambda x: x[:2])[2]
        return out

    def put(self, seen, entries, anchor=None):
        """Keeps the lines of a scrolling block seen in one frame: `seen` is [(key, (x, y))],
        `entries` the same lines' {w, h, japanese, slot}. Lines already known give the new ones
        their places; with none known, they start a scrolling text of their own. A new key at
        the place of a known line is that line seen another way, and shares its entry, when it
        reads the same; reading otherwise, it is other text in the same slot (a menu, a fixed
        panel) and gets an entry of its own. New lines are provisional. `anchor` (entry, (x, y)):
        a known line found by its text with no key of its own, placing them as well. Returns
        the scrolling text's number."""
        with self.lock:
            anchor = next(((self.get(k), p) for k, p in seen if k in self.keys), None) or anchor
            if anchor:
                scroll = anchor[0]["scroll"]
                base = (anchor[0]["offset"][0] - anchor[1][0], anchor[0]["offset"][1] - anchor[1][1])
            else:
                scroll, base = self.scrolls, (0, 0)
                self.scrolls += 1
            for (k, (x, y)), e in zip(seen, entries):
                if not k or k in self.keys or not JAPANESE.search(e.get("japanese") or ""):
                    continue
                at = (x + base[0], y + base[1])
                i = next((i for i, o in enumerate(self.entries) if o["scroll"] == scroll and "merged_into" not in o
                          and abs(o["offset"][0] - at[0]) <= SAME_PLACE and abs(o["offset"][1] - at[1]) <= SAME_PLACE
                          and _bare(o["japanese"]) == _bare(e["japanese"])), None)
                if i is None:
                    i = len(self.entries)
                    self.entries.append({"scroll": scroll, "offset": list(at), "w": int(e["w"]), "h": int(e["h"]),
                                         "japanese": e["japanese"], "slot": list(e["slot"]), "state": PROVISIONAL,
                                         "by": "play", "t": round(time.time(), 1)})
                self.keys[k] = i
                self.dirty = True
            return scroll

    def revise(self, entry, slot, by="play", state=PROVISIONAL, why=None):
        """A line's slot replaced (a revision while it is on screen, its passage's polish), the
        version before kept in `was`. An owner's slot, or a final one revised in play, stays.
        Returns whether it changed."""
        with self.lock:
            slot = [s for s in (slot or ()) if s.strip()]
            if not slot or entry.get("by") == "owner" and by != "owner" or final(entry) and by == "play":
                return False
            if list(entry.get("slot") or ()) == slot:
                same = entry.get("state") == state
                entry.update(state=state, by=entry.get("by") if same else by, t=round(time.time(), 1))
                self.dirty = self.dirty or not same or "recheck" in entry
                entry.pop("recheck", None)
                return False
            old = {k: entry[k] for k in ("slot", "state", "by", "t") if k in entry}
            entry["was"] = (entry.get("was") or [])[-(WAS - 1):] + [old]
            entry.update(slot=slot, state=state, by=by, t=round(time.time(), 1))
            if why:
                entry["why"] = why
            entry.pop("recheck", None)
            self.dirty = True
            return True

    def mark(self, changed):
        """Lines whose Japanese has one of the `changed` glossary terms, marked for a re-check
        (their passage's polish fixes them). Returns how many."""
        n = 0
        with self.lock:
            for e in self.live():
                hit = sorted(t for t in changed if t and t in (e.get("japanese") or ""))
                if hit:
                    e["recheck"] = sorted(set(e.get("recheck") or ()) | set(hit))
                    n += 1
                    self.dirty = True
        return n

    def fold(self):
        """Passages kept twice folded into the one that holds them (see the class)."""
        for s in range(self.scrolls):
            mine = [e for e in self.live(s) if JAPANESE.search(e.get("japanese") or "")]
            if not mine:
                continue
            sizes = collections.Counter(e["scroll"] for e in self.live())
            for first in sorted((o for o in sizes if o != s and (sizes[o] > len(mine) or sizes[o] == len(mine) and o < s)),
                                key=lambda o: (-sizes[o], o)):
                theirs = self.live(first)
                ds, pairs = [], []
                for e in mine:
                    match = [o for o in theirs if same_text(o["japanese"], e["japanese"])]
                    if not match:
                        break
                    pairs.append((e, match))
                if len(pairs) < len(mine):
                    continue
                # One shift for all: each line's match nearest the shift of the first pairs' best.
                dy = collections.Counter((o["offset"][1] - e["offset"][1]) // PLACE_TEXT
                                         for e, ms in pairs for o in ms).most_common(1)[0][0]
                into = {}
                for e, ms in pairs:
                    o = min(ms, key=lambda o: abs(o["offset"][1] - e["offset"][1] - dy * PLACE_TEXT))
                    if abs(o["offset"][1] - e["offset"][1] - dy * PLACE_TEXT) > 2 * PLACE_TEXT:
                        break
                    into[self.index(e)] = self.index(o)
                if len(into) < len(pairs):
                    continue
                for i, j in into.items():
                    e, o = self.entries[i], self.entries[j]
                    if not final(o) and final(e):  # the definitive version of the two is kept
                        o["was"] = (o.get("was") or [])[-(WAS - 1):] + [{k: o[k] for k in ("slot", "state", "by", "t")
                                                                        if k in o}]
                        o.update({k: e[k] for k in ("slot", "state", "by", "t") if k in e})
                    elif e.get("slot") != o.get("slot"):
                        o["was"] = (o.get("was") or [])[-(WAS - 1):] + [
                            {k: e[k] for k in ("slot", "state", "by", "t") if k in e} | {"folded": True}]
                    e["merged_into"] = j
                for k, i in self.keys.items():
                    if i in into:
                        self.keys[k] = into[i]
                self.dirty = True
                break

    def font(self, scroll):
        """The font (path, size) a scrolling text is drawn in, or None before it has one."""
        f = self.fonts.get(str(scroll))
        return tuple(f) if f else None

    def set_font(self, scroll, font):
        if self.font(scroll) != tuple(font):
            self.fonts[str(scroll)] = list(font)
            self.dirty = True

    def ink(self, kind, fill):
        """The colour a kind of text is written in, given the fill read on this look: the main
        colour of the game's palette for it (the fill read most often), learnt look by look; a
        reading near a colour of the palette counts for it, another one is a colour of its own
        (the background or the text's shadow taken for its ink over a light map, in a
        prologue; a game that changes its text's colour comes to it as it is read more often). The
        translation's colour never flips with one look's reading."""
        palette = self.inks.setdefault(kind, [])
        fill = [int(v) for v in fill]
        near = min(palette, key=lambda p: sum(abs(a - b) for a, b in zip(p["fill"], fill)), default=None)
        if near is not None and sum(abs(a - b) for a, b in zip(near["fill"], fill)) <= INK_SPLIT:
            near["n"] += 1
        else:
            palette.append({"fill": fill, "n": 1})
        self.dirty = True
        return tuple(max(palette, key=lambda p: p["n"])["fill"])

    def room(self, scroll):
        return self.rooms.get(str(scroll))

    def set_room(self, scroll, chars, slot_lines):
        if str(scroll) not in self.rooms:
            self.rooms[str(scroll)] = {"chars": int(chars), "slot_lines": int(slot_lines)}
            self.dirty = True

    def place(self, seen, shape, entries=()):
        """Every line of the scrolling text of the known lines in `seen` ([(key, (x, y))]) that
        is at least partly on a frame of this (height, width), as (entry, (x, y)) in the frame's
        pixels: where the known lines put it. `entries`: [(entry, (x, y))] of lines known by
        their text with no key, placing it as well."""
        known = [(self.get(k), p) for k, p in seen if k in self.keys] + \
            [(e, p) for e, p in entries if e is not None]
        if not known:
            return []
        scroll = known[0][0]["scroll"]
        known = [(e, p) for e, p in known if e["scroll"] == scroll]
        bx = int(np.median([p[0] - e["offset"][0] for e, p in known]))
        by = int(np.median([p[1] - e["offset"][1] for e, p in known]))
        out = []
        for e in self.live(scroll):
            x, y = e["offset"][0] + bx, e["offset"][1] + by
            if x + e["w"] > 0 and y + e["h"] > 0 and x < shape[1] and y < shape[0]:
                out.append((e, (x, y)))
        return out

    def save(self):
        with self.lock:
            if not self.dirty:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"lines": self.entries, "keys": self.keys, "scrolls": self.scrolls,
                                       "fonts": self.fonts} | ({"rooms": self.rooms} if self.rooms else {})
                                      | ({"inks": self.inks} if self.inks else {}),
                                      ensure_ascii=False, indent=0), encoding="utf-8")
            tmp.replace(self.path)
            self.dirty = False


# Keys that hold while text is typed out or a cursor moves. The ink key is
# a hash: a pixel off and the block is new. With steady keys, the memory also keeps each block's
# ink and where it was drawn; a block whose key it does not know is compared with the blocks
# kept at the same place: the same ink but for specks (a patterned window's pixels next to the
# strokes) is the same text, and ink that is the start of a known block's, the rest of it after
# it in reading order, is that text being typed out.

PLACE = 4      # pixels within which two blocks' ink starts at the same place
SHIFT = 2      # pixels two inks are aligned within
TYPED = 0.5    # share of a known block's ink that must be there for it to be that text being typed
CURSORS = re.compile("[▶▸►→]")  # a cursor the reader wrote in a text: a cursor match would move it
SPECKS = 0.02  # share of a known block's ink all the specks together may make
SPECK = 6      # pixels a cluster of ink found in one ink and not the other may have to be a speck
# Over compressed video, the same card's ink differs by specks of noise from one showing to the
# next (up to 20 pixels together, 6 % of its ink as the median), another text's by a stroke (26
# pixels and more): a PC-FX game's title cards, 446 blocks from five passes of the opening.
NOISE = 16       # pixels a cluster found in one ink and not the other may have over video
NOISE_IOU = 0.7  # overlap two inks of the same card over video keep at least


def ink_sig(frame, readings, earlier=()):
    """A block's ink as the key is made from it, trimmed, with where it starts on the frame:
    (mask, (x, y)), or None."""
    if earlier:
        ink = steady_ink(frame, readings, earlier)
        if ink is False:
            return None
        if ink is None:
            ink = moving_ink(frame, readings, earlier)
            if ink is None:
                return None
            # moving_ink's mask is in the frame's own coordinates too (ink_full's)
    else:
        ink = ink_full(frame, readings)
    if ink is None:
        return None
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if not len(rows):
        return None
    return ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], (int(cols[0]), int(rows[0]))


def pack(sig):
    m, (x, y) = sig
    return {"x": x, "y": y, "h": int(m.shape[0]), "w": int(m.shape[1]),
            "bits": np.packbits(m).tobytes().hex()}


def unpack(d):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(d["bits"]), np.uint8))[:d["h"] * d["w"]]
    return bits.reshape(d["h"], d["w"]).astype(bool), (d["x"], d["y"])


def placed(sig, x0, y0, h, w):
    """A signature's mask on a canvas (h, w) whose corner is (x0, y0) of the frame."""
    m, (x, y) = sig
    out = np.zeros((h, w), bool)
    out[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]] = m
    return out


def largest(m):
    if not m.any():
        return 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max())


def compare(cur, known, lines=None):
    """How a block's ink (`cur`, a signature) stands to a known one's at about the same place,
    at the shift within SHIFT pixels where they overlap most: {extra: the largest cluster of
    ink in cur not in known, missing: the same the other way, after: whether all of known's ink
    that cur lacks comes after cur's in reading order (rows below its last line, or right of its
    ink on that line; `lines` are cur's line boxes), iou}. None when they do not start at the
    same place."""
    (a, (ax, ay)), (b, (bx, by)) = cur, known
    if abs(ax - bx) > PLACE or abs(ay - by) > PLACE:
        return None
    x0, y0 = min(ax, bx) - SHIFT, min(ay, by) - SHIFT
    h = max(ay + a.shape[0], by + b.shape[0]) - y0 + SHIFT
    w = max(ax + a.shape[1], bx + b.shape[1]) - x0 + SHIFT
    A = placed(cur, x0, y0, h, w)
    best = None
    for dy in range(-SHIFT, SHIFT + 1):
        for dx in range(-SHIFT, SHIFT + 1):
            B = placed(((b, (bx + dx, by + dy))), x0, y0, h, w)
            score = (A & B).sum()
            if best is None or score > best[0]:
                best = (score, B, dx, dy)
    _, B, dx, dy = best
    extra, missing = A & ~B, B & ~A
    after = True
    if missing.any():
        if lines:
            last = max(lines, key=lambda l: l[1])
            top = last[1] - y0 - 1
            band_end = last[1] + last[3] - y0 + 1
            ink_rows = A[max(0, top):band_end]
            right = (np.flatnonzero(ink_rows.any(axis=0)).max() if ink_rows.any() else -1)
            ys, xs = np.nonzero(missing)
            ok = (ys >= band_end) | ((ys >= top) & (xs > right))
            after = bool(ok.all())
        else:
            after = False
    big_extra, big_missing = pieces(extra), pieces(missing)
    # A cursor: one shape in cur and the same shape elsewhere in known (it moved), or one shape
    # in either alone, in the margin left of the other ink on its rows (it blinked).
    moved = len(big_extra) == 1 and len(big_missing) == 1 and big_extra[0][1].shape == big_missing[0][1].shape \
        and np.array_equal(big_extra[0][1], big_missing[0][1])
    cursor = sum(int(m.sum()) for _, m in big_extra + big_missing) if moved else 0
    margin = False
    if len(big_extra) + len(big_missing) == 1:
        (x, y, w, h), _ = (big_extra or big_missing)[0]
        rest = (A & B)[y:y + h]
        cols = np.flatnonzero(rest.any(axis=0))
        margin = bool(len(cols) and x + w <= cols[0])
        cursor = int((big_extra or big_missing)[0][1].sum()) if margin else 0
    return {"extra": largest(extra), "missing": largest(missing), "after": after, "moved": bool(moved),
            "margin": margin, "extra_all": int(extra.sum()), "missing_all": int(missing.sum()), "cursor": cursor, "iou": float((A & B).sum() / max(1, (A | B).sum())), "cur": int(A.sum()),
            "known": int(B.sum())}


def pieces(m):
    """The clusters of a mask larger than a speck: [((x, y, w, h), their mask cropped)]."""
    if not m.any():
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area > SPECK:
            out.append(((int(x), int(y), int(w), int(h)), lab[y:y + h, x:x + w] == i))
    return out


def steady(c, loose=False):
    """Whether a comparison (`compare`) is the same text: the same ink but for specks or a
    cursor (moved, or in the margin of a line), or the start of the known ink, the rest after it in reading order, at least TYPED of it there.
    `loose` (text over compressed video): specks of noise up to NOISE pixels each, the inks
    overlapping by NOISE_IOU."""
    if loose:
        if c["extra"] > NOISE:
            return False
        if c["missing"] <= NOISE and c["iou"] >= NOISE_IOU:
            return True
        return c["after"] and c["cur"] >= TYPED * c["known"]
    specks = max(2 * SPECK, SPECKS * c["known"])  # all the pixels specks may add up to
    if c["moved"] or c["margin"]:
        return c["extra_all"] + c["missing_all"] - c["cursor"] <= specks
    if c["extra"] > SPECK or c["extra_all"] > specks:
        return False
    if c["missing"] <= SPECK and c["missing_all"] <= specks:
        return True
    return c["after"] and c["cur"] >= TYPED * c["known"]
