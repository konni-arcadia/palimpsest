# SPDX-License-Identifier: AGPL-3.0-only
"""Bitmap glyphs on a fixed grid: separate the text from its background, cut it into cells and
compare cells as binary masks.

A block is read at native resolution. Its pixels are split from the background by colour
distance on one side of the background's luminance (bright text, or dark text); both sides are
tried and the caller keeps the one that reads better. Long straight runs of ink (window
frames) are removed. Rows of ink make line bands; a thin band right above a line is a row of
detached dakuten, as older Famicom fonts draw them. Each line is cut into cells of a fixed
pitch, at the offset that puts the fewest inked columns on the cell edges, or, for proportional
fonts, cut at blank columns. A cell's fingerprint is its ink mask, trimmed.
"""

import unicodedata

import numpy as np

FRAME_RUN = 26          # a straight run of ink this long (pixels) is a frame, not a glyph
MIN_INK = 2             # a cell with fewer inked pixels is blank
TRIM_ROWS = True        # fingerprints are trimmed to their ink both ways


def luminance(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


FAMILY_STEP = 48        # colours this close (RGB distance) chain into one background family
FAMILY_SHARE = 0.01     # ... when each covers at least this share of the block


def colour_families(colours, counts):
    """The common colours chained by small steps into families: [(colours, pixel count)]."""
    keep = counts >= FAMILY_SHARE * counts.sum()
    common, n = colours[keep].astype(np.float32), counts[keep]
    near = np.sqrt(((common[:, None] - common[None]) ** 2).sum(-1)) <= FAMILY_STEP
    group = np.arange(len(common))
    for _ in range(len(common)):
        new = np.array([group[near[i]].min() for i in range(len(common))])
        if (new == group).all():
            break
        group = new
    return [(common[group == g], int(n[group == g].sum())) for g in set(group)]


def background_family(colours, counts):
    """The common colours of the block chained by small steps into families; the family that
    covers most pixels is the background: a window's background with its pattern (two or three
    shades of blue in diamonds) outweighs the letters' outline even where the outline is the
    single most common colour."""
    return max(colour_families(colours, counts), key=lambda f: f[1])[0]


def scene_ink(rgb, share=0.2):
    """Ink over a piece of the screen holding several backgrounds (a map and a window): every
    colour family covering `share` of it is background, the rest is ink."""
    colours, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
    fams = [f for f, n in colour_families(colours, counts) if n >= share * counts.sum()]
    if not fams:
        return np.zeros(rgb.shape[:2], bool)
    fam = np.concatenate(fams)
    return np.sqrt(((rgb[..., None, :] - fam) ** 2).sum(-1)).min(-1) > FAMILY_STEP / 2


def binarise(rgb, polarity):
    """Ink mask of a block: pixels far from the background colour, on the brighter (polarity
    +1) or darker (-1) side of it. The background is the most common colour. Polarity 0 takes
    the background's whole family of colours as background and everything else as ink, letter
    and outline alike, whatever their colour."""
    flat = rgb.reshape(-1, 3)
    colours, counts = np.unique(flat, axis=0, return_counts=True)
    if polarity == 0:
        fam = background_family(colours, counts)
        d = np.sqrt(((rgb[..., None, :] - fam) ** 2).sum(-1)).min(-1)
        m = d > FAMILY_STEP / 2
        return m if m.mean() < 0.6 else np.zeros(rgb.shape[:2], bool)
    bg = colours[counts.argmax()].astype(np.float32)
    d = np.sqrt(((rgb - bg) ** 2).sum(-1))
    side = (luminance(rgb) - luminance(bg)) * polarity > 0
    if not side.any():
        return np.zeros(rgb.shape[:2], bool)
    far = np.percentile(d[side], 95)
    if far < 40:
        return np.zeros(rgb.shape[:2], bool)
    return side & (d > far / 2)


def runs_mask(m, length):
    """Pixels that belong to a horizontal run of ink at least `length` long."""
    out = np.zeros_like(m)
    for y in range(m.shape[0]):
        row = np.concatenate([[0], m[y].astype(np.int8), [0]])
        edges = np.flatnonzero(np.diff(row))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= length:
                out[y, a:b] = True
    return out


def strip_frames(m):
    return m & ~runs_mask(m, FRAME_RUN) & ~runs_mask(m.T, FRAME_RUN).T


def bands(m):
    """(top, bottom) of each run of inked rows."""
    rows = np.concatenate([[0], m.any(1).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(rows))
    return list(zip(edges[::2], edges[1::2]))


def line_bands(m, pitch):
    """Text lines as (top, bottom, diacritic band or None). A band at most a third of the pitch
    tall that ends within a third of the pitch above the next band is that line's row of detached
    dakuten. Other bands under a third of the pitch are noise."""
    bs = [b for b in bands(m)]
    out, i = [], 0
    small = max(2, pitch // 3)
    while i < len(bs):
        t, b = bs[i]
        if b - t <= small:
            if i + 1 < len(bs) and bs[i + 1][0] - b <= small and bs[i + 1][1] - bs[i + 1][0] > small:
                out.append((bs[i + 1][0], bs[i + 1][1], (t, b)))
                i += 2
                continue
            i += 1
            continue
        out.append((t, b, None))
        i += 1
    return out


def best_offset(cols, pitch):
    """Offset of the cell edges that puts the least ink on edge columns, over the line's ink."""
    nz = np.flatnonzero(cols)
    if not len(nz):
        return 0, 0
    lo, hi = nz[0], nz[-1] + 1
    costs = np.array([cols[lo + ((o - lo) % pitch):hi:pitch].sum() for o in range(pitch)])
    # Several offsets often tie (glyphs narrower than the pitch): take the middle of the
    # longest run of tied offsets, so the glyph sits in the middle of its cell.
    tied = costs == costs.min()
    best, run, best_run = 0, 0, -1
    for o in range(2 * pitch):
        run = run + 1 if tied[o % pitch] else 0
        if run > best_run and run <= pitch:
            best_run, best = run, o - run // 2
    o = best % pitch
    return lo - ((lo - o) % pitch), int(costs.min())


def trim(mask, rows=True):
    """The mask cropped to its ink; with rows=False, to its inked columns only, so that a
    glyph keeps its height in the line (ー and _ differ only there)."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not rows:
        return mask[:, xs[0]:xs[-1] + 1]
    return mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def grid_runs(cols, pitch):
    """Column ranges of fixed-pitch cells over a line, and the ink on the cell edges."""
    start, cost = best_offset(cols, pitch)
    return [(x, x + pitch) for x in range(start, len(cols), pitch)], cost


def start_runs(cols, pitch):
    """Fixed-pitch cells from the line's first inked column: glyphs whose outlines touch leave
    no blank column to fit the grid on, but the first one starts at the ink."""
    nz = np.flatnonzero(cols)
    if not len(nz):
        return [], 0
    return [(x, x + pitch) for x in range(int(nz[0]), int(nz[-1]) + 1, pitch)], 0


def word_runs(cols, pitch):
    """As grid_runs, but the grid is fitted again after each gap of half a cell or more, as a
    half-width space shifts it."""
    inked = np.concatenate([[0], (cols > 0).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(inked))
    pieces = list(zip(edges[::2], edges[1::2]))
    words = []
    for a, b in pieces:
        if words and a - words[-1][1] < max(2, pitch // 2):
            words[-1] = (words[-1][0], b)
        else:
            words.append((a, b))
    runs, cost = [], 0
    for a, b in words:
        sub = np.zeros_like(cols)
        sub[a:b] = cols[a:b]
        start, c = best_offset(sub, pitch)
        runs += [(x, x + pitch) for x in range(start, b, pitch)]
        cost += c
    return runs, cost


def gap_runs(cols, width):
    """Column ranges of glyphs cut at blank columns, neighbouring pieces merged while the
    merged glyph stays within `width` (a kana such as い or ハ is two pieces)."""
    inked = np.concatenate([[0], (cols > 0).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(inked))
    pieces = list(zip(edges[::2], edges[1::2]))
    out = []
    for a, b in pieces:
        if out and b - out[-1][0] <= width:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out, 0


def cells(m, size, mode="grid"):
    """Lines of cells: per line, the non-blank cells, each with its ink mask over the line band
    (trimmed) and, under a row of detached dakuten, the mark's mask. `mode` is "grid" (fixed
    pitch `size`), "start" (fixed pitch from the first ink), "words" (the grid
    fitted per word) or "gaps" (glyphs at most `size` wide, cut at blank columns)."""
    out = []
    for t, b, dia in line_bands(m, size):
        band = m[t:b]
        runs, cost = {"grid": grid_runs, "start": start_runs, "words": word_runs, "gaps": gap_runs}[mode](band.sum(0), size)
        line = []
        for x0, x1 in runs:
            c = band[:, max(0, x0):max(0, x1)]
            if c.sum() < MIN_INK:
                continue
            dm = None
            if dia:
                dm = m[dia[0]:dia[1], max(0, x0):max(0, x1)]
                dm = trim(dm) if dm.sum() >= MIN_INK else None
            line.append({"x": int(x0), "x1": int(x1), "top": int(t), "bottom": int(b), "mask": trim(c, TRIM_ROWS),
                         "dakuten": dm is not None, "dmask": dm})
        out.append({"top": int(t), "bottom": int(b), "dakuten_row": dia is not None, "cells": line,
                    "cost": int(cost)})
    return out


def fingerprint_key(mask):
    """A fingerprint as text, the same across runs: its size and its packed bits."""
    return f"{mask.shape[0]}x{mask.shape[1]}:" + np.packbits(mask).tobytes().hex()


class Table:
    """Labelled fingerprints of one font: distinct trimmed masks, each with the labels it was
    given and how often."""

    def __init__(self):
        self.labels = []          # per fingerprint: {label: count}
        self.keys = []            # per fingerprint: its key (see key())
        self.override = {}        # key -> label given by someone who looked at the glyph
        self.exact = {}           # (shape, bytes) -> fingerprint index
        self.by_shape = {}        # (h, w) -> (indices, stacked masks)
        self.ink = []

    def add(self, mask, label, n=1):
        """Count a label on a fingerprint; n=-1 takes one back (for leaving a screen out)."""
        key = (mask.shape, np.packbits(mask).tobytes())
        i = self.exact.get(key)
        if i is None:
            i = self.exact[key] = len(self.labels)
            self.labels.append({})
            self.keys.append(fingerprint_key(mask))
            self.ink.append(int(mask.sum()))
            idx, stack = self.by_shape.get(mask.shape, ([], None))
            self.by_shape[mask.shape] = (idx + [i], mask[None] if stack is None else np.concatenate([stack, mask[None]]))
        self.labels[i][label] = self.labels[i].get(label, 0) + n
        if not self.labels[i][label]:
            del self.labels[i][label]

    def __len__(self):
        return sum(1 for ls in self.labels if ls)

    def chars(self):
        return {l for ls in self.labels for l in ls}

    def label(self, i):
        ls = self.labels[i]
        if not ls:
            return None
        given = self.override.get(self.keys[i])
        if given is not None:
            return given or None      # "" marks a shape that is not a whole glyph
        return max(ls, key=ls.get)

    def match(self, mask):
        """(label, distance) of the nearest fingerprint: differing pixels over the larger ink
        count, the best of shifts by one pixel, among fingerprints at most one pixel larger or
        smaller each way. (None, 1.0) when there is none."""
        key = (mask.shape, np.packbits(mask).tobytes())
        if key in self.exact and self.labels[self.exact[key]]:
            return self.label(self.exact[key]), 0.0
        h, w = mask.shape
        ink = int(mask.sum())
        best, bi = 1.0, -1
        for dh in (-1, 0, 1):
            for dw in (-1, 0, 1):
                got = self.by_shape.get((h + dh, w + dw))
                if not got:
                    continue
                idx, stack = got
                H, W = max(h, h + dh) + 2, max(w, w + dw) + 2
                es = np.zeros((len(idx), H, W), bool)
                es[:, 1:1 + h + dh, 1:1 + w + dw] = stack
                q = np.zeros((H + 2, W + 2), bool)
                q[2:2 + h, 2:2 + w] = mask
                diffs = np.stack([np.count_nonzero(es ^ q[None, dy:dy + H, dx:dx + W], axis=(1, 2))
                                  for dy in (0, 1, 2) for dx in (0, 1, 2)]).min(0)
                norm = np.maximum(ink, np.array([self.ink[i] for i in idx]))
                d = diffs / np.maximum(1, norm)
                d[[not self.labels[i] for i in idx]] = 2.0
                j = int(d.argmin())
                if d[j] < best:
                    best, bi = float(d[j]), idx[j]
        if bi < 0:
            return None, 1.0
        return self.label(bi), best


def window_sums(ii, h, w):
    """Ink in every h×w window, from an integral image."""
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def scan(m, table, unknown="�"):
    """Read a block by looking for every known glyph everywhere, with no cutting first.

    A glyph is found where a window holds exactly its mask and the one-pixel ring around the
    window holds no ink, so a part of a larger glyph (ー inside キ) does not count. Overlapping
    finds keep the larger. Ink no find covers is cut at blank columns into unknown glyphs. Finds
    go to the line band they sit in, left to right; a thin band right above a line holds
    detached dakuten, composed with the glyph below. Returns the text and the number of finds
    and unknowns."""
    H, W = m.shape
    if not m.any():
        return "", 0, 0
    p = np.pad(m, 1)
    ii = np.pad(p.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    finds = []
    for (h, w), (idx, stack) in table.by_shape.items():
        if h > H or w > W:
            continue
        alive = [i for i in idx if table.labels[i]]
        if not alive:
            continue
        inner = window_sums(ii, h, w)[1:H - h + 2, 1:W - w + 2]        # window at (y, x) of m
        # The same window with a one-pixel ring, which must be blank. Letting ink touch the sides
        # (a clipped dakuten) was tried: small glyphs were then found inside unknown kanji.
        outer = window_sums(ii, h + 2, w + 2)[:H - h + 1, :W - w + 1]
        cand = (inner == outer) & np.isin(inner, [table.ink[i] for i in alive])
        for y, x in zip(*np.nonzero(cand)):
            win = m[y:y + h, x:x + w]
            i = table.exact.get(((h, w), np.packbits(win).tobytes()))
            if i is not None and table.label(i):
                finds.append((h * w, int(y), int(x), h, w, table.label(i)))
    finds.sort(reverse=True)
    taken = np.zeros_like(m)
    kept = []
    for _, y, x, h, w, label in finds:
        if not taken[y:y + h, x:x + w].any():
            taken[y:y + h, x:x + w] = True
            kept.append((y, x, h, w, label))
    # Ink left over within two columns of a find, in its rows, is a clipped part of it.
    rest = m & ~taken
    for y, x, h, w, label in kept:
        rest[y:y + h, max(0, x - 2):x + w + 2] = False
    bs = bands(m)
    heights = sorted(b - t for t, b in bs)
    tall = heights[len(heights) // 2] if heights else 1
    items = []                           # (band, x, text)
    for y, x, h, w, label in kept:
        c = y + h / 2
        band = min(range(len(bs)), key=lambda k: 0 if bs[k][0] <= c < bs[k][1] else min(abs(c - bs[k][0]), abs(c - bs[k][1])))
        items.append([band, x, x + w, label])
    for k, (t, b) in enumerate(bs):
        cols = rest[t:b].sum(0)
        if cols.sum() < MIN_INK:
            continue
        for x0, x1 in gap_runs(cols, max(4, tall))[0]:
            if rest[t:b, x0:x1].sum() >= MIN_INK:
                items.append([k, int(x0), int(x1), unknown])
    # Detached dakuten: a band at most a third of the common height, just above another.
    marks = {"゛": "゙", "゜": "゚", "゛": "゙", "゜": "゚"}
    out = []
    for k, (t, b) in enumerate(bs):
        line = sorted((it for it in items if it[0] == k), key=lambda it: it[1])
        thin = b - t <= max(2, tall // 3) and k + 1 < len(bs) and bs[k + 1][0] - b <= max(2, tall // 3)
        if thin and all(it[3] in marks for it in line):
            below = [it for it in items if it[0] == k + 1]
            for it in line:
                hit = [o for o in below if o[1] < it[2] and it[1] < o[2] and o[3] != unknown]
                if hit:
                    o = max(hit, key=lambda o: o[1])
                    o[3] = unicodedata.normalize("NFC", o[3] + marks[it[3]])
            continue
        for it in line:
            # A mark found on its own right after a kana belongs to it.
            if it[3] in marks and out and out[-1] != unknown:
                out[-1] = unicodedata.normalize("NFC", out[-1] + marks[it[3]])
            else:
                out.append(it[3])
    text = "".join(out)
    return text, len(kept), text.count(unknown)
