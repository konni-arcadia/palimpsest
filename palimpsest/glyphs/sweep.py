# SPDX-License-Identifier: AGPL-3.0-only
"""Glyphs found by sweeping the known ones along each line, with no cutting first.

Every labelled fingerprint is slid over every position of a line band. It matches where its
pixels and the band's agree within the threshold, counting as differences any ink in the
columns it covers outside its own rows: a glyph must explain all the ink of its columns, so ロ
does not match inside 品. Glyphs may touch or be drawn in a proportional font; the boundaries
come out of the matches.

- Reading (`read`): the line is covered from left to right by matches of confirmed
  fingerprints and blank columns (a shortest path over columns); an ink column no match
  explains is unknown, and the block is read locally only when none is.
- Learning (`align_text`): the teacher's characters are laid over the columns. A match whose
  label is the character costs nothing, an unknown span costs by how far its width is from the
  font's usual glyph width, and spans that cut through ink or hold a wide blank inside cost
  more. Known glyphs are anchors, so the ink between two of them is the unknown character the
  text puts there: a kanji is learnt among known kana in any font.

Lines are the mask's ink bands (a row of detached dakuten belongs to its line, so a voiced kana
is one glyph), after dropping parts much taller than a glyph (a cursor or a portrait).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from palimpsest.glyphs.glyphs import line_bands, trim

MIN_W, MAX_W = 0.25, 1.4    # an unknown glyph's width, in line heights
KEEP = 0.6                  # a laying out of the text is learnt at most at this cost per character
SKIP_CHAR = 1.0
SKIP_INK = 0.5              # per ink column left unexplained when learning
WRONG = 2.5
CUT_INK = 0.5               # an unknown span ending where the ink goes on
INNER_GAP = 0.5             # an unknown span holding a blank run of GAP line heights or more
GAP = 0.3
NARROW_GAP = 0.2            # one holding a blank run of 2 columns
MARK_ROWS = 1 / 3           # ink only this high up in a column, a few pixels: a mark overflowing


TALL = 1.8                  # parts taller than this many median glyph heights are not text


def components(m):
    """(rows, cols) of each 8-connected part of the mask."""
    seen = np.zeros_like(m)
    out = []
    for y, x in zip(*np.nonzero(m)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack, ys, xs = [(y, x)], [], []
        while stack:
            cy, cx = stack.pop()
            ys.append(cy)
            xs.append(cx)
            for ny in range(max(0, cy - 1), min(m.shape[0], cy + 2)):
                for nx in range(max(0, cx - 1), min(m.shape[1], cx + 2)):
                    if m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        out.append((np.array(ys), np.array(xs)))
    return out


def without_tall(m):
    """The mask without the parts much taller than the text's (a cursor or a portrait beside
    the lines joins them into one band)."""
    parts = components(m)
    heights = [ys.max() - ys.min() + 1 for ys, _ in parts]
    big = [h for h in heights if h >= 3]
    if not big:
        return m
    limit = TALL * np.median(big)
    out = m.copy()
    for (ys, xs), h in zip(parts, heights):
        if h > limit:
            out[ys, xs] = False
    return out


def lines(block, p, pitch):
    """Line bands of the block's mask (bool arrays), cached."""
    key = (p, pitch)
    cache = block.setdefault("sweep_lines", {})
    if key not in cache:
        m = without_tall(block["masks"][p])
        cache[key] = [m[(dia[0] if dia else t):b] for t, b, dia in line_bands(m, pitch)]
    return cache[key]


def candidates(band, table, threshold, ok=None):
    """Per column x, the matches starting there: (width, fingerprint, distance)."""
    H, W = band.shape
    b = band.astype(np.float32)
    cum = np.concatenate([[0], np.cumsum(band.sum(0))]).astype(np.float32)
    out = [[] for _ in range(W)]
    for (h, w), (idx, stack) in table.by_shape.items():
        if h > H or w > W:
            continue
        keep = [k for k, i in enumerate(idx) if table.labels[i] and (ok is None or ok(i))]
        if not keep:
            continue
        T = stack[keep].reshape(len(keep), -1).astype(np.float32)
        P = sliding_window_view(b, (h, w)).reshape(-1, h * w)
        ink_p, ink_t = P.sum(1), T.sum(1)
        xs = np.arange(P.shape[0]) % (W - w + 1)
        strip = cum[xs + w] - cum[xs]
        diff = ink_p[:, None] + ink_t[None, :] - 2 * (P @ T.T) + (strip - ink_p)[:, None]
        d = diff / np.maximum(1, np.maximum(ink_t[None, :], strip[:, None]))
        for q, k in np.argwhere(d <= threshold):
            out[xs[q]].append((w, idx[keep[k]], float(d[q, k])))
    return out


def read(bands, table, threshold, confirmed):
    """(labels, every ink column explained) for the block's lines."""
    labels, whole = [], True
    for band in bands:
        H, W = band.shape
        ink = band.any(0)
        low = band[int(H * MARK_ROWS):].any(0)
        stray = ink & ~low & (band.sum(0) <= 3)     # a dakuten's last pixels past its glyph
        cand = candidates(band, table, threshold, confirmed)
        INF = float("inf")
        cost, back = [0.0] + [INF] * W, [None] * (W + 1)
        for x in range(W):
            if cost[x] == INF:
                continue
            step = cost[x] + (1.0 if ink[x] and not stray[x] else 0.0)
            if step < cost[x + 1]:
                cost[x + 1], back[x + 1] = step, (x, None)
            for w, i, d in cand[x]:
                c = cost[x] + 0.001 + 0.01 * d
                if c < cost[x + w]:
                    cost[x + w], back[x + w] = c, (x, i)
        out, x = [], W
        while x:
            px, i = back[x]
            if i is not None:
                out.append(table.label(i))
            elif ink[px] and not stray[px]:
                out.append(None)
            x = px
        out = out[::-1]
        # A run of unexplained ink columns is one unknown glyph in the reading.
        merged = [l for k, l in enumerate(out) if l is not None or k == 0 or out[k - 1] is not None]
        labels += merged
        whole &= all(l is not None for l in merged)
    return labels, whole


def align_text(bands, text_lines, table, threshold, width):
    """Lay each text line's characters over its band's columns (the counts of lines must
    agree). Returns (cost per character, [(mask, char, known, cost)]) or None. `width` is the
    font's usual glyph width in pixels."""
    if len(bands) != len(text_lines) or not bands:
        return None
    total, out = 0.0, []
    for band, chars in zip(bands, text_lines):
        got = align_line(band, chars, table, threshold, width)
        if got is None:
            return None
        total += got[0]
        out += got[1]
    return total / max(1, sum(len(t) for t in text_lines)), out


def unknown_spans(ink, H, width):
    """Per column, the unknown glyph spans starting there: (w, cost full-width, cost half)."""
    W = len(ink)
    r = max(2, int(round(GAP * H)))
    starts = np.array([not ink[x:x + r].any() for x in range(max(0, W - r + 1))] or [False])
    gaps = np.concatenate([[0], np.cumsum(starts)])
    pairs = np.concatenate([[0], np.cumsum(~ink[:-1] & ~ink[1:])])
    out = [[] for _ in range(W)]
    for x in np.flatnonzero(ink):
        for w in range(max(1, int(MIN_W * H)), min(int(MAX_W * H), W - x) + 1):
            if not ink[x + w - 1]:
                continue
            extra = (CUT_INK if x + w < W and ink[x + w] else 0.0)
            if w > r and gaps[min(len(starts), x + w - r)] - gaps[x + 1] > 0:
                extra += INNER_GAP
            elif w > 2 and pairs[x + w - 2] - pairs[x + 1] > 0:
                extra += NARROW_GAP
            out[x].append((w, 0.3 + min(1.0, abs(w - width) / width) + extra,
                           0.3 + min(1.0, abs(w - 0.6 * width) / (0.6 * width)) + extra))
    return out


def align_line(band, chars, table, threshold, width):
    H, W = band.shape
    m = len(chars)
    width = width or 0.8 * H
    ink = band.any(0)
    cand = candidates(band, table, threshold)
    spans = unknown_spans(ink, H, width)
    full = [ord(c) >= 0x2E80 for c in chars]
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(W + 1)]
    back = [[None] * (m + 1) for _ in range(W + 1)]
    cost[0][0] = 0.0
    for x in range(W + 1):
        row = cost[x]
        for j in range(m + 1):
            c0 = row[j]
            if c0 == INF:
                continue
            if j < m and c0 + SKIP_CHAR < row[j + 1]:
                row[j + 1], back[x][j + 1] = c0 + SKIP_CHAR, (x, j, None)
            if x == W:
                continue
            c = c0 + (SKIP_INK if ink[x] else 0.0)
            if c < cost[x + 1][j]:
                cost[x + 1][j], back[x + 1][j] = c, (x, j, None)
            if j == m or not ink[x]:
                continue
            ch = chars[j]
            for w, i, d in cand[x]:
                c = c0 + (d if table.label(i) == ch else WRONG)
                if c < cost[x + w][j + 1]:
                    cost[x + w][j + 1], back[x + w][j + 1] = c, (x, j, (x + w, i, 0.0))
            for w, cf, ch_ in spans[x]:
                c = c0 + (cf if full[j] else ch_)
                if c < cost[x + w][j + 1]:
                    cost[x + w][j + 1], back[x + w][j + 1] = c, (x, j, (x + w, None, c - c0))
    if cost[W][m] == INF:
        return None
    out, x, j = [], W, m
    while (x, j) != (0, 0):
        px, pj, got = back[x][j]
        if got is not None:
            x1, i, c = got
            out.append((trim(band[:, px:x1]), chars[pj], i is not None, c))
        x, j = px, pj
    return cost[W][m], out[::-1]
