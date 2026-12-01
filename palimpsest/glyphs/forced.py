# SPDX-License-Identifier: AGPL-3.0-only
"""Cells from the ink itself: pieces of ink grouped into glyphs, either to fit a known text (forced
alignment, to learn from the teacher) or to fit the glyphs already known (to read locally).

A line's ink is split into pieces at every blank column, so a kana drawn in strokes (ふ, い, ハ)
is several pieces. Grouping neighbouring pieces into glyphs is then a shortest path:

- with the teacher's text (`align_text`), each group is one character: a group whose mask the
  table knows costs nothing if it carries that character and much if it carries another; an
  unknown group costs by how far its width is from a full or half-width glyph. A character with
  no ink (the teacher read one more) or a piece with no character (a stray pixel, a cursor) can
  be skipped at a price. Unknown groups that fit get the character as their label: a kanji
  among known kana is learnt from the text even when no fixed way of cutting matches its length.
- without text (`read_pieces`), the grouping that leaves the fewest unknown groups is the
  reading.

Groups never cross a line band. Fonts with detached dakuten rows are left to the fixed cuts.
"""

import numpy as np

from palimpsest.glyphs.glyphs import line_bands, trim

MAX_PIECES = 4          # pieces one glyph may be made of
WIDE = 1.4              # a glyph is at most this many line heights wide
SKIP_CHAR = 1.0
SKIP_PIECE = 1.0
WRONG = 2.5
TWO = 0.5               # a group taking two touching half-width characters


def pieces(block, p, pitch):
    """Per line band of the block's mask, its ink pieces (column ranges); None with detached
    dakuten rows."""
    key = (p, pitch)
    cache = block.setdefault("pieces", {})
    if key not in cache:
        m = block["masks"][p]
        lines = []
        for t, b, dia in line_bands(m, pitch):
            if dia:
                cache[key] = None
                return None
            band = m[t:b]
            inked = np.concatenate([[0], band.any(0).astype(np.int8), [0]])
            edges = np.flatnonzero(np.diff(inked))
            lines.append({"band": band, "height": b - t, "pieces": list(zip(edges[::2], edges[1::2]))})
        cache[key] = lines
    return cache[key]


def flat(lines):
    """(line index, x0, x1) of every piece, in reading order."""
    return [(k, int(a), int(b)) for k, l in enumerate(lines) for a, b in l["pieces"]]


def groups(seq, i, lines):
    """Groups starting at piece i: (pieces taken, mask, width, widest inner gap)."""
    k, x0, _ = seq[i]
    h = lines[k]["height"]
    out = []
    for g in range(1, MAX_PIECES + 1):
        j = i + g - 1
        if j >= len(seq) or seq[j][0] != k:
            break
        x1 = seq[j][2]
        if g > 1 and x1 - x0 > WIDE * h:        # one piece alone is always a candidate
            break
        gap = max([seq[q + 1][1] - seq[q][2] for q in range(i, j)], default=0)
        out.append((g, trim(lines[k]["band"][:, x0:x1]), x1 - x0, gap))
    return out


def full_width(c):
    return ord(c) >= 0x2E80


def align_text(lines, chars, table, threshold):
    """Shortest grouping of the pieces into the characters. Returns (cost per character,
    [(mask, char, known)] for the groups aligned with a character)."""
    seq = flat(lines)
    n, m = len(seq), len(chars)
    if not n or not m:
        return None
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    found = {}
    for i in range(n + 1):
        for j in range(m + 1):
            c0 = cost[i][j]
            if c0 == INF:
                continue
            if j < m and c0 + SKIP_CHAR < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c0 + SKIP_CHAR, ("char", i, j, None)
            if i < n and c0 + SKIP_PIECE < cost[i + 1][j]:
                cost[i + 1][j], back[i + 1][j] = c0 + SKIP_PIECE, ("piece", i, j, None)
            if i == n or j == m:
                continue
            h = lines[seq[i][0]]["height"]
            for g, mask, w, gap in groups(seq, i, lines):
                if (i, g) not in found:
                    found[(i, g)] = table.find(mask)
                fi, d = found[(i, g)]
                known = fi >= 0 and d <= threshold
                # One group may also be two half-width characters drawn touching (Lv).
                for k in (1, 2) if j + 1 < m and not full_width(chars[j]) and not full_width(chars[j + 1]) else (1,):
                    text = "".join(chars[j:j + k])
                    if known:
                        c = 0.0 if table.label(fi) == text else WRONG
                    else:
                        want = h if full_width(chars[j]) else 0.6 * h * k
                        c = 0.3 + min(1.0, abs(w - want) / want) + (1.0 if gap > 0.4 * h else 0.0) + TWO * (k - 1)
                    if c0 + c < cost[i + g][j + k]:
                        cost[i + g][j + k], back[i + g][j + k] = c0 + c, ("glyph", i, j, (mask, text, known, c))
    if cost[n][m] == INF:
        return None
    out, i, j = [], n, m
    while (i, j) != (0, 0):
        kind, pi, pj, got = back[i][j]
        if kind == "glyph":
            out.append(got)
        i, j = pi, pj
    return cost[n][m] / m, out[::-1]


def align_lines(lines, text_lines, table, threshold):
    """As align_text, line by line: the text's lines and the ink's must agree in number, and no
    character moves to another line (a skipped character would shift every label after it)."""
    if len(lines) != len(text_lines):
        return None
    total, out = 0.0, []
    for line, chars in zip(lines, text_lines):
        got = align_text([line], list(chars), table, threshold)
        if got is None:
            return None
        total += got[0] * len(chars)
        out += got[1]
    return total / max(1, sum(len(t) for t in text_lines)), out


def read_pieces(lines, table, threshold, confirmed):
    """The grouping with the fewest unknown groups: (text with unknown as None, all known)."""
    seq = flat(lines)
    n = len(seq)
    if not n:
        return [], False
    INF = float("inf")
    cost, back = [0.0] + [INF] * n, [None] * (n + 1)
    for i in range(n):
        if cost[i] == INF:
            continue
        for g, mask, w, gap in groups(seq, i, lines):
            fi, d = table.find(mask)
            ok = fi >= 0 and d <= threshold and confirmed(fi)
            c = cost[i] + (0.0 if ok else 1.0) + 0.001 * g       # ties: fewer pieces per glyph
            if c < cost[i + g]:
                cost[i + g], back[i + g] = c, (i, table.label(fi) if ok else None)
    out, i = [], n
    while i:
        pi, label = back[i]
        out.append(label)
        i = pi
    out = out[::-1]
    return out, all(l is not None for l in out)
