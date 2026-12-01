# SPDX-License-Identifier: AGPL-3.0-only
"""A spoken line drawn as a subtitle, for the wrapper core's overlay (palimpsest/overlay.py).

    rgba, boxes = subtitle(width, height, "Capitaine, on a un problème !", font)
    Overlay(path).show(rgba, boxes=boxes, animate=True)

A band of the core's frosted glass across the screen, as tall as the text needs, and the text in
white with a dark edge on it. The band goes at the bottom, unless it would cover one of the
rectangles to `avoid` (the game's own text, a translation shown): then at the top, else in the
tallest stretch of rows none of them crosses, else wherever it covers the least of them. No pixel has a role: there is no original text on
screen for the core to watch, so the subtitle stays until it is hidden (Overlay.hide), at the
end of the line.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from palimpsest.draw import scripts, textlayout  # noqa: E402

MARGIN = 6      # pixels from the screen's sides and bottom
PAD = 3         # pixels of glass around the text
LEADING = 2     # pixels between two lines
MOST_LINES = 3


def wrap(text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if font.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def place(height, tall, avoid=()):
    """The band's top row: the bottom, the top, the free stretch nearest the bottom, or the row
    whose band covers the fewest rows of the rectangles to avoid."""
    lo, hi = MARGIN, height - MARGIN - tall  # the band's top rows possible
    if hi < lo:
        return max(0, hi)
    taken = np.zeros(height, bool)
    for x0, y0, x1, y1 in avoid:
        taken[max(0, int(y0)):max(0, min(height, int(y1)))] = True
    cover = lambda y: int(taken[y:y + tall].sum())
    for y in (hi, lo):
        if not cover(y):
            return y
    free = [y for y in range(hi, lo - 1, -1) if not cover(y)]
    if free:
        return free[0]
    return min(range(hi, lo - 1, -1), key=cover)


def subtitle(width, height, text, font, speaker=None, avoid=()):
    """(rgba (h, w, 4) uint8, [(x0, y0, x1, y1)] of glass) for `text`, placed by `place`; the font
    is shrunk to the next size given when the text needs more than MOST_LINES lines.
    `font`: a PIL font, or a list of them from the largest."""
    fonts = font if isinstance(font, (list, tuple)) else [font]
    for f in fonts:
        lines = wrap(text, f, width - 2 * (MARGIN + PAD))
        if len(lines) <= MOST_LINES:
            break
    a, d = f.getmetrics()
    step = a + d + LEADING
    tall = len(lines) * step - LEADING
    y0 = place(height, tall + 2 * PAD, avoid)
    y1 = y0 + tall + 2 * PAD
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((MARGIN, y0, width - MARGIN - 1, y1 - 1), fill=(8, 10, 24, 150))
    for i, line in enumerate(lines):
        line = scripts.display(line)  # Arabic letters joined, a right-to-left line in display order
        x = (width - f.getlength(line)) / 2
        y = y0 + PAD + i * step
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((x + dx, y + dy), line, font=f, fill=(0, 0, 0, 255))
        draw.text((x, y), line, font=f, fill=(255, 255, 255, 255))
    return np.asarray(img), [(MARGIN, y0, width - MARGIN, y1)]


def fonts(paths_sizes):
    """PIL fonts from ("path", size) pairs."""
    return [textlayout.font(p, s) for p, s in paths_sizes]
