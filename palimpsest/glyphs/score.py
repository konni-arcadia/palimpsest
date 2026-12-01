# SPDX-License-Identifier: AGPL-3.0-only
"""Score the local steps (run_local.py) against the annotated corpus.

Usage: python score.py <corpus dir> <local.jsonl> [--json out.json]

The reference for a screen is its arbitrated reading when there is one, else the first reading
(the two readings agree on every other screen). Reference boxes are in pixels of the upscaled
image and are approximate (drawn by eye), so blocks are matched by how much they cover each
other, never by exact edges.

1. Reading: per reference block to translate (Japanese, no unreadable ?), the text each reader
   finds inside it, and a vote between the three readers on MeikiOCR's lines; character error
   (edit distance over the reference's length), by system and by glyph height.
2. Text windows: whether the prototype's blocks find the reference blocks, split or merge
   them, or add blocks where the reference has none; and whether "has Japanese" is right.
3. Logo or text: a size-and-agreement rule against the reference's untranslated titles.
4. Erasing: each block's background kind as the eraser classifies it, and the time of each
   step.
"""

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")
READERS = ("meiki", "paddle", "vision")
LOGO_HEIGHT, LOGO_HEIGHT_DOUBT, LOGO_AGREEMENT = 20, 14, 0.5


def norm(text):
    """NFKC (full-width forms, ？ to ?), no spaces, then NFC so a detached dakuten (て゛)
    joins its kana (で)."""
    t = "".join(unicodedata.normalize("NFKC", text).split())
    return unicodedata.normalize("NFC", t)


def edits(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def xyxy(box):
    x, y, w, h = box
    return (x, y, x + w, y + h)


def reading_order(lines):
    """Lines top to bottom, those on the same row left to right."""
    rows = []
    for l in sorted(lines, key=lambda l: l["box"][1]):
        x, y, w, h = l["box"]
        if rows and abs((y + h / 2) - rows[-1]["mid"]) <= max(h, rows[-1]["h"]) / 2:
            rows[-1]["lines"].append(l)
        else:
            rows.append({"mid": y + h / 2, "h": h, "lines": [l]})
    return [l for r in rows for l in sorted(r["lines"], key=lambda l: l["box"][0])]


def inside(lines, ref):
    return [l for l in lines if area(xyxy(l["box"])) and inter(xyxy(l["box"]), ref) >= 0.5 * area(xyxy(l["box"]))]


def medoid(texts):
    """The reading closest to the others (ties to the first, MeikiOCR)."""
    texts = [t for t in texts if t]
    if not texts:
        return ""
    return min(texts, key=lambda t: sum(edits(t, o) for o in texts))


def height_bucket(h):
    return "≤8" if h <= 8 else "9-12" if h <= 12 else "13-16" if h <= 16 else ">16"


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"
