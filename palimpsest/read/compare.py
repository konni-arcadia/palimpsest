# SPDX-License-Identifier: AGPL-3.0-only
"""Align the readers' readings and list the characters they disagree on.

Usage: python compare.py <captures dir> <readings.jsonl> <out dir> [--sample N]

MeikiOCR gives a box per character, so its lines are the anchors: every other reader's text
for the same region is aligned to them character by character. A position where the readers
do not all agree becomes a check item: the line crop, the glyph crop, and the candidates.
Writes items.json (all disagreements) and sample/<id>.json (the checking sample, images as
data URIs).
"""

import argparse
import base64
import difflib
import io
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")


def spread(items, n, rng):
    """Up to n items, taken round-robin across games."""
    by_game = defaultdict(list)
    for it in items:
        by_game[it["capture"].rsplit("/", 1)[0]].append(it)
    for v in by_game.values():
        rng.shuffle(v)
    out = []
    while len(out) < n and any(by_game.values()):
        for v in by_game.values():
            if v and len(out) < n:
                out.append(v.pop())
    return out


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def overlaps(a, b):
    """Same text line: vertical overlap of at least half the smaller height, some horizontal overlap."""
    ay0, ay1, by0, by1 = a[1], a[1] + a[3], b[1], b[1] + b[3]
    v = min(ay1, by1) - max(ay0, by0)
    h = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    return v >= 0.5 * min(a[3], b[3]) and h > 0


def text_for(region, lines):
    hits = sorted((l for l in lines if overlaps(region, l["box"])), key=lambda l: l["box"][0])
    return norm("".join(l["text"] for l in hits)) if hits else None


def align(anchor, other):
    """For each anchor position, the other reader's character there, or None when unknown."""
    out = [None] * len(anchor)
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, anchor, other, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and i1 - i0 == j1 - j0):
            for k in range(i1 - i0):
                out[i0 + k] = other[j0 + k]
        elif op == "delete":
            for k in range(i0, i1):
                out[k] = ""  # the other reader has nothing there
    return out


def png_uri(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def cell(chars, i, line_box):
    """The glyph's cell: the full line height (MeikiOCR's character boxes are tight and cut
    dakuten), and halfway to each neighbour horizontally (its boxes overlap them)."""
    x, y, w, h = chars[i]["box"]
    left = (chars[i - 1]["box"][0] + chars[i - 1]["box"][2] + x) / 2 if i > 0 else x - 1
    right = (x + w + chars[i + 1]["box"][0]) / 2 if i + 1 < len(chars) else x + w + 1
    # Never narrower than the middle half of the glyph's own box.
    left, right = min(left, x + w / 4), max(right, x + 3 * w / 4)
    ly, lh = line_box[1], line_box[3]
    top, bottom = min(y, ly) - 2, max(y + h, ly + lh) + 1
    return [round(left), round(top), round(right - left), round(bottom - top)]


def crops(frame, line_box, char_box):
    W, H = frame.size
    x, y, w, h = line_box
    pad = max(3, h // 3)
    lx0, ly0, lx1, ly1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    line = frame.crop((lx0, ly0, lx1, ly1)).convert("RGB")
    k = 4
    line = line.resize((line.width * k, line.height * k), Image.NEAREST)
    cx, cy, cw, ch = char_box
    d = ImageDraw.Draw(line)
    d.rectangle(((cx - lx0) * k - 2, (cy - ly0) * k - 2, (cx - lx0 + cw) * k + 1, (cy - ly0 + ch) * k + 1),
                outline=(255, 64, 160), width=2)
    glyph = frame.crop((max(0, cx), max(0, cy), min(W, cx + cw), min(H, cy + ch))).convert("RGB")
    g = max(1, 96 // max(glyph.width, glyph.height))
    glyph = glyph.resize((glyph.width * g, glyph.height * g), Image.NEAREST)
    return png_uri(line), png_uri(glyph)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("captures")
    p.add_argument("readings")
    p.add_argument("out")
    p.add_argument("--sample", type=int, default=150)
    a = p.parse_args()
    captures, out = Path(a.captures), Path(a.out)
    (out / "sample").mkdir(parents=True, exist_ok=True)

    items, lines_total, chars_total = [], 0, 0
    for rec in map(json.loads, open(a.readings, encoding="utf-8")):
        R = rec["readers"]
        manga = {tuple(l["box"]): l["text"] for l in R["manga"]["lines"]}
        for li, line in enumerate(R["meiki"]["lines"]):
            chars = [c for c in line["chars"] if norm(c["char"])]
            anchor = "".join(norm(c["char"]) for c in chars)
            if len(anchor) != len(chars) or not anchor:
                continue  # a character that normalises to several; skip the line
            lines_total += 1
            chars_total += len(anchor)
            texts = {"vision": text_for(line["box"], R["vision"]["lines"]),
                     "paddle": text_for(line["box"], R["paddle"]["lines"]),
                     "manga": norm(manga.get(tuple(line["box"]), "")) or None}
            aligned = {k: align(anchor, v) for k, v in texts.items() if v}
            for i, c in enumerate(anchor):
                votes = defaultdict(list)
                votes[c].append("meiki")
                for k, col in aligned.items():
                    if col[i]:
                        votes[col[i]].append(k)
                if len(votes) > 1:
                    items.append({"capture": rec["capture"], "line": li, "pos": i, "line_box": line["box"],
                                  "char_box": cell(chars, i, line["box"]), "line_text": texts | {"meiki": anchor},
                                  "candidates": dict(votes)})
    json.dump(items, open(out / "items.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{lines_total} anchor lines, {chars_total} characters, {len(items)} disagreements")

    # Only Japanese characters are checked. Where three of the four readers agree, the majority
    # is taken as provisional truth; most of the sample is contested positions, the rest checks
    # how far the majority can be trusted.
    jp = [it for it in items if any(JAPANESE.match(c) for c in it["candidates"])]
    for it in jp:
        it["majority"] = max(len(v) for v in it["candidates"].values()) >= 3
    contested = [it for it in jp if not it["majority"]]
    settled = [it for it in jp if it["majority"]]
    print(f"{len(jp)} on Japanese characters: {len(contested)} contested, {len(settled)} settled by majority")
    rng = random.Random(0)
    n_settled = a.sample // 5
    sample = spread(contested, a.sample - n_settled, rng) + spread(settled, n_settled, rng)
    rng.shuffle(sample)
    by_game = {it["capture"].rsplit("/", 1)[0] for it in sample}
    for n, it in enumerate(sample):
        frame = Image.open(captures / it["capture"])
        line_img, glyph_img = crops(frame, it["line_box"], it["char_box"])
        doc = {"order": n, "game": it["capture"].split("/")[1], "capture": it["capture"],
               "line": it["line"], "pos": it["pos"], "candidates": it["candidates"],
               "majority": it["majority"],
               "line_text": it["line_text"], "line_img": line_img, "glyph_img": glyph_img}
        json.dump(doc, open(out / "sample" / f"i{n:03d}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(sample)} items in the checking sample, from {len(by_game)} games")


if __name__ == "__main__":
    main()
