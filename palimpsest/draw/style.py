# SPDX-License-Identifier: AGPL-3.0-only
"""What the original text looks like, beyond its position: the box it sits in, and the colour
and height of each line and character.

Colour runs (words drawn in another colour, often a keyword) are marked in the Japanese given
to the translator as ⟦n|…⟧, so that the translator can mark the matching words; the writer then
draws them in that colour.
"""

import re

import numpy as np

from palimpsest.draw.erase import FLAT_DIST, TEXT_DIST, dist, solid, text_colour

EDGE = 60   # colour distance from the text's edge colour within which a pixel is its edge
OTHER = 90  # colour distance from a line's main colour that marks a word in another colour
# A character over artwork: at most this share of its box in the line's colour, at least this
# share in its own, for it to be in another colour.
SCENE_MAIN, SCENE_OWN = 0.02, 0.12
SCENE_LEFT = 0.35  # over artwork, share of a character's ink off the scene in its own colour
LETTER = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff]")  # a kana or a kanji (not ー, ・)
# A mark as the translator writes it: ⟦n| opens, ⟧ closes. A bracket without its number (a mark
# written wrong) is a mark too, of no colour: none of it is ever drawn as text.
MARK = re.compile(r"⟦(\d*)\|?|⟧")


def box(frame, region, model):
    """The box the text sits in: the region grown in the four directions over the same
    background, or None when the background is not one colour per row."""
    if model is None:
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = region
    col, top, last = model[:, 0], model[0, 0], model[-1, 0]

    def same(pixels, ref):
        return (dist(pixels, ref) <= FLAT_DIST + 10).mean() >= 0.9

    while x0 > 0 and same(frame[y0:y1, x0 - 1], col):
        x0 -= 1
    while x1 < w and same(frame[y0:y1, x1], col):
        x1 += 1
    while y0 > 0 and same(frame[y0 - 1, x0:x1], top[None]):
        y0 -= 1
    while y1 < h and same(frame[y1, x0:x1], last[None]):
        y1 += 1
    return x0, y0, x1, y1


def centred_in(region, bounds, label=False):
    """The text has the same margin on the left and the right of its box; for a `label` (one
    line, a name in its tag), about the same: a tag's box may take in the edge of a portrait."""
    if not bounds:
        return False
    a, b = region[0] - bounds[0], bounds[2] - region[2]
    return min(a, b) >= 2 and abs(a - b) <= max(3, (0.25 if label else 0.04) * (bounds[2] - bounds[0]))


def lines_centred(boxes):
    """Lines of different lengths centred on one another (narration as wide as the screen):
    their middles agree, their left edges do not."""
    if len(boxes) < 3:
        return False
    mids = [x + w / 2 for x, _, w, _ in boxes]
    lefts = [x for x, _, _, _ in boxes]
    mid = float(np.median(mids))
    return all(abs(m - mid) <= 4 for m in mids) and max(lefts) - min(lefts) > 16


def lines_left(boxes):
    """Lines of different lengths that start at one left edge."""
    if len(boxes) < 2:
        return False
    lefts = [x for x, _, _, _ in boxes]
    rights = [x + w for x, _, w, _ in boxes]
    return max(lefts) - min(lefts) <= NEAR and max(rights) - min(rights) > 8


def _ink(frame, x, y, w, h, bg):
    crop = frame[y:y + h, x:x + w].reshape(-1, 3)
    return crop[dist(crop, np.asarray(bg, np.uint8)) > TEXT_DIST]


def _scene(frame, line, x, w, bg, band=3, share=0.1):
    """The colours behind a character over artwork (a translucent box shows the scene through
    it): the frequent colours of the rows just above and below its line, over its columns, and
    `bg`. Text has few pixels there (the gap between lines)."""
    lx, ly, lw, lh = line
    h = frame.shape[0]
    rows = [r for r in list(range(max(0, ly - band), ly)) + list(range(ly + lh, min(h, ly + lh + band)))]
    pixels = frame[rows, x:x + w].reshape(-1, 3) if rows else np.zeros((0, 3), np.uint8)
    tones = [np.asarray(bg, np.uint8)]
    if len(pixels):
        q = (pixels // 16) * 16
        values, counts = np.unique(q, axis=0, return_counts=True)
        for v in values[counts >= share * len(pixels)]:
            tones.append(np.median(pixels[np.all(q == v, axis=1)], axis=0).astype(np.uint8))
    return tones


def _ink_over(frame, line, box, bg):
    """_ink over artwork: the character's pixels far from the scene behind it (_scene)."""
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w].reshape(-1, 3)
    tones = _scene(frame, line, x, w, bg)
    far = np.min([dist(crop, t) for t in tones], axis=0) > TEXT_DIST
    return crop[far]


def _colour(frame, x, y, w, h, bg):
    pixels = _ink(frame, x, y, w, h, bg)
    return np.array(text_colour(pixels, bg)), len(pixels)


def _other(pixels, colour, main, bg, typical, area, letter=True, scene=False):
    """A character is drawn in another colour when its ink is mostly that colour and hardly
    any of the line's own: a small mark (、っ…) has few pixels, and the few it has are often its
    shadow, the box's edge or artwork behind it, while its body is still in the line's colour.
    It also needs about as much ink as the line's other characters, no more than a glyph covers
    ("ink" over most of its box is background taken for text, artwork behind a translucent box),
    and a colour that stands out from the background as text does, not a shadow barely off it.
    Over artwork (text on a scene, a translucent band) the "ink" is most of the box: a character
    then counts when not one of its pixels is in the line's colour and enough of them are in its
    own (a keyword in orange over the scene, its strokes a fraction of the box); only a kana or a
    kanji (`letter`): punctuation and gaps over the scene are mostly artwork. With `scene`, the
    pixels are already those off the scene behind the character (_ink_over); what is left of
    it is still a good share of them, so less of the own colour is asked, and only a kana or a
    kanji counts (a quote mark's few pixels are often the scene's)."""
    if not len(pixels) or len(pixels) < 0.4 * typical or scene and not letter:
        return False
    bg = np.asarray(bg, np.uint8)[None]
    if dist(colour[None].astype(np.uint8), bg)[0] < 0.35 * dist(main[None].astype(np.uint8), bg)[0]:
        return False
    near_main = (dist(pixels, main.astype(np.uint8)) <= OTHER).mean()
    near_own = (dist(pixels, colour.astype(np.uint8)) <= OTHER).mean()
    if len(pixels) > 0.6 * area:
        return letter and near_main < SCENE_MAIN and near_own >= SCENE_OWN and near_own * len(pixels) >= 0.1 * area
    return near_main < 0.15 and near_own >= (SCENE_LEFT if scene else 0.5)


def inks(frame, box, bg):
    """The one or two colours a line is drawn with (a fill and its outline), most used first."""
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w].reshape(-1, 3)
    pixels = crop[dist(crop, np.asarray(bg, np.uint8)) > TEXT_DIST]
    if not len(pixels):
        return []
    q = (pixels // 16) * 16
    values, counts = np.unique(q, axis=0, return_counts=True)
    order = counts.argsort()[::-1]
    out = [tuple(int(v) + 8 for v in values[order[0]])]
    if len(order) > 1 and counts[order[1]] >= 0.3 * counts[order[0]]:
        out.append(tuple(int(v) + 8 for v in values[order[1]]))
    return out


def glyph_height(frame, box, chars, colour):
    """How tall a line's glyphs are drawn: per character, the rows that hold pixels of the
    line's colour, in its OCR box and a pixel above and below. Taken over the characters (the
    upper quartile: small kana and punctuation are shorter), so that dakuten drawn in the row
    above and OCR boxes a few pixels off either way do not count."""
    heights = []
    for c in chars or [{"box": box}]:
        x, y, w, h = c["box"]
        y0, y1 = max(0, y - 1), min(frame.shape[0], y + h + 1)
        crop = frame[y0:y1, x:x + w]
        if not crop.size:
            continue
        near = dist(crop.reshape(-1, 3), np.asarray(colour, np.uint8)).reshape(crop.shape[:2]) <= OTHER
        rows = np.flatnonzero(near.any(axis=1))
        if len(rows):
            heights.append(int(rows[-1] - rows[0] + 1))
    return int(round(np.percentile(heights, 75))) if heights else box[3]


DAKUTEN_ROWS = 3   # rows a voicing mark is at most, drawn apart above its kana


def glyph_body(frame, box, chars, colour):
    """How tall a line's glyphs are drawn, without the voicing marks a game draws in the row of
    tiles above its kana (a Master System RPG's dialogue: バ drawn as ハ with its two strokes a tile
    higher, so glyph_height measures 11 pixels where its menus, in the same font, measure 7).
    As glyph_height, per character over its box and a pixel above and below, the upper quartile;
    but a band of ink at the top of a character that an empty row parts from the rest, at most
    DAKUTEN_ROWS rows tall and no wider than half the character, is a mark, not the glyph.
    The document's window style reads this one; the default keeps glyph_height."""
    heights = []
    for c in chars or [{"box": box}]:
        x, y, w, h = c["box"]
        y0, y1 = max(0, y - 1), min(frame.shape[0], y + h + 1)
        crop = frame[y0:y1, x:x + w]
        if not crop.size:
            continue
        near = dist(crop.reshape(-1, 3), np.asarray(colour, np.uint8)).reshape(crop.shape[:2]) <= OTHER
        rows = np.flatnonzero(near.any(axis=1))
        if not len(rows):
            continue
        gaps = np.flatnonzero(np.diff(rows) > 1)
        if len(gaps):
            top = rows[:gaps[0] + 1]
            cols = np.flatnonzero(near[top[0]:top[-1] + 1].any(axis=0))
            if len(top) <= DAKUTEN_ROWS and cols[-1] - cols[0] + 1 <= max(2, w / 2):
                rows = rows[gaps[0] + 1:]
        heights.append(int(rows[-1] - rows[0] + 1))
    return int(round(np.percentile(heights, 75))) if heights else box[3]


def lines(frame, readings, bg, model=None, first_row=0, edge=None):
    """Per original line: its height, main colour, its inks, and the runs of characters in
    another colour, as (first, last index, colour). With `model` (the background of the region
    starting at row `first_row`, one colour per row for a gradient), each line is compared with the
    background behind it rather than with `bg`, the region's first row. With `edge` (the colour
    of the text's outline or shadow, colours.read), each character's colour is read off its edge:
    a keyword's fill, not the outline every character shares."""
    out = []
    for line in readings:
        if model is not None:
            row = line["box"][1] + line["box"][3] // 2 - first_row
            bg = model[min(max(row, 0), len(model) - 1), 0]
        chars = line.get("chars") or []
        # Over artwork, what is behind each character is the scene, not one colour.
        pixels = [_ink(frame, *c["box"], bg) if model is not None else _ink_over(frame, line["box"], c["box"], bg)
                  for c in chars]
        if edge is not None:
            pixels = [p[dist(p, np.asarray(edge, np.uint8)) > EDGE] for p in pixels]
        colours = [(np.array(text_colour(p, bg)), len(p)) for p in pixels]
        inked = [c for c, n in colours if n]
        typical = float(np.median([n for _, n in colours])) if colours else 0
        if not inked:
            main = np.array(_colour(frame, *line["box"], bg)[0])
        else:
            q = [tuple((c // 32) * 32) for c in inked]
            top = max(set(q), key=q.count)
            main = np.median([c for c, k in zip(inked, q) if k == top], axis=0)
        runs = []
        for i, (c, n) in enumerate(colours):
            other = (n and dist(c[None].astype(np.uint8), main[None].astype(np.uint8))[0] > OTHER
                     and _other(pixels[i], c, main, bg, typical,
                                chars[i]["box"][2] * chars[i]["box"][3], bool(LETTER.match(chars[i]["char"])),
                                model is None))
            if other and runs and runs[-1][1] == i - 1 and dist(c[None].astype(np.uint8), runs[-1][2][None])[0] <= OTHER:
                runs[-1] = (runs[-1][0], i, runs[-1][2])
            elif other:
                runs.append((i, i, c.astype(np.uint8)))
        lx, ly, lw, lh = line["box"]
        on = dist(frame[ly:ly + lh, lx:lx + lw], np.asarray(main, np.uint8)) <= OTHER // 2
        out.append({"height": line["box"][3], "glyph": glyph_height(frame, line["box"], chars, main),
                    "body": glyph_body(frame, line["box"], chars, main),
                    "colour": tuple(int(v) for v in main),
                    # The colour fills most of the line's box, or as an area: what is behind the text.
                    "area": bool(on.size and (on.mean() >= 0.5 or solid(on) >= 0.5)),
                    "inks": inks(frame, line["box"], bg),
                    "runs": [(a, b, tuple(int(v) for v in c)) for a, b, c in runs],
                    "text": "".join(ch["char"] for ch in chars) or line.get("text", ""),
                    "x": line["box"][0], "starts": [c["box"][0] for c in chars],
                    "others": [t for t in line.get("others", []) if t]})
    return out


OPENING = "「『（(｢◆◇♦"  # a speech's diamond (a Game Boy Advance RPG) opens it as 「 does
NEAR = 3  # pixels within which two left edges are the same column


def _opening(text, reach=8):
    """Index of the opening mark that starts a speech in an original line (after a speaker's
    name at most `reach` characters long), or None."""
    return next((i for i, ch in enumerate(text[:reach + 1]) if ch in OPENING), None)


def opens_speech(line):
    """The original line opens a speech, as far as any reader saw it: OCR often drops the
    opening mark, which is small and at the edge of the line."""
    return any(_opening(t) is not None for t in [line["text"]] + line.get("others", []))


def hanging(line_styles):
    """How the original lays out the lines that continue a speech, when they start further
    right than the lines that open one (「…, or a name then 「…). None when it does not, else
    its kind: "mark" when they line up under the opening mark (a name hangs out to the left),
    "after" under the text that follows it, "chars" some characters in; how many characters in
    (for lines with no opening mark to line up with), and whether the first line is one of them
    (a box that continues a speech)."""
    if len(line_styles) < 2 or any("x" not in l for l in line_styles):
        return None
    starts = [l for l in line_styles if opens_speech(l)]
    rest = [l for l in line_styles if not opens_speech(l)]
    if not starts or not rest:
        return None
    widths = [w for l in line_styles for w in np.diff(l["starts"]) if w > 4]
    char_w = float(np.median(widths)) if widths else 12.0
    # A line whose opening mark only another reader saw, at its very start, begins in
    # MeikiOCR's box with the text after the mark: about a character right of the others.
    seen = [l for l in starts if _opening(l["text"]) is not None]
    missed = [l for l in starts if l not in seen and any(t[:1] in OPENING for t in l.get("others", []))]
    sx = [l["x"] for l in seen] or [l["x"] - (char_w if l in missed else 0) for l in starts]
    rx = [l["x"] for l in rest]
    # Two columns, each tight, the second to the right: centred narration that happens to
    # quote a word in 「」 has lines all over the place.
    if max(sx) - min(sx) > NEAR or max(rx) - min(rx) > NEAR:
        return None
    start, cont = min(sx), float(np.median(rx))
    if cont - start <= 1 or cont - start > 6 * char_w:
        return None
    out = {"kind": "chars", "chars": max(1, round((cont - start) / char_w)),
           "first": not opens_speech(line_styles[0])}
    for l in seen:
        k = _opening(l["text"])
        if k >= len(l["starts"]):
            continue
        if abs(l["starts"][k] - cont) <= NEAR:
            return out | {"kind": "mark"}
        if k + 1 < len(l["starts"]) and abs(l["starts"][k + 1] - cont) <= NEAR:
            return out | {"kind": "after"}
    if any(abs(l["x"] - cont) <= NEAR for l in missed):
        return out | {"kind": "after"}
    return out


def arrangement(line_styles, speaker):
    """Where the original puts the speaker's name: "inline" when its first line goes on after
    the name (name「…), "own" when the name has a line to itself, "hidden" when the box shows
    no name (a box that continues a speech opens on 「 straight away), None when unknown."""
    if not speaker or not line_styles:
        return None
    first = line_styles[0]
    texts = [t for t in [first["text"]] + first.get("others", []) if t]
    if not texts:
        return None
    shown = [t for t in texts if speaker in t]
    if shown:
        return "inline" if any(len(t.split(speaker, 1)[1].strip()) > 1 for t in shown) else "own"
    ks = [_opening(t) for t in texts]
    if any(k is not None and k > 0 for k in ks):
        return "inline"
    if all(t[:1] in OPENING for t in texts):
        return "hidden"
    return None


PROSE = set("、。，．！？!?…「」『』")


def is_list(line_styles):
    """The original is a list, one item per line (a menu, a list of options, credits): several
    short lines with no punctuation of running text in any of them."""
    return len(line_styles) >= 2 and all(len(l["text"]) <= 12 and not PROSE & set(l["text"])
                                         for l in line_styles)


def marked(line_styles, start=1):
    """The lines' Japanese with each colour run marked ⟦n|…⟧, and the colour of each n."""
    texts, colours, n = [], {}, start
    for l in line_styles:
        t, pos = "", 0
        for a, b, c in l["runs"]:
            t += l["text"][pos:a] + f"⟦{n}|" + l["text"][a:b + 1] + "⟧"
            colours[n], pos, n = c, b + 1, n + 1
        texts.append(t + l["text"][pos:])
    return texts, colours


def plain(text):
    return MARK.sub("", text)


def segments(text, current=None):
    """[(piece, mark number or None)] of a translated line, and the mark still open at its end
    (a marked phrase can run onto the next line)."""
    out, pos = [], 0
    for m in MARK.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], current))
        current = int(m.group(1)) if m.group(1) else None
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], current))
    return out, current
