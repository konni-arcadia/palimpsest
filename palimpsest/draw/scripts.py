# SPDX-License-Identifier: AGPL-3.0-only
"""Text in any script for the writer, with the standard library and Pillow's basic layout only:
a font made of several (a character the main font lacks is drawn in the first fallback that
has it, as a browser does), Arabic letters in their joined forms, right-to-left text in display
order, and where a line may break in text written without spaces.

Scripts whose letters combine or reorder (Devanagari and the other Indic scripts, Sinhala,
Khmer, Myanmar, Tibetan) need a shaping engine that Pillow's basic layout does not have: a run
in a font whose OpenType tables shape one of them is shaped by HarfBuzz and drawn glyph by glyph
by FreeType (`Shaper`; the uharfbuzz and freetype-py wheels). Without them, those letters are
drawn one after the other, which is not readable text.
"""

import math
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from palimpsest.draw import textlayout

try:
    import freetype
    import uharfbuzz as hb
except ImportError:  # optional: only the scripts that need shaping go without it
    hb = None

GLUE = "\u200b"  # a break opportunity with no space (zero-width space), between two tokens
TSHEG = "\u0f0b"  # Tibetan's syllable mark: a line may break after it

# Where text has no spaces: Chinese and Japanese break between any two characters, but not
# before closing punctuation or small kana, nor after an opening bracket. Thai, Lao, Khmer and
# Myanmar break only where the translator put a zero-width space, Tibetan also after each tsheg.
NO_SPACES = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x3000, 0x303F),
             (0xFF00, 0xFFEF))
# Burmese, Khmer, Tibetan and Devanagari sentence marks (။ ၊ ។ ៕ ། ༎ । ॥) close what is before them too.
NOT_FIRST = set("、。，．・：；？！」』）〕】》〉ー…‥々ゝゞぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ,.!?:;)]}»”’%"
                "။၊។៕།༎।॥")
NOT_LAST = set("「『（〔【《〈([{«“‘")


def spaceless(ch):
    return any(a <= ord(ch) <= b for a, b in NO_SPACES)


def split(token):
    """A token without spaces cut where a line may break: [first, GLUE + next, ...]. A token of
    Latin letters (or Hangul, which uses spaces) stays whole; the translator's zero-width spaces
    are break opportunities too."""
    out, cur = [], ""
    for i, ch in enumerate(token):
        if ch == GLUE:
            nxt = token[i + 1] if i + 1 < len(token) else ""
            if nxt in NOT_FIRST or cur[-1:] in NOT_LAST:  # the translator's break before "…" or "။": none
                continue
            if cur:
                out.append(cur)
            cur = GLUE
            continue
        prev = token[i - 1] if i else ""
        if cur.strip(GLUE) and prev != GLUE and ((spaceless(ch) or spaceless(prev)) and ch not in NOT_FIRST
                                                 and prev not in NOT_LAST or prev == TSHEG):
            out.append(cur)
            cur = GLUE
        cur += ch
    if cur.strip(GLUE):
        out.append(cur)
    return out or [token]


def joined(tokens):
    """Tokens back into text: a space between two, none before a glued one."""
    text = ""
    for t in tokens:
        text += t[1:] if t.startswith(GLUE) else (" " + t if text else t)
    return text


def lines_joined(lines, cut=False):
    """Translation lines run together into one text: a space between two, none where both sides
    are written without spaces in a language that has none (`cut`)."""
    text = ""
    for line in lines:
        line = line.strip()
        if line:
            text += line if not text else line if cut and spaceless(text[-1]) and spaceless(line[0]) else " " + line
    return text


# Arabic joining, from the presentation forms' decompositions (no data file needed): a letter
# with an initial or medial form joins the next one, a letter with a final form the one before.
def _arabic():
    forms, pairs = {}, {}
    for cp in list(range(0xFB50, 0xFE00)) + list(range(0xFE70, 0xFF00)):
        ch = chr(cp)
        tag, _, codes = unicodedata.decomposition(ch).partition(" ")
        tag = tag.strip("<>")
        if tag not in ("isolated", "final", "initial", "medial") or not codes:
            continue
        base = "".join(chr(int(c, 16)) for c in codes.split())
        if len(base) == 1:
            forms.setdefault(base, {}).setdefault(tag, ch)
        elif len(base) == 2 and base[0] == "ل":  # lam with alef: one ligature
            pairs.setdefault(base, {}).setdefault(tag, ch)
    return forms, pairs


FORMS, LAM_ALEF = _arabic()
JOIN_CAUSING = {"ـ", "‍"}  # tatweel, zero-width joiner


def _forward(ch):
    return ch in JOIN_CAUSING or ch in FORMS and ("initial" in FORMS[ch] or "medial" in FORMS[ch])


def _backward(ch):
    return ch in JOIN_CAUSING or ch in FORMS and "final" in FORMS[ch]


def arabic(text):
    """Arabic (Persian, Urdu…) letters in the form their neighbours call for, lam-alef as one
    ligature; marks (harakat) are skipped when looking for a neighbour."""
    if not any(ch in FORMS for ch in text):
        return text
    letters = [i for i, ch in enumerate(text) if unicodedata.category(ch) != "Mn"]
    out, skip = list(text), set()
    for n, i in enumerate(letters):
        ch = text[i]
        if i in skip or ch not in FORMS:
            continue
        prev = text[letters[n - 1]] if n else ""
        nxt = text[letters[n + 1]] if n + 1 < len(letters) else ""
        before = bool(prev) and _forward(prev) and "final" in FORMS[ch]
        if ch == "ل" and ch + nxt in LAM_ALEF:
            lig = LAM_ALEF[ch + nxt]
            out[i] = lig.get("final" if before else "isolated", out[i])
            out[letters[n + 1]] = ""
            skip.add(letters[n + 1])
            continue
        after = bool(nxt) and _backward(nxt) and _forward(ch)
        form = ("medial" if before and after else "final" if before else "initial" if after else "isolated")
        out[i] = FORMS[ch].get(form) or FORMS[ch].get("isolated", ch)
    return "".join(out)


MIRROR = dict(zip("()[]{}<>«»‹›", ")(][}{><»«›‹"))


def rtl(text):
    """Whether the text holds right-to-left letters (Hebrew, Arabic…)."""
    return any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


def visual(line):
    """A line in display order, left to right, by a reduced Unicode bidi algorithm: the line's
    direction is its first strong letter's; right-to-left runs are reversed, numbers and Latin
    words inside them keep their own order, brackets in them are mirrored."""
    if not rtl(line):
        return line
    # A letter and the marks over or under it (Hebrew points, Arabic vowels) move together and
    # stay in that order: drawn after their letter, the marks land on it.
    text = []
    for ch in line:
        if text and unicodedata.combining(ch):
            text[-1] += ch
        else:
            text.append(ch)
    kinds = [unicodedata.bidirectional(ch[0]) for ch in text]
    first = next(k for k in kinds if k in ("L", "R", "AL"))
    base = 0 if first == "L" else 1
    strong = []  # each character's direction, neutrals still None
    for k in kinds:
        strong.append("R" if k in ("R", "AL") else "L" if k == "L" else "N" if k in ("EN", "AN") else None)
    levels = []
    for i, s in enumerate(strong):
        if s == "R":
            levels.append(1)
        elif s == "L":
            levels.append(2 if base else 0)
        elif s == "N":  # a number: left to right, inside a right-to-left line too
            levels.append(2 if base else 0)
        else:
            left = next((strong[j] for j in range(i - 1, -1, -1) if strong[j]), None)
            right = next((strong[j] for j in range(i + 1, len(strong)) if strong[j]), None)
            side = lambda d: "R" if d in ("R", "N") and base or d == "R" else "L" if d else None  # noqa: E731
            levels.append(1 if side(left) == side(right) == "R" else
                          (2 if base else 0) if side(left) == side(right) == "L" else base)
    chars = [MIRROR.get(ch, ch) if lv % 2 else ch for ch, lv in zip(text, levels)]
    for level in range(max(levels), 0, -1):
        i = 0
        while i < len(chars):
            if levels[i] >= level:
                j = i
                while j < len(chars) and levels[j] >= level:
                    j += 1
                chars[i:j], levels[i:j] = chars[i:j][::-1], levels[i:j][::-1]
                i = j
            else:
                i += 1
    return "".join(chars)


def display(text):
    """What is drawn for a line of logical text: Arabic joined, then in display order."""
    return visual(arabic(text))


# OpenType script tags of the scripts HarfBuzz must shape (the font's GSUB says which it has).
SHAPED = {"deva", "dev2", "beng", "bng2", "guru", "gur2", "gujr", "gjr2", "orya", "ory2", "taml", "tml2",
          "telu", "tel2", "knda", "knd2", "mlym", "mlm2", "sinh", "khmr", "mymr", "mym2", "tibt",
          "thai", "lao ", "hebr"}


class Shaper:
    """One font at one pixel size: text shaped by HarfBuzz (glyphs chosen, reordered, joined,
    placed), each glyph drawn by FreeType with one bit per pixel, as the writer draws text."""

    def __init__(self, path, size):
        face = hb.Face(Path(path).read_bytes())
        self.font, self.scale = hb.Font(face), size / face.upem
        self.ft = freetype.Face(str(path))
        self.ft.set_pixel_sizes(0, size)
        self.bitmaps = {}

    @staticmethod
    @lru_cache(maxsize=None)
    def of(path, size):
        """The shaper of a font whose tables shape a script that needs it, else None."""
        if hb is None:
            return None
        tags = set(hb.Face(Path(path).read_bytes()).get_table_script_tags("GSUB"))
        return Shaper(path, size) if tags & SHAPED else None

    def shape(self, text):
        """[(glyph, advance, x offset, y offset)] in pixels."""
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        buf.direction = "ltr"  # the runs come in display order (visual): Hebrew already reversed
        hb.shape(self.font, buf, {})
        k = self.scale
        return [(i.codepoint, p.x_advance * k, p.x_offset * k, p.y_offset * k)
                for i, p in zip(buf.glyph_infos, buf.glyph_positions)]

    def bitmap(self, glyph):
        """A glyph's ink (0 or 255) and its left and top bearings from the pen on the baseline."""
        if glyph not in self.bitmaps:
            self.ft.load_glyph(glyph, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_MONO)
            g, b = self.ft.glyph, self.ft.glyph.bitmap
            ink = np.zeros((b.rows, b.width), np.uint8)
            if b.rows and b.width:
                bits = np.unpackbits(np.array(b.buffer, np.uint8).reshape(b.rows, b.pitch), axis=1)
                ink = bits[:, :b.width] * 255
            self.bitmaps[glyph] = (ink, g.bitmap_left, g.bitmap_top)
        return self.bitmaps[glyph]

    def length(self, text):
        return sum(a for _, a, _, _ in self.shape(text))

    def bbox(self, text):
        """(x0, y0, x1, y1) of the ink from the pen's start on the baseline (y up is negative)."""
        x, box = 0.0, None
        for glyph, advance, dx, dy in self.shape(text):
            ink, left, top = self.bitmap(glyph)
            if ink.size:
                b = (x + dx + left, -dy - top, x + dx + left + ink.shape[1], -dy - top + ink.shape[0])
                box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
            x += advance
        return box or (0, 0, 0, 0)

    def draw(self, im, x, baseline, text):
        for glyph, advance, dx, dy in self.shape(text):
            ink, left, top = self.bitmap(glyph)
            if ink.size:
                im.paste(255, (round(x + dx + left), round(baseline - dy - top)), Image.fromarray(ink))
            x += advance


class Fallback(ImageFont.FreeTypeFont):
    """A main font with fallbacks: each run of characters is drawn in the first of them that has
    its glyphs, on a common baseline; the line's height is the tallest of them. Right-to-left
    text is shaped and reordered for display here, so the writer measures and draws logical
    text. `has(font, ch)` says whether a font draws a character. A fallback's height is that of
    the ink of the characters of `needs` it draws, when below what it declares: an outline font
    declares room for marks and scripts the language does not use (Noto Sans Arabic about 1.6
    times its size), more than a game's text rows have."""

    def __init__(self, main, fallbacks, has, needs=""):
        super().__init__(main.path, main.size, layout_engine=textlayout.LAYOUT)
        self.fonts = [main] + list(fallbacks)
        self.has = has
        self.shapers = {id(f): Shaper.of(f.path, f.size) for f in fallbacks}
        heights = [main.getmetrics()] + [self.height(f, needs) for f in fallbacks]
        self.ascent = max(a for a, _ in heights)
        self.descent = max(d for _, d in heights)

    def height(self, f, needs):
        """(ascent, descent) of fallback `f`: its ink over the characters of `needs` it has."""
        ascent, descent = f.getmetrics()
        mine = "".join(ch for ch in needs if self.has(f, ch) and unicodedata.category(ch) != "Cf")
        if not mine:
            return ascent, descent
        shaper = self.shapers.get(id(f))
        box = shaper.bbox(mine) if shaper else f.getbbox(mine, anchor="ls")
        # Whole pixels, outward: a shaped glyph's offset is a fraction of one.
        return min(ascent, max(0, math.ceil(-box[1]))), min(descent, max(0, math.ceil(box[3])))

    def runs(self, text):
        """(text, font) runs of the display form of `text`; a space or a character no font has
        stays with the run it is in."""
        out, spaces = [], ""
        for ch in display(text):
            if unicodedata.category(ch) == "Cf":  # zero-width space, joiners, direction marks: not drawn
                continue
            if ch.isspace():  # held until the next letter says which font it goes with
                spaces += ch
                continue
            f = next((f for f in self.fonts if self.has(f, ch)), None)
            if f is None or unicodedata.combining(ch):
                f = out[-1][1] if out else self.fonts[0]
            if spaces:
                # Spaces between a run of the game's font (a figure) and one of a fallback's
                # take the fallback's width: the script's own spacing, not the Latin font's.
                prev = out[-1][1] if out else f
                into = f if prev is self.fonts[0] else prev
                if out and out[-1][1] is into:
                    out[-1][0] += spaces
                else:
                    out.append([spaces, into])
                spaces = ""
            if out and out[-1][1] is f:
                out[-1][0] += ch
            else:
                out.append([ch, f])
        if spaces:
            if out:
                out[-1][0] += spaces
            else:
                out.append([spaces, self.fonts[0]])
        return out

    def getmetrics(self):
        return self.ascent, self.descent

    def length(self, t, f):
        shaper = self.shapers.get(id(f))
        return shaper.length(t) if shaper else f.getlength(t)

    def getlength(self, text, *args, **kwargs):
        return sum(self.length(t, f) for t, f in self.runs(text))

    def getbbox(self, text, *args, anchor=None, **kwargs):
        x, box = 0.0, None
        for t, f in self.runs(text):
            shaper = self.shapers.get(id(f))
            b = shaper.bbox(t) if shaper else f.getbbox(t, anchor="ls")
            b = (x + b[0], self.ascent + b[1], x + b[2], self.ascent + b[3])
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
            x += self.length(t, f)
        box = box or (0, 0, 0, 0)
        # Outward: a shaped glyph's edge at a fraction of a pixel is drawn rounded, not cut.
        return math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])

    def getmask2(self, text, mode="", *args, **kwargs):
        """The runs drawn on one mask; its offset from the text's top left (anchor "la")."""
        x0, y0, x1, y1 = self.getbbox(text)
        im = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
        d = ImageDraw.Draw(im)
        d.fontmode = "1" if mode == "1" else "L"
        x = 0.0
        for t, f in self.runs(text):
            shaper = self.shapers.get(id(f))
            if shaper:
                shaper.draw(im, x - x0, self.ascent - y0, t)
            else:
                d.text((x - x0, self.ascent - y0), t, font=f, fill=255, anchor="ls")
            x += self.length(t, f)
        if mode == "1":
            im = im.convert("1")
        return im.im, (x0, y0)

    def getmask(self, text, mode="", *args, **kwargs):
        return self.getmask2(text, mode)[0]
