# SPDX-License-Identifier: AGPL-3.0-only
"""Write a translation into an erased text block with a pixel font at native resolution.

Text is drawn without anti-aliasing in the original text's fill, with its outline or shadow
(colours.py: an outline is added when the fill stands out too little). The translator's line
breaks are kept; a line that is too long is wrapped to the block's measured width, and
the font steps down in size if the font allows it. What still does not fit is reported, never
drawn outside the block.
"""

import hashlib
import re
import unicodedata

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

from palimpsest.draw import colours
from palimpsest.draw import scripts
from palimpsest.draw import textlayout
from palimpsest.draw.scripts import GLUE, Fallback
from palimpsest.draw.style import MARK, arrangement, hanging, is_list, marked, opens_speech, plain, segments


LEADING = (4, 3, 2, 1)  # pixels between lines, from roomy to tight
PAD = 2                 # pixels the erase region adds around the original text
SPACED_DOTS = re.compile(r"(?<=\w) +(…|\.{3,})")
LABEL_SPILL = 2         # pixels a name may cover its label's border by
MARGIN = 6              # pixels kept free before the right edge of the text window
SAME = 2                # pixels of glyph height within which two blocks are one window type
WINDOW_PITCH = "letters"  # what of a window's font must fit its line pitch: "letters" or "inked" (Writer.fits_pitch)
NARROW = 12             # characters of running text a window must hold not to be a narrow one
# The ladder's taller fonts (file, size), found next to the ladder's or in the repository's
# fonts: capitals of 9, 11 and 13 pixels, close to the height of 10, 12 and 16 pixel glyphs,
# where the ladder's own stop at 7 and 9. Wider too, so a window only keeps one while its
# texts fit (Writer.above, styled).
TALLER = (("Galmuri9.ttf", 10), ("Galmuri11.ttf", 12), ("DotGothic16-Regular.ttf", 16))

HANGING = {"!", "?", ":", ";", "»", "…", "..."}


def words(text, cut=False):
    """Split for wrapping, keeping French high punctuation (« ! », « ? ») with its word. With
    `cut` (a language written without spaces), text is also cut where a line may break (Chinese
    and Japanese between characters, Thai at the translator's zero-width spaces), the pieces
    glued (scripts.split): `joined` puts them back."""
    out = []
    for w in text.split():
        if out and (w in HANGING or out[-1] == "«"):
            out[-1] += "\u00a0" + w
        else:
            out.append(w)
    return [p for w in out for p in scripts.split(w)] if cut else out


joined = scripts.joined


PAUSE_END = ("...", "…", ".", "!", "?", "»", ")", "」")
OPENS = "«“\"(「『‹◆♦•—"  # what a translated line of speech opens with
DASH = "—"  # a speech the original opens and never closes (FF6's 「) opens with it in French
LEADS = "◆♦•*"  # a speech's diamond (pipeline.markers) in the first of these the font has
# Drawn instead of a character the font lacks (a cursor, a long vowel mark left in a name);
# anything else it lacks is left out rather than drawn as an empty box.
SUBSTITUTES = {"▷": ">", "▶": ">", "►": ">", "▸": ">", "◁": "<", "◀": "<", "◄": "<",
               "→": ">", "←": "<", "ー": "-", "・": ".", "★": "*", "☆": "*", "♪": "~"}


def is_heading(line):
    """A line in capitals. A script without capitals (Arabic, Hebrew, Thai, Chinese, the Indic
    scripts...) has no such line: its text equals its upper case without being one."""
    line = plain(line)
    return any(c.isalpha() for c in line) and line == line.upper() and line != line.lower()


KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u30fc]+")
KUNREI = {"si": "shi", "ti": "chi", "tu": "tsu", "hu": "fu", "zi": "ji", "di": "ji", "du": "zu", "wo": "o"}


def romaji(kana):
    """Kana in Latin letters (Hepburn, roughly), from the characters' Unicode names: a name the
    player typed, which the font cannot draw and the translator may have left as it was."""
    out = ""
    double = False
    for ch in kana:
        if ch == "ー":
            out += out[-1:] if out[-1:] in "aeiou" else ""
            continue
        words = unicodedata.name(ch, "").split()
        syl = KUNREI.get(words[-1].lower(), words[-1].lower()) if words else ""
        if "SMALL" in words and words[-1] == "TU":
            double = True
            continue
        if "SMALL" in words and out:
            if syl in ("ya", "yu", "yo") and out.endswith("i"):
                out = out[:-1] + ("" if out[-2:-1] in ("h", "j") else "y") + syl[1]
                continue
            if syl in "aeiou" and out[-1:] in "aeiou":
                out = out[:-1] + syl
                continue
        if double and syl:
            syl = ("t" if syl.startswith("ch") else syl[0]) + syl
            double = False
        out += syl
    return out


def paragraphs(lines, keep=False):
    """Join the translator's lines into paragraphs, re-flowed later for the font. A line that
    ends on a pause (… . ! ? ») keeps its break: in the original such a break is usually
    deliberate, a beat between two thoughts. So does a heading, a line in capitals, and the line
    before one that opens a speech («…). An empty line separates two texts the block holds (a
    title above its sentence): it always ends the paragraph."""
    if keep:  # a list keeps one item per line
        return [l for l in lines if l.strip()]
    out, cur = [], ""
    for l in lines:
        if not l.strip():
            if cur:
                out.append(cur)
            cur = ""
            continue
        if cur and plain(l)[:1] in OPENS:
            out.append(cur)
            cur = ""
        cur = (cur + " " + l).strip()
        if cur.endswith(PAUSE_END) or is_heading(l):
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def speaker_and_text(block, where=None, items=0):
    """(speaker line, dialogue paragraphs) from a translated block. The translator puts the
    speaker's name, in Latin letters, on the first line when the screen shows one; the speaker
    field itself may still be in Japanese. `where` is the original's arrangement
    (style.arrangement): a name the original writes before its speech opens the first
    paragraph, and one the box does not show (it continues a speech) is left out. When the
    original is a list of `items` lines and the translator gave as many, they stay apart. Empty
    lines between the translator's lines separate texts (paragraphs())."""
    lines = list(block["translation_lines"])
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    count = sum(bool(l.strip()) for l in lines)
    if block.get("speaker") and count > 1 and len(lines[0]) <= 16 and lines[0][0] not in "«(\"'-":
        name, paras = lines[0], paragraphs(lines[1:], keep=items == count - 1)
        if where == "inline":
            return "", [name + " " + paras[0]] + paras[1:]
        if where == "hidden":
            return "", paras
        return name, paras
    return "", paragraphs(lines, keep=items == count)


def speech_ink(look, styles, named):
    """The block's ink, read over all its text, can be another colour than the speech's: a name
    on a line of its own read with its speech as one block (no layout parted the plate from the
    box; Hoshi no Saiban's white name over a light blue thought), or a keyword that holds more of the
    block's pixels than the speech (an orange "“カノジョ" after a blue "("). Each line's own colour
    tells (style.lines); `named`: the block's first line is the speaker's name, drawn on a line
    of its own; a line whose colour is an area of its box (the plate behind it, misread) does not
    count. Returns (the ink to draw the speech in, the name's colour or None): the
    speech's lines' colour when they agree and the block's ink is far from it."""
    if look is None or not styles:
        return look, None
    own = named and len(styles) >= 2
    body = [l.get("colour") for l in (styles[1:] if own else styles)]
    if any(c is None for c in body):
        return look, None
    far = lambda a, b: sum(abs(int(x) - int(y)) for x, y in zip(a, b)) > colours.SPLIT  # noqa: E731
    fill = look["fill"]
    name = styles[0].get("colour") if own else None
    if any(far(c, body[0]) for c in body):
        return look, None
    if not far(body[0], fill):
        # The block's ink is the speech's already; the name may still have its own.
        return look, (tuple(int(v) for v in name) if name is not None and far(name, fill) else None)
    # Only where the block's ink is known to be the name's or a keyword's: elsewhere a line's
    # own colour can be its outline's (thin strokes) and the block's ink is the truer one.
    # A keyword is a few of the block's characters, not most of them.
    chars = sum(len(l.get("text") or "") for l in styles)
    hit = sum(b - a + 1 for l in styles for a, b, c in l["runs"] if not far(c, fill))
    # An ink read with an outline holding it is the text's fill (FE6's white name in a dark
    # outline, a pale violet read off its line).
    # At least three characters in the speech's colour: a name's few (a plate's shadow read as
    # its colour) are not a speech.
    keyword = 0 < hit < 0.5 * chars and chars - hit >= 3 and look.get("kind") != "outline"
    if not (own or keyword):
        return look, None
    if any(l.get("area") for l in (styles[1:] if own else styles)):
        return look, None
    speech = tuple(int(v) for v in np.median(np.array(body), axis=0))
    # The edge was read with the other fill: the speech's own is not known, so none is taken.
    look = {"fill": speech, "edge": None, "kind": None, "offset": None, "kernel": None}
    return look, (tuple(int(v) for v in name) if name is not None and far(name, speech) else None)


QUOTES = "“”\"'「」『』«»\ufffd"  # marks around a quoted word (OCR often reads “” as U+FFFD)
QUOTED = re.compile(r"(«\s*|“|\"|「|『)([^«»“”\"「」『』⟦⟧]+?)(\s*»|”|\"|」|』|$)")


def quoted_runs(paras, styles):
    """The translation with the original's quoted words in another colour marked, when the
    translator marked none: a run (style.lines) the original puts between quotes takes the
    text the translation quotes, in the same order (Hoshi no Saiban's orange “カノジョ”, given back
    as « Sa copine » with no ⟦n|…⟧). Other runs are left to the translator's marks."""
    if any(MARK.search(p) for p in paras):
        return paras
    runs, n = [], 1
    for l in styles:
        for a, b, _ in l["runs"]:
            t = l["text"]
            # Between an opening quote and a closing one (or the line's end, the quote still to be
            # typed): a run read a few characters short over the scene still counts.
            if any(c in QUOTES for c in t[:a + 1]) and (any(c in QUOTES for c in t[b:]) or b + 1 >= len(t)):
                runs.append(n)
            n += 1
    if not runs:
        return paras
    out = []
    for p in paras:
        def wrap(m):
            if not runs:
                return m.group(0)
            return f"{m.group(1)}⟦{runs.pop(0)}|{m.group(2)}⟧{m.group(3)}"
        out.append(QUOTED.sub(wrap, p))
    return out


def opening(line, reach=20):
    """Index of the mark that opens a speech in a translated line, after a name at most `reach`
    characters long, or None."""
    text = plain(line)
    return next((i for i, ch in enumerate(text[:reach + 1]) if ch in OPENS), None)


SAMPLE = "Le pouvoir appelé magie disparut du monde, mais les hommes ont-ils oublié ?"


class Writer:
    """Writes with the main font, stepping down to min_size, then with a narrower fallback font
    (path, size) for blocks the main one cannot fill without overflowing.

    With `ladder` (fonts as (path, size), any order) and a style memory passed to write(), the
    font follows the original instead (pick()), and the first screen of a window type fixes its
    font, spacing and indent for the screens after it (kind(), styled()).

    `taller` (fonts as (path, size)) are tried before the ladder's font in a window whose
    glyphs are as tall as theirs: the tallest in which the window's text fits is the window's,
    until a text fits a lower font and not it (above(), styled())."""

    def __init__(self, font_path, size, min_size=None, fallback=None, ladder=(), taller=()):
        self.fonts = [(font_path, s) for s in range(size, (min_size or size) - 1, -1)]
        if fallback:
            self.fonts.append(fallback)
        self.lacks = {}
        self.cache = {}
        self.known = [p for p, _ in self.fonts] + [p for p, _ in ladder] + [p for p, _ in taller]  # this machine's font files
        # Fonts for the characters a main font lacks (fallback()): families as {size: path}, and
        # the characters the language written needs.
        self.families, self.needs = [], ""
        self.cut = False  # lines break inside words (words(cut=True)): Chinese, Thai, Lao
        self.sample = SAMPLE  # running text the width per character is measured on
        self.inks = True  # the original's fill and edge (colours.py); False: its text_colour, no edge
        # Widest first: what a block falls back to when its text is too long is narrower.
        self.ladder = sorted(set(ladder) or set(self.fonts), key=lambda f: -self.width(self.font(*f)))
        self.taller = [f for f in dict.fromkeys(taller) if f not in self.ladder] if ladder else []
        self.every = (list(self.fonts), list(self.ladder), list(self.taller))  # before only() left any out

    def only(self, keep, instead=None):
        """Draws with the fonts `keep` says yes to ((path, size) -> bool) from now on: the others
        are left out of the main sizes, the fallback and the ladder (a font without the letters
        of the language written), or replaced by the font `instead` gives for them ((path, size)
        or None: one of the same size that has the letters). A list none of whose fonts would
        stay is kept whole."""
        fonts, ladder, taller = self.every

        def kept(fs):
            out = []
            for f in fs:
                g = f if keep(f) else instead(f) if instead else None
                if g and g not in out:
                    out.append(g)
            return out
        self.fonts = kept(fonts) or list(fonts)
        self.ladder = sorted(kept(ladder), key=lambda f: -self.width(self.font(*f))) or list(ladder)
        self.taller = [f for f in taller if keep(f)]  # a taller font without the letters: none, the ladder's

    def plain_font(self, path, size):
        if (path, size) not in self.cache:
            self.cache[path, size] = textlayout.font(self.local(path), size)
        return self.cache[path, size]

    def local(self, path):
        """The font file on this machine: `path` itself, or, for a path a seed learnt on another
        machine (synced seeds, e.g. a Windows path), the known font of the same file name."""
        if Path(path).is_file():
            return path
        name = re.split(r"[\\/]", str(path))[-1]
        return next((p for p in self.known if Path(p).name == name), path)

    def font(self, path, size):
        """The font at that size; when it lacks characters the language needs, with the fallback
        fonts that have them (scripts.Fallback), each family in its size closest to this one."""
        if not self.families:
            return self.plain_font(path, size)
        key = (path, size, "fallback")
        if key not in self.cache:
            main = self.plain_font(path, size)
            gone, more = [ch for ch in self.needs if self.missing(main, ch)], []
            for family in self.families:
                if not gone:
                    break
                below = [n for n in family if n <= size]
                f = self.plain_font(family[max(below) if below else min(family)], max(below) if below else min(family))
                if any(not self.missing(f, ch) for ch in gone):
                    more.append(f)
                    gone = [ch for ch in gone if self.missing(f, ch)]
            self.cache[key] = Fallback(main, more, lambda f, ch: not self.missing(f, ch), self.needs) if more else main
        return self.cache[key]

    def fallback(self, families, needs):
        """Draws the characters of `needs` (the language's letters) that a font lacks in the first
        of `families` ([{size: path}]) that has them; none: each font alone, as before."""
        self.families, self.needs = list(families), needs
        for key in [k for k in self.cache if len(k) == 3]:
            del self.cache[key]

    @staticmethod
    def extent(font):
        """How tall the font's letters are, from the top of a capital to the bottom of a descender."""
        box = font.getbbox("Hg")
        return box[3] - box[1]

    @staticmethod
    def bottom(font, lines=None):
        """The lowest row the last line's ink reaches (any descender without lines), below the
        top of its line box."""
        text = plain(lines[-1][0]) if lines else ""
        return font.getbbox(text if text.strip() else "Hgjpqyç")[3]

    @staticmethod
    def top(font, lines):
        """The highest row the first line's ink reaches, below the top of its line box."""
        text = plain(lines[0][0]) if lines else ""
        return font.getbbox(text if text.strip() else "H")[1]

    def needed(self, font, lines, line_h):
        """The height lines take, from the first line's highest ink to the last one's lowest: a
        font that keeps room for accents above its capitals and below its descenders inside its
        line height needs none of it before the first line or after the last. Up to PAD more
        than the window is allowed: the text then starts higher, into the margin the erased
        region keeps around the original text."""
        return (len(lines) - 1) * line_h + self.bottom(font, lines) - self.top(font, lines)

    def tightest(self, font):
        """The least spacing between lines: none for a font whose line height already leaves
        room above its capitals (for accents) and below its descenders."""
        return 0 if sum(font.getmetrics()) - self.extent(font) >= 3 else LEADING[-1]

    @staticmethod
    def inked(font):
        """How tall a line of the font is drawn: from the top of its tallest lowercase accent or
        capital to the bottom of its descenders (running text, not a capital's accent)."""
        box = font.getbbox("Hgjpqyéèàêç")
        return box[3] - box[1]

    @staticmethod
    def cap(font):
        """The height of its capitals, in pixels drawn."""
        mask = font.getmask("H", mode="1")
        rows = [y for y in range(mask.size[1]) if any(mask.getpixel((x, y)) for x in range(mask.size[0]))]
        return len(rows)

    def width(self, font):
        """Pixels per character of running text in the language written (`sample`; French by default)."""
        return font.getlength(self.sample) / len(self.sample)

    def missing(self, font, ch):
        """The font has no glyph for ch: it draws the same box as for a character no font has."""
        if isinstance(font, Fallback):
            return all(self.missing(f, ch) for f in font.fonts)
        key = (font.path, font.size, ch)
        if key not in self.lacks:
            box = font.getmask("\U0010fffd")
            mask = font.getmask(ch)
            self.lacks[key] = (mask.size, bytes(mask)) == (box.size, bytes(box))
        return self.lacks[key]

    def drawable(self, text, font):
        """The text with what the font cannot draw replaced or left out; marks stay. Kana the
        font lacks are written in Latin letters."""
        if any(self.missing(font, ch) for ch in "".join(KANA.findall(text))):
            text = KANA.sub(lambda m: romaji(m.group(0)), text)
        text = SPACED_DOTS.sub(r"\1", text)  # "Gegenstand ..." : an ellipsis ends its word
        out, pos = [], 0
        for m in list(MARK.finditer(text)) + [None]:
            end = m.start() if m else len(text)
            for ch in text[pos:end]:
                if ch.isspace() or ch == GLUE and self.cut or not self.missing(font, ch):
                    out.append(ch)
                elif ch in LEADS:
                    out.append(next((c for c in LEADS if not self.missing(font, c)), ""))
                elif ch in SUBSTITUTES and not any(self.missing(font, c) for c in SUBSTITUTES[ch]):
                    out.append(SUBSTITUTES[ch])
            if m:
                out.append(m.group(0))
                pos = m.end()
        return "".join(out)

    @staticmethod
    def wrap(draw, font, words, width, rest=None):
        """Lines of at most `width` pixels, or `rest` after the first one (a hanging indent)."""
        lines, cur = [], ""
        for w in words:
            cand = cur + w[1:] if w.startswith(GLUE) else (cur + " " + w).strip()
            if draw.textlength(plain(cand), font=font) <= (width if not lines or rest is None else rest) or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w.lstrip(GLUE)
        if cur:
            lines.append(cur)
        return lines

    @staticmethod
    def indents(draw, font, paras, hang):
        """Per paragraph, the indent of its first line and of the others, in pixels. Under a
        hanging indent (style.hanging) a paragraph that opens a speech starts at the edge and
        its next lines line up as in the original: under its opening mark, under the text
        after it, or some characters in; every other line is indented likewise."""
        if not hang:
            return [(0, 0)] * len(paras)
        step = round(hang["chars"] * draw.textlength("n", font=font))
        out, last = [], step
        for k, para in enumerate(paras):
            m = opening(para)
            if m is None:
                out.append((0 if k == 0 and not hang["first"] else last, last))
                continue
            text = plain(para)
            if hang["kind"] == "mark":
                last = round(draw.textlength(text[:m], font=font))
            elif hang["kind"] == "after":
                n = m + 1
                while n < len(text) and text[n] in " \u00a0":
                    n += 1
                last = round(draw.textlength(text[:n], font=font))
            else:
                last = step
            out.append((0, last))
        return out

    def layout(self, draw, text_lines, width, height, hang=None, fonts=None, leadings=LEADING):
        """(font, lines as (text, indent), line height, fits) for the first font and spacing that
        fit the block. Lines get room to breathe (LEADING pixels between them); the spacing is
        tightened before falling back to a narrower font."""
        for path, size in fonts or self.fonts:
            font = self.font(path, size)
            # A font with room for accents inside its line height may also go without spacing.
            tight = (0,) if self.tightest(font) == 0 and min(leadings) == LEADING[-1] else ()
            for leading in tuple(leadings) + tight:
                paras = [self.drawable(p, font) for p in text_lines]
                asc, desc = font.getmetrics()
                line_h = asc + desc + leading
                # Paragraphs are re-flowed, since the translator's breaks were made for another
                # font; a speaker's name on a line of its own is a paragraph of its own.
                lines = []
                for para, (first, rest) in zip(paras, self.indents(draw, font, paras, hang)):
                    wrapped = self.wrap(draw, font, words(para, self.cut), width - first, width - rest) if para else [""]
                    lines.extend((l, first if n == 0 else rest) for n, l in enumerate(wrapped))
                if self.needed(font, lines, line_h) <= height + PAD and \
                        all(d + draw.textlength(plain(l), font=font) <= width for l, d in lines):
                    return font, lines, line_h, True
        return font, lines, line_h, False

    def pick(self, glyph_h):
        """The font of the ladder drawn in the largest pixel cell (its size: a pixel font is drawn
        at the size it was designed for, one pixel per dot) that is no taller than the original's
        glyph cell, a pixel more than the glyphs measure (a kana in an 8-pixel cell is 7 pixels
        tall); between two of the same size, the one with taller capitals."""
        fonts = [(f, self.font(*f)) for f in self.ladder]
        fit = [fk for fk in fonts if fk[0][1] <= glyph_h + 1] or [min(fonts, key=lambda fk: fk[0][1])]
        return max(fit, key=lambda fk: (fk[0][1], self.cap(fk[1])))[0]

    def paced(self, glyph_h, pitch):
        """The font of the ladder for lines `pitch` pixels apart (a slot learnt from its box): one
        whose drawn letters (`inked`, not the room its metrics keep around them) fit in the pitch
        with a pixel between lines, the one with the tallest capitals no
        taller than the original's glyphs, so that the lines keep the game's spacing; the
        smallest when none fits."""
        fonts = [(f, self.font(*f)) for f in self.ladder]
        room = [fk for fk in fonts if self.inked(fk[1]) + 1 <= pitch]
        if not room:
            return min(fonts, key=lambda fk: self.inked(fk[1]))[0]
        under = [fk for fk in room if self.cap(fk[1]) <= glyph_h] or [min(room, key=lambda fk: self.cap(fk[1]))]
        return max(under, key=lambda fk: (self.cap(fk[1]), fk[0][1]))[0]

    def above(self, base, glyph_h, pitch=None, under=None):
        """The taller fonts to try before `base` (the ladder's font for a window) on glyphs
        `glyph_h` tall, the tallest capitals first: those with taller capitals than `base` and,
        as the ladder's own are chosen, a size no more than a pixel over the glyphs (pick), or
        for lines `pitch` apart drawn letters that fit the pitch and capitals no taller than the
        glyphs (paced). `under`: capitals a window was seen not to hold (a text fitted a lower
        font and not that one); only lower ones are tried."""
        base_cap, out = self.cap(self.font(*base)), []
        for f in self.taller:
            font = self.font(*f)
            cap = self.cap(font)
            if cap <= base_cap or under and cap >= under:
                continue
            if (self.inked(font) + 1 <= pitch and cap <= glyph_h) if pitch else f[1] <= glyph_h + 1:
                out.append(f)
        return sorted(out, key=lambda f: -self.cap(self.font(*f)))

    def dropped(self, kind, fonts, paras=None):
        """What a window type no longer holds: the lowest capitals of the taller `fonts` dropped,
        with the type they were dropped from, and which text showed it (a digest: the seed keeps
        the drop only once distinct texts showed it, Session.proven)."""
        out = {"cap": min(self.cap(self.font(*f)) for f in fonts), "kind": kind["kind"],
               "narrow": kind["narrow"], "glyph": kind.get("height", kind["glyph"])}
        if paras is not None:
            out["text"] = hashlib.md5(repr(paras).encode("utf-8")).hexdigest()[:12]
        return out

    def face(self, kind):
        """The font a window type is drawn in now: the tallest of the taller fonts it still
        holds, else its own (the ladder's)."""
        return tuple((kind.get("above") or [kind["font"] or kind["picked"]])[0])

    def narrower(self, chosen):
        """The ladder's fonts narrower than `chosen`, closest in size first (an 8-pixel game falls
        back to a 10-pixel font before a 12-pixel one), the wider of two as close."""
        w = self.width(self.font(*chosen))
        return sorted((f for f in self.ladder if self.width(self.font(*f)) < w),
                      key=lambda f: (abs(f[1] - chosen[1]), -self.width(self.font(*f))))

    def kind(self, i, memory, width):
        """A block's window type in a game's style memory: a name tag or text, with glyphs of
        one height, in a window `width` pixels wide that holds a line of running text in the
        font that height calls for, or a narrow one (a label, a status column) that does not.
        Glyphs within SAME pixels of a type already seen are of that type (one game font
        measures 7 to 9 pixels from screen to screen: OCR boxes, dakuten, small kana), so they
        keep its font: the one the glyph height of its first screen called for, or for a narrow
        window the first that fitted its first screen."""
        heights = [l.get("glyph", l["height"]) for l in i.get("lines") or []]
        glyph_h = float(np.median(heights)) if heights else i["region"][3] - i["region"][1] - 2 * PAD
        kind = "tag" if i["role"] == "tag" else "text"
        font = self.pick(glyph_h)
        narrow = width < NARROW * self.width(self.font(*font))
        types = memory.setdefault("types", [])
        near = [t for t in types if t["kind"] == kind and t["narrow"] == narrow and abs(t["glyph"] - glyph_h) <= SAME]
        if near:
            t = min(near, key=lambda t: abs(t["glyph"] - glyph_h))
            # What a window of such glyphs was seen not to hold since this type was made (a
            # type next to it, the same box measured a few pixels apart on another screen).
            under = [u["cap"] for u in memory.get("under") or ()
                     if u["kind"] == kind and u["narrow"] == narrow and abs(u["glyph"] - t["glyph"]) <= SAME]
            if under and t.get("above"):
                t["above"][:] = [f for f in t["above"] if self.cap(self.font(*f)) < min(under)]
            return t
        # The taller fonts tried first, but those the game's earlier sessions saw such a window
        # not to hold (memory["under"], kept in the seed, and this session's).
        under = [u["cap"] for u in memory.get("under") or ()
                 if u["kind"] == kind and u["narrow"] == narrow and abs(u["glyph"] - glyph_h) <= SAME]
        types.append({"kind": kind, "glyph": glyph_h, "narrow": narrow, "font": None if narrow else font,
                      "picked": font, "leading": None, "hang": None,
                      "above": self.above(font, glyph_h, under=min(under, default=None))})
        return types[-1]

    def capacity(self, font, width, height, leading):
        """(lines, characters per line) of running French text that `font` fits in a window."""
        pitch = sum(font.getmetrics()) + leading
        ink = self.bottom(font) - self.top(font, [("H", 0)])
        return {"max_lines": max(1, (height + PAD - ink) // pitch + 1),
                "max_chars": max(4, int(width // self.width(font)))}

    def styled(self, draw, paras, width, height, hang, i, kind):
        """Lay out in the window type's style: its font, and the spacing its first screen that
        fitted used, which later screens keep (it may only tighten). Text still too long is not
        shrunk to fit: it is flagged for a shorter translation (i["shorter"]: the limits in that
        font) and only drawn, until then, in the next narrower font that fits it.

        Before that, the taller fonts the window still holds (kind["above"], tallest first): the
        first the text fits in is the window's from then on, the taller ones dropped (a window
        keeps one font from screen to screen: the tallest its texts were seen to fit). A text
        that fits none of them, nor the window's own font, drops nothing: it is the text that
        is too long, not the font that is too tall. What was dropped is told in i["under"] (the
        capitals the window does not hold, and its type), for the seed to keep."""
        if kind["font"] is None:
            # A narrow window's first screen: the font its glyphs call for, or the first
            # narrower one that fits it.
            for f in [kind["picked"]] + self.narrower(kind["picked"]):
                if self.layout(draw, paras, width, height, hang, [f])[3]:
                    kind["font"] = f
                    break
        above = kind.get("above") or []
        for n, f in enumerate(list(above)):
            metrics = sum(self.font(*f).getmetrics())
            # At the slot's pitch as its own font is; else the spacing its first fit used.
            lead = round(kind["pitch"]) - metrics if kind.get("pitch") else kind.get("above_leading")
            leadings = LEADING if lead is None else [lead] + [l for l in LEADING + (0,) if l < lead]
            font, lines, line_h, fits = self.layout(draw, paras, width, height, hang, [f], leadings)
            if not fits:
                continue
            if n:
                i["under"] = self.dropped(kind, above[:n], paras)
                del above[:n]
            if not kind.get("pitch") and (n or kind.get("above_leading") is None):
                kind["above_leading"] = line_h - metrics
            if hang and not kind["hang"]:
                kind["hang"] = hang
            if kind["leading"] is None:
                # Its own font's spacing is fixed by its first screen, as without a taller font.
                own = kind["font"] or kind["picked"]
                _, _, own_h, held = self.layout(draw, paras, width, height, hang, [own])
                if held:
                    kind["leading"] = own_h - sum(self.font(*own).getmetrics())
            i["style"] = {"font": list(f), "own": list(kind["font"] or kind["picked"]), "glyph": kind["glyph"],
                          "remembered": lead is not None}
            return font, lines, line_h, fits
        chosen = kind["font"] or kind["picked"]
        # The spacing kept (a remembered one, or a slot's pitch), tightened only if need be.
        leadings = LEADING if kind["leading"] is None else \
            [kind["leading"]] + [l for l in LEADING + (0,) if l < kind["leading"]]
        font, lines, line_h, fits = self.layout(draw, paras, width, height, hang, [chosen], leadings)
        i["style"] = {"font": list(chosen), "glyph": kind["glyph"], "remembered": kind["leading"] is not None}
        if fits and above:
            # Its own font holds what no taller one did: the window's font from now on.
            i["under"] = self.dropped(kind, above, paras)
            del above[:]
        if fits:
            if kind["leading"] is None:
                kind["leading"] = line_h - sum(font.getmetrics())
            if hang and not kind["hang"]:
                kind["hang"] = hang
            return font, lines, line_h, fits
        i["shorter"] = self.capacity(self.font(*chosen), width, height, self.tightest(self.font(*chosen)))
        smaller = self.narrower(chosen)
        if smaller:
            # What the narrowest fallback holds: a whole word up to that is drawn smaller.
            least = min(smaller, key=lambda f: self.width(self.font(*f)))
            i["shorter"]["smaller_chars"] = self.capacity(self.font(*least), width, height,
                                                          self.tightest(self.font(*least)))["max_chars"]
        if smaller and kind.get("pitch"):
            # A slot learnt from its box keeps the game's pitch in a narrower font too.
            for f in smaller:
                lead = max(0, round(kind["pitch"]) - sum(self.font(*f).getmetrics()))
                font, lines, line_h, fits = self.layout(draw, paras, width, height, hang, [f],
                                                        [lead] + [l for l in LEADING + (0,) if l < lead])
                if fits:
                    break
            i["style"]["shrunk"] = [font.path, font.size]
        elif smaller:
            font, lines, line_h, fits = self.layout(draw, paras, width, height, hang, smaller)
            i["style"]["shrunk"] = [font.path, font.size]
        return font, lines, line_h, fits

    def limits(self, info, shape, memory):
        """Per block, the size limit to give the translator: what the font of its window type
        holds, rather than a guess at a font."""
        out = {}
        for i in info:
            if i.get("doc_style"):  # a document's window: its font, at its pitch, in the lines it has
                (x0, y0, x1, y1), *_ = self.window(dict(i), shape, None, memory)
                font = self.window_font(i["doc_style"], memory)
                lead = self.window_leadings(font, i.get("doc_step") or i["doc_style"].get("step"))[0]
                out[i["block"]] = self.capacity(self.font(*font), x1 - x0, y1 - y0, lead)
                if i.get("slot") and i["slot"].get("lines"):
                    out[i["block"]]["max_lines"] = min(out[i["block"]]["max_lines"], i["slot"]["lines"])
                continue
            (x0, y0, x1, y1), _, _, _, _, kind = self.window(dict(i), shape, None, memory)
            font = self.font(*self.face(kind))
            out[i["block"]] = self.capacity(font, x1 - x0, y1 - y0,
                                            self.tightest(font) if kind.get("above") or kind["leading"] is None
                                            else kind["leading"])
            if i.get("slot") and i["slot"].get("lines"):
                out[i["block"]]["max_lines"] = min(out[i["block"]]["max_lines"], i["slot"]["lines"])
            smaller = self.narrower(self.face(kind))
            if smaller and len(i.get("lines") or []) <= 1:
                # A label of one line may be drawn whole in a narrower font (styled()).
                least = self.font(*min(smaller, key=lambda f: self.width(self.font(*f))))
                out[i["block"]]["smaller_chars"] = max(4, int((x1 - x0) // self.width(least)))
        return out

    def slot_font(self, name):
        """A slot's font ("file stem:size") among the ladder's and main fonts, else the first."""
        stem, _, size = (name or "").rpartition(":")
        for f in list(self.ladder) + list(self.taller) + list(self.fonts):
            if Path(f[0]).stem == stem and str(f[1]) == size:
                return f
        return self.fonts[0]

    def slotted(self, i, memory):
        """Where a block of a template's slot is written (palimpsest/templates.py): the slot's
        rectangle, its font and alignment, the same on every screen; a name tag centred. Its
        window type is the slot's own, so its spacing is kept from screen to screen too."""
        s = i["slot"]
        heights = [l.get("glyph", l["height"]) for l in i.get("lines") or []]
        glyph = s.get("glyph") or (float(np.median(heights)) if heights else s["rect"][3] - s["rect"][1])
        # A name written as the text is (a name row inside the box, `as_text`) takes the text's
        # font and pitch, so the two match.
        paced = s.get("pitch") and not s.get("font") and (s.get("role") != "tag" or s.get("as_text"))
        # A window whose line pitch the player set "free" (templates.json `line_pitch`): the font
        # its glyphs call for, its lines as far apart as that font needs when the box has room
        # for them; when it has not, the narrower fonts at the game's pitch, as below.
        free = paced and s.get("line_pitch") == "free"
        if s.get("font"):
            font = self.slot_font(s["font"])
        elif free:
            font = self.pick(glyph)
        elif paced:  # a slot learnt from its box: its lines a pitch apart, as the game draws them
            font = self.paced(glyph, s["pitch"])
        else:  # a proposed slot: the font its glyphs' height calls for, as for any window
            font = self.pick(glyph)
        # The taller fonts tried first: not over a font the player chose, nor those the seed
        # says the slot does not hold.
        under = [s["under"]] if isinstance(s.get("under"), (int, float)) else []
        # A window that is not kept in the seed (one proposed for the session): what the game's
        # such slots with glyphs this tall were seen not to hold.
        under += [u["cap"] for u in (memory or {}).get("under") or ()
                  if u["kind"] == "slot" and abs(u["glyph"] - glyph) <= SAME
                  and u.get("slot") in (None, f"{s.get('window')}/{s['name']}")]
        under = min(under, default=None)
        above = [] if s.get("font") and s.get("font_by") in ("play", "owner") else \
            self.above(font, glyph, s["pitch"] if paced and not free else None, under)
        kinds = (memory if memory is not None else {}).setdefault("slots", {})
        kind = kinds.setdefault(f"{s.get('window')}/{s['name']}", {
            "kind": "tag" if s.get("role") == "tag" else "text", "glyph": 0, "narrow": False,
            "font": font, "picked": font, "hang": None, "above": above,
            # At the pitch, whatever room the font's metrics keep: its drawn lines fit (paced).
            "leading": round(s["pitch"]) - sum(self.font(*font).getmetrics()) if paced and not free else None})
        # What the font was chosen from: the slot's own measures, not a screen's glyph heights
        # (a slot without its own glyph height keeps its first screens' font, as before).
        basis = (s.get("font"), s.get("pitch") and round(s["pitch"], 1), s.get("glyph") and round(s["glyph"], 1), bool(free))
        if s.get("font") and kind["font"] != font:
            # The slot's font kept in the seed (learnt after a few screens, or the player's)
            # replaces the one its first screens were drawn in, spacing measured again.
            kind.update(font=font, picked=font, leading=None,
                        above=[f for f in above if f in (kind.get("above") or ())], above_leading=None)
        elif kind.get("basis") is not None and kind["basis"] != basis:
            # The slot learnt again (play revised its window: another pitch or glyph height): the
            # font and spacing are chosen again, not kept from its first screens.
            kind.update(font=font, picked=font, hang=None, above=above, above_leading=None,
                        leading=round(s["pitch"]) - sum(self.font(*font).getmetrics()) if paced and not free else None)
        kind["basis"] = basis
        if under is not None and kind.get("above"):  # what was seen since (this session's)
            kind["above"][:] = [f for f in kind["above"] if self.cap(self.font(*f)) < under]
        kind["height"] = glyph
        tag = s.get("role") == "tag"
        i["centred"] = s.get("align") == "center"
        styles = i.get("lines") or []
        if paced:
            kind["pitch"] = s["pitch"]
        # How the lines that continue a speech are indented (under the text after its opening
        # mark), as for any window; a single line of speech keeps the slot's earlier indent.
        hang = None if tag else hanging(styles)
        if hang is None and not tag and len(styles) == 1 and opens_speech(styles[0]):
            hang = kind.get("hang")
        if hang:
            i["centred"] = False
        return tuple(s["rect"]), tag, None, hang, styles, kind

    # ---- one style a window ("Step 3: one style a window") -----------------
    # A block written in a screen document's window carries `doc_style` (docgroup.styles): the
    # window's family, its measured glyph height and line pitch, the key its kind's style is kept
    # under. Every block of a family is written in one font, chosen for the family, never per block.

    def called_for(self, glyph, pitch):
        """The font a window's measures call for: at its line pitch when it has one (as paced(): the
        tallest capitals no taller than the glyphs among the fonts that fit the pitch, fits_pitch;
        the shortest when none does), else by its glyphs' height (pick)."""
        if not pitch:
            return self.pick(glyph)
        fonts = [(f, self.font(*f)) for f in self.ladder]
        room = [fk for fk in fonts if self.fits_pitch(fk[1], pitch)]
        if not room:
            return min(fonts, key=lambda fk: (self.lettered(fk[1]), self.inked(fk[1])))[0]
        under = [fk for fk in room if self.cap(fk[1]) <= glyph] or [min(room, key=lambda fk: self.cap(fk[1]))]
        return max(under, key=lambda fk: (self.cap(fk[1]), fk[0][1]))[0]

    @staticmethod
    def lettered(font):
        """How tall a line of the font's letters is drawn, accents left out: from the top of its
        capitals to the bottom of its descenders (an accent may reach into the gap between lines)."""
        box = font.getbbox("Hgjpqy")
        return box[3] - box[1]

    def fits_pitch(self, font, pitch):
        """Whether lines `pitch` pixels apart hold the font: its letters, capitals to descenders,
        within the pitch (WINDOW_PITCH "letters": an 8-pixel game font fills its 8-pixel rows, and
        an accent reaches into the gap above), or its letters with their accents and a pixel
        between lines ("inked", as paced() does)."""
        if WINDOW_PITCH == "inked":
            return self.inked(font) + 1 <= pitch
        return self.lettered(font) <= pitch

    def window_ladder(self, glyph, pitch):
        """The fonts a window may be written in, in the order they are tried: the one its measures
        call for, then the ladder's fonts no taller (capitals) that fit its pitch (fits_pitch),
        the tallest first (of two as tall, the wider)."""
        first = self.called_for(glyph, pitch)
        top = self.cap(self.font(*first))
        rest = [f for f in self.ladder if f != first and self.cap(self.font(*f)) <= top
                and (not pitch or self.fits_pitch(self.font(*f), pitch))]
        return [first] + sorted(rest, key=lambda f: (-self.cap(self.font(*f)), -self.width(self.font(*f))))

    def window_leadings(self, font, pitch):
        """The spacings a window's lines are tried at: the game's pitch first, tighter after."""
        if not pitch:
            return LEADING
        lead = max(0, round(pitch) - sum(self.font(*font).getmetrics()))
        return [lead] + [l for l in LEADING + (0,) if l < lead]

    def named_font(self, name):
        """A font ("file stem:size") among this machine's ladder, taller and main fonts, or None."""
        stem, _, size = (name or "").rpartition(":")
        return next((f for f in list(self.ladder) + list(self.taller) + list(self.fonts)
                     if Path(f[0]).stem == stem and str(f[1]) == size), None)

    @staticmethod
    def font_name(font):
        return f"{Path(font[0]).stem}:{font[1]}"

    def kept_window(self, st, memory):
        """The font kept for a window's kind, or None: this session's (memory["windows"]), else the
        game's (the kind's style in the region provider's memory, `kept`). A window kept under its
        name only (no kind) is the same window only while its glyphs and pitch are."""
        kept = ((memory or {}).get("windows") or {}).get(st["key"])
        if kept and st["key"] == st["family"] and (
                abs((kept.get("glyph") or 0) - (st.get("glyph") or 0)) > SAME
                or (kept.get("pitch") is None) != (st.get("step") is None)
                or kept.get("pitch") is not None and abs(kept["pitch"] - st["step"]) > 1):
            kept = None
        font = self.named_font(kept["font"]) if kept else None
        if font is None and st.get("kept"):
            font = self.named_font(st["kept"].get("font"))
        return font

    def window_font(self, st, memory):
        """The font a window is written in before its texts are known (the translator's limits):
        its kind's, else the one its measures call for."""
        return self.kept_window(st, memory) or self.called_for(st.get("glyph") or 8, st.get("step"))

    def fit_in(self, draw, paras, rect, hang, font, leadings, i, tag=False):
        """Whether a block's text fits its room in `font`, in the lines it has (its slot's)."""
        x0, y0, x1, y1 = rect
        _, lines, _, fits = self.layout(draw, paras, x1 - x0, y1 - y0 + (LABEL_SPILL if tag else 0), hang,
                                        [font], leadings)
        most = (i.get("slot") or {}).get("lines")
        return fits and not (most and len(lines) > most)

    def window_fonts(self, draw, items, memory):
        """One font for a family of windows (`items`: [(info, paragraphs, rect, hang, tag)] of its
        blocks): its kind's when kept; else, of window_ladder (for running text, a family with no
        cell, its first font only until a text was asked shorter), the first in which every block's text
        fits its room in the lines it has, and when none does, the one most of them fit (of two, the
        earlier). Never a second font: a block that does not fit is asked shorter (write). The
        font is kept for the kind (memory["windows"]) once every block fitted in it; each block
        gets `window_font`, and `window_fitted` when every block of its family fitted."""
        st = items[0][0]["doc_style"]
        kept = self.kept_window(st, memory)
        best = None
        ladder = self.window_ladder(st.get("glyph") or 8, st.get("step"))
        if not any((i.get("slot") or {}).get("cell") for i, *_ in items) and \
                not any(i.get("window_asked") for i, *_ in items):
            # Running text (a dialogue, its name plate): first the font its measures call for, a text
            # too long asked shorter, as for any window type; the ladder only for a text asked
            # shorter already (written again after the translator's answer) that still does not fit.
            ladder = ladder[:1]
        for f in [kept] if kept else ladder:
            n = sum(self.fit_in(draw, paras, rect, hang, f, self.window_leadings(f, i.get("doc_step") or st.get("step")),
                                i, tag) for i, paras, rect, hang, tag in items)
            if best is None or n > best[1]:
                best = (f, n)
            if n == len(items):
                break
        font, every = best[0], best[1] == len(items)
        if memory is not None and not kept and every:
            # Kept once every block fitted: a text asked shorter is written again in the font that
            # then holds them all, and that one is the kind's.
            memory.setdefault("windows", {})[st["key"]] = {"font": self.font_name(font), "glyph": st.get("glyph"),
                                                           "pitch": st.get("step")}
        for i, *_ in items:
            i["window_font"] = list(font)
            i["window_kept"] = bool(kept)
            i["window_fitted"] = every
        return font

    def block_paras(self, i, b, styles, where, hang):
        """A block's paragraphs as write() lays them out (before colours and quotes)."""
        items = styles[1:] if where == "own" else styles
        # A document's cell keeps the lines it was read in when the translator gives as many (a
        # name and its qualifier stay two lines in their cell, not re-flowed as one text).
        cell = bool(i.get("doc_style") and (i.get("slot") or {}).get("cell") and len(items) > 1)
        text = speaker_and_text(b, where, len(items) if is_list(items) or i["centred"] and len(items) > 1 or cell else 0)
        if i.get("slot") and i["role"] == "tag":  # a template's name slot: its own translation
            paras = [t for t in b["translation_lines"] if t.strip()][:1]
        elif i["role"] == "tag":
            paras = [text[0]] if text[0] else []
        elif i["role"] == "body":
            paras = text[1]
        else:
            paras = ([text[0]] if text[0] else []) + text[1]
        if not any(paras):
            return paras, text
        lead = i.get("lead")
        if not lead and hang and styles and opens_speech(styles[0]) and not any(
                c in t for l in styles for t in [l["text"]] + l.get("others", []) for c in "」』"):
            lead = DASH
        if lead and paras and paras[0] and paras[0][:1] not in OPENS:
            paras = [lead + " " + paras[0]] + paras[1:]
        return paras, text

    def window(self, i, shape, speaker=None, memory=None):
        """Where a block is written: (x0, y0, x1, y1), whether it is a name tag, where the
        original puts the speaker's name, its hanging indent, its line styles and, with a style
        memory, its window type (kind())."""
        if i.get("slot"):
            return self.slotted(i, memory)
        # The space is the whole text window when it could be measured; a centred original
        # (narration, titles) is re-centred across the screen's width.
        x0, y0, x1, y1 = i["space"]
        # Start where the original text started (the region has PAD pixels around it), and
        # keep a margin on the right as wide as the original's on the left of its window.
        x0, y0 = x0 + PAD, y0 + PAD
        if x1 > i["region"][2]:  # the space was grown over a text window: keep off its edge
            x1 = max(x0 + 8, x1 - MARGIN)
        if i["role"] == "body" and x1 <= i["region"][2]:
            # Dialogue under a name tag: such boxes span the screen even when their width
            # could not be measured (a translucent box over artwork).
            x1 = shape[1] - MARGIN - 4
        tag = i["role"] == "tag"
        if tag:  # a name in its label is centred both ways, like the original
            x0, y0, x1, y1 = i["region"]
        # Where the original puts the speaker's name, and how it indents the lines that
        # continue a speech; text with such an indent is not centred, whatever its margins.
        styles = i.get("lines") or []
        where = arrangement(styles, speaker) if i["role"] == "box" else None
        hang = None if tag else hanging(styles[1:] if where == "own" else styles)
        kind = self.kind(i, memory, x1 - x0) if memory is not None else None
        if kind and hang is None and not tag and len(styles) == 1 and opens_speech(styles[0]):
            # One line of speech shows no indent; the window type's earlier screens did.
            hang = kind["hang"]
        if i["centred"] and hang:
            i["centred"] = False
        if i["centred"]:
            rx0, _, rx1, _ = i["region"]
            if i.get("box"):
                # Centred where the original is, inside the box it was measured in and off its
                # edges: a box found around narration (a dark sky) need not be symmetric about it.
                bx0, bx1 = i["box"][0], i["box"][2]
                m = MARGIN if bx1 - bx0 > 8 * MARGIN else PAD
                c = (rx0 + rx1) / 2
                if len(styles) <= 1 and bx1 - bx0 <= 12 * MARGIN:
                    # A name in its tag: centred in the tag, its whole width for the name.
                    c, m = (bx0 + bx1) / 2, PAD
                half = min(c - bx0 - m, bx1 - m - c)
                x0, x1 = round(c - half), round(c + half)
            elif x1 > rx1:
                # Centred in a text window: stay inside it, symmetric about the original.
                c = (rx0 + rx1) / 2
                half = min(c - 4, x1 - c)
                x0, x1 = round(c - half), round(c + half)
            else:
                # Nothing measured around it (narration over artwork): the original's own
                # width, which the frosted glass covers; wider lines would run onto the artwork.
                x0, x1 = rx0, rx1
        if (i.get("framed") or [False] * 4)[3]:
            # A frame line just below: the PAD the fit allows past the bottom stays off it.
            y1 = min(y1, i["region"][3] - PAD)
        return (x0, y0, x1, y1), tag, where, hang, styles, kind

    @staticmethod
    def edge(layer, ink, fills, erased, clip, i):
        """The glyphs drawn on `layer` (in `fills`, the text's colour and its coloured words')
        edged as colours.edge_for says, measured against the erased frame around them (inside
        `clip`); what was decided goes in i["edge"]."""
        rgba = np.array(layer)
        glyphs = rgba[..., 3] > 0
        around = cv2.dilate(glyphs.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~glyphs & clip
        edge = colours.edge_for(ink, fills, erased[around], i.get("ground"))
        i["edge"] = edge
        if edge:
            rgba[colours.edged(glyphs, edge)] = edge[1] + (255,)
        return Image.fromarray(rgba)

    def write(self, erased, info, blocks, memory=None):
        img = Image.fromarray(erased)
        draw = ImageDraw.Draw(img)
        draw.fontmode = "1"  # no anti-aliasing: pixels are either text or background
        by_id = {b["block"]: b for b in blocks}
        # A screen document's windows: one font a family of windows, chosen before any is drawn.
        families = {}
        for i in info:
            b = by_id.get(i["block"])
            if not i.get("doc_style") or not b or not b["translation_lines"]:
                continue
            i.pop("window_font", None)
            c = dict(i)  # as the writing below sees it (window() sets its alignment)
            (x0, y0, x1, y1), tag, where, hang, styles, _ = self.window(c, erased.shape, b.get("speaker"), memory)
            if i.get("markers"):
                x0 = max(x0, max(m[0] + m[2] for m in i["markers"]) + 1)
            rect = (x0, y0, x1, y1)
            paras = self.block_paras(c, b, styles, where, hang)[0]
            if any(paras):
                families.setdefault(i["doc_style"]["family"], []).append((i, paras, rect, hang, tag))
        for items in families.values():
            self.window_fonts(draw, items, memory)
        for i in info:
            i.pop("drawn", None)  # from an earlier writing (a text asked shorter)
            b = by_id.get(i["block"])
            if not b or not b["translation_lines"]:
                continue
            (x0, y0, x1, y1), tag, where, hang, styles, kind = self.window(i, erased.shape, b.get("speaker"), memory)
            if i.get("markers"):  # a mark the game draws at a line's start (pipeline.markers): after it
                x0 = max(x0, max(m[0] + m[2] for m in i["markers"]) + 1)
            # A list keeps its items apart; its first line is the name when the name has a line.
            items = styles[1:] if where == "own" else styles
            # Centred text keeps its lines too (a date and a place), when the translation has as many;
            # so does a screen document's cell (block_paras).
            cell = bool(i.get("doc_style") and (i.get("slot") or {}).get("cell") and len(items) > 1)
            text = speaker_and_text(b, where, len(items) if is_list(items) or i["centred"] and len(items) > 1
                                    or cell else 0)
            if i.get("slot") and i["role"] == "tag":  # a template's name slot: its own translation
                paras = [t for t in b["translation_lines"] if t.strip()][:1]
            elif i["role"] == "tag":
                paras = [text[0]] if text[0] else []
            elif i["role"] == "body":
                paras = text[1]
            else:
                paras = ([text[0]] if text[0] else []) + text[1]
            if not any(paras):
                continue
            lead = i.get("lead")
            if not lead and hang and styles and opens_speech(styles[0]) and not any(
                    c in t for l in styles for t in [l["text"]] + l.get("others", []) for c in "」』"):
                # The original opens a speech it never closes (FF6's 「): the French dialogue
                # dash, which opens a speech and is not closed either, so the indent has a reason.
                lead = DASH
            if lead and paras and paras[0] and paras[0][:1] not in OPENS:
                # The mark the game opens a speech with, written as text of the font: it lines
                # up with the translation, and the next lines with the text after it.
                paras = [lead + " " + paras[0]] + paras[1:]
            # A heading drawn apart in the original (another colour, or taller) keeps that look.
            look = i.get("ink") if self.inks else None
            named = bool(text[0] and paras and paras[0] == text[0])
            look, name_fill = speech_ink(look, styles, named)
            fills = {0: tuple(look["fill"] if look else i["text_colour"])}
            fills.update(marked(styles)[1])
            i["fill"] = fills[0]
            paras = quoted_runs(paras, styles)
            if name_fill and named:
                # The name keeps its own colour: drawn as a marked run of it.
                n = max(fills) + 1
                fills[n] = name_fill
                paras = [f"⟦{n}|{paras[0]}⟧"] + paras[1:]
            heading = None
            if len(paras) > 1 and is_heading(paras[0]) and len(styles) > 1:
                first, rest = styles[0], styles[1:]
                taller = first["height"] >= 1.4 * float(np.median([l["height"] for l in rest]))
                # Its fill is the ink farthest from the body text's colour; a second ink close to
                # it is an outline.
                body = i["text_colour"]
                far = lambda c: sum(abs(a - b) for a, b in zip(c, body))
                ink = sorted(first.get("inks") or [first["colour"]], key=far, reverse=True)
                fill, outline = ink[0], (ink[1] if len(ink) > 1 else None)
                if taller or far(fill) > 90:
                    path, size = self.fonts[0]
                    big = self.font(path, size * 2)
                    hfont = big if taller and draw.textlength(plain(paras[0]), font=big) <= x1 - x0 else \
                        self.font(path, size)
                    heading = (self.drawable(paras.pop(0), hfont), hfont, tuple(fill), outline)
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.fontmode = "1"
            y = y0
            if heading:
                text_h, hfont, hcolour, outline = heading
                stroke = 1 if outline else 0
                x = x0 + ((x1 - x0 - draw.textlength(plain(text_h), font=hfont)) / 2 if i["centred"] else stroke)
                ld.text((round(x), y + stroke), plain(text_h), font=hfont, fill=hcolour + (255,),
                        stroke_width=stroke, stroke_fill=tuple(outline or hcolour) + (255,))
                y += sum(hfont.getmetrics()) + 2 * stroke + LEADING[0]
            if hang and named:
                hang = dict(hang, first=False)  # a name line of its own is not part of the speech
            # A name's accents and descenders may cover its label's border (Greek "Φίνιξ"),
            # rather than the name taking another font.
            room = y1 - y + (LABEL_SPILL if tag else 0)
            if i.get("font"):  # a font chosen for it (one text spread over several blocks)
                font, lines, line_h, fits = self.layout(draw, paras, x1 - x0, room, hang, [tuple(i["font"])])
            elif i.get("window_font"):  # its window's font (window_fonts), at the game's pitch; never another
                wf, st = tuple(i["window_font"]), i["doc_style"]
                leadings = self.window_leadings(wf, i.get("doc_step") or st.get("step"))
                font, lines, line_h, fits = self.layout(draw, paras, x1 - x0, room, hang, [wf], leadings)
                most = (i.get("slot") or {}).get("lines")
                if fits and most and len(lines) > most:
                    fits = False
                i["style"] = {"font": list(wf), "glyph": st.get("glyph"), "window": st["family"],
                              "remembered": bool(i.get("window_kept"))}
                if not fits:  # asked shorter (Pipeline.write), in this font
                    i["window_asked"] = True
                    i["shorter"] = self.capacity(font, x1 - x0, room, leadings[0])
                    if most:
                        i["shorter"]["max_lines"] = min(i["shorter"]["max_lines"], most)
            elif kind is None:
                font, lines, line_h, fits = self.layout(draw, paras, x1 - x0, room, hang)
            else:
                font, lines, line_h, fits = self.styled(draw, paras, x1 - x0, room, hang, i, kind)
            # A name in a slot is aligned as its slot says (a name row starts where the text
            # does); a name tag found on the screen is centred, like the original.
            centred = i["centred"] or tag and not i.get("slot")
            if centred:
                widest = max(draw.textlength(plain(l), font=font) for l, _ in lines)
                pad = (x1 - x0 - widest) / 2
            # One line for one line (a button, a label, a short reply): it takes the original
            # line's vertical middle, since the Latin font is shorter than the Japanese one.
            if tag or len(i.get("lines") or []) == 1 and len(lines) == 1 and not heading:
                top, bottom = (y, y1) if tag else (i["region"][1] + PAD, i["region"][3] - PAD)
                y = top + max(0, (bottom - top - self.needed(font, lines, line_h)) // 2)
            i["fits"] = fits
            # The ink starts where the window does (not the room the font keeps above it), and
            # text that needs the erased region's margin to fit starts that much higher.
            y -= self.top(font, lines) + min(PAD, max(0, self.needed(font, lines, line_h) - (y1 - y)))
            # Draw on a layer and keep only what falls inside the block: text never spills out.
            # Words marked by the translator take the colour of the matching Japanese words.
            mark, used = None, set()
            # Text that does not fit even the smallest font is still drawn whole, never cut: it
            # may run over its block (the box measured around it can stop short of its window).
            cx0, cy0, cx1, cy1 = (x0, y0 - PAD, x1, y1 + (LABEL_SPILL if tag else 0)) if fits else (0, 0) + img.size
            for line, indent in lines:
                if y + self.bottom(font, [(line, 0)]) > (y1 if fits else cy1) + 2:  # the glyphs, not the spacing below
                    break
                x = x0 + (pad + (widest - draw.textlength(plain(line), font=font)) / 2 if centred else indent)
                pieces, mark = segments(line, mark)
                if scripts.rtl(plain(line)):
                    # Right to left: the line ends at the window's right edge, its pieces (each
                    # put in display order by the font) drawn from the last.
                    if not centred:
                        x = max(x0, x1 - indent - draw.textlength(plain(line), font=font))
                    pieces = pieces[::-1]
                for piece, n in pieces:
                    used.add(fills.get(n or 0, fills[0]))
                    ld.text((round(x), y), piece, font=font, fill=fills.get(n or 0, fills[0]) + (255,))
                    x += draw.textlength(piece, font=font)
                y += line_h
            i["used"] = sorted(used)
            clip = Image.new("L", img.size, 0)
            ImageDraw.Draw(clip).rectangle((cx0, cy0, cx1 - 1, cy1 - 1), fill=255)
            if self.inks:
                layer = self.edge(layer, look, used or {fills[0]}, erased, np.asarray(clip) > 0, i)
            alpha = Image.fromarray(np.minimum(np.asarray(layer.getchannel("A")), np.asarray(clip)))
            img.paste(layer.convert("RGB"), (0, 0), alpha)
            i["drawn"] = inked_bands(np.asarray(alpha) > 0)
        return np.asarray(img)


def inked_bands(mask):
    """The rectangles (x0, y0, x1, y1) a drawn text's pixels (`mask`) fill, one per band of rows
    with ink (a line of text, its accents and descenders with it): where its glass must reach."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return []
    cuts = np.flatnonzero(np.diff(rows) > 1)
    out = []
    for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts, len(rows) - 1]):
        y0, y1 = int(rows[a]), int(rows[b]) + 1
        cols = np.flatnonzero(mask[y0:y1].any(axis=0))
        out.append([int(cols[0]), y0, int(cols[-1]) + 1, y1])
    return out
