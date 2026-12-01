# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 3 with a screen's document ("Step 2: rows"): the lines read laid
into a provider's windows, rows and cells, for `Pipeline.group`.

A provider may give a screen's document (screendoc.py, version 2). `prepare(doc, lines)` returns
what the hook needs: the lines left as drawn, the lines as they are to be grouped (a line read
across a text cell and a kept cell is cut at the cell's edge), and windows of the game's kind
(templates.py, `"box": "hand"`) with **one slot per text or name cell**, which `templates.apply`
turns into one block per slot. The rules, each said in the doc:

- **A window with rows**: each text or name cell is a block of its own: the lines whose middle
  lies in the cell (an item on two lines is one cell, one block). Its room is the cell, from where
  its ink starts, grown to the right up to the next column's start (any cell or line of the window
  starting to its right, GAP pixels off), else to the window's inner edge (the window's right edge
  less the left margin its text keeps); its height is the cell's, and rooms one above the other in
  a column never overlap. Its kind is the window's; it is written in at most as many lines as were
  read in it (a list keeps one line an item), in the list's glyph height and at its rows' pitch.
  A name cell is written as text in its cell (the glossary already holds names).
- **Rows the model missed** (lines read in a window with rows that lie in no cell), and a **list
  window given without rows** (a `menu_list` with running text or nothing inside): each line read
  is a row of its own, its room from its ink to the next column's start or the window's inner
  edge. And when a cell holds three short lines or more (regions.kind_from_lines: a list), the
  geometry wins: each line is a block of its own.
- **Running text** stays one block in the window's room, as with version 1 (regions.windows_for).
- **Kept cells** (`value`, `keep`, `cursor`) are left as drawn, with two guards. (1) A line read
  across a text cell and a kept cell is cut at the cell's edge: its characters whose middle lies
  in the kept cell are left as drawn, the rest is the line (a run of characters on each side: two
  pieces). (2) A kept cell is honoured only where no Japanese is read under it: a run of Japanese
  characters MeikiOCR reads in it stays text (a model's keep is wrong on about one block in six,
  and Japanese left on screen is the costly error); a lone prolonged-sound mark or middle dot does
  not count. The same guard holds for a document's marks. (`GUARD = "paddle"`, measured and not
  the default: unless PaddleOCR found no Japanese in that line, as for pad inputs MeikiOCR reads
  as kana.)
- **A kind taught before** (a window with `"more": {"relay": true}`): its rows are a pattern, not
  a count: the kept rows' columns (each cell's span across and role) and their height are laid
  over this frame's lines, one row from each line not yet in a row, so a longer or shorter list
  of another length is still a list.

`stats` counts what fired on the screen (the still level counts them over every still).
"""

import json
import re

import numpy as np

from palimpsest import regions as R
from palimpsest import screendoc

GAP = 2                 # pixels kept between a cell's room and the next column's start
JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")
KEPT = ("value", "keep", "cursor", "transcribe")
TRANSLATED = ("text", "name")


def middle(box):
    x, y, w, h = box
    return x + w / 2, y + h / 2


def within(point, rect):
    return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]


def ink(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)]


def japanese(text):
    return bool(JAPANESE.search(text or ""))


def piece(line, chars, index):
    """A line made of some of its characters: its box their extent, its text theirs (every
    reader's: the others read the whole line, which held the part left as drawn)."""
    boxes = [c["box"] for c in chars]
    x0, y0, x1, y1 = ink(boxes)
    text = "".join(c["char"] for c in chars)
    return dict(line, index=index, box=[x0, y0, x1 - x0, y1 - y0], chars=list(chars), meiki=text,
                paddle=text, vision=text, cut_from=line["index"])


SOFT = "ー・"         # marks a reader reads anywhere: alone, never a confirmation


def japanese_runs(chars, keep):
    """The runs of consecutive Japanese characters among the indices `keep` (in the line's order)."""
    out, cur = [], []
    for k, c in enumerate(chars):
        if k in keep and japanese(c["char"]):
            cur.append(k)
        else:
            if cur:
                out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


GUARDS = ("meiki", "paddle")
GUARD = "meiki"   # what says Japanese is read under a kept place (measured on the corpus)


def agreed(text, line):
    """Whether Japanese MeikiOCR read (`text`, part of `line`) is Japanese read under a kept place.
    GUARD "meiki" (the default): always (MeikiOCR's reading alone, as the `left` check reads it).
    GUARD "paddle": unless PaddleOCR read the same line and found no Japanese in it at all: a pad
    input or an icon MeikiOCR reads as kana (Guilty Gear's arrows as メング) PaddleOCR reads as
    figures and signs (144+A), and stays as drawn; measured, it keeps Guilty Gear's inputs but
    leaves more lines the `left` check counts (kana grids, icons MeikiOCR reads as kanji)."""
    core = "".join(c for c in text if japanese(c))
    if not core or core.strip(SOFT) == "":
        return False
    if GUARD == "meiki":
        return True
    other = (line.get("paddle") or "").strip()
    return not other or japanese(other)


# ---- stage 5: what is content --------------------------------------------------
#
# The owner's line: whatever is not in the player's alphabet is translated, in its room and with no
# added emphasis; a Latin game word is better translated (left as drawn, a minor fault); Latin
# names, copyright lines, stats and figures are kept; text in the scenery is translated discreetly;
# the kana grid of a name-entry screen is transcribed (KA, KI, KU); what only looks like letters is
# not text. Measured against the owner's verdicts (the rule
# asked of Sonnet whether Latin letters are a word or a name): only MeikiOCR and PaddleOCR are read,
# never Apple Vision (a Mac only).

CONTENT = True    # stage 5 decides each line and piece of a document's screen (False: the two guards)
ANSWERS = ("translate", "translate_discreetly", "keep", "not_text", "transcribe")
WRITTEN = ("translate", "translate_discreetly")      # the answers that are erased and written over
CONTENT_READERS = ("meiki", "paddle")
# Kana and kanji; a prolonged-sound mark or a middle dot does not count (the measure's own test).
CONTENT_JAPANESE = re.compile(r"[぀-ゟ゠-ヺヽ-ヿ㐀-鿿々〆]")
# Figures, Latin letters, punctuation and the signs games draw beside them (no kana, no kanji).
SIMPLE = re.compile(r"^[0-9A-Za-z０-９Ａ-Ｚａ-ｚ\s\.,:;!?/\-+%#*'\"()\[\]<>=_&@©×・ー…~〜：／％＋－＊]+$")
LATIN_RUN = re.compile(r"[A-Za-z]{4,}")
# The document's word for a place: a cell's role, a mark's class (a window's own word is translate).
CELL_WORDS = {"text": "translate", "name": "translate", "value": "keep", "keep": "keep", "cursor": "not_text",
              "transcribe": "transcribe"}
# The rule's question (regions_taught.MARKUP_RULE) says what Latin letters are by the place's
# class: a name or an abbreviation is kept (keep, value), a word is text. Its keep and not text
# stand for Sonnet's Latin answer; its text leaves the readings to tell a word from a figure.
RULE_LATIN = {"keep": ("keep", "Latin letters in a place the rule's question keeps"),
              "transcribe": ("keep", "Latin letters in a place the rule's question transcribes"),
              "not_text": ("not_text", "Latin letters the rule's question calls not text")}
MARK_WORDS = {"label_keep": "keep", "not_text": "not_text", "background_text": "background"}
# Sonnet's answer on Latin letters (the document's `latin` places, screendoc.LATIN; "japanese" and
# "not_text" are what the measure's question could answer too: kana the readers took for Latin, a
# pattern).
LATIN_ANSWERS = {"word": ("translate", "Latin letters Sonnet calls a word"),
                 "japanese": ("translate", "Latin letters Sonnet calls misread Japanese"),
                 "name": ("keep", "Latin letters Sonnet calls a name"),
                 "code": ("keep", "Latin letters Sonnet calls a code or a figure"),
                 "not_text": ("not_text", "Latin letters Sonnet calls not text")}
# The kana table in its order, rows of five (や and わ rows short): a name-entry grid draws it so.
GOJUON = ["アイウエオ", "カキクケコ", "サシスセソ", "タチツテト", "ナニヌネノ", "ハヒフヘホ", "マミムメモ",
          "ヤユヨ", "ラリルレロ", "ワヲン", "ガギグゲゴ", "ザジズゼゾ", "ダヂヅデド", "バビブベボ", "パピプペポ"]
PLAIN = 10        # the rows of the plain table (ア to ワ); the voiced rows after it
_AT = {ch: (r, c) for r, row in enumerate(GOJUON) for c, ch in enumerate(row)}


def content_japanese(text):
    return bool(CONTENT_JAPANESE.search(text or ""))


def simple(text):
    """Only figures, Latin letters and punctuation, with at least one figure or letter."""
    text = (text or "").strip()
    return bool(text) and bool(SIMPLE.match(text)) and bool(re.search(r"[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]", text))


def latin_word(text):
    """A Latin word of four letters or more (START, MENU): at least three different letters and a
    vowel (a wall's pattern read IIIL is none), and letters at least as many as figures (a label
    with its figure, PLAY 000:11:26, is a figure)."""
    text = text or ""
    if len(re.findall(r"[A-Za-z]", text)) < len(re.findall(r"[0-9]", text)):
        return False
    return any(len(set(run.lower())) >= 3 and re.search(r"[aeiouAEIOU]", run) for run in LATIN_RUN.findall(text))


def kana_grid(text):
    """Whether a reading is a run of the kana table as a name-entry grid draws it (らりるれろ,
    サタナハマヤラ): kana only, two or more, and at least half of the neighbouring pairs next to each
    other in the table, along a row or down a column (a reader's slip, ナニスネノ, still counts)."""
    kana = [chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in re.sub(r"\s", "", text or "")]
    if len(kana) < 2 or not all("゠" <= ch <= "ヿ" for ch in kana):
        return False
    pairs = list(zip(kana, kana[1:]))

    def near(a, b):
        if a not in _AT or b not in _AT:
            return False
        (ra, ca), (rb, cb) = _AT[a], _AT[b]
        # Down a column only within the plain table (its first ten rows): the voiced rows follow
        # their own order, and ン above グ is no column.
        return (ra == rb and cb == ca + 1) or (ca == cb and rb == ra + 1 and rb < PLAIN)
    return 2 * sum(near(a, b) for a, b in pairs) >= len(pairs)


# ---- the transcription: kana given their reading (a name-entry grid, the name being typed) ----
# Katakana to their reading (Hepburn, capitals, as a grid's cells are drawn: KA, SHI, TSU).
# Hiragana are read as their katakana; the small kana combine with the one before them (キャ KYA,
# small ッ doubles the next consonant); the long mark repeats the last vowel; a dakuten or
# handakuten drawn apart (゛゜) voices the kana before it.
_ROWS = {"アイウエオ": "A I U E O", "カキクケコ": "KA KI KU KE KO", "サシスセソ": "SA SHI SU SE SO",
         "タチツテト": "TA CHI TSU TE TO", "ナニヌネノ": "NA NI NU NE NO", "ハヒフヘホ": "HA HI FU HE HO",
         "マミムメモ": "MA MI MU ME MO", "ヤユヨ": "YA YU YO", "ラリルレロ": "RA RI RU RE RO",
         "ワヰヱヲン": "WA I E O N", "ガギグゲゴ": "GA GI GU GE GO", "ザジズゼゾ": "ZA JI ZU ZE ZO",
         "ダヂヅデド": "DA JI ZU DE DO", "バビブベボ": "BA BI BU BE BO", "パピプペポ": "PA PI PU PE PO",
         "ヴ": "VU"}
KANA = {k: r for row, rs in _ROWS.items() for k, r in zip(row, rs.split())}
SMALL = {"ァ": "A", "ィ": "I", "ゥ": "U", "ェ": "E", "ォ": "O", "ャ": "YA", "ュ": "YU", "ョ": "YO", "ヮ": "WA",
         "ヵ": "KA", "ヶ": "KE"}
VOICED = {"カ": "ガ", "キ": "ギ", "ク": "グ", "ケ": "ゲ", "コ": "ゴ", "サ": "ザ", "シ": "ジ", "ス": "ズ", "セ": "ゼ",
          "ソ": "ゾ", "タ": "ダ", "チ": "ヂ", "ツ": "ヅ", "テ": "デ", "ト": "ド", "ハ": "バ", "ヒ": "ビ", "フ": "ブ",
          "ヘ": "ベ", "ホ": "ボ", "ウ": "ヴ"}
HALF = {"ハ": "パ", "ヒ": "ピ", "フ": "プ", "ヘ": "ペ", "ホ": "ポ"}
LONG = "ーｰ−—―-~〜"


def katakana(ch):
    return chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch


def transcription(text):
    """The reading of a run of kana, in capitals (カキクケコ: KAKIKUKEKO; マハハ: MAHAHA; キャ: KYA,
    シャ: SHA, ジュ: JU; ッテ: TTE; ラー: RAA; ガ or カ゛: GA), or None when nothing in it is a kana
    (a blank cell, a figure). What is not a kana (a figure, a Latin letter, a mark) is kept as it
    is; spaces are dropped."""
    out, pending_small_tsu, any_kana = [], False, False
    for ch in (katakana(c) for c in re.sub(r"\s", "", text or "")):
        if ch in "゛ﾞ" and out and out[-1][0] in VOICED:
            k = VOICED[out[-1][0]]
            out[-1] = (k, KANA[k])
            continue
        if ch in "゜ﾟ" and out and out[-1][0] in HALF:
            k = HALF[out[-1][0]]
            out[-1] = (k, KANA[k])
            continue
        if ch in SMALL and out and out[-1][1] and out[-1][0] in KANA:
            prev, read = out[-1]
            small = SMALL[ch]
            if small.startswith("Y") and read.endswith("I") and len(read) > 1:
                stem = read[:-1]
                # シャ SHA, チャ CHA, ジャ JA: the Y goes after SH, CH and J.
                read = (stem + small[1:]) if stem in ("SH", "CH", "J") else stem + small
            elif not small.startswith("Y"):
                # ファ FA, ティ TI, ウェ WE: the small vowel replaces the kana's own.
                read = (read[:-1] if len(read) > 1 else ("W" if read == "U" else read)) + small
            else:
                read = read + small
            out[-1] = (prev + ch, read)
            any_kana = True
            continue
        if ch in SMALL:  # a small kana alone (a grid's own cell): its plain reading
            out.append((ch, SMALL[ch]))
            any_kana = True
            continue
        if ch in "ッ":
            pending_small_tsu, any_kana = True, True
            continue
        if ch in LONG and out and out[-1][1]:
            out.append((ch, out[-1][1][-1] if out[-1][1][-1] in "AIUEO" else "-"))
            continue
        if ch in KANA:
            read = KANA[ch]
            if pending_small_tsu:
                read = ("T" if read.startswith("CH") else read[0]) + read if read[0] not in "AIUEON" else read
                pending_small_tsu = False
            out.append((ch, read))
            any_kana = True
            continue
        out.append((ch, ch.upper() if ch.isascii() else ""))
    if pending_small_tsu:
        out.append(("ッ", "TSU"))  # a small tsu last (a cry cut short) or alone in a grid's cell
    return "".join(r for _, r in out) if any_kana else None


SPACED = 1.25  # kana this many glyph heights apart, start to start: a grid's columns, not one word


def transcribed_runs(chars):
    """A line's characters cut into what is written apart: a grid row (kana spaced like columns)
    one cell per kana; kana drawn side by side (a name typed, a grid whose rows are packed words of
    five) one run; blanks and what has no
    reading left out. [(chars, reading)]."""
    # A reader's boxes may cover a glyph and the gap after it, or slip by a few pixels: the row's
    # median pitch (start to start) against the glyphs' height (a kana is about square) tells a
    # grid's columns (every kana its own cell); else the line is cut only where two kana lie far
    # apart (a name typed beside a label).
    starts = [c["box"][0] for c in chars]
    height = float(np.median([c["box"][3] for c in chars])) if chars else 1.0
    pitches = [b - a for a, b in zip(starts, starts[1:])]
    grid = bool(pitches) and float(np.median(pitches)) > SPACED * max(height, 1.0)
    runs_, cur = [], []
    for c in chars:
        if cur and (grid or c["box"][0] - cur[-1]["box"][0] > SPACED * max(cur[-1]["box"][3], c["box"][3], 1)):
            runs_.append(cur)
            cur = []
        cur.append(c)
    if cur:
        runs_.append(cur)
    out = []
    for r in runs_:
        reading = transcription("".join(c["char"] for c in r))
        if reading:
            out.append((r, reading))
    return out


NAME_WHY = "a character's name: to the translator as a name"
ENTRY_KANA = 4  # kana in a line that reads as a run of the kana table: the screen is an entry grid


def entry_screen(readings):
    """Whether a screen shows a name-entry or password grid: one of its lines (any reader's
    reading) is a run of the kana table of ENTRY_KANA kana or more (kana_grid)."""
    for t in readings:
        kana = [ch for ch in re.sub(r"\s", "", t or "") if "゠" <= katakana(ch) <= "ヿ"]
        if len(kana) >= ENTRY_KANA and kana_grid(t):
            return True
    return False


def content(element):
    """Stage 5 for one element (a line read, or a piece of one cut at a kept place's edge, or a kept
    place): (one of ANSWERS, the reason). `element`:

    - `readings`: {"meiki": text, "paddle": text} (other readers are not read; "paddle" None: not
      run, as in the memory's lookup);
    - `piece`: True for a piece of a line (only MeikiOCR's reading is the piece's own: the other
      readers read the whole line);
    - `word`: the document's word for the element's place (`word_at`: translate, keep, not_text,
      background, transcribe, or None where the document says nothing);
    - `latin`: Sonnet's answer on the Latin letters there (word, name, code, not_text, japanese),
      or None;
    - `rule`: True when the document answers the question that carries the owner's rule
      (regions_taught.MARKUP_RULE): its word on Latin letters then stands for `latin`;
    - `entry`: True when the screen shows a kana grid (`entry_screen`): Sonnet's transcribe is
      then the grid or the name typed; elsewhere it is a character's name, translated as a name
      (NAME_WHY);
    - `cell`: the role of the document's cell there (`name` under the rule's question, v5, is a
      character's name).

    The branches, in order: figures and Latin letters read by two readers (or by the only reader,
    with no Japanese seen) take Sonnet's Latin answer (a word and misread Japanese translated, a
    name and a code kept; under the rule's question its keep or not text), else a Latin word is translated (discreetly in the scenery) and the rest
    kept; a kana-table run in a place Sonnet keeps is a name-entry grid, transcribed, as is
    Japanese where Sonnet says transcribe on a screen with a kana grid (elsewhere it is a
    character's name, translated as a name); then the
    document's word as it is (translate needs a reader seeing Japanese; background is translated
    discreetly); where the document is silent, Japanese seen by both readers is translated."""
    rd = element.get("readings") or {}
    read = own_readings(element)
    seeing = sum(content_japanese(t) for t in read.values())
    word, latin = element.get("word"), element.get("latin")
    if latin_class(element):
        if not latin and element.get("rule") and word in RULE_LATIN:
            return RULE_LATIN[word]
        if latin:
            return LATIN_ANSWERS.get(latin, ("keep", f"Latin letters, Sonnet's answer {latin!r} not known: kept"))
        if any(latin_word(t) for t in read.values()) or latin_word(rd.get("meiki")):
            if word == "background":
                return "translate_discreetly", "a Latin word in the scenery"
            return "translate", "a Latin word"
        return "keep", "figures or Latin letters"
    if word == "keep" and any(kana_grid(t) for t in read.values()):
        return "transcribe", "a run of the kana table Sonnet keeps: a name-entry grid"
    if word == "transcribe":
        if not seeing:
            return "keep", "Sonnet says transcribe, no reader sees Japanese"
        if element.get("entry"):
            return "transcribe", "Sonnet says transcribe on a screen with a kana grid"
        # The owner's rule: a character's name outside an entry grid goes to the translator as a
        # name (its consecrated form for the game, else a readable transcription).
        return "translate", NAME_WHY
    if word == "translate":
        if seeing and element.get("rule") and element.get("cell") == "name":
            # The rule's question's name cell (v5): a character's name, to the translator; on a
            # screen with a kana grid it is the name being chosen, transcribed as the rule says.
            if element.get("entry"):
                return "transcribe", "a name on a screen with a kana grid: the name being chosen"
            return "translate", NAME_WHY
        if seeing:
            return "translate", "Sonnet says translate, Japanese seen"
        return "keep", "Sonnet says translate, no reader sees Japanese"
    if word == "background":
        return "translate_discreetly", "Sonnet says background"
    if word in ("keep", "not_text"):
        return word, f"Sonnet says {word.replace('_', ' ')}"
    if seeing >= 2:
        return "translate", "Sonnet silent, both readers see Japanese"
    if rd.get("paddle") is None and not element.get("piece") and seeing:
        # The memory's lookup reads with MeikiOCR alone: it must group at least what the full
        # reading will, or it could serve a screen with a line missing.
        return "translate", "Sonnet silent, MeikiOCR alone read (the other reader not run)"
    return "keep", "Sonnet silent, Japanese not seen by both readers"


def own_readings(element):
    """{reader: text} of the readers that read the element itself (a piece: MeikiOCR only)."""
    rd = element.get("readings") or {}
    rs = {"meiki": rd.get("meiki") or ""} if element.get("piece") else {r: rd.get(r) or "" for r in CONTENT_READERS}
    return {r: t for r, t in rs.items() if t.strip()}


def latin_class(element):
    """Figures and Latin letters read by both readers, or by the only one that read, with no
    Japanese seen: the elements Sonnet's word on Latin letters decides."""
    read = own_readings(element)
    simple_by = sum(simple(t) for t in read.values())
    seeing = sum(content_japanese(t) for t in read.values())
    return simple_by >= 2 or (simple_by >= 1 and len(read) == 1 and not seeing)


def area_of(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def places(doc):
    """The document's places with a word, smallest first (the smallest place holding a point
    speaks for it: a cell before its window, a mark inside a window before the window):
    [(rect, word, what)]."""
    out = [(list(m["rect"]), MARK_WORDS[m["cls"]], m["cls"]) for m in doc.get("marks") or [] if m.get("cls") in MARK_WORDS]
    for w in doc.get("windows") or []:
        for r in w.get("rows") or []:
            for c in r["cells"]:
                out.append((list(c["rect"]), CELL_WORDS.get(c["role"], "translate"), f"{w['role']}:{c['role']}"))
        out.append((list(w["rect"]), "translate", w["role"]))
    return sorted(out, key=lambda p: area_of(p[0]))


def word_at(placed, point):
    """(word, what) of the smallest place holding the point, or (None, None)."""
    for rect, word, what in placed:
        if within(point, rect):
            return word, what
    return None, None


def latin_at(doc, point):
    """Sonnet's answer on the Latin letters at the point (the smallest `latin` place holding it)."""
    got = sorted((l for l in doc.get("latin") or [] if within(point, l["rect"])), key=lambda l: area_of(l["rect"]))
    return got[0]["cls"] if got else None


def written(line, japanese_text):
    """Whether a line is erased and written over: stage 5's answer where it spoke, else whether
    MeikiOCR read Japanese in it (`japanese_text`)."""
    if "content" in line:
        return line["content"] in WRITTEN
    return japanese_text(line)


def marks_cut(doc):
    """The marks a line is cut at: all but the scenery's (background text is text, around it)."""
    return [m["rect"] for m in doc.get("marks") or [] if m.get("cls") != "background_text"]


def int_box(chars_):
    x0, y0, x1, y1 = ink([c["box"] for c in chars_])
    return [int(x0), int(y0), int(round(x1 - x0)), int(round(y1 - y0))]


LATIN_ASK = None  # (frame, runs) -> answers: Sonnet asked about the Latin runs (latinask.Asker), or None


def decided(doc, lines, kept_rects, mark_rects, next_index, left, kept_boxes, stats, ask_latin=None):
    """Stage 5 over a document's screen: each line cut where its characters (by their middle) go
    in or out of a kept cell or a mark, every line and piece then judged by `content`, its answer
    and reason kept on it (`content`, `content_by`); what is not written goes to `left`, and the
    boxes of the pieces left beside a written one to `kept_boxes` (put back after the erasing).
    `ask_latin(runs)`: Sonnet's word on the Latin runs the document says nothing of, asked once
    for the screen (latinask). Returns (the lines and pieces, the next free index)."""
    placed = places(doc)
    kept = list(kept_rects) + list(mark_rects)
    entry = entry_screen(t for l in lines for t in (l.get("meiki"), l.get("paddle")))
    said, touched, out = {}, set(), []
    items = []   # (line or piece, is a piece, the element stage 5 judges)

    def element_of(l, is_piece):
        p = middle(l["box"])
        return {"readings": {"meiki": l.get("meiki"), "paddle": None if l.get("others_unread") else l.get("paddle")},
                "piece": is_piece,
                "word": word_at(placed, p)[0], "latin": latin_at(doc, p), "rule": doc.get("question") == "rule",
                "entry": entry, "cell": (word_at(placed, p)[1] or "").rsplit(":", 1)[-1]}

    def judge(l, e):
        p = middle(l["box"])
        answer, why = content(e)
        l["content"], l["content_by"] = answer, why
        if why == NAME_WHY:
            l["content_name"] = True
        said[answer] = said.get(answer, 0) + 1
        if answer in WRITTEN:
            k = next((k for k, r in enumerate(kept) if within(p, r)), None)
            if k is not None:
                touched.add(k)
        else:
            left.add(l["index"])
        return l

    for l in lines:
        chars = l.get("chars") or []
        sig = [next((k for k, r in enumerate(kept) if within(middle(c["box"]), r)), None) for c in chars]
        parts = []
        for c, s in zip(chars, sig):
            if parts and parts[-1][0] == s:
                parts[-1][1].append(c)
            else:
                parts.append((s, [c]))
        if len(parts) <= 1:
            items.append([(l, element_of(l, False))])
            continue
        stats["cut"] += 1
        mine = []
        for j, (_, part) in enumerate(parts):
            if j:
                index, next_index = next_index, next_index + 1
            else:
                index = l["index"]
            p_ = piece(l, part, index)
            mine.append((p_, element_of(p_, True)))
        items.append(mine)
    if ask_latin is not None and not any(l.get("others_unread") for l in lines):  # not on the memory's lookup
        asked = [(l, e) for group in items for l, e in group if not e["latin"] and latin_class(e)]
        if asked:
            runs = [{"rect": [l["box"][0], l["box"][1], l["box"][0] + l["box"][2], l["box"][1] + l["box"][3]],
                     "text": max(own_readings(e).values(), key=len)} for l, e in asked]
            for (_, e), a in zip(asked, ask_latin(runs)):
                e["latin"] = a
            stats["latin_asked"] = len(asked)
    for group in items:
        mine = [judge(l, e) for l, e in group]
        if len(mine) > 1 and any(m["content"] in WRITTEN for m in mine):
            kept_boxes += [int_box(m["chars"]) for m in mine if m["content"] not in WRITTEN]
        out += mine
    stats["content"] = said
    stats["keep_refused"] = sum(1 for k in touched if k < len(kept_rects))
    stats["marks_refused"] = sum(1 for k in touched if k >= len(kept_rects))
    return out, next_index


def runs(chars, keep):
    """The runs of consecutive characters not in `keep` (indices into chars)."""
    out, cur = [], []
    for k, c in enumerate(chars):
        if k in keep:
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(c)
    if cur:
        out.append(cur)
    return out


# ---- known kinds: the kept rows laid over this frame's lines ------------------------------------

def pattern(window):
    """(row height, [(x0, x1, role) the columns relative to the window's left]) of a window's rows."""
    rows = window.get("rows") or []
    if not rows:
        return None
    wx = window["rect"][0]
    widest = max(rows, key=lambda r: len(r["cells"]))
    heights = sorted(r["rect"][3] - r["rect"][1] for r in rows)
    cols = [(c["rect"][0] - wx, c["rect"][2] - wx, c["role"]) for c in widest["cells"]]
    return heights[len(heights) // 2], cols


def relaid(window, lines):
    """The window's rows laid over the lines (each [index, box]) whose middle lies in it: one row
    from the top of each line not yet in a row, the pattern's height tall, its columns across."""
    p = pattern(window)
    if p is None:
        return window
    height, cols = p
    x0, y0, x1, y1 = window["rect"]
    mine = sorted((l for l in lines if within(middle(l["box"]), window["rect"])), key=lambda l: l["box"][1])
    rows, taken = [], set()
    for l in mine:
        if l["index"] in taken:
            continue
        top = l["box"][1]
        bottom = min(y1, top + max(height, l["box"][3]))
        for o in mine:
            if top <= middle(o["box"])[1] < bottom:
                taken.add(o["index"])
        cells = [{"rect": [max(x0, x0 + a), top, min(x1, x0 + b), bottom], "role": role} for a, b, role in cols
                 if min(x1, x0 + b) > max(x0, x0 + a)]
        if cells:
            rows.append({"rect": [x0, top, x1, bottom], "cells": cells})
    out = {k: v for k, v in window.items() if k not in ("rows", "text")}
    if rows:
        out["rows"] = rows
    return out


# ---- the hook --------------------------------------------------------------------------------------

def resolve(doc, lines):
    """The document's windows with their class decided (a window whose `more` says `kind_from:
    lines` takes its class from its lines) and known kinds' rows laid over the lines."""
    out = []
    for w in json.loads(json.dumps(doc["windows"])):  # a copy: the provider's document is not changed
        more = w.get("more") or {}
        if more.get("kind_from") == "lines":
            boxes = [l["box"] for l in lines if within(middle(l["box"]), w["rect"])]
            if boxes:
                w = dict(w, role=R.kind_from_lines(boxes, w["rect"]))
        if more.get("relay"):
            w = relaid(w, lines)
        out.append(w)
    return out


def prepare(doc, lines, japanese_text=None, ask_latin=None):
    """(the indices of the lines left as drawn, the lines to group (cut ones replaced by their
    pieces, new pieces appended), windows for templates.apply, stats, the boxes [x, y, w, h] of
    what is left as drawn inside lines that are cut or kept whole, which the erasing puts back).
    `lines`: the screen's lines read ([{index, box, chars, meiki, ...}]), not changed."""
    stats = {"kept_cells": 0, "keep_refused": 0, "cut": 0, "split": 0, "marks_refused": 0,
             "cells": 0, "missed_rows": 0, "list_rows": 0, "geometry_list": 0}
    windows = resolve(doc, lines)
    out_lines = [dict(l) for l in lines]
    next_index = max([l["index"] for l in lines] + [-1]) + 1
    left = set()

    def in_window(l, w):
        return within(middle(l["box"]), w["rect"])

    # The kept cells and the marks (guard 2: honoured only where no Japanese is read under them).
    kept_rects = [c["rect"] for w in windows for r in w.get("rows") or [] for c in r["cells"] if c["role"] in KEPT]
    marks = [m["rect"] for m in doc.get("marks") or []]
    refused = set()
    kept_boxes = []

    def box_of(chars_):
        x0, y0, x1, y1 = ink([c["box"] for c in chars_])
        return [int(x0), int(y0), int(round(x1 - x0)), int(round(y1 - y0))]

    def place(point):
        """('cell', k) or ('mark', k) the point lies in, or None."""
        k = next((k for k, r in enumerate(kept_rects) if within(point, r)), None)
        if k is not None:
            return ("cell", k)
        k = next((k for k, r in enumerate(marks) if within(point, r)), None)
        return ("mark", k) if k is not None else None

    cut_lines = []
    if CONTENT and japanese_text is not None:
        cut_lines, next_index = decided(doc, out_lines, kept_rects, marks_cut(doc), next_index, left, kept_boxes, stats,
                                        ask_latin)
        out_lines = []
    # Guard 1: lines cut at a kept place's edge; a line wholly kept is left as drawn.
    for l in out_lines:
        chars = l.get("chars") or []
        if not chars:  # a line with no characters placed: by its middle, whole
            where = place(middle(l["box"]))
            if where is not None:
                if agreed(l.get("meiki") or "", l):
                    refused.add(where)
                else:
                    left.add(l["index"])
            cut_lines.append(l)
            continue
        where = [place(middle(c["box"])) for c in chars]
        keep = {k for k, w in enumerate(where) if w is not None}
        # Guard 2: Japanese a second reader read too stays text, whatever the model said.
        for run in japanese_runs(chars, keep):
            if agreed("".join(chars[k]["char"] for k in run), l):
                keep -= set(run)
                refused |= {where[k] for k in run}
        if not keep:
            cut_lines.append(l)
            continue
        parts = runs(chars, keep)
        kept_boxes += [box_of(r) for r in runs(chars, set(range(len(chars))) - keep)]
        if not parts:
            left.add(l["index"])
            cut_lines.append(l)
            continue
        stats["cut"] += 1
        cut_lines.append(piece(l, parts[0], l["index"]))
        for p in parts[1:]:
            cut_lines.append(piece(l, p, next_index))
            next_index += 1
    if refused or not (CONTENT and japanese_text is not None):
        stats["keep_refused"] = sum(1 for w in refused if w[0] == "cell")
        stats["marks_refused"] = sum(1 for w in refused if w[0] == "mark")
    stats["kept_cells"] = len(kept_rects) - stats["keep_refused"]

    # A line across two text cells of a row: one piece per cell.
    final = []
    for l in cut_lines:
        chars = l.get("chars") or []
        if l["index"] in left or len(chars) < 2:
            final.append(l)
            continue
        cells = [c for w in windows if in_window(l, w) for r in w.get("rows") or [] for c in r["cells"]
                 if c["role"] in TRANSLATED and r["rect"][1] <= middle(l["box"])[1] < r["rect"][3]]
        owner = [next((j for j, c in enumerate(cells) if c["rect"][0] <= middle(ch["box"])[0] < c["rect"][2]), None)
                 for ch in chars]
        if len({o for o in owner if o is not None}) < 2:
            final.append(l)
            continue
        stats["split"] += 1
        groups, cur, at = [], [], owner[0]
        for ch, o in zip(chars, owner):
            if o is not None and at is not None and o != at and cur:
                groups.append(cur)
                cur = []
            if o is not None:
                at = o
            cur.append(ch)
        groups.append(cur)
        final.append(piece(l, groups[0], l["index"]))
        for g in groups[1:]:
            final.append(piece(l, g, next_index))
            next_index += 1

    # One line read twice (the same box, two readings of one ink): the first one is the line.
    seen_boxes = {}
    for l in final:
        b = tuple(int(v) for v in l["box"])
        if b in seen_boxes and l["index"] not in left:
            left.add(l["index"])
            stats["twins"] = stats.get("twins", 0) + 1
        seen_boxes.setdefault(b, l["index"])
    usable = [l for l in final if l["index"] not in left and (japanese_text is None or written(l, japanese_text))]
    made = []
    for w in sorted(windows, key=lambda w: (w["rect"][2] - w["rect"][0]) * (w["rect"][3] - w["rect"][1])):
        mine = [l for l in usable if in_window(l, w) and not any(l["index"] in s.get("only", ()) for m in made
                                                                    for s in m["slots"])]
        if not mine:
            continue
        rows = w.get("rows") or []
        if rows or w["role"] == "menu_list":
            got = cell_window(w, mine, stats)
        else:
            got = text_window(w, mine)
        if got:
            for sl in got["slots"]:
                sl["doc"] = about(w)
            made.append(got)
    return left, final, made, stats, kept_boxes


def about(w):
    """What the writer's window style needs of a document's window ("Step
    3"): its id, role and rectangle, the kind it is a window of and the style kept with it (a known
    kind's, regions_taught.kind_doc), and its links."""
    more = w.get("more") or {}
    out = {"id": w["id"], "role": w["role"], "rect": [int(round(v)) for v in w["rect"]]}
    if more.get("kind"):
        out["kind"] = more["kind"]
    if isinstance(more.get("style"), dict):
        out["kept"] = dict(more["style"])
    out.update({k: w[k] for k in ("for", "of") if w.get(k)})
    return out


def text_window(w, mine):
    """Running text (or a window with nothing said inside): one block, as version 1 has it."""
    region = R.region(w["rect"], w["role"], w["framed"], w["confidence"], w["source"])
    got = R.windows_for([region], [{"index": l["index"], "box": l["box"]} for l in mine], prefix="doc")
    if not got:
        return None
    got[0]["slots"][0]["only"] = [l["index"] for l in mine]
    return got[0]


def cell_window(w, mine, stats):
    """A window with rows (or a list window): one slot per text or name cell, per line in no cell,
    and per line of a cell holding a list."""
    x0, y0, x1, y1 = (int(round(v)) for v in w["rect"])
    items = []          # (lines, cell rect or None, role)
    taken = set()
    for r in w.get("rows") or []:
        for c in r["cells"]:
            if c["role"] not in TRANSLATED:
                continue
            ls = [l for l in mine if l["index"] not in taken and within(middle(l["box"]), c["rect"])]
            if not ls:
                continue
            taken |= {l["index"] for l in ls}
            boxes = [l["box"] for l in ls]
            if len(ls) >= 3 and R.kind_from_lines(boxes, c["rect"]) == "menu_list":
                stats["geometry_list"] += 1
                items += [([l], None, c["role"]) for l in ls]
            else:
                items.append((ls, list(c["rect"]), c["role"]))
                stats["cells"] += 1
    rest = [l for l in mine if l["index"] not in taken]
    if rest:
        stats["missed_rows" if w.get("rows") else "list_rows"] += len(rest)
        twins = {}  # one line read twice (the same box): one item
        for l in rest:
            twins.setdefault(tuple(int(v) for v in l["box"]), []).append(l)
        items += [(ls, None, "text") for ls in twins.values()]
    if not items:
        return None
    # Where each column starts (cells and lines), for the room of the one to its left.
    starts = sorted({c["rect"][0] for r in w.get("rows") or [] for c in r["cells"]} | {l["box"][0] for l in mine})
    lx0 = min(l["box"][0] for l in mine)
    inner = max(max(l["box"][0] + l["box"][2] for l in mine), x1 - (lx0 - x0)) if w.get("framed") else x1
    # One glyph height for the whole list: its lines' median (each item in the same font to begin
    # with); and its rows' pitch, the commonest step from an item's top to the next one's below it in
    # its column, which the writer keeps (a font whose lines fit it, as for a slot learnt from its box).
    heights = sorted(l["box"][3] for l in mine)
    glyph = heights[len(heights) // 2]
    tops = [(min(l["box"][0] for l in ls), min(l["box"][1] for l in ls)) for ls, _, _ in items]
    steps = sorted(b[1] - a[1] for a in tops for b in tops
                   if abs(a[0] - b[0]) <= glyph and b[1] - a[1] > glyph / 2
                   and not any(abs(c[0] - a[0]) <= glyph and a[1] < c[1] < b[1] for c in tops))
    pitch = steps[len(steps) // 2] if steps else None
    slots = []
    for k, (ls, cell, role) in enumerate(sorted(items, key=lambda it: (min(l["box"][1] for l in it[0]),
                                                                       min(l["box"][0] for l in it[0])))):
        ix0, iy0, ix1, iy1 = ink([l["box"] for l in ls])
        end = max(ix1, cell[2] if cell else ix1)
        ahead = [s for s in starts if s >= end - 1 and s > ix0]
        right = max(ix1, min(ahead) - GAP if ahead else inner)
        top, bottom = (min(iy0, cell[1]), max(iy1, cell[3])) if cell else (iy0, iy1)
        rect = [ix0, top, max(right, ix1), bottom]
        slots.append({"name": f"cell{k}", "role": "text", "rect": rect, "anchors": [], "by": "start",
                      "source": w["source"], "align": "left", "align_by": "document", "rect_by": "document",
                      "lines": len({round(l["box"][1]) for l in ls}), "glyph": glyph, **({"pitch": pitch} if pitch else {}),
                      "variants": [], "rhythm": None, "only": [l["index"] for l in ls], "cell": role,
                      "ink": [iy0, iy1]})
    # Rooms one above the other in a column do not overlap: they meet halfway between the two inks.
    for a in slots:
        for b in slots:
            ra, rb = a["rect"], b["rect"]
            if a is b or min(ra[2], rb[2]) <= max(ra[0], rb[0]) or a["ink"][0] > b["ink"][0]:
                continue
            if rb[1] < ra[3]:  # b lies below a (its ink starts lower) and the rooms meet
                cut = max(a["ink"][1], min(b["ink"][0], (a["ink"][1] + b["ink"][0]) / 2))
                ra[3], rb[1] = min(ra[3], round(cut)), max(rb[1], round(cut))
    for sl in slots:
        del sl["ink"]
    name = f"doc:{w['role']}@{x0},{y0},{x1},{y1}"
    return {"name": name, "role": R.PRODUCT[w["role"]], "z": 100, "box": "hand", "frame": [x0, y0, x1, y1],
            "framed": bool(w.get("framed")), "source": w["source"], "auto": True, "cells": True, "slots": slots}


# ---- one style a window ("Step 3") ------------------------------------------

TOUCH = 3          # pixels within which two windows' edges touch (a plate on its box, a submenu on its menu)
FOLLOWERS = ("menu_list", "panel")   # windows that may belong to a menu opened beside or over them


def touching(a, b, by=TOUCH):
    """Whether two rectangles (x0, y0, x1, y1) overlap or come within `by` pixels of each other."""
    return a[0] - by < b[2] and b[0] - by < a[2] and a[1] - by < b[3] and b[1] - by < a[3]


def area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def leader(doc, others):
    """The window (one of `others`, the screen's document windows that hold blocks) whose font
    `doc` takes, by geometry, or None: a name plate takes its dialogue's (the one the document
    links it to with `for`, else a dialogue box it touches); a list or a panel takes the font of a
    larger list it is opened over or beside (a submenu, a quantity). Links a model gives are not
    trusted otherwise (step 1: 1 to 3 right of 5)."""
    rect = doc["rect"]
    if doc["role"] == "name_plate":
        said = [o for o in others if doc.get("for") and o["id"] == doc["for"] and o["role"] == "dialogue"]
        near = [o for o in others if o["role"] == "dialogue" and touching(rect, o["rect"])]
        got = said or sorted(near, key=lambda o: -area(o["rect"]))
        return got[0] if got else None
    if doc["role"] in FOLLOWERS:
        near = [o for o in others if o["role"] == "menu_list" and o["id"] != doc["id"]
                and area(o["rect"]) > area(rect) and touching(rect, o["rect"])]
        return max(near, key=lambda o: area(o["rect"])) if near else None
    return None


def bunched(steps):
    """Steps bunched within two pixels, the shortest first."""
    out = []
    for v in sorted(steps):
        if out and v - out[-1][0] <= 2:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def line_step(boxes, glyph):
    """The step between a line and the next one below it in its column (their spans across meet),
    the tightest the window holds regularly: the shortest bunch of two steps or more (Guilty Gear's
    moves: a name and its qualifier 9 pixels apart, the moves 16), else the shortest step; a step
    under SHORTEST_STEP glyphs is none (lines read over each other). None with no such step."""
    least = max(1.0, screendoc.SHORTEST_STEP * (glyph or 0))
    steps = []
    for a in boxes:
        below = [b[1] - a[1] for b in boxes if b[1] - a[1] >= least and min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0])]
        if below:
            steps.append(min(below))
    if not steps:
        return None
    groups = bunched(steps)
    regular = [g for g in groups if len(g) >= 2] or groups
    g = regular[0]
    return round(g[len(g) // 2], 1)


def styles(info, groups, measure):
    """Each block written in a document's window gets `doc_style` (the writer picks one font for
    the window from it, write.py `Writer.window_fonts`): the window's name, the family it is
    written with (`family`: the window whose font it takes, itself when none, by `leader`), the
    glyph height and line pitch measured over all the family leader's lines (`measure`:
    screendoc.measure, on the reading's boxes and the writer's glyph height without voicing marks
    drawn apart, style.glyph_body), the key a kind's style is kept under (`kind/id`, else the
    window's name) and the style a known kind keeps (`kept`). Blocks of other windows are left as
    they are; returns the windows' styles by name."""
    by_block = {g["block"]: g for g in groups}
    wins = {}
    for i in info:
        s = i.get("slot") or {}
        if not s.get("doc") or not s.get("window"):
            continue
        w = wins.setdefault(s["window"], {"doc": s["doc"], "blocks": [], "lines": []})
        w["blocks"].append(i)
        g = by_block.get(i["block"]) or {}
        mine = [{"box": r["box"], "glyph": l.get("body", l.get("glyph"))}
                for r, l in zip(g.get("readings") or [], i.get("lines") or [])]
        w["lines"] += mine
        if len(mine) >= 2:  # a block of several lines keeps their own step (a name and its qualifier)
            i["doc_step"] = line_step([l["box"] for l in mine], _median([l["glyph"] or l["box"][3] for l in mine]))
    docs = [dict(w["doc"], name=name) for name, w in wins.items()]
    for name, w in wins.items():
        style = measure({"rect": w["doc"]["rect"]}, w["lines"]) if w["lines"] else {}
        w["glyph"] = style.get("font-size")
        w["pitch"] = style.get("line-height")
        w["step"] = line_step([l["box"] for l in w["lines"]], w["glyph"])
        lead = leader(w["doc"], [d for d in docs if d["name"] != name])
        w["leader"] = lead["name"] if lead else None
    out = {}
    for name, w in wins.items():
        root, seen = name, {name}
        while wins[root]["leader"] and wins[root]["leader"] not in seen:  # never a loop
            root = wins[root]["leader"]
            seen.add(root)
        r = wins[root]
        key = f"{r['doc']['kind']}/{r['doc']['id']}" if r["doc"].get("kind") else root
        st = {"window": name, "family": root, "glyph": r["glyph"] or w["glyph"], "pitch": r["pitch"],
              "step": r["step"] or r["pitch"],
              "key": key, **({"kept": r["doc"]["kept"]} if r["doc"].get("kept") else {}),
              **({"follows": root} if root != name else {})}
        out[name] = st
        for i in w["blocks"]:
            i["doc_style"] = st
    return out


def _median(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None
