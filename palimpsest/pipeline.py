# SPDX-License-Identifier: AGPL-3.0-only
"""From a game frame to the same frame with its text translated in place.

Assembles what the spikes validated: OCR readings (MeikiOCR, PaddleOCR, Apple Vision), Claude
reading the screen and translating with the session's history and a space limit per block,
erasing (frosted glass by default, or the classic erase with LaMa for text over artwork), and
pixel-font writing.
"""

import collections
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import re
import unicodedata
from difflib import SequenceMatcher

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

from palimpsest.read import readers  # noqa: E402
from palimpsest.cells import ZERO, same_row, tables  # noqa: E402  (menus-columns)
from palimpsest.ask.common import ask, client  # noqa: E402
from palimpsest.draw.erase import cover, erase, window  # noqa: E402
from palimpsest.fidelity import added_names  # noqa: E402
from palimpsest.memory import REACH, SAME_PLACE, Lines, Memory, final as lines_final, cut, figure_boxes, figure_runs, fill, glyph, ink_sig, ink_full, ink_key, line_keys, scroll_shifts, stretched, text_ink, text_shift, video_lines  # noqa: E402
from palimpsest.draw.style import marked, plain  # noqa: E402
from palimpsest.ask.translate import HISTORY, SYSTEM, blocks  # noqa: E402
from palimpsest.draw.write import LEADING, MARGIN as WRITE_MARGIN, PAD, SAME as WRITE_SAME, TALLER, Writer, joined as joined_words, words  # noqa: E402
from palimpsest.draw.scripts import Fallback, lines_joined  # noqa: E402  (erase-and-write)

from palimpsest.read.compare import norm, text_for  # noqa: E402  (ocr-bench)
from palimpsest.read.detect import detect, detect_lines  # noqa: E402  (classic-detect)
from palimpsest import frames  # noqa: E402  (prototype)
from palimpsest import games  # noqa: E402  (prototype)
from palimpsest import glossary as terms  # noqa: E402
from palimpsest import names as agreed  # noqa: E402  (the names agreed before play)
from palimpsest import polish as polishing  # noqa: E402  (the scrolling passages polished)
from palimpsest import story as stories  # noqa: E402  (the game's sheet and its story so far)
from palimpsest import seed as seeds  # noqa: E402
from palimpsest import templates  # noqa: E402
from palimpsest import boxlearn  # noqa: E402
from palimpsest import speech  # noqa: E402

# What a block of a game's layout is (templates.py), told the translator with its limits.
LAYOUT_ROLES = {
    "dialogue/speaker": "the speaker's name, in its name plate",
    "dialogue/text": "a line of dialogue, in the game's dialogue box (the same box on every screen)",
    "panel/title": "a panel's title (an item's or a person's name)",
    "panel/text": "a panel's description",
    "caption/text": "a card shown centred (a place, a date)",
    "menu/text": "menu entries, one per line",
}
# A block stage 5 says is a character's name (the owner's rule).
NAME_NOTE = ("a character's name: give the form consecrated for this game in the destination language "
             "(the glossary's, the official localisation's, else the players'), else a readable transcription")
FAMILY_MODEL = "claude-sonnet-5-5"  # links a disc game to its Western release, once per game
SHOTS = 16  # screens with text a session keeps, for the layouts page when there is no journal
from palimpsest.languages import DESTINATIONS, FONTS, families, lacking, letters, script_note, spaceless, stand_in, plain_note  # noqa: E402  (prototype)
from palimpsest import local as tier  # noqa: E402
from palimpsest.rhythm import Rhythm  # noqa: E402
from palimpsest import regions as screen_regions  # noqa: E402  (a screen's regions)
from palimpsest import regionsource  # noqa: E402  (where they come from)
from palimpsest import screendoc  # noqa: E402  (a screen's document)
from palimpsest import docgroup  # noqa: E402  (the document at stage 3)


KEEP = """
Only a logo or a stylised title drawn as artwork stays as it is: set keep to true for it and
give its text unchanged; it is not erased. So does a grid of characters to pick from (the kana,
letters or symbols of a name-entry keyboard): the player types with it, so it is kept whole,
row by row; its buttons and the question above it are translated. So does a piece of text a
window drawn over it hides in part (the end of a word sticking out from behind the window): it
is not read as a word of its own. Everything else is
translated, including text in English (menus, labels) and credits and copyright lines, with
Japanese names written in Latin letters (©藤島康介 becomes ©Kosuke Fujishima).

A character's or a place's name is written as the game's official translation or its usual
romanization writes it when it has one (the spelling of its release in Latin letters, not one
made syllable by syllable), kana for kana in Latin letters only when it has none, and the
same way every time. That holds on a name-entry screen too: a name the game offers there is
the character's; one the player typed has no official form and is written kana for kana.

Words drawn in another colour on screen (keywords) are marked in a block's coloured text as
⟦n|…⟧. Put the same marks, with the same n, around the words of your translation that render
them, so they can be drawn in that colour. The japanese field has no marks."""

# The blocks come from the lines' places alone: one text can come split over several blocks
# (narration with its lines spaced wide apart). The translator, which sees the whole screen,
# joins them in the same call.
JOIN = """

The blocks were grouped from where the lines are on screen, so one sentence or one passage may
come split over several blocks (narration with its lines spaced wide apart). When blocks read as
one text, join them: set part_of of each to the number of the first of them, and translate the
whole text once, in that first block (its japanese and translation_lines hold all of it). Its
limit is then the joined limits of all the joined blocks added up (a block's "joined" lines, at
its joined width): use that room, shortening only as much as it needs. Each other block gives
its own Japanese and no translation lines. The translation is spread over the blocks' places in order. Join only what
reads as one text: a title, a heading, a name, a menu item, a label or a sentence that stands
on its own keeps its block. A block not joined has part_of its own number. The other way, a
block may hold lines that do not read as one text (the items of a list, a menu or a shop): give
it one translation line per line then, in order, each item on its own line. And a block may hold
several texts one above the other (a title above its sentence, two speakers' lines, a label
above a message): keep them apart, with an empty string in translation_lines between two texts
and an empty line between them in japanese."""

# Menus and panels: a block laid out in cells is drawn cell by cell.
TABLE = """

A block listed with cells (a menu, a status panel, a shop's list, options side by side) is
drawn cell by cell, each translation line in its cell's place, so its columns stay where they
are. Give it exactly one translation line per cell listed, in the order listed, each the plain
translation within its cell's limit, shortened only as said below when it would run over.
No empty line and no line for anything not listed: figures are not listed and stay as drawn,
and so does a cursor."""

FIT = """

A limit in characters is the room a text has on screen. Within it, give the plain translation.
Only when it would run over, in this order: a shorter whole word or a synonym a player
understands, with the same meaning {plain}; then
an abbreviation games themselves use {abbreviations}; last,
the plain words within the smaller limit when one is given ("in a smaller font"), which are
drawn smaller. Never a word cut short or an abbreviation of your own {own},
and never a word or a name split over two lines."""

# The same "you" from screen to screen (languages.py: `address`, empty for a language with one).
ADDRESS = """

Say "you" the same way from screen to screen ({address}): the narration and the game's own
words to the player (polite Japanese: です, ます, ください) take the polite form throughout; two
characters keep the form they first used with each other."""

# The game's names and terms as chosen on earlier screens (glossary.py), given back with the
# request whenever the glossary has some on the screen; the answer lists nothing more.
NAMES = """

A glossary may come with the request: names and terms of this game as written on earlier
screens. Write each of them as given wherever it appears (in a sentence too), never another
spelling or another word."""

WHOLE = ("shorter whole words or synonyms with the same meaning; then an abbreviation games themselves use; "
         "last, the plain words within the smaller limit; never a word cut short, an abbreviation of your own "
         "or a name split")

# The game's glossary: terms listed with each answer, given back on later screens.
TERMS = """

In "terms", list the words of this screen that the game repeats from screen to screen: names of
people and places, items and weapons, spells and skills, classes, stats and their labels, menu
commands. Not sentences or common words. For each, the source text as on screen (japanese), the
translation you would write where there is room (translation), and the one abbreviation to use
wherever that does not fit, the kind games use {short}, in short ("" when the
translation is short enough everywhere). A glossary may come with the request: the terms of this
screen as chosen on earlier screens. Write each of them as given, the translation where it fits,
else its short form; never another word or another abbreviation, and list them again in terms
as given."""

TERMS_SCHEMA = {"type": "array", "items": {
    "type": "object",
    "properties": {"japanese": {"type": "string"}, "translation": {"type": "string"}, "short": {"type": "string"}},
    "required": ["japanese", "translation", "short"], "additionalProperties": False}}

FALLBACK_MODEL = "claude-sonnet-5-5"  # asked when the main model refuses
MAX_TOKENS = 3000  # an answer is under 2,000 tokens; a call that runs on (a refusal) stops here
LIMIT = "API call limit reached"  # why `run` stopped where the API would be asked, past the limit
TYPING = "still typing"  # why `run` (settle) left a screen whose text is still coming
# A run whose clock is not the game's (the seed farm plays uncapped) learns no
# rhythm: the game's pauses are measured there in frames instead.
# A taller font a window did not hold is kept dropped in the seed once this many distinct texts
# showed it (Session.proven); the texts kept as evidence, per window.
STEP_TEXTS = 2
MISSES_KEPT = 8
FREEZE_RHYTHM = bool(os.environ.get("PALIMPSEST_FREEZE_RHYTHM"))

SCHEMA = {
    "type": "object",
    "properties": {"blocks": {"type": "array", "items": {
        "type": "object",
        "properties": {"block": {"type": "integer"}, "part_of": {"type": "integer"}, "keep": {"type": "boolean"},
                       "japanese": {"type": "string"}, "speaker": {"type": "string"},
                       "translation_lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["block", "part_of", "keep", "japanese", "speaker", "translation_lines"],
        "additionalProperties": False}}},
    "required": ["blocks"], "additionalProperties": False,
}
# Without joining (Pipeline(join=False)): the answer as it was before part_of.
ALONE = {**SCHEMA, "properties": {"blocks": {"type": "array", "items": {
    **SCHEMA["properties"]["blocks"]["items"],
    "properties": {k: v for k, v in SCHEMA["properties"]["blocks"]["items"]["properties"].items() if k != "part_of"},
    "required": [k for k in SCHEMA["properties"]["blocks"]["items"]["required"] if k != "part_of"]}}}}

# For a screen with scrolling text (memory.Lines): its lines in reading order, the ones already
# known with their translation, fixed; a slot of translation for each new one.
SCROLL = """
Scrolling text: the lines listed under "Scrolling lines" belong to a text scrolling past (a
prologue, credits), in reading order, after the lines of the same passage already gone (under
"Passage so far"). A sentence may run over several lines and go on beyond the screen. Each line
gets its own slot of translation, drawn in its place and moving with it: give one in "scroll"
for every line marked new, at most {lines} lines of {chars} characters, so that the slots read
naturally one after the other, in order, each saying what its own line says as far as the
language allows. Do not end a slot with an ellipsis the Japanese does not have to show that the
sentence goes on. Lines marked known are already shown with the translation given: do not
repeat them, continue from them. A known line marked "may be revised" was translated before the
lines after it were seen: when the new lines change how it must be said (the sentence goes on,
grammar, word order), give it again in "scroll" with its new slot, changing only what must
change; otherwise leave it out. A line marked "final" is never given again. Do not put the
scrolling lines in "blocks"."""

SCROLL_SCHEMA = {
    "type": "object",
    "properties": {"blocks": SCHEMA["properties"]["blocks"], "scroll": {"type": "array", "items": {
        "type": "object",
        "properties": {"line": {"type": "integer"}, "japanese": {"type": "string"},
                       "translation_lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["line", "japanese", "translation_lines"], "additionalProperties": False}}},
    "required": ["blocks", "scroll"], "additionalProperties": False,
}
# A screen the memory knows in part (Pipeline.block_memory): the known blocks stay as translated.
KNOWN = """

Blocks marked known under "Text blocks" were translated on an earlier screen and are shown with
the translation given: do not answer for them, but keep your translation of the other blocks
consistent with them (names, terms, the sentence they continue). Answer for every other block.
A block marked known is never joined: part_of of a block you answer names a block you answer."""

# Text shown line by line (automatic mode's --added-lines): the box was translated with its first
# lines; more came since, and the whole text is asked again with the translation shown.
REVISE = """

Text shown line by line: a text box on this screen was translated when only its first lines were
there, and that translation is on screen now (under "Shown now"). More lines have appeared in it
since. Translate the whole text again, all its lines together, as one text. Keep the translation
shown word for word for the lines it covers and continue it with the new lines, unless the new
lines change how the first ones must be said (a sentence that goes on, grammar, word order): then
change only what must change."""

# The player asked for another translation of the screen shown (a chord on the
# gamepad): the translation they saw is given, and another is asked for.
DIFFER = """

Another rendering: the player saw the translation given under "Shown before" for this screen and
asked for another one. Translate the screen again, saying the same things differently: another
wording, closer to the Japanese where the first strayed from it, or more natural where it was
stiff; correct what it got wrong. Do not give the same translation again."""


def differ_part(shown):
    """The translation the player asked another one for, as the request's part."""
    lines = "\n".join(f"- {b['japanese']} -> {' / '.join(b.get('translation_lines') or ())}" for b in shown)
    return {"type": "text", "text": "Shown before:\n" + lines}

# A dialogue box whose text moves up a line at a time: one translation line per
# Japanese line, the lines still on screen kept as they were shown.
BOX = """

Dialogue box scrolling a line at a time: a block marked so is a box whose text moves up one line
each time the player reads on, so a sentence often runs over lines that are never on screen
together. Give exactly one translation line for each of its Japanese lines, in order, each
rendering its own line as far as word order allows, so that the lines read on from one another
and from the lines scrolled away above it (given with it). Lines marked shown are on screen with
the translation given: write them word for word. A line that opens a new utterance (another
speaker, narration after speech; the notes about the game may say how the game marks it) starts
a new one in the translation too: keep its mark at the start of its line, and never run two
utterances into one line."""

# What the memory gives a block the API found no text in (a sprite, a cursor): it stays as drawn.
BLANK = {"keep": False, "japanese": "", "speaker": "", "translation_lines": []}

SLOT_LINES = 2   # target lines a scrolling line's slot may hold, if the space between lines allows
MARGIN = 8       # pixels kept free at either end of a scrolling line's slot
WIDEN = 10       # pixels erased past either end of a scrolling line (MeikiOCR can miss a 「)
LINE_BLOCK = 1000  # block numbers of scrolling lines in erase()'s info, after the blocks'
READ_PAD = 0.125  # the DBNet finder's rectangles read with this share of their height around them
LINE_MIN = 8     # pixels across a line must have to scroll (MeikiOCR reads specks too)
PASSAGE_BEFORE = 8  # lines of the passage so far given with a screen of scrolling text
CELL_BLOCK = 2000  # block numbers of a table's cells in erase()'s info: CELL_BLOCK + 100 * block + cell
# The in-game indicator's corner at the top right, where the core puts it first (the scroll, its
# margin and the drops beside it: IND_MARGIN, IND_W, IND_H and IND_FLIGHT_W in
# core/indicator.h): width from the right edge and height from the top.
INDICATOR = (4 + 12 + 15 + 1, 4 + 11)
LINE_ID = 60000  # numbers of scrolling lines with no place in a memory (offline), one per line drawn
READ_OFF = 3  # pixels the ink may put the scrolling lines off where the boxes read put them (Pipeline.ink_base)
READ_FAR = 8  # pixels a scrolling line may be read off where its passage puts it and still be drawn there
INK_SAMPLES = 256  # ink pixels of the scrolling lines last placed, to place the next ones on (Pipeline.ink_base)
INK_NEAR = 48  # summed over R, G, B: an ink pixel holds where the frame is within this of its colour
FULL_SECONDS = 2.0  # at the 0.5 s loops, a full stage 3 at least this often (Pipeline.look)
MOST_CROPS = 3      # classic blocks to read on a look over which a full stage 3 is made instead
STAND = 0.9         # share of a line's ink that must come back, colour for colour, for it to stand moved

JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


def readable(lines):
    """Whether a block's lines are text rather than scenery the OCR read: most of them hold two
    Japanese characters or more, read the same by MeikiOCR and one other reader at least."""
    def same(a, b):
        a, b = (re.sub(r"[^\u3040-\u30ff\u3400-\u9fff]", "", t or "") for t in (a, b))
        return len(a) >= 2 and (a == b or len(b) >= 2 and (a in b or b in a))
    good = sum(1 for l in lines if same(l.get("meiki"), l.get("paddle")) or same(l.get("meiki"), l.get("vision")))
    return bool(lines) and good * 2 >= len(lines)


def has_japanese(line):
    return any(JAPANESE.search(line[k]) for k in ("meiki", "paddle", "vision"))


def japanese_text(line):
    """Whether MeikiOCR read Japanese in the line (the same with or without the other readers,
    so the memory's lookup and a full reading group a screen alike); a 0 read as ロ alone is not."""
    t = (line["meiki"] or "").strip()
    return bool(JAPANESE.search(t)) and t not in ZERO


def japanese_screen(lines):
    return any(japanese_text(l) for l in lines)


class Session:
    """What is remembered across screens of one game (RetroArch's label)."""

    def __init__(self, label, memory=None, lines=None, glyphs=None):
        self.label = label
        self.history = []  # {"japanese", "translation"}
        self.style = {}    # the writer's style memory: how each window type is drawn
        # Gives what shows a background error to the player (the pipeline's `on_error`), or None.
        self.teller = lambda: None
        self.memory = memory  # translations of blocks already seen (memory.Memory), or None
        self.lines = lines    # translations of scrolling lines already seen (memory.Lines), or None
        self.glyphs = glyphs  # the game's glyph table for the local tier (local.Glyphs), or None
        self.looks = Looks()  # stage 3 at the 0.5 s loops, shared by the scrolling follow and the probe
        self.screens = {True: 0, False: 0}  # screens read with Japanese in them, and without
        self.glossary = None  # the game's terms (glossary.Glossary), or None
        self.game = games.Game()  # what is known of the game beforehand (games.Game)
        self.last = []   # the last screen translated: its blocks' places, lines and slots (Pipeline.box_note)
        self.box_places = []  # where a dialogue box scrolled a line at a time on this game
        self.seed = None      # the game's folder (seed.Seed), with a memory folder
        self.templates = []   # the game's windows drawn always in one place (templates.py)
        self.play = boxlearn.Play()  # the screens layouts are learnt from, kept in the seed (boxlearn.py)
        self.proposals = 0    # screens with text seen this session
        self.notices = []     # windows put in use on their own this session, for the settings page
        self.learner = templates.Learner()  # what play teaches the windows in use: room, variants, fonts
        self.size = None      # the game's screen (width, height) last seen
        self.shots = collections.deque(maxlen=SHOTS)  # (number, frame, line boxes) of the last screens with text
        self.story = stories.Story()  # the game's sheet and story so far (story.py), kept in the seed
        self.passage = None   # the scrolling text (memory.Lines' number) last translated, until it ends
        self.glossed = set()  # the lines checked against the glossary as it is (Pipeline.gloss_lines)
        self.line_base = None  # scrolling lines last placed: (passage, (x, y) of its offsets' origin, ink samples)
        # Several screens may be asked at once (the server's translations in flight): the one
        # whose answer is being kept (`order`, the server's request number) and the newest
        # whose answer was kept (`newest`). Answers are kept in the order they arrive, but the
        # history is in screen order: a late answer goes in before the newer screens' blocks.
        self.order = None
        self.newest = None

    def said(self, entry):
        """A block translated: into the history given to the next screens, and the story kept.
        With answers kept out of order, in its screen's place: before the blocks of the screens
        after it (left out if one of those said the same text already)."""
        seq = self.order
        newer = 0
        if seq is not None:
            while newer < len(self.history) and (self.history[-1 - newer].get("seq") or -1) > seq:
                newer += 1
            if any(h["japanese"] == entry["japanese"] for h in self.history[len(self.history) - newer:]):
                return
            entry = dict(entry, seq=seq)
        self.history.insert(len(self.history) - newer, entry)
        self.story.said({k: v for k, v in entry.items() if k != "seq"}, newer=newer)

    def behind(self):
        """Whether the answer being kept is older than a screen kept already."""
        return self.order is not None and self.newest is not None and self.order < self.newest

    def latest(self):
        """Whether the answer being kept is of the newest screen kept so far (one with no number,
        out of the server, always is): what the next screen is compared with (the box last
        shown, the passage going on) follows only the newest screen, never a late answer."""
        if self.order is None:
            return True
        if self.newest is not None and self.order < self.newest:
            return False
        self.newest = self.order
        return True

    def seen_lines(self, frame, blocks, every_line=None, wait=False, texts=None):
        """Keeps a screen's blocks (their line boxes: geometry only; `texts`, what was read on
        each line, tells a name row from speech) and the boxes found on it (boxlearn.Play, in the
        game's seed, so a restart carries on); when due, layouts are
        proposed box first (boxfind.propose, on its own thread unless `wait`): those that cut no
        block go in use at once, with a notice the settings page shows and can undo; the others
        wait there for the player's yes (templates.merge)."""
        if not every_line:
            return
        self.shots.append((self.proposals, frame.copy(), [l for b in every_line for l in b]))
        self.proposals += 1
        if self.seed is None:
            return
        self.play.add(frame, blocks, every_line, texts)
        # Proposals every screen while no window is in use, or while the last screens show boxes
        # holding text and no window of the current learner with its box's model is in use (old
        # windows alone do not settle it: a kind of box may still be found); otherwise as
        # boxlearn.Play.due says. Text in
        # no box (an opening over black) is not proposed again at every screen: a window learnt
        # from a few screens would keep giving way to the next. Not past a session's first
        # boxlearn.KEEP screens either way.
        boxed = any(x.get("facts") for x in self.play.screens[-3:])
        settled = bool(self.templates) and (
            not boxed or any(w.get("model") and w.get("learner") == templates.LEARNER for w in self.templates))
        if not self.play.due(settled or self.proposals > boxlearn.KEEP) or self.play.busy:
            self.play.save()
            return
        self.play.busy = True
        size = templates.size_of(frame)
        if wait:
            self.learn(size)
        else:
            threading.Thread(target=self.learn, args=(size,), daemon=True).start()

    def learn(self, size):
        """Proposes layouts from the screens kept and merges them into the seed."""
        try:
            got = self.play.propose(size)
            refreshed = []  # the windows in use brought up to more screens
            added = templates.merge(self.seed.folder, got, size=size, revise=True, refreshed=refreshed)
            if added or refreshed:
                self.templates = templates.load(self.seed.folder, size=size)
            if added:
                names = {w["name"] for w in added}  # a window revised: its notice is the new one's
                self.notices = [n for n in self.notices if n["window"] not in names
                                and any(w["name"] == n["window"] for w in self.templates)]
                self.notices += [{"window": w["name"], "role": w["role"], "added": w["added"]} for w in added]
                print(json.dumps({"layouts_added": [w["name"] for w in added], "game": self.label,
                                  "screens": self.play.count}), flush=True)
            self.play.save()
        except Exception as e:  # on its own thread: nobody would see it; the player is told, play goes on
            tell = self.teller()
            if tell is None:
                raise
            tell(RuntimeError(f"learning the layouts failed: {type(e).__name__}: {e}"))
        finally:
            self.play.busy = False

    def at_size(self, frame):
        """The game's screen size noted; a seed's templates.json of the first version (pixels) is
        migrated on the first screen, now that its size is known."""
        size = templates.size_of(frame)
        if size != self.size:
            self.size = size
            if self.seed is not None and self.templates and any("place" not in w for w in self.templates):
                self.templates = templates.load(self.seed.folder, size=size)

    def observe(self, frame, groups, lines):
        """What this screen teaches the windows in use (templates.Learner): each slot's room, lines
        and variants, kept in the game's seed when they change."""
        windows = self.templates
        if windows and self.learner.observe(windows, groups, lines, frame):
            self.keep_templates(windows)

    def keep_templates(self, windows):
        """Writes the windows play changed into the seed, unless the player's edit (the seed page)
        replaced them meanwhile: the edit wins, play learns again on the next screens."""
        if self.seed is None:
            return
        with templates.lock:
            if self.templates is windows:
                templates.save(self.seed.folder, windows, templates.load(self.seed.folder, rejected=True))

    def proven(self, where, under):
        """The capitals a window (`where`: a stored slot at a resolution, else a window type) is
        shown not to hold by STEP_TEXTS distinct texts, the games' sessions together: each text
        that dropped a taller font (Writer.styled) did not fit that font nor any taller, so the
        drop kept is the STEP_TEXTS-th lowest. None until then. The texts are kept in the seed
        (fonts.misses), the last MISSES_KEPT per window."""
        text = under.get("text")
        if text is None:
            return under["cap"]
        misses = self.style.setdefault("misses", [])

        def here(m):
            if "slot" in where:
                return (m.get("slot"), m.get("size")) == (where["slot"], where["size"])
            return "slot" not in m and (m.get("kind"), m.get("narrow")) == (where["kind"], where["narrow"]) \
                and abs(m.get("glyph", 0) - where["glyph"]) <= WRITE_SAME
        same = [m for m in misses if here(m)]
        seen = next((m for m in same if m["text"] == text), None)
        if seen is None or seen["cap"] > under["cap"]:
            if seen is not None:
                misses.remove(seen)
            misses.append(dict(where, cap=under["cap"], text=text))
            old = [m for m in misses if here(m)][:-MISSES_KEPT]
            misses[:] = [m for m in misses if not any(m is o for o in old)]
            if self.seed is not None:
                self.seed.update(lambda d: d.setdefault("fonts", {}).update(misses=list(misses)))
        caps = sorted(m["cap"] for m in misses if here(m))
        return caps[STEP_TEXTS - 1] if len(caps) >= STEP_TEXTS else None

    def slot_fonts(self, info):
        """Counts the font the writer drew each block of a template's slot in, when the slot has
        none at this resolution (the one its glyphs' height called for, or the narrower one a text
        too long for it fell back to, but for a slot drawn at its box's pitch); after
        templates.FONT_FROM screens the one drawn most is the
        slot's there, kept in the game's seed, so it is the same on every screen from then on."""
        for i in info:
            style = i.get("style") or {}
            # A slot learnt from its box draws at its pitch (Writer.paced): its font follows from
            # the pitch on every screen, nothing to keep (a font kept would outlive a better
            # choice). Elsewhere the font its glyphs called for is kept, as a default (not
            # learnt: templates.LEARNER re-checks it), never the narrower one a long text fell
            # back to.
            paced = (i.get("slot") or {}).get("pitch") and ((i.get("slot") or {}).get("role") != "tag"
                                                            or (i.get("slot") or {}).get("as_text"))
            # A taller font the slot does not hold (Writer.styled): kept in the seed, so that the
            # slot is in one font on the next sessions' screens too.
            under = i.pop("under", None)
            stored = under and i.get("slot") and any(w["name"] == i["slot"].get("window") for w in self.templates)
            if under and not stored and i.get("slot"):
                under = dict(under, kind="slot", narrow=False)  # a window proposed for the session: by its glyphs
            if under:
                # Kept for the next sessions only once distinct texts showed it: one long text
                # costs the window its taller font for this session, not for good.
                where = {"slot": f"{i['slot'].get('window')}/{i['slot']['name']}",
                         "size": templates.res(self.size or (0, 0))} if stored else \
                    {k: under[k] for k in ("kind", "narrow", "glyph")}
                cap = self.proven(where, under)
                if cap is None:
                    # Not shown yet: dropped for this session only (a window learnt again or
                    # proposed anew on a later screen does not climb back to it), not in the seed.
                    self.style.setdefault("under", []).append(
                        dict(under, kind="slot", narrow=False, slot=where["slot"], session=True) if stored
                        else dict(under, session=True))
                    under = stored = None
                else:
                    under = dict(under, cap=cap)
            if stored:
                if templates.set_under(self.templates, i["slot"].get("window"), i["slot"]["name"], under["cap"],
                                       self.size or (0, 0)):
                    self.keep_templates(self.templates)
                    print(json.dumps({"slot_under": under["cap"], "window": i["slot"].get("window"),
                                      "slot": i["slot"]["name"], "game": self.label}), flush=True)
            elif under:
                # Text in no layout: by its window type (Writer.kind), for the game's next sessions.
                known = self.style.setdefault("under", [])
                same = [u for u in known if (u["kind"], u["narrow"]) == (under["kind"], under["narrow"])
                        and abs(u["glyph"] - under["glyph"]) <= WRITE_SAME and "slot" not in u]
                if not same or min(u["cap"] for u in same) > under["cap"]:
                    known[:] = [u for u in known if u not in same] + [under]
                    if self.seed is not None:  # what this session alone dropped is not kept
                        self.seed.update(lambda d: d.setdefault("fonts", {}).update(
                            under=[u for u in known if not u.get("session")]))
            # The slot's own font (the ladder's), not a taller one drawn while its texts fit.
            font = style.get("own") or style.get("font") or i.get("font")
            if "fits" not in i or not font or paced:
                continue
            best = self.learner.font(self.templates, i.get("slot"), f"{Path(font[0]).stem}:{font[1]}",
                                     self.size or (0, 0))
            if best:
                self.keep_templates(self.templates)
                s = i["slot"]
                print(json.dumps({"slot_font": best, "window": s.get("window"), "slot": s["name"],
                                  "game": self.label}), flush=True)

    def japanese(self, lines):
        """Whether the game is Japanese, as far as these lines and the screens read so far say:
        Japanese on this screen, or on most of the screens before it."""
        return japanese_screen(lines) or self.screens[True] > self.screens[False]


class Looks:
    """What the last look at the 0.5 s loops found (Pipeline.look): its frame and lines, when the
    last full stage 3 was, whether this look was a cheap one (lines followed) and found lines
    moved, and what the classic finder saw."""

    def __init__(self):
        self.frame, self.lines, self.full = None, [], None
        self.cheap = False
        self.moved = False  # whether some of the last look's lines came back moved (text scrolling)
        self.seen = None  # (frame, the classic finder's blocks and lines on it)

    def classic(self, frame):
        """detect_lines on `frame`, run again only when its pixels changed since the last look."""
        if self.seen is None or not np.array_equal(self.seen[0], frame):
            self.seen = frame, detect_lines(frame, "cc+local")
        return self.seen[1]


def share(a, b):
    """The share of rectangle a (x0, y0, x1, y1) inside b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


ROW_SAME = 4   # pixels within which two scrolling lines' tops are one row
ROW_GAP = 12   # and pieces of a row this close across are one line read in pieces


def one_row(placed):
    """Pieces of one row drawn as one line: MeikiOCR reads a row in pieces now and then (a
    letter's row read as three pieces), and the memory may hold the whole row and its
    pieces, each found again on a later look; drawn each in its place they write over each other.
    In a row, a piece whose Japanese another one holds, or whose box is mostly inside a wider
    one's, is left out; pieces still overlapping keep the widest; pieces side by side are drawn
    as one line over them all, their slots joined in reading order (the first one's number)."""
    def row_of(a, b):
        (ea, (xa, ya)), (eb, (xb, yb)) = a, b
        return abs(ya - yb) <= ROW_SAME and xa <= xb + eb["w"] + ROW_GAP and xb <= xa + ea["w"] + ROW_GAP
    rows = []
    for item in sorted(placed, key=lambda p: (p[1][1], p[1][0])):
        row = next((r for r in rows if any(row_of(item, o) for o in r)), None)
        if row is None:
            rows.append([item])
        else:
            row.append(item)
    out = []
    for row in rows:
        if len(row) == 1:
            out += row
            continue
        text = lambda e: norm(e.get("japanese") or "")  # noqa: E731
        kept = [a for a in row if not any(b is not a and text(a[0]) and text(a[0]) in text(b[0])
                                          and len(text(b[0])) > len(text(a[0])) for b in row)]
        def inside(a, b):
            (ea, (xa, _)), (eb, (xb, _)) = a, b
            return eb["w"] > ea["w"] and min(xa + ea["w"], xb + eb["w"]) - max(xa, xb) >= 0.5 * ea["w"]
        kept = [a for a in kept if not any(b is not a and inside(a, b) for b in kept)]
        left = []
        for a in sorted(kept, key=lambda p: -p[0]["w"]):  # overlapping: the widest stays
            (ea, (xa, _)) = a
            if not any(xa < xb + eb["w"] and xb < xa + ea["w"] for eb, (xb, _) in left):
                left.append(a)
        left.sort(key=lambda p: p[1][0])
        if len(left) == 1:
            out += left
            continue
        x0, y0 = left[0][1][0], min(p[1][1] for p in left)
        x1 = max(p[1][0] + p[0]["w"] for p in left)
        first = left[0][0]
        slot = [" ".join(t for e, _ in left for t in (e.get("slot") or ()) if t.strip())]
        out.append((dict(first, w=x1 - x0, h=max(e["h"] for e, _ in left), slot=slot,
                         japanese="".join(e.get("japanese") or "" for e, _ in left), _of=Pipeline.entry_of(first)),
                    (x0, y0)))
    return out


def taller_fonts(folders):
    """The ladder's taller fonts (write.TALLER) as (path, size): each found in the first of
    `folders` that has it, else in the repository's fonts; one that is nowhere is left out."""
    out = []
    for name, size in TALLER:
        path = next((Path(d) / name for d in [*folders, FONTS] if (Path(d) / name).is_file()), None)
        if path:
            out.append((str(path), size))
    return out


class Pipeline:
    def __init__(self, font, font_size=8, lama=None, target="fr", translate=True, fallback=None, frost=4.0,
                 recheck=False, ladder=(), shorten=False, classic=True, memory=None, threads=2, join=True,
                 cells=True, local=False, local_url=None, block_memory=False,
                 steady_keys=False, live_figures=False, glossary=False, names=True, boxes=True, disc_names=True,
                 fast=True, backend="api", names_search=True, names_again=True, story=False, story_full=False,
                 taller=None, weak_frames=False, refresh_windows=False, regions=None, region_options=None,
                 finder="meiki"):
        # Each onnxruntime session on `threads` intra-op threads and one inter-op thread, OpenCV
        # on one (0: each library's default, a thread per core): at a look every 0.5 s on frames
        # this small, more threads spend more CPU for little time.
        self.fast = fast  # fast mode on the main model: about half the wait, twice the price
        threads = (threads, 1) if threads else None
        if threads:
            cv2.setNumThreads(1)
        self.meiki = readers.Meiki(scale=3, threads=threads)
        # Who finds the text (stage 3): MeikiOCR's own detection ("meiki"), or DBNet with the
        # tightening on top ("dbnet", dbfind.py), MeikiOCR then reading each rectangle. A DBNet
        # that cannot load is kept as its error, raised at each finding: the indicator shows it.
        self.finder, self.dbnet, self.finder_error = finder, None, None
        if finder == "dbnet":
            from palimpsest import dbfind
            try:
                self.dbnet = dbfind.DBNetFinder(threads=threads[0] if threads else None)
            except dbfind.FinderError as e:
                self.finder_error = e
        elif finder != "meiki":
            raise ValueError("finder: meiki or dbnet, not %r" % finder)
        self.paddle = readers.Rapid(scale=3, threads=threads)
        try:
            self.vision = readers.Vision()
        except ImportError:  # Apple Vision, macOS only
            self.vision = None
        # Taller fonts, off unless asked: True for the ladder's (write.TALLER, those found next
        # to the ladder's fonts, else in the repository's), or the fonts given.
        if taller is True:
            taller = taller_fonts([Path(f).parent for f, _ in ladder]) if ladder else []
        taller = list(taller or [])
        templates.WEAK_FRAMES, templates.REFRESH_WINDOWS = bool(weak_frames), bool(refresh_windows)
        self.writer = Writer(font, font_size, font_size, fallback, ladder, taller)
        # With a ladder of fonts, the writer keeps a style per game (Session.style) and the
        # translator gets the limits of the font each block will be drawn in.
        self.styled = bool(ladder)
        self.shorten = shorten  # ask again, once, for blocks still too long for their font
        self.inpainter = None
        self.frost = None if lama else frost  # a blur radius; LaMa, when given, replaces it
        if lama:
            from palimpsest.draw.inpaint import Lama
            self.inpainter = Lama(lama, threads=threads)
        self.join = join  # the translator may join blocks that read as one text (JOIN)
        self.speech = False  # the translator says how each block is spoken (speech.py; the settings' speech)
        self.cells = cells  # menus and panels drawn cell by cell (TABLE)
        self.backend = backend  # where the model calls go: api or claude-code (common.client)
        self.client = client(backend) if translate else None
        self.recheck = recheck  # translate again, once, the blocks that name someone the screen does not
        self.classic = classic  # also look for text where MeikiOCR found none
        self.memory_dir = memory  # where each game's seed is kept, if anywhere (seed.py)
        # A disc game seen for the first time: one call asks its Western title, so its regions
        # share one seed (Redump has no parent/clone groups). Off: no call.
        self.disc_names = disc_names
        self.seeds = None         # the seeds found there (seed.Seeds)
        self.retarget(target)
        # The local tier (local.py): new blocks the game's glyph table reads whole are translated
        # by the model on the llama.cpp server at `local_url`, without an API call.
        self.local, self.local_url = local, local_url
        self.translators = {}
        # A screen the memory knows in part: its known blocks drawn from the memory, only the
        # others asked of the API; off, the whole screen is asked.
        self.block_memory = block_memory
        # A block whose key the memory does not know is compared with the ink of the blocks
        # kept at its place: the same but for specks or a cursor, or the start of one being typed out.
        self.steady_keys = steady_keys
        # The figures shown are the screen's, not the memory's: a known block whose figures
        # changed is drawn with the ones read now when they can be placed for sure, a table's
        # whatever its figures (they keep their pixels); blocks are also kept under a key without
        # the figures' ink.
        self.live_figures = live_figures
        # The game's glossary (glossary.py): the translator lists the screen's terms, and gets
        # back those of the next screens as first chosen.
        self.glossary = glossary
        # Without it, the glossary still keeps the names (a name tag, a place) as first written
        # and gives back those on the screen, at no cost in the answer.
        self.names = names
        # The game's names searched on the web the first time it is identified (names.py), on
        # its own thread; `on_call(record)` keeps that call in the journal (the server sets it).
        self.names_search = names_search
        self.on_call = None
        # A translation that writes a name of the glossary otherwise (names.check): a near
        # spelling is corrected; another form of a name agreed in advance or chosen by a person
        # has the screen asked again once, naming it.
        self.names_again = names_again
        # A dialogue box that scrolls a line at a time is asked a translation line per line, the
        # lines still on screen kept as shown.
        self.boxes = boxes
        # The context a human translator would have (story.py): the game's sheet (tone, narrator,
        # characters' voices, who says tu or vous to whom), prepared before play next to its
        # names, and the story so far, summarised every story.EVERY blocks; given with each
        # request as a cached prefix, and an answer breaking the address table asked again once.
        # The last blocks translated are kept in the seed whatever this says, so a restart
        # resumes the history. Measured, the whole sheet brought no gain
        # beyond the model's own variation and made it add names from the context: the request
        # gets the characters' voices and the address rows only, unless `story_full`.
        self.story = story
        self.story_full = story_full
        # Whether the screen being run may call the API: a memory entry marked for a re-check is
        # then asked again rather than drawn (polish.mark).
        self.asking = False
        # The background polish of scrolling passages (polish.py); `on_error(e)` shows its errors
        # on the player's indicator (the server sets it), `may_call()` whether the server's call
        # limit allows one more.
        self.polish = True
        self.on_error = None
        self.may_call = lambda: True
        # Where stage 3's regions come from (regionsource.py): `rules`, the
        # default, gives none and changes nothing; another provider's windows give the blocks
        # their window, room and kind, and its labels to keep are left as drawn.
        self.region_source = regionsource.get(regions, **(region_options or {}))
        if hasattr(self.region_source, "on_error"):
            # A provider's background error (a failed teaching call) reaches the player's
            # indicator the way the pipeline's own do; `on_error` is set by the server later.
            self.region_source.on_error = lambda e: self.on_error and self.on_error(e)
        self.provided = (None, None)  # the last frame's key and what the provider gave for it
        self.windows_seen = []  # the windows found on the last screen grouped (regions.decided)

    def retarget(self, target):
        """Translates into `target` (a code of languages.DESTINATIONS) from now on: the prompts
        with its examples, the writer's width per character measured on its running text. The
        sessions made before keep the memory of the language they were made with."""
        lang = DESTINATIONS[target]
        self.target, self.fit = target, FIT.format(**lang)
        self.terms = TERMS.format(**lang)
        # Names in the destination's script, where lines break; plain words where it has no examples.
        self.note = script_note(target) + plain_note(target)
        self.system = SYSTEM.format(language=lang["name"]) + KEEP + self.note + (JOIN if self.join else "") + \
            (TABLE if self.cells else "") + self.fit + (ADDRESS.format(**lang) if lang["address"] else "")
        self.writer.sample = lang["sample"]
        # A font without all the language's letters is left out (Micro 5 has no Cyrillic or
        # Greek): the text is drawn in the others rather than with letters missing.
        w = self.writer
        # Not for Chinese and Korean: a Latin font with some of their characters (Ark Pixel 12
        # has common Chinese ones) would be the only one left, and lack the others.
        alphabet = lang.get("script") not in ("han_hans", "han_hant", "hangul")
        gone = lambda f: [ch for ch in letters(target) if w.missing(w.plain_font(*f), ch)]  # noqa: E731
        has = lambda f: not gone(f)  # noqa: E731
        folder = Path(w.every[0][0][0]).parent
        # Or replaced by a font of its size that has them (Galmuri, languages.stand_in); else
        # kept when it lacks only a few, which the fallback fonts draw (Kazakh's ғ қ ң in Noto Sans).
        few = lambda f: len(gone(f)) <= len(letters(target)) // 8  # noqa: E731
        w.only(lambda f: not alphabet or has(f),
               lambda f: stand_in(f[1], folder, lambda *g: has(g)) or (f if few(f) else None))
        # What no font of the game's has (Chinese, Arabic, Thai...) is drawn in a fallback font.
        w.fallback(families(target, Path(w.every[0][0][0]).parent), letters(target))
        w.cut = spaceless(target)

    def fonts_lacking(self):
        """The characters of the destination each of the writer's fonts cannot draw (none: {}):
        {"path:size": {"lacks", "left_out", "with": the fallback fonts drawing them, "missing":
        what none draws}}."""
        w = self.writer
        every = sorted(set(w.every[0]) | set(w.every[1]) | set(w.every[2]))
        used = set(w.fonts) | set(w.ladder) | set(w.taller)
        gone = lacking(w, [w.plain_font(*f) for f in every], self.target)
        names = {f"{Path(p).name}:{z}": (p, z) for p, z in every}
        out = {}
        for n, ch in gone.items():
            font = w.font(*names[n])
            more = font.fonts[1:] if isinstance(font, Fallback) else []
            out[n] = {"lacks": ch, "left_out": names[n] not in used,
                      "with": [f"{Path(f.path).name}:{f.size}" for f in more],
                      "missing": "".join(c for c in ch if w.missing(font, c))}
        return out

    def session(self, label, path=None, core=None):
        """A new session for a game, with its seed when there is a folder for them (seed.py):
        found from the dump's `path` when the wrapper core gives it, else from the label."""
        if not self.memory_dir:
            session = Session(label, glyphs=tier.Glyphs())
            session.glossary = terms.Glossary()
            session.rhythm = Rhythm()
            session.rhythm.frozen = FREEZE_RHYTHM
            session.story = stories.Story(target=self.target)
            return session
        if self.seeds is None or self.seeds.root != Path(self.memory_dir):
            self.seeds = seeds.Seeds(self.memory_dir)
        self.seeds.ask_family = self.ask_family if self.disc_names and self.client else None
        seed = self.seeds.of(label, path, core)
        session = Session(label, Memory(seed.memory(self.target)), Lines(seed.lines(self.target)),
                          tier.Glyphs(seed.glyphs()))
        session.seed = seed
        session.teller = lambda: self.on_error  # as it is when an error comes (the server sets it after the start)
        # The taller fonts the game's window types were seen not to hold (Session.slot_fonts).
        fonts = seed.read().get("fonts") or {}
        session.style["under"] = list(fonts.get("under") or [])
        session.style["misses"] = list(fonts.get("misses") or [])  # the evidence for them (Session.proven)
        session.glossary = terms.Glossary.in_seed(seed, self.target)
        session.game = games.Game(seed.game_path)
        templates.refresh(seed.folder)  # learning from an older learner re-checked (templates.LEARNER)
        session.templates = templates.load(seed.folder)
        session.play = boxlearn.Play(seed.folder)
        session.rhythm = Rhythm(seed.folder)
        session.rhythm.frozen = FREEZE_RHYTHM
        session.story = stories.Story(seed, self.target)
        session.history = session.story.resume()
        if self.names_search or self.story:
            self.onboard(session)
        return session

    def onboard(self, session, force=False):
        """Searches the game's names on the web (names.py) on its own thread, when the game is
        identified and its seed has none yet, or always with `force` (the seed page); then, with
        the story on, prepares its sheet (story.py) the same way, after the names so it writes
        them as agreed. Returns whether a search started."""
        seed = getattr(session, "seed", None)
        if seed is None or not self.client:
            return False
        target = self.target
        sheet = self.story and stories.needed(seed.read(), target)
        if not (self.names_search or force) or not force and not agreed.needed(seed.read(), target):
            return bool(sheet) and self.prepare_sheet(session)
        fresh = client(self.backend)  # its own client: a Claude Code process of its own, closed after

        def done(g):
            self.take_names(session, g, target)
            if sheet:
                self.prepare_sheet(session)
        return agreed.start(seed, target, fresh, journal=self.on_call, close=True, on_done=done) is not None

    def prepare_sheet(self, session, force=False):
        """The game's sheet prepared on its own thread (story.py), when the game is identified and
        has none yet, or always with `force` (the seed page). Returns whether a call started."""
        seed = getattr(session, "seed", None)
        if seed is None or not self.client:
            return False
        if not force and not stories.needed(seed.read(), self.target):
            return False
        target = self.target

        def done(sheet):
            if session.story.target == target:
                session.story.sheet = sheet
        return stories.start(seed, target, client(self.backend), journal=self.on_call, close=True,
                             on_done=done) is not None

    @staticmethod
    def take_names(session, there, target):
        """The running session takes the names just written in its seed: each term whose entry
        there ranks at least as high as its own (names.rank), met in play if it was here."""
        g = session.glossary
        if g is None or g.target != target:
            return
        before = dict(g.terms)
        for term, e in there.items():
            mine = g.terms.get(term)
            if mine is None or agreed.rank(e) >= agreed.rank(mine):
                g.terms[term] = {**e, "met": bool(e.get("met") or (mine or {}).get("met"))}
        # The lines and blocks translated before the names were agreed, looked at again.
        session.glossed = set()
        polishing.mark(polishing.changed_terms(before, g.terms), session.lines, session.memory)

    def ask_family(self, ident):
        """The Western title of a disc game (identity.Identity) as Redump names it, or "" when it
        had no release outside Japan: (title, source). One small call, made once per game."""
        system = ("You link releases of one video game across regions. Answer only from what you know "
                  "for certain; when unsure, or when the game had no release outside Japan, answer an empty string.")
        text = (f"System: {ident.system}. Japanese release, as Redump names it: {ident.dump or ident.title}.\n"
                f"Give the title of the same game's North American or European release as Redump names it, "
                f"without region, language or disc tags.")
        schema = {"type": "object", "properties": {"western_title": {"type": "string"}},
                  "required": ["western_title"], "additionalProperties": False}
        from palimpsest import journal
        try:
            got, stats = ask(self.client, system, [{"type": "text", "text": text}], schema, effort="low",
                             max_tokens=200, model=FAMILY_MODEL)
        except Exception as e:  # no answer: asked again at the next start
            print(json.dumps({"disc_family_error": str(e)}), flush=True)
            return None
        if got is None:
            return None
        title = (got.get("western_title") or "").strip()
        print(json.dumps({"disc_family": ident.title, "western": title, "cost": journal.cost(stats)},
                         ensure_ascii=False), flush=True)
        return title, f"model:{FAMILY_MODEL}"

    def translator(self):
        """The local tier's client for the current server URL, or None when the tier is off."""
        if not self.local or not self.local_url:
            return None
        key = (self.local_url, self.target)
        if key not in self.translators:
            self.translators[key] = tier.Translator(self.local_url, DESTINATIONS[self.target]["name"],
                                                    self.note + (TABLE if self.cells else "") + self.fit)
        return self.translators[key]

    def local_fell(self):
        """Why the local tier's server was set aside since the last call ("unreachable",
        "slow"), or None: the player's indicator shows it."""
        translator = self.translator()
        return translator.fallen() if translator is not None else None

    @staticmethod
    def later(work, *args):
        """Runs work the reply does not wait for (the glyph table's learning) on its own thread."""
        threading.Thread(target=work, args=args, daemon=True).start()

    # The stages of docs/architecture.md, each with a fixed input and output; `run` chains them.

    def regions_for(self, frame, session):
        """Stage 3's regions from the provider for this frame (a screen's regions, regions.py),
        or None: always None with `rules` (nothing changes). Asked once per frame: recall and
        the reading group the same frame's lines, the second time from what the first got."""
        source = self.region_source
        if isinstance(source, regionsource.Rules):
            return None
        key = (frame.shape, hashlib.sha1(np.ascontiguousarray(frame).tobytes()).digest())
        if self.provided[0] == key:
            return self.provided[1]
        t0 = time.perf_counter()
        got = source.regions(frame, game=session.label, memory=session.seed.folder if session.seed else None)
        if got is not None:
            checked = screendoc.check(got) if got.get("version") == screendoc.VERSION else screen_regions.check(got)
            got = dict(checked, ms=got.get("ms", round(1000 * (time.perf_counter() - t0), 2)))
        self.provided = (key, got)
        return got

    def detect_read(self, img):
        """The lines of an image (a frame or a crop of it), found and read: MeikiOCR's detection
        and recognition, or DBNet's rectangles each read by MeikiOCR's recognition alone (a
        rectangle it reads nothing sure in is left out, as its own detection leaves such lines
        out). The same line dicts either way: text, box (x, y, w, h: DBNet's rectangle, tight
        to the pixel), chars."""
        if self.finder == "meiki":
            return self.meiki.read(img)
        if self.dbnet is None:
            raise self.finder_error
        rects = self.dbnet.rects(img)
        if not rects:
            return []
        # read with a margin of READ_PAD of the line's height: on a rectangle tight to the pixel
        # MeikiOCR's recognition misreads (on 30 screens: 214 of 423 read for sure, 309 with it)
        h, w = img.shape[:2]
        m = [max(1, round(READ_PAD * (r[3] - r[1]))) for r in rects]
        padded = [[max(0, r[0] - k), max(0, r[1] - k), min(w, r[2] + k), min(h, r[3] + k)] for r, k in zip(rects, m)]
        return [dict(l, box=[r[0], r[1], r[2] - r[0], r[3] - r[1]])
                for r, l in zip(rects, self.meiki.read_boxes(img, padded)) if l]

    def find(self, frame, trace=None, blocks=None):
        """Stage 3, finding the text: MeikiOCR's lines, with their boxes and what it read there
        (with the DBNet finder, DBNet's rectangles read by MeikiOCR, and no classic complement).
        With classic, the blocks the classic finder sees where MeikiOCR's lines cover less than
        half are read again by MeikiOCR on their own, which finds lines it missed on the whole
        frame; then each of the classic finder's lines in such a block that no line covers yet,
        recognised alone in its box (a menu item drawn with a shadow, missed on the whole frame
        and on the block's crop alike); a block nobody reads anything in is dropped further on, with the
        empty lines. With `trace` (a dict), who found each line and what the classic finder saw
        are put there. `blocks`: the classic finder's blocks and line pieces (`detect_lines`)
        when they are already known."""
        found = self.detect_read(frame)
        by, seen = [self.finder] * len(found), []

        def add(lines, x0=0, y0=0):
            new = 0
            for l in lines:
                l = windowed(frame, shifted(l, x0, y0))
                x, y, w, h = l["box"]
                if not any(overlap(m["box"], (x, y, x + w, y + h)) >= 0.5 * min(w * h, m["box"][2] * m["box"][3])
                           for m in found):
                    found.append(l)
                    by.append("classic")
                    new += 1
            return new
        # The classic finder makes up for MeikiOCR's own detection; DBNet's chain has its own
        # complement (cells, marks: dbfind.py) and was measured without it.
        if self.classic and self.finder == "meiki":
            boxes, pieces = detect_lines(frame, "cc+local") if blocks is None else blocks
            single = []  # (block's place in seen, the line's rectangle)
            for x0, y0, x1, y1 in boxes:
                if sum(overlap(l["box"], (x0, y0, x1, y1)) for l in found) >= 0.5 * (x1 - x0) * (y1 - y0):
                    seen.append({"box": [x0, y0, x1, y1], "covered": True, "lines": 0})
                    continue
                seen.append({"box": [x0, y0, x1, y1], "covered": False, "lines": 0})
                cx0, cy0 = max(0, x0 - 2), max(0, y0 - 2)
                seen[-1]["lines"] += add(self.detect_read(frame[cy0:y1 + 2, cx0:x1 + 2]), cx0, cy0)
                h, w = frame.shape[:2]
                single += [(len(seen) - 1, (max(0, x - 1), max(0, y - 1), min(w, x + bw + 1), min(h, y + bh + 1)))
                           for x, y, bw, bh in rows(p for p in pieces if x0 <= p[0] and p[2] <= x1 and y0 <= p[1]
                                                    and p[3] <= y1)
                           if bh >= LINE_MIN and not any(overlap(m["box"], (x, y, x + bw, y + bh)) >= 0.3 * bw * bh
                                                         for m in found)]
            # Its lines that no line covers yet, read on their own (one batch, recognition alone).
            for (i, _), l in zip(single, self.meiki.read_boxes(frame, [r for _, r in single]) if single else []):
                seen[i]["lines"] += add([l] if l else [])
        if trace is not None:
            trace["classic"] = seen
            trace["lines"] = [{"index": i, "box": list(l["box"]), "by": b, "meiki": norm(l["text"])}
                              for i, (l, b) in enumerate(zip(found, by))]
        return [{"index": i, "box": l["box"], "chars": l.get("chars") or [], "meiki": norm(l["text"])}
                for i, l in enumerate(found)]

    def look(self, frame, session, now, trace=None, full=False):
        """Stage 3 at the 0.5 s loops (the scrolling follow, automatic mode's probe), from the
        session's last look: its lines stand where their ink still is, in
        place (a fade aside) or moved by the text's shift; the classic finder's lines that none
        of them covers, away from the screen's edges (a line coming in is read once whole), have
        their block read by MeikiOCR on its crop. The full stage 3 (`find`) instead on the first
        look, every FULL_SECONDS (`now`: seconds), and when more than MOST_CROPS blocks would be
        read (the screen changed), or with `full`. The memory's keys still come from lines
        MeikiOCR read, at this look or an earlier one."""
        s = session.looks
        s.cheap = s.moved = False
        if not self.classic or full:
            found = self.find(frame, trace, s.classic(frame) if self.classic else None)
            s.frame, s.lines, s.full = frame, [dict(l) for l in found], now
            return found
        boxes, pieces = s.classic(frame)
        kept = self.stand(s, frame) if s.frame is not None and s.frame.shape == frame.shape else None
        h, w = frame.shape[:2]
        # Rows of ink no followed line covers, or that run on past the lines they lie over (text
        # typing on along a line: its line stands on the ink it had, the new characters beside it).
        free = [r for r in rows(pieces) if r[0] > 2 and r[1] > 2 and r[0] + r[2] < w - 2 and r[1] + r[3] < h - 2
                and (not any(overlap(r, box_rect(l["box"])) >= 0.3 * r[2] * r[3] for l in kept or ())
                     or runs_on(r, [l["box"] for l in kept or () if overlap(r, box_rect(l["box"]))]))]
        todo = [b for b in boxes if any(overlap(r, b) >= 0.5 * r[2] * r[3] for r in free)]
        if kept is None or not now - FULL_SECONDS < s.full <= now or len(todo) > MOST_CROPS:
            found = self.find(frame, trace, (boxes, pieces))
            s.frame, s.lines, s.full = frame, [dict(l) for l in found], now
            return found
        out, s.cheap = kept, True
        for x0, y0, x1, y1 in todo:
            x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
            for l in self.detect_read(frame[y0:y1 + 2, x0:x1 + 2]):
                l = windowed(frame, shifted(l, x0, y0))
                x, y, bw, bh = l["box"]
                over = [m for m in out
                        if overlap(m["box"], (x, y, x + bw, y + bh)) >= 0.5 * min(bw * bh, m["box"][2] * m["box"][3])]
                if not over:
                    out.append({"box": l["box"], "chars": l["chars"], "meiki": norm(l["text"])})
                elif runs_on(l["box"], [m["box"] for m in over]):
                    # A followed line typed on further: the line read whole now stands for it.
                    out = [m for m in out if not any(m is o for o in over)]
                    out.append({"box": l["box"], "chars": l["chars"], "meiki": norm(l["text"])})
        out = [dict(l, index=i) for i, l in enumerate(out)]
        s.frame, s.lines = frame, out
        if trace is not None:
            trace["lines"] = [{"index": l["index"], "box": list(l["box"]), "by": "followed", "meiki": l["meiki"]}
                              for l in out]
        return [dict(l) for l in out]

    @staticmethod
    def stand(looks, frame):
        """The last look's lines whose ink holds in `frame`, block by block: in place, a fade
        aside (the server's test, frames.same_text, pixel for pixel), or moved by the text's shift when at least
        STAND of the ink comes back there colour for colour. A line the screen's edge cut, or
        would cut once moved, goes: its shape changes as it comes in (read again once whole)."""
        out, then = [], looks.frame
        for g in blocks([{"index": i, "box": l["box"]} for i, l in enumerate(looks.lines)]):
            group = [looks.lines[i] for i in g["lines"]]
            boxes = [l["box"] for l in group]
            cands = []
            ink = ink_full(then, [{"box": b} for b in boxes], candidates=cands)
            ink = ink if ink is not None else (cands[0] if cands else None)
            if ink is None or not ink.any():
                continue
            if frames.same_text(then, frame, ink, noisy=False):
                out += [dict(l) for l in group]
                continue
            dy, dx, held, _ = text_shift(then, frame, boxes, ink)
            if (dy, dx) == (0, 0) or held < STAND:
                continue
            looks.moved = True
            for l in group:
                x, y, w, h = l["box"]
                if not cut(l["box"], frame.shape) and not cut((x + dx, y + dy, w, h), frame.shape):
                    out.append(dict(l, box=[x + dx, y + dy, w, h],
                                    chars=[dict(c, box=[c["box"][0] + dx, c["box"][1] + dy] + list(c["box"][2:]))
                                           for c in l["chars"]]))
        return out

    def read(self, frame, lines):
        """Stage 4, reading: what the other readers read on each line. PaddleOCR recognises each
        line's crop (its detection over the whole frame, upscaled, took 2 s on a 640x400 screen
        on a 2015 PC, and read worse); Apple Vision's lines are matched by their box."""
        paddle = self.paddle.read_lines(frame, [l["box"] for l in lines])
        vision = self.vision.read(frame) if self.vision else []
        for l, text in zip(lines, paddle):
            l.update(paddle=text, manga="", vision=text_for(l["box"], vision) or "")
        return lines

    def lines(self, frame):
        """Every MeikiOCR line with what each reader read there."""
        return self.read(frame, self.find(frame))

    @staticmethod
    def group(lines, japanese=False, frame=None, windows=None, regions=None, seen=None):
        """Stage 3, the end of it: lines grouped into blocks, each with every reader's text. In a
        Japanese game (`japanese`), a line MeikiOCR read no Japanese in (HP, LV, figures, a label
        in Latin letters) is left out: it stays as drawn, neither erased nor translated. With the
        `frame`, a block is cut where two of its lines lie on flat grounds of different colours
        (a speaker's name tag over a dialogue box, `apart`). With a provider's `regions` (a
        screen's regions, regions.py; `regions_for`), the lines in its labels to keep, not text
        or background text are left out (left as drawn), and its windows come before the game's
        own: the lines in one make its block, written in its room as its kind. `seen` (a list):
        the windows found on screen are put there (templates.apply). A provider's screen document
        (screendoc.py, version 2) is laid out by `group_doc` instead."""
        if regions and regions.get("version") == screendoc.VERSION:
            return Pipeline.group_doc(lines, japanese, frame, windows, regions, seen)
        left = screen_regions.kept_lines(regions["regions"], lines) if regions else ()
        groups = blocks([l for l in lines if (not japanese or japanese_text(l)) and l["index"] not in left])
        if frame is not None:
            groups = apart(frame, groups, {l["index"]: l for l in lines})
        if regions:
            held = {i for g in groups for i in g["lines"]}
            windows = screen_regions.windows_for(regions["regions"], [l for l in lines if l["index"] in held]) \
                + list(windows or ())
        if windows:  # the game's templates: the lines in a slot make its block (templates.py)
            groups = templates.apply(groups, {l["index"]: l for l in lines}, windows, frame, seen=seen)
        for g in groups:
            # The other readers' text too: they sometimes see an opening mark or a speaker's
            # name that MeikiOCR dropped, which the writer needs to lay the lines out.
            g["readings"] = [{"box": lines[i]["box"], "chars": lines[i]["chars"], "text": lines[i]["meiki"],
                              "others": [lines[i]["paddle"], lines[i]["vision"]]}
                             for i in g["lines"]]
        return groups

    @staticmethod
    def group_doc(lines, japanese, frame, windows, doc, seen):
        """`group` with a provider's screen document (docgroup.py, "Step 2:
        rows"): its kept cells and marks left as drawn under the two guards, a line read across a
        text cell and a kept cell cut at the cell's edge (`lines` gets the pieces in its place:
        what is erased and translated is the text part), and the document's windows before the
        game's own, one block per text or name cell."""
        ask = docgroup.LATIN_ASK
        ask_latin = (lambda runs: ask(frame, runs)) if ask is not None and frame is not None else None
        left, read, made, _, kept = docgroup.prepare(doc, lines, japanese_text if japanese else None, ask_latin)
        lines[:] = read
        by = {l["index"]: l for l in lines}
        # Stage 5 (docgroup.content) has said what is written: its answer where it spoke (a Latin
        # word too), MeikiOCR's Japanese otherwise.
        groups = blocks([l for l in lines if (not japanese or docgroup.written(l, japanese_text))
                         and l["index"] not in left])
        if frame is not None:
            groups = apart(frame, groups, by)
        windows = made + list(windows or ())
        if windows:
            groups = templates.apply(groups, by, windows, frame, seen=seen)
        groups += transcribed_groups(lines, by, len(groups))
        for g in groups:
            g["readings"] = [{"box": by[i]["box"], "chars": by[i]["chars"], "text": by[i]["meiki"],
                              "others": [by[i]["paddle"], by[i]["vision"]]}
                             for i in g["lines"]]
            # A character's name (stage 5 under the owner's rule): told the translator as a name.
            if g["lines"] and all(by[i].get("content_name") for i in g["lines"]):
                g["name"] = True
            # What is left as drawn next to its text (pad inputs after a move's name): put back after
            # the erasing, which grows a block's region over strokes a pixel or two away.
            near = [b for b in kept if b[0] < g["x1"] + 4 and b[0] + b[2] > g["x0"] - 4
                    and b[1] < g["y1"] + 4 and b[1] + b[3] > g["y0"] - 4
                    and not any(overlaps(b, t["x0"], t["y0"], t["x1"], t["y1"]) for t in groups if t.get("transcription"))]
            if near:
                g["kept_boxes"] = near
            # Text in the scenery, translated discreetly (same size, no box, no added contrast):
            # said here; the writer does not draw it apart yet ("Next").
            if g["lines"] and all(by[i].get("content") == "translate_discreetly" for i in g["lines"]):
                g["discreet"] = True
        return groups

    def prepare(self, frame, groups, session):
        """Stage 8, first half, before translating: the erased frame, each block's region and
        colours, and the words in another colour, which the translator is told about. With a
        ladder of fonts, each block also gets the limits of the font it will be drawn in."""
        holes = {}
        # Erased and written over the strokes connected to the lines, not only MeikiOCR's boxes;
        # the groups themselves keep the boxes the memory's keys are made from. A mark that
        # starts a line (a cursor, a speech's diamond) is part of the game: left out of the line,
        # neither erased nor written over, the text starting after it.
        wide, kept, leads = [], {}, {}
        for g in groups:
            rs = stretched(frame, g["readings"])
            shown = markers(g)
            cursors = {k: w for k, (w, sym) in shown.items() if sym is None}
            for k, r in enumerate(g["readings"]):
                if k in cursors:
                    r["marker"] = cursors[k]  # read by cells.cut too: a menu's cursor stays as it is
            # A cursor is kept as drawn; a mark that opens a speech (a diamond mark) is text
            # of the font: erased with its line, read as that mark (an opening mark, as 「 is) and
            # written again at the start of the translation.
            rs = [after_marker(r, g["readings"][k]["box"][0] + cursors[k]) if k in cursors
                  else as_mark(r, shown[k][1]) if k in shown else r for k, r in enumerate(rs)]
            boxes = [[r["box"][0], r["box"][1], cursors[k], r["box"][3]] for k, r in enumerate(g["readings"]) if k in cursors]
            w = {**g, "readings": rs, "x0": min(r["box"][0] for r in rs) if boxes else min([g["x0"]] + [r["box"][0] for r in rs]),
                 "x1": max([g["x1"]] + [r["box"][0] + r["box"][2] for r in rs])}
            if boxes:
                w["limit"] = (max(b[0] + b[2] for b in boxes), frame.shape[1])
                kept[g["block"]] = boxes
            if 0 in shown and shown[0][1]:
                leads[g["block"]] = shown[0][1]
            wide.append(w)
        erased, info = erase(frame, wide, self.inpainter, self.frost, holes)
        for g in groups:  # a screen document's kept cells beside a block's text: as drawn (group_doc)
            if g.get("kept_boxes"):
                erased = put_back(erased, frame, g["kept_boxes"])
        for i in info:
            if i["block"] in kept:
                i["markers"] = kept[i["block"]]
                put_back(erased, frame, kept[i["block"]])
            if i["block"] in leads:
                i["lead"] = leads[i["block"]]
        marks = {i["block"]: marked(i["lines"])[0] for i in info
                 if any(l["runs"] for l in i.get("lines", []))}
        if any((i.get("slot") or {}).get("doc") for i in info):
            # A screen document's windows: one style a window, measured over all its lines
            # (docgroup.styles; the writer picks the window's font from it).
            docgroup.styles(info, groups, screendoc.measure)
        if self.styled:
            for g in groups:
                g.update(self.writer.limits(info, frame.shape, session.style).get(g["block"], {}))
        if self.join:
            self.joined_limits(frame.shape, info, groups, session)
        if self.cells:
            self.table_cells(frame, info, groups, session)
        return erased, info, holes, marks

    def transcribed_rooms(self, info, groups):
        """The transcribed blocks of a screen (a grid's cells, a name typed) written alike: each
        centred on its kana, in a room as wide as its column (half the way to the cells on either
        side of its row), every one in the same font, the largest of the writer's in which each
        reading fits its room (the narrowest when none does: its cells may then run over their
        neighbours' gap)."""
        mine = {g["block"]: g for g in groups if g.get("transcription")}
        rows = [i for i in info if i["block"] in mine]
        if not rows:
            return
        # The kana's own boxes (the erased region grows over the strokes around them).
        own = {i["block"]: (mine[i["block"]]["x0"], mine[i["block"]]["x1"]) for i in rows}
        for i in rows:
            (x0, x1), (_, y0, _, y1) = own[i["block"]], i["region"]
            row = [own[o["block"]] for o in rows if o is not i and min(o["region"][3], y1) - max(o["region"][1], y0) > 0]
            lefts = [b for a, b in row if b <= x0]
            rights = [a for a, b in row if a >= x1]
            rx0 = round((max(lefts) + x0) / 2) if lefts else min(x0, i["region"][0])
            rx1 = round((x1 + min(rights)) / 2) if rights else max(x1, i["region"][2])
            i.update(space=[rx0, y0, rx1, y1], region=[rx0, y0, rx1, y1], centred=True, box=None)
        fonts = list(dict.fromkeys(list(self.writer.ladder) + list(self.writer.fonts)))
        fonts.sort(key=lambda f: -self.writer.font(*f).getbbox("KA")[3])

        def fits(f):
            face = self.writer.font(*f)
            return all(face.getlength(mine[i["block"]]["transcription"][0]) <= i["space"][2] - i["space"][0] - 2 * PAD
                       and face.getbbox("KA")[3] <= i["space"][3] - i["space"][1] for i in rows)
        font = next((f for f in fonts if fits(f)), fonts[-1])
        for i in rows:
            i["font"] = list(font)

    def keep_window_styles(self, info, session):
        """A known kind's window written for the first time in this game: its style (the font
        chosen, the glyph height and pitch measured) kept with the kind in the region provider's
        memory (regions_taught.Memory), so that the next session writes it in that font too."""
        keep = getattr(self.region_source, "keep_style", None)
        if keep is None or session.seed is None:
            return
        done = set()
        for i in info:
            st, font = i.get("doc_style"), i.get("window_font")
            if not st or not font or i.get("window_kept") or not i.get("window_fitted") or "/" not in st["key"] \
                    or st["key"] in done:
                continue
            done.add(st["key"])
            kind, wid = st["key"].split("/", 1)
            try:
                keep(session.label, session.seed.folder, kind, wid,
                     {"font": self.writer.font_name(font), "glyph": st.get("glyph"), "pitch": st.get("pitch")})
            except Exception as e:  # the screen goes on; the player is told (never only the log)
                if self.on_error is None:
                    raise
                self.on_error(e)

    def drawn_font(self, i, shape, session):
        """The font a block (its erase info) is written in, as (path, size), and the spacings
        between lines the writer may use: its window type's (Writer.kind) with a ladder, else
        the main font's."""
        if not self.styled:
            return self.writer.fonts[0], LEADING
        kind = self.writer.window(dict(i), shape, None, session.style)[5]
        font = self.writer.face(kind)
        if kind.get("above"):  # a taller font the window holds: at the slot's pitch, or its own spacing
            lead = round(kind["pitch"]) - sum(self.writer.font(*font).getmetrics()) if kind.get("pitch") else \
                kind.get("above_leading")
        else:
            lead = kind["leading"]
        return font, LEADING if lead is None else [lead] + [l for l in LEADING + (0,) if l < lead]

    def joined_limits(self, shape, info, groups, session):
        """Each block's room when joined to the blocks above and below it, as the spread gives it
        (`joined_lines` of `joined_chars`): the width of the blocks in its column (those whose
        x-ranges meet it), and down to the next block's top below it (none below: its own
        lines)."""
        regions = {i["block"]: i for i in info}
        for g in groups:
            i = regions.get(g["block"])
            column = [o for o in groups if min(o["x1"], g["x1"]) > max(o["x0"], g["x0"]) and o["block"] in regions]
            if i is None or len(column) < 2:
                continue
            x0 = min(regions[o["block"]]["region"][0] for o in column)
            x1 = max(regions[o["block"]]["region"][2] for o in column)
            r = i["region"]
            below = [regions[o["block"]]["region"][1] for o in column if o["y0"] > g["y1"]]
            bottom = min(below) - PAD if below else r[3]
            font, leadings = self.drawn_font(dict(i, region=[x0, r[1], x1, r[3]], space=[x0, r[1], x1, r[3]]),
                                             shape, session)
            room = self.writer.capacity(self.writer.font(*font), x1 - x0 - PAD, bottom - r[1] - PAD, min(leadings))
            g["joined_lines"], g["joined_chars"] = room["max_lines"], room["max_chars"]

    def table_cells(self, frame, info, groups, session):
        """The cells of each block laid out as a table (cells.tables), in `groups` (g["cells"]),
        each with how far right it may be written (`right`: up to the next text on its row,
        else the edge of its window) and the characters that holds in the table's font
        (`limit`) and in the narrowest fallback (`smaller`), for the translator (FIT: a shorter
        whole word; failing that, a whole word drawn smaller)."""
        # A screen document's cell is a cell already, written in its own room (group_doc): no table.
        found = tables(frame, [g for g in groups if not (g.get("slot") or {}).get("cell")])
        regions = {i["block"]: i for i in info}
        boxes = [c["box"] for cs in found.values() for c in cs] + \
            [r["box"] for g in groups if g["block"] not in found for r in g["readings"]]
        for g in groups:
            i = regions.get(g["block"])
            if g["block"] not in found or i is None:
                continue
            first = self.table_font(i)
            font = self.writer.font(*first)
            least = min([self.writer.font(*f) for f in self.writer.narrower(first)] if self.styled else [],
                        key=self.writer.width, default=font)
            edge = (i["box"] or i["space"])[2] - PAD
            g["cells"] = []
            for c in found[g["block"]]:
                x0, x1 = c["box"][0], c["box"][0] + c["box"][2]
                ahead = [b[0] for b in boxes if b[0] >= x1 - 1 and b is not c["box"] and same_row(b, c["box"])]
                right = max(x1, min(ahead) - 2 * PAD if ahead else edge)
                g["cells"].append(dict(c, right=right, limit=max(2, int((right - x0) // self.writer.width(font))),
                                       smaller=max(2, int((right - x0) // self.writer.width(least)))))

    def table_font(self, i):
        """The font a table is written in first: the one its glyphs' height calls for
        (Writer.pick), the same for every table of that height on the screen, whatever the
        width of each block's window."""
        if not self.styled:
            return self.writer.fonts[0]
        heights = [l.get("glyph", l["height"]) for l in i.get("lines") or []]
        return self.writer.pick(float(np.median(heights)) if heights else i["region"][3] - i["region"][1] - 2 * PAD)

    def tabulate(self, frame, erased, info, holes, groups, result, session, redo=None, stats=None):
        """Stage 8, between erasing and writing: each block laid out as a table whose answer
        gives one line per cell of text is erased and written cell by cell. Its whole region
        is put back as it was, then each cell of text is erased on its own, kept off the cells
        beside it and off the window's frame, and gets its translation line, on one line, in
        the font most of the table's cells fit in (the block's, or a narrower one). Cells of figures and a cursor keep their pixels. The table's own entry leaves
        `info` and its cells join it, numbered from CELL_BLOCK (in `info`, `holes` and
        `result`, in place). With `redo`, cells too long for every font are asked again once,
        shorter (as Pipeline.write does for blocks). Returns the erased frame and the blocks drawn
        as cells."""
        answers = {b["block"]: b for b in result["blocks"]}
        joined = {m for ms in joins(result["blocks"]).values() for m in ms}
        by_info = {i["block"]: i for i in info}
        plans = []
        for g in groups:
            a, i = answers.get(g["block"]), by_info.get(g["block"])
            if not g.get("cells") or not a or a.get("keep") or g["block"] in joined or i is None \
                    or g.get("transcription"):  # a transcribed cell is a block of its own already
                continue
            cells = [c for c in g["cells"] if c["kind"] == "text"]
            said = self.cell_lines(a, cells)
            if said:
                plans.append([g, i, cells, said, *self.cell_fonts(i, cells, said)])
        tight = {p[0]["block"]: p for p in plans if p[5]}
        if tight and redo is not None:
            note = "\n".join(f'Block {b}: "{p[2][k]['text']}" ("{p[3][k]}") in at most {p[2][k]['limit']} characters '
                             f"({p[2][k]['smaller']} in a smaller font)" for b, p in tight.items() for k in p[5])
            again, more = redo("These cells came out too long for their place:\n" + note + "\nTranslate these "
                               f"blocks again, one line per cell as before, the cells named within their limit: {WHOLE}.")
            if stats is not None:
                stats["shortened_cells"], stats["shorten_cells_seconds"] = sorted(tight), more["seconds"]
            for b in (again or {}).get("blocks", []):
                p = tight.get(b["block"])
                said = self.cell_lines(b, p[2]) if p else None
                if said:
                    p[3:] = [said, *self.cell_fonts(p[1], p[2], said)]
                    answers[b["block"]]["translation_lines"] = list(b["translation_lines"])
                    if session.memory is not None:
                        session.memory.revise(answers[b["block"]])
            if again and session.memory is not None:
                session.memory.save()
        done = {}
        for g, i, cells, said, fonts, _ in plans:
            # Put back what the block's erase covered, except where another block's erase
            # or another table's cells reach (a region widened over the next column's text).
            x0, y0, x1, y1 = i["region"]
            before = erased.copy()
            erased[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
            for o in info:
                if o is not i:
                    ox0, oy0, ox1, oy1 = o["region"]
                    erased[oy0:oy1, ox0:ox1] = before[oy0:oy1, ox0:ox1]
            holes.pop(g["block"], None)
            info.remove(i)
            boxes = [c["box"] for c in g["cells"]] + [c["cursor"] for c in g["cells"] if c["cursor"]]
            for k, (c, t) in enumerate(zip(cells, said)):
                cx, cy, cw, ch = c["box"]
                behind = [b[0] + b[2] for b in boxes if b[0] + b[2] <= cx + 1 and b is not c["box"] and same_row(b, c["box"])]
                pane = {"block": CELL_BLOCK + 100 * g["block"] + k, "lines": [g["lines"][0]],
                        "readings": [{"box": c["box"], "chars": c["chars"], "text": c["text"], "others": []}],
                        "x0": cx, "y0": cy, "x1": cx + cw, "y1": cy + ch,
                        "limit": (max(behind + [0]) + 1, c["right"] + PAD)}
                fresh, [new] = erase(frame, [pane], self.inpainter, self.frost, holes)
                rx0, ry0, rx1, ry1 = new["region"]
                erased[ry0:ry1, rx0:rx1] = fresh[ry0:ry1, rx0:rx1]
                # Written from the cell's first character, up to its `right` (Writer.window
                # keeps WRITE_MARGIN off a space wider than the region).
                new.update(space=[cx - PAD, ry0, c["right"] + WRITE_MARGIN, ry1], centred=False, box=None,
                           font=list(fonts[k]), cell=g["block"], first_font=list(self.table_font(i)))
                slot = i.get("slot") or {}
                if slot.get("align") == "center" and slot.get("rect") and not any(
                        same_row(b, c["box"]) for b in boxes if b is not c["box"]):
                    # A cell alone on its row, centred in a slot that centres its text (a
                    # name set on its window's frame): centred there too.
                    sx0, _, sx1, _ = slot["rect"]
                    if abs((cx - sx0) - (sx1 - cx - cw)) <= 3:
                        new.update(space=[sx0, ry0, sx1, ry1], centred=True, box=[sx0, ry0, sx1, ry1])
                info.append(new)
                result["blocks"].append({"block": new["block"], "part_of": new["block"], "keep": False,
                                         "japanese": c["text"], "speaker": "", "translation_lines": [t]})
            done[g["block"]] = len(cells)
        return erased, done

    @staticmethod
    def cell_lines(answer, cells):
        """The answer's translation lines, one per cell of text, or None in another count."""
        said = list(answer["translation_lines"])
        if len(said) != len(cells):
            said = [t for t in said if t.strip()]
        return said if cells and len(said) == len(cells) else None

    def cell_fonts(self, i, cells, said):
        """The font each cell is written in: the one most cells fit in (the block's first among
        equals), or for a cell that does not fit, the first narrower one it fits in; and the
        cells that fit in none."""
        measure = ImageDraw.Draw(Image.new("L", (1, 1)))
        first = self.table_font(i)
        options = [first] + (self.writer.narrower(first) if self.styled else [])
        fitting = [[self.writer.layout(measure, [t], c["right"] - c["box"][0], c["box"][3] + PAD, None, [f])[3]
                    for c, t in zip(cells, said)] for f in options]
        best = max(range(len(options)), key=lambda n: (sum(fitting[n]), -n))
        fonts = [options[best] if fitting[best][k] else
                 next((options[n] for n in range(best + 1, len(options)) if fitting[n][k]), options[-1])
                 for k in range(len(cells))]
        return fonts, [k for k in range(len(cells)) if not any(f[k] for f in fitting)]

    def translate(self, frame_png_block, lines, groups, session, marks=None, scroll=None, known=None, shown=None,
                  differ=None, gate=None):
        """Stage 6, translating, then stage 7, checking it. With `scroll` (Pipeline.split), the
        scrolling lines are asked for apart, a slot each, the known ones given as they are. With
        `known` (block: its answer from the memory), those blocks are given with their
        translation and only the others are asked for. With `shown` (`run`), the translation on
        screen of the text's first lines, to keep (REVISE). With `differ` ([{"japanese",
        "translation_lines"}]), the translation the player saw, another one asked for (DIFFER).
        With `gate` (`run`), the first call (and its fallback on a refusal) goes through it;
        stage 7, which reads and writes the glossary, comes after, the server's lock held again."""
        if not self.client:
            # Offline check of the rest of the chain: the reading stands in for a translation.
            result = {"blocks": [{"block": g["block"], "part_of": g["block"], "keep": not any(has_japanese(lines[i]) for i in g["lines"]),
                                  "japanese": "", "speaker": "",
                                  "translation_lines": ["[" + " ".join(lines[i]["meiki"] for i in g["lines"]) + "]"]}
                                 for g in groups]}
            if scroll:
                result["scroll"] = [{"line": l["index"], "japanese": "", "translation_lines": ["[" + l["text"] + "]"]}
                                    for l in scroll["lines"] if not l["cut"] and not l["known"]]
            return result, {"seconds": 0}
        history = session.history[-HISTORY:]
        parts = self.request(frame_png_block, lines, groups, session, marks, scroll, known, shown)
        if differ:
            parts.insert(-1, differ_part(differ))
        # One call reads and translates; effort low translates as well as medium, and faster.
        system = self.system + (SCROLL.format(lines=scroll["slot_lines"], chars=scroll["chars"]) if scroll else "") \
            + (KNOWN if known else "") + (REVISE if shown else "") + (DIFFER if differ else "") + self.glossed() \
            + (BOX if any(g.get("box") is not None for g in groups) else "") + (speech.PROMPT if self.speech else "")
        schema = self.schema(scroll)

        def call():
            result, stats = ask(self.client, system, parts, schema, effort="low", model="claude-opus-5-5",
                                max_tokens=MAX_TOKENS, speed="fast" if self.fast else None)
            if stats.get("stop") == "refusal":
                # A refusal of plain game text is a false alarm: another model is asked once.
                seconds = stats.get("seconds", 0)
                result, stats = ask(self.client, system, parts, schema, effort="low", model=FALLBACK_MODEL,
                                    max_tokens=MAX_TOKENS)
                stats = stats | {"refused_first": True, "seconds": stats.get("seconds", 0) + seconds}
            return result, stats
        result, stats = gate(call) if gate is not None else call()
        if not result:
            return result, stats
        result = self.check(result, stats, parts, lines, history)
        result = self.keep_names(session, result, stats, system, parts, scroll)
        result = self.keep_address(session, result, stats, system, parts, scroll)
        self.learn(session, result, stats)
        return result, stats

    def keep_names(self, session, result, stats, system, parts, scroll=None):
        """Stage 7 for names: the answer against the glossary (names.check). A near spelling is
        corrected in place; a name agreed in advance or chosen by a person written in another
        form has its blocks asked again once with names_again, and corrected again."""
        if session.glossary is None or not (self.glossary or self.names) or not result.get("blocks"):
            return result
        fixed, wrong = agreed.check(result["blocks"], session.glossary)
        wrong = {b: items for b, items in ((b, [(t, e) for t, e in items if agreed.rank(e) >= 1])
                                           for b, items in wrong.items()) if items}
        if wrong:
            stats["names_wrong"] = sum(len(v) for v in wrong.values())
        if wrong and self.names_again:
            try:
                again, more = ask(self.client, system, parts + [{"type": "text", "text": agreed.note(wrong)}],
                                  self.schema(scroll), effort="low", model="claude-opus-5-5", max_tokens=MAX_TOKENS,
                                  speed="fast" if self.fast else None)
            except Exception as e:  # the first answer stands: the screen is not lost for a name
                again, more = None, {"error": f"{type(e).__name__}: {e}"}
                stats["names_again_error"] = more["error"]
            stats["names_again_seconds"] = more.get("seconds")
            for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
                stats[k] = stats.get(k, 0) + more.get(k, 0)  # the journal's cost counts the call
            if again and again.get("blocks"):
                redone = {b["block"]: b for b in again["blocks"] if b["block"] in wrong}
                result["blocks"] = [redone.get(b["block"], b) for b in result["blocks"]]
                more_fixed, still = agreed.check(result["blocks"], session.glossary)
                fixed += more_fixed
                stats["names_still"] = sum(len(v) for b, v in still.items() if b in wrong)
        if fixed:
            stats["names_fixed"] = [f"{f['was']}→{f['now']}" for f in fixed]
        return result

    def request(self, frame_png_block, lines, groups, session, marks=None, scroll=None, known=None, shown=None):
        """The translation request (content_with_frame), with the glossary's terms on this screen
        when the glossary is on."""
        parts = content_with_frame(frame_png_block, lines, groups, session.history[-HISTORY:], marks, scroll, known,
                                   shown)
        if (self.glossary or self.names) and session.glossary is not None:
            found = session.glossary.on_screen([l.get(k) for l in lines for k in ("meiki", "paddle", "vision")])
            if found:
                parts.insert(-1, {"type": "text", "text": terms.listed(found)})
        if session.game.notes:
            parts.insert(-1, {"type": "text", "text": session.game.text()})
        if self.story:
            context = self.story_context(session, lines)
            if context:
                # First, so it and the system prompt are the cached prefix (common.ask): it changes
                # only when a character is met or a summary is written.
                parts.insert(0, {"type": "text", "text": context, "cache_control": {"type": "ephemeral"}})
        return parts

    def story_context(self, session, lines):
        """The story's block for this screen (story.Story.context), its characters on screen met."""
        st = session.story
        if not st.sheet and not st.summary:
            return ""
        st.meet([l.get(k) for l in lines for k in ("meiki", "paddle", "vision")], glossary=session.glossary)
        ident = (session.seed.read().get("identity") or {}) if session.seed is not None else {}
        return st.context(ident.get("title"), reduced=not self.story_full)

    def keep_address(self, session, result, stats, system, parts, scroll=None):
        """Stage 7 for the address table (story.check): blocks whose speaker says "you" in the
        other form than the table's are asked again once, naming the pairs."""
        st = session.story
        if not self.story or not result.get("blocks") or not st.sheet.get("address"):
            return result
        wrong = stories.check(result["blocks"], st, session.history)
        if not wrong:
            return result
        stats["address_wrong"] = sum(len(v) for v in wrong.values())
        try:
            again, more = ask(self.client, system, parts + [{"type": "text", "text": stories.note(wrong, st)}],
                              self.schema(scroll), effort="low", model="claude-opus-5-5", max_tokens=MAX_TOKENS,
                              speed="fast" if self.fast else None)
        except Exception as e:
            again, more = None, {"error": f"{type(e).__name__}: {e}"}
            stats["address_again_error"] = more["error"]
        stats["address_again_seconds"] = more.get("seconds")
        for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            stats[k] = stats.get(k, 0) + more.get(k, 0)
        if again and again.get("blocks"):
            redone = {b["block"]: b for b in again["blocks"] if b["block"] in wrong}
            result["blocks"] = [redone.get(b["block"], b) for b in result["blocks"]]
            stats["address_still"] = sum(len(v) for v in stories.check(result["blocks"], st, session.history).values())
        return result

    def tell(self, session):
        """After a screen: the story's history kept in the seed, the speakers met, and a summary
        on its own thread when due."""
        st = session.story
        st.save()
        if not self.story or not self.client or not st.due():
            return
        st.busy = True

        def work():
            try:
                st.summarize(self.client, journal=self.on_call)
            finally:
                st.busy = False
        threading.Thread(target=work, daemon=True, name="story").start()

    def glossed(self):
        """The prompt's part for the glossary: listing the screen's terms (TERMS) when it is on,
        else writing the names given as given (NAMES), or nothing."""
        return self.terms if self.glossary else NAMES if self.names else ""

    def learn(self, session, result, stats=None):
        """The terms of an answer into the game's glossary when it is on; else, with names, the
        names the answer wrote as blocks of their own (`terms.names`)."""
        if not (self.glossary or self.names) or session.glossary is None or not result:
            return
        blocks = result.get("blocks")
        listed = (result.get("terms") if self.glossary else terms.names(blocks)) or []
        listed = listed + [t for t in terms.speakers(blocks) if all(t["japanese"] != x.get("japanese") for x in listed)]
        session.glossary.learn(listed, seq=session.order)
        session.glossary.meet(agreed.unknown(blocks, session.glossary))
        session.glossary.save()
        if stats is not None:
            stats["terms"] = len(listed or [])

    def schema(self, scroll=None):
        """The answer's form: with part_of when the translator may join blocks, with terms when
        the glossary is on, with say and tone when the translation is spoken (speech.py)."""
        if not self.join:
            form = {**SCROLL_SCHEMA, "properties": {**SCROLL_SCHEMA["properties"], "blocks": ALONE["properties"]["blocks"]}} \
                if scroll else ALONE
        else:
            form = SCROLL_SCHEMA if scroll else SCHEMA
        if self.speech:
            form = speech.schema(form)
        if not self.glossary:
            return form
        return {**form, "properties": {**form["properties"], "terms": TERMS_SCHEMA},
                "required": form["required"] + ["terms"]}

    def check(self, result, stats, parts, lines, history):
        """Stage 7: the translator may write in what it knows of the game; a name the screen
        does not show is logged, and with recheck the screen is asked again once, naming what
        was added."""
        readings = [l[k] for l in lines for k in ("meiki", "paddle", "vision")]
        added = added_names(result["blocks"], readings, history)
        if not added:
            return result
        stats["added"] = added
        if not self.recheck:
            return result
        note = "\n".join(f"Block {b}: {', '.join(ns)}" for b, ns in added.items())
        again, more = ask(self.client, self.system + self.glossed(), parts + [{"type": "text", "text":
                          "A first translation named people or things this screen does not show:\n" + note
                          + "\nUnless the screen or the earlier screens do show them, translate again "
                          "without them, adding nothing that is not on screen."}],
                          self.schema(), effort="low", model="claude-opus-5-5", max_tokens=MAX_TOKENS,
                            speed="fast" if self.fast else None)
        stats["recheck_seconds"] = more["seconds"]
        if again:
            redone = {b["block"]: b for b in again["blocks"] if b["block"] in added}
            result["blocks"] = [redone.get(b["block"], b) for b in result["blocks"]]
            stats["added_after"] = added_names(result["blocks"], readings, history)
        return result

    def again(self, frame_block, lines, groups, session, marks, note, known=None, shown=None):
        """The writer's re-ask for blocks too long (`redo` in run): the same request with `note`.
        With the glossary, the terms' short forms are in the request, and a short form the
        answer gives a term that had none is kept. With `known`, the blocks the memory gave;
        with `shown`, the translation on screen of the text's first lines."""
        again, more = ask(self.client, self.system + (KNOWN if known else "") + (REVISE if shown else "")
                          + self.glossed() + (BOX if any(g.get("box") is not None for g in groups) else "")
                          + (speech.PROMPT if self.speech else ""),
                          self.request(frame_block, lines, groups, session, marks, known=known, shown=shown)
                          + [{"type": "text", "text": note}],
                          self.schema(), effort="low", model="claude-opus-5-5", max_tokens=MAX_TOKENS,
                            speed="fast" if self.fast else None)
        self.learn(session, again)
        return again, more

    def keys(self, frame, groups, earlier=()):
        """Stage 5's key for each block: its text's ink, over the earlier frames too if any.
        With live_figures, each group also gets its key without the figures' ink ("free"), the
        same when MeikiOCR read no figure in it, and the shape of each figure's digit ("digits":
        [(digit, memory.glyph)])."""
        keys = {g["block"]: ink_key(frame, g["readings"], earlier) for g in groups}
        if self.live_figures:
            for g in groups:
                g["digits"] = [(unicodedata.normalize("NFKC", c["char"]), glyph(frame, c["box"]))
                               for r in g["readings"] for c in r.get("chars") or () if figure_runs(c.get("char"))]
                g["free"] = ink_key(frame, g["readings"], earlier, True) if figure_boxes(g["readings"]) \
                    else keys[g["block"]]
        return keys

    def recall(self, frame, lines, session, earlier=(), trace=None, partial=None):
        """Stage 5, before reading: the blocks and their translations when every block of the
        screen is already in the game's memory, else None. With `trace` (a dict), each block's
        key and whether the memory knows it are put there. With `partial` (a dict), a screen
        the memory knows only in part puts there its blocks, their keys and what is known."""
        if not session.memory or not lines:
            return None
        for l in lines:
            # MeikiOCR alone: stage 5 is told the other readers did not read (docgroup.content).
            l.update(paddle="", manga="", vision="", others_unread=True)
        session.at_size(frame)
        grouped = self.group(lines, session.japanese(lines), frame, session.templates, self.regions_for(frame, session),
                             self.windows_seen)
        if not grouped:
            return None
        groups, scroll = self.split(frame, grouped, session, earlier)
        keys = self.keys(frame, groups, earlier)
        sigs = self.sigs(frame, groups, earlier)
        known, part = self.known(session, groups, keys, sigs)
        if trace is not None:
            trace["recall"] = [{"block": g["block"], "lines": g["lines"], "key": keys[g["block"]],
                                "known": bool(known[g["block"]])}
                               | ({"part_of": part[g["block"]][0]} if g["block"] in part else {}) for g in groups]
            if scroll:
                trace["scroll"] = [{"line": l["index"], "box": list(l["box"]), "key": l["key"], "cut": l["cut"],
                                    "known": l["known"]} for l in scroll["lines"]]
        if partial is not None:
            partial.update(groups=groups, keys=keys, known=known, part=part, scroll=scroll, sigs=sigs)
        if not all(known.values()):
            return None
        if scroll and not all(l["known"] for l in scroll["lines"] if not l["cut"]):
            return None
        return groups, {"blocks": served(known, part)}, scroll

    def sigs(self, frame, groups, earlier=()):
        """Each block's ink and line boxes (memory.ink_sig), and whether it is over compressed
        video, its ink then compared loosely (Memory.near): with steady_keys for every block,
        else for the blocks over video only (their keys hold only by chance: the video's noise),
        None when there are none."""
        out = {}
        for g in groups:
            loose = bool(earlier) and video_lines(frame, g["readings"], REACH)
            sig = ink_sig(frame, g["readings"], earlier) if self.steady_keys or loose else None
            out[g["block"]] = (sig, [r["box"] for r in g["readings"]], loose)
        return out if any(v[0] is not None for v in out.values()) else None

    def known(self, session, groups, keys, sigs=None):
        """What the memory knows of each block (block: ink key): ({block: its entry, or for a
        block of a joined text (first block, place in the text, the text's entry), or None},
        {block: the same for the joined texts' blocks}). A block is known only with the
        figures MeikiOCR read in it and in the shape it had when it was kept. With block_memory,
        a block the API found no text in before is known as that (BLANK). With `sigs`
        (steady_keys), a block whose key is not known may be found by its ink (Memory.near).
        With live_figures, a known block whose figures MeikiOCR reads otherwise than when it was
        kept is given with the figures read now in their place (memory.fill), and is not known
        when they cannot be placed for sure; a block whose key is not known is then looked up by
        its key without the figures (`keys`), with the figures placed the same way."""
        if self.live_figures:
            return self.known_live(session, groups, keys, sigs)
        # Texts the translator joined first, then each other block on its own.
        joined = session.memory.joined(keys) if self.join else []
        part = {b: (members[0], n, j) for members, j in joined for n, b in enumerate(members)}
        known = {b: (part.get(b) or session.memory.get(k) or (self.block_memory and session.memory.is_blank(k) and BLANK)
                     or None) for b, k in keys.items()}
        if self.asking:
            # A text marked for a re-check (the glossary changed since) is asked again.
            known = {b: None if v is not None and b not in part and isinstance(v, dict) and v.get("recheck") else v
                     for b, v in known.items()}
        # A block is known only with the figures it had and in its shape: figures in another
        # colour than the text are out of its key (a unit's stats panel has one key for all units).
        figures, shapes = digits_of(groups), shapes_of(groups)
        for b, k in keys.items():
            if b not in part and known[b] and not (session.memory.same_figures(k, figures[b])
                                                   and session.memory.same_shape(k, shapes[b])):
                known[b] = None
        if sigs:
            for b, v in known.items():
                if v is None and sigs[b][0] is not None:
                    near = session.memory.near(sigs[b][0], sigs[b][1], figures[b], shapes[b], loose=sigs[b][2])
                    known[b] = near and {**near, "near": True}
        return read_only(groups, known, part), part

    def known_live(self, session, groups, keys, sigs=None):
        """`known` with live_figures."""
        mem = session.memory
        runs, shapes, bare = runs_of(groups), shapes_of(groups), shapes_of(groups, figures=False)
        joined = mem.joined(keys) if self.join else []
        part = {b: (members[0], n, j) for members, j in joined for n, b in enumerate(members)}
        free = {g["block"]: g.get("free") for g in groups}
        sure = {g["block"]: mem.sure_digits(g.get("digits", ())) for g in groups}
        figures = digits_of(groups)
        known = {}
        for b, k in keys.items():
            if b in part:
                known[b] = part[b]
            elif mem.get(k) and self.asking and mem.get(k).get("recheck"):
                known[b] = None  # the glossary changed since: asked again
            elif mem.get(k):
                # As without live_figures (the same figures and shape), else with the figures placed.
                if mem.same_shape(k, shapes[b]) and mem.same_figures(k, figures[b]):
                    known[b] = mem.get(k)
                else:
                    known[b] = mem.same_bare(k, bare[b]) and fill(mem.get(k), mem.runs.get(k), runs[b], sure[b], True,
                                                                  k in mem.cells) or None
            elif free[b] and mem.get(free[b]):
                k = free[b]
                known[b] = mem.same_bare(k, bare[b]) and fill(mem.get(k), mem.runs.get(k), runs[b], sure[b],
                                                              cells=k in mem.cells) or None
            else:
                known[b] = self.block_memory and mem.is_blank(k) and BLANK or None
            if known[b] is None and sigs and sigs[b][0] is not None:
                near = mem.near(sigs[b][0], sigs[b][1], figures[b], shapes[b], loose=sigs[b][2])
                known[b] = near and {**near, "near": True}
        return read_only(groups, known, part), part

    def partial(self, session, groups, keys, sigs=None):
        """With block_memory, the answer the memory gives for the blocks of a screen it knows in
        part (block: ink key), as {block: answer}; None when it knows none of them or is off.
        A block whose translation has figures MeikiOCR does not read in it now (a turn count in
        another colour, a figure beside the block: out of its key) is asked again: its figures
        may have changed. A screen known whole is drawn from the memory as before."""
        if not self.block_memory or session.memory is None:
            return None
        known, part = self.known(session, groups, keys, sigs)
        figures = digits_of(groups)
        known = {b: v for b, v in known.items() if v and (b in part or digits_of_text(v["japanese"]) in ("", figures[b]))}
        return {b["block"]: b for b in served(known, part)} or None

    def box_mark(self, groups, lines, session):
        """Marks the blocks that are a dialogue box scrolling a line at a time (g["box"]): a
        block whose first lines are the last lines of a block at the same place on the last
        screen translated (the box moved its text up and new lines came in under it), or a block
        of two lines or more where such a box was seen before. g["box"] = {"shown": [slot or
        None for each line kept], "before": [(japanese, translation)] of the lines scrolled away
        in the same utterance}."""
        if not self.boxes:
            return
        by = {l["index"]: l for l in lines}
        for g in groups:
            texts = [line_text(by[i]) for i in g["lines"] if i in by]
            rect = (g["x0"], g["y0"], g["x1"], g["y1"])
            step = None
            placed = any(box_near(r, rect) for r in session.box_places)
            for q in session.last:
                k = scrolled(q["texts"], texts, whole=placed and bool(q["slots"]))
                if k and box_near(q["rect"], rect):
                    step = (q, k)
                    break
            if step:
                q, k = step
                if not any(box_near(r, rect) for r in session.box_places):
                    session.box_places.append(rect)
                gone = list(zip(q["japanese"], q["slots"]))[:-k] if q["slots"] else \
                    ([("\n".join(q["japanese"][:-k]), q["translation"])] if q["translation"] else [])
                before = utterance(q["before"] + gone, session.game.opens)
                g["box"] = {"shown": q["slots"][-k:] if q["slots"] else [None] * k,
                            "japanese": q["japanese"][-k:], "before": before}
            elif len(texts) >= 2 and placed:
                g["box"] = {"shown": [], "japanese": [], "before": []}

    def box_whole(self, session, groups, keys, sigs=None):
        """The answer for a screen with nothing new to ask: a dialogue box all of whose lines were
        shown on the screen before (it scrolled and the next line has not come yet, or the same
        lines were caught again), every other block known to the memory. None otherwise."""
        boxes = {g["block"]: g["box"] for g in groups if g.get("box") and len(g["box"]["shown"]) == len(g["lines"])
                 and all(g["box"]["shown"])}
        if not boxes:
            return None
        known, part = self.known(session, groups, keys, sigs) if session.memory is not None else ({}, {})
        out = []
        for g in groups:
            b = g["block"]
            if b in boxes:
                out.append({"block": b, "part_of": b, "keep": False, "japanese": "\n".join(boxes[b]["japanese"]),
                            "speaker": "", "translation_lines": list(boxes[b]["shown"])})
            elif known.get(b) and b not in part:
                out.append(dict(known[b], block=b, part_of=b))
            else:
                return None
        return {"blocks": out}

    @staticmethod
    def box_answer(groups, result, stats=None):
        """A dialogue box's answer (box_mark) held to its form: as many translation lines as
        Japanese lines, the ones shown before as they were. An answer of another shape is left as
        it is (its lines then have no slots of their own: stats' "box_shape")."""
        by = {b["block"]: b for b in result.get("blocks", [])}
        for g in groups:
            b, box = by.get(g["block"]), g.get("box")
            if not b or box is None:
                continue
            got = [t for t in b["translation_lines"] if t.strip()]
            if len(got) != len(g["lines"]):
                if stats is not None:
                    stats.setdefault("box_shape", []).append(g["block"])
                continue
            for n, slot in enumerate(box["shown"]):
                if slot:
                    got[n] = slot
            b["translation_lines"] = got

    def box_note(self, session, groups, lines, result):
        """The screen's blocks as the next one's box_mark compares them: place, each line's text
        and Japanese, and its slot when the block's translation has a line per line."""
        by = {l["index"]: l for l in lines}
        answers = {b["block"]: b for b in result.get("blocks", [])}
        last = []
        for g in groups:
            b = answers.get(g["block"])
            if b is None:
                continue
            texts = [line_text(by[i]) for i in g["lines"] if i in by]
            ja = [j for j in (b.get("japanese") or "").split("\n") if j.strip()]
            tr = [t for t in b.get("translation_lines") or [] if t.strip()]
            if len(ja) != len(texts):
                ja = [by[i].get("meiki") or "" for i in g["lines"] if i in by]
            last.append({"rect": (g["x0"], g["y0"], g["x1"], g["y1"]), "texts": texts, "japanese": ja,
                         "slots": tr if len(tr) == len(texts) else None, "translation": " ".join(tr),
                         "before": (g.get("box") or {}).get("before", []), "age": 0})
        if not session.latest():
            return  # a late answer: the next screen follows on from the newer ones
        # A block of the screens before stays a while where nothing new was read (a screen
        # caught as the box scrolled, a menu over it).
        kept = [dict(q, age=q["age"] + 1) for q in session.last
                if q["age"] + 1 < BOX_AGE and not any(box_near(q["rect"], n["rect"]) for n in last)]
        session.last = last + kept

    def split(self, frame, groups, session, earlier=(), moving=None):
        """The blocks that do not scroll, and the ones that do as one scrolling text: {lines:
        [{index, box, text, key, cut, known, entry}], column, font, chars, slot_lines}, or None:
        `font` is the one its slots are drawn in, `chars` and `slot_lines` what a slot holds in it. Only with a memory of lines and
        earlier frames; without, or when nothing scrolls, the blocks are all kept as they are.
        Text that moves along its lines (a marquee looping at the bottom of the screen) is
        neither: it is left as it is, and with `moving` (a list) its lines' boxes are put there."""
        if session.lines is None or not earlier:
            return groups, None
        still, lines, along = [], [], []
        for g in groups:
            # Only text can scroll: Japanese read in it, lines a glyph high (not specks).
            text = any(JAPANESE.search(r["text"] or "") for r in g["readings"]) and \
                all(min(r["box"][2:]) >= LINE_MIN for r in g["readings"])
            shifts = scroll_shifts(frame, g["readings"], earlier) if text else None
            if shifts is None:
                still.append(g)
                continue
            if marquee(g["readings"], shifts):
                along.append(g)
                continue
            for i, r, k in zip(g["lines"], g["readings"], line_keys(frame, g["readings"], earlier, shifts)):
                entry = session.lines.get(k)
                lines.append({"index": i, "box": tuple(int(v) for v in r["box"]), "text": r["text"], "key": k,
                              "cut": cut(r["box"], frame.shape), "known": entry is not None, "entry": entry})
        if along:
            # The pieces the screen's edges cut on a marquee's rows are more of it.
            rows = [r["box"] for g in along for r in g["readings"]]
            more = [g for g in still if all(cut(r["box"], frame.shape) and any(same_rows(r["box"], b) for b in rows)
                                            for r in g["readings"])]
            still = [g for g in still if g not in more]
            if moving is not None:
                moving += [r["box"] for g in along + more for r in g["readings"]]
        if not lines:
            return still, None
        # A block cut by the screen's edge next to scrolling text is a line of it coming in or
        # going out: too little of it shows to find its motion, and it gets no key either way.
        edge = [g for g in still if all(cut(r["box"], frame.shape) for r in g["readings"])]
        still = [g for g in still if g not in edge]
        still = self.identify(frame, session, lines, still, earlier)
        lines += [{"index": i, "box": tuple(int(v) for v in r["box"]), "text": r["text"], "key": None,
                   "cut": True, "known": False, "entry": None} for g in edge for i, r in zip(g["lines"], g["readings"])]
        # Reading order: rows top to bottom, columns (vertical Japanese) right to left.
        column = sum(l["box"][3] > l["box"][2] for l in lines) > len(lines) / 2
        lines.sort(key=(lambda l: -l["box"][0]) if column else (lambda l: l["box"][1]))
        whole = [l["box"] for l in lines if not l["cut"]] or [l["box"] for l in lines]
        known = next((l["entry"] for l in lines if l["entry"]), None)
        font = (known and session.lines.font(known["scroll"])) or self.scroll_font(whole)
        # The passage so far: its lines above the screen's, for the sentence they begin.
        before = []
        if known:
            top = min(l["entry"]["offset"][1] for l in lines if l["entry"] and l["entry"]["scroll"] == known["scroll"])
            before = [e for e in session.lines.passage(known["scroll"]) if e["offset"][1] < top - SAME_PLACE]
        return still, {"lines": lines, "column": column, "font": font, "number": known and known["scroll"],
                       "before": before[-PASSAGE_BEFORE:], **self.slot_room(frame.shape, whole, font)}

    def identify(self, frame, session, lines, still, earlier=()):
        """One version per line: the scrolling lines whose key the memory of lines does not know,
        found by their text where their passage puts them (Lines.identify), are that line, and
        their key is kept as another view of it. A still block beside scrolling text whose every
        line is a line of its passage where it puts it (lines that did not move between the
        earlier frames: the scroll's step came between them) is those lines too. Returns the
        still blocks left."""
        mem = session.lines
        if not mem.entries:
            return still
        near = [g for g in still if all(JAPANESE.search(r["text"] or "") and not cut(r["box"], frame.shape)
                                        for r in g["readings"])]
        seen = [(l["key"], l["box"][:2], "" if l["cut"] else l["text"], l["entry"]) for l in lines]
        at = []  # each still block's readings' places in `seen`
        for g in near:
            at.append(range(len(seen), len(seen) + len(g["readings"])))
            seen += [(None, tuple(int(v) for v in r["box"][:2]), r["text"], None) for r in g["readings"]]
        found = mem.identify(seen)
        if not found:
            return still
        for n, e in found.items():
            if n < len(lines):
                lines[n].update(entry=e, known=True, by_text=True)
                mem.alias(lines[n]["key"], e)
        taken = []
        for g, places in zip(near, at):
            if not all(n in found for n in places):
                continue
            for i, r, n in zip(g["lines"], g["readings"], places):
                k = line_keys(frame, [r], earlier, [(0, 0)] * len(earlier))[0] if earlier else None
                lines.append({"index": i, "box": tuple(int(v) for v in r["box"]), "text": r["text"],
                              "key": k, "cut": False, "known": True, "entry": found[n], "by_text": True})
                mem.alias(k, found[n])
            taken.append(g)
        if mem.dirty and self.client:
            mem.save()
        return [g for g in still if not any(g is t for t in taken)]

    def passage_at(self, session, scroll):
        """A screen is translated: when its scrolling text is not the passage translated before
        (another passage, or none: the screen changed), that passage has ended and is polished."""
        number = scroll.get("number") if scroll else None
        if session.passage is not None and number != session.passage:
            self.end_passage(session)
        if number is not None:
            session.passage = number

    def end_passage(self, session):
        """The passage last translated has ended (its text stopped or left the screen): polished
        in the background when it has provisional lines (polish.py)."""
        number, session.passage = session.passage, None
        if number is None or not self.polish or not self.client or session.lines is None:
            return None
        try:
            if not self.may_call():
                return None
            return polishing.start(self, session, number, on_error=self.on_error)
        except Exception as e:  # the screen goes on; the player is told
            if self.on_error is None:
                raise
            self.on_error(e)
            return None

    def gloss_blocks(self, session, blocks, keys):
        """Blocks drawn from the memory checked against the glossary, where it is cheap
        (names.check): a near spelling of a name is corrected in the memory too; a block that
        writes a name agreed in advance or chosen by a person otherwise is marked for a re-check,
        asked again the next time it shows."""
        g = session.glossary
        if g is None or session.memory is None or not g.terms or not (self.glossary or self.names):
            return
        todo = [b for b in blocks if b.get("japanese") and keys.get(b["block"]) and
                (keys[b["block"]], len(g.terms)) not in session.glossed]
        if not todo:
            return
        fixed, wrong = agreed.check(todo, g)
        for b in todo:
            session.glossed.add((keys[b["block"]], len(g.terms)))
            e = session.memory.get(keys[b["block"]])
            if e is None:
                continue
            if any(f["block"] == b["block"] for f in fixed):
                e["translation_lines"] = list(b["translation_lines"])
                session.memory.dirty = True
            # Once asked again for a name, a text is not asked again for it (no call at each showing).
            bad = [t for t, x in wrong.get(b["block"], ()) if agreed.rank(x) >= 1 and t not in (e.get("rechecked") or ())]
            if bad:
                e["recheck"] = sorted(set(e.get("recheck") or ()) | set(bad))
                session.memory.dirty = True
        if self.client:
            session.memory.save()

    def gloss_lines(self, session, entries):
        """Scrolling lines drawn from the memory checked against the glossary the same way: a
        near spelling corrected in place, another form of an agreed name marked for a re-check
        (its passage's polish fixes it)."""
        g = session.glossary
        if g is None or session.lines is None or not g.terms or not (self.glossary or self.names):
            return
        todo = [(i, e) for i, e in enumerate(entries) if (id(e), len(g.terms)) not in session.glossed
                and e.get("japanese") and e.get("by") != "owner"]
        if not todo:
            return
        blocks = [{"block": i, "japanese": e["japanese"], "translation_lines": list(e.get("slot") or ())}
                  for i, e in todo]
        fixed, wrong = agreed.check(blocks, g)
        with session.lines.lock:
            for (i, e), b in zip(todo, blocks):
                session.glossed.add((id(e), len(g.terms)))
                if any(f["block"] == i for f in fixed):
                    e["slot"] = b["translation_lines"]
                    session.lines.dirty = True
                bad = [t for t, x in wrong.get(i, ()) if agreed.rank(x) >= 1]
                if bad and not lines_final(e):  # a final line had the glossary in its polish
                    e["recheck"] = sorted(set(e.get("recheck") or ()) | set(bad))
                    session.lines.dirty = True
        if self.client:
            session.lines.save()

    def scroll_font(self, boxes):
        """The font a new scrolling text's slots are drawn in: the ladder's for its glyphs'
        height (a line's box across)."""
        return self.writer.pick(float(np.median([min(b[2], b[3]) for b in boxes])))

    def slot_room(self, shape, boxes, font):
        """What a scrolling line's slot holds in `font`: {chars, slot_lines}. Its length is the
        screen's width (a column's: its height) less MARGIN at either end; its depth is the
        space from one line to the next (the median step between the lines' boxes), at most
        SLOT_LINES lines of the font."""
        column = sum(b[3] > b[2] for b in boxes) > len(boxes) / 2
        length = (shape[0] if column else shape[1]) - 2 * MARGIN
        f = self.writer.font(*font)
        return {"chars": max(4, int(length // self.writer.width(f))),
                "slot_lines": self.slot_lines(f, pitch(boxes, column))}

    def slot_lines(self, font, step):
        """Lines of `font` a slot holds between two scrolling lines `step` apart, a pixel kept
        free on either side: the first line's ink, then a line's height for each more."""
        ink = self.writer.bottom(font) - self.writer.top(font, [("H", 0)])
        return max(1, min(SLOT_LINES, int((step - 2 - ink) // sum(font.getmetrics())) + 1))

    def remember(self, session, result, keys=None, local=False):
        """Stage 5, filled by stage 6: what was translated, for the next screens' context, and
        with `keys` (block: ink key), in the game's memory, the local tier's translations
        (`local`) as the API's."""
        together = joins(result["blocks"])
        member = {b for m in together.values() for b in m[1:]}
        if keys and session.memory and (self.client or local):
            # A text translated before is shown with the same words as then; a block that is
            # only a part of a joined text has no words of its own.
            result["blocks"] = [b if b["block"] in member else session.memory.first(b) for b in result["blocks"]]
            by = {b["block"]: b for b in result["blocks"]}
            for b in result["blocks"]:
                if b["block"] in together:
                    session.memory.put_joined([keys.get(m) for m in together[b["block"]]], b,
                                              [by[m]["japanese"] for m in together[b["block"]]])
                elif b["block"] not in member:
                    session.memory.put(keys.get(b["block"]), b)
            session.memory.save()
        for b in result["blocks"]:
            if b["japanese"] and b["block"] not in member:
                session.said({"japanese": b["japanese"], "translation": plain(" ".join(b["translation_lines"])),
                              **({"speaker": b["speaker"]} if b.get("speaker") else {})})
        if self.story:
            session.story.plates(result["blocks"])
            session.story.meet(speakers=[b.get("speaker") for b in result["blocks"]], glossary=session.glossary)
        self.tell(session)

    def local_tier(self, frame, session, seen, trace=None):
        """The local tier's turn on a screen the memory knows only in part (`seen`, from
        recall): ("local", readings) when the game's glyph table reads every new block whole
        and the local server is up; ("audit", readings by box) on an audit's turn, the screen
        going to the API and the readings to be compared with its; else None, the screen going
        to the API, with the reason in `trace`."""
        translator = self.translator()
        if translator is None or session.glyphs is None or not seen.get("groups"):
            return None
        start, why, readings, new = time.perf_counter(), None, {}, []
        if seen["scroll"]:
            why = "scrolling text"
        elif seen["part"]:
            why = "a text the memory knows joined"
        elif not translator.up():
            why = f"local server down ({translator.last_error})"
        else:
            blank = session.glyphs.blank
            new = [g for g in seen["groups"] if not seen["known"][g["block"]] and seen["keys"][g["block"]] not in blank]
            readings = session.glyphs.read(frame, new)
            unsure = [b for b, r in readings.items() if not r["whole"]]
            grids = [b for b, r in readings.items() if tier.grid(r["lines"])]
            why = f"not read whole: blocks {unsure}" if unsure else f"a grid of characters: blocks {grids}" if grids \
                else session.glyphs.turn(len(new))
            why = None if why == "local" else why
        if trace is not None:
            trace["local"] = {"glyphs": len(session.glyphs), "why": why, "seconds": round(time.perf_counter() - start, 3),
                              "readings": [{"block": b, "lines": r["lines"], "whole": r["whole"]}
                                           for b, r in readings.items()]}
        if why == "audit":
            return "audit", {(g["x0"], g["y0"], g["x1"], g["y1"]): "\n".join(readings[g["block"]]["lines"]) for g in new}
        return None if why else ("local", readings)

    def run_local(self, frame, session, seen, readings, t, trace=None, shown=None):
        """Stage 6 by the local tier: the blocks the memory does not know, as the glyph table
        read them, translated by the local model, the known ones from the memory. Returns what
        `run` goes on with (groups, result, stats, erased, info, holes, marks, and the request
        again for blocks too long), or None when the screen is to go to the API after all: a
        menu cell the reading does not cover, the server silent, an answer that does not parse."""
        groups, known, translator = seen["groups"], seen["known"], self.translator()
        t["ocr"] = time.perf_counter()
        erased, info, holes, marks = self.prepare(frame, groups, session)
        t["erase"] = time.perf_counter()

        def refuse(why):
            if trace is not None:
                trace["local"]["why"] = why
            return None

        asked = []
        for g in groups:
            if known[g["block"]] or g["block"] not in readings:
                continue
            r, cells = readings[g["block"]], None
            if g.get("cells"):
                if r["chars"] is None:
                    return refuse("a menu read without its characters' places")
                cells = [dict(c, text=tier.cell_text(c, r["chars"])) for c in g["cells"] if c["kind"] == "text"]
                if not all(c["text"] for c in cells):
                    return refuse("a menu cell the reading does not cover")
            asked.append({"block": g["block"], "lines": r["lines"], "max_lines": g["max_lines"],
                          "max_chars": g["max_chars"], "smaller_chars": g.get("smaller_chars", 0), "cells": cells})
        japanese = {a["block"]: "\n".join(a["lines"]) for a in asked}
        remembered = [(v["japanese"], plain(" ".join(v["translation_lines"]))) for v in known.values() if v]
        turns = [{"role": "user", "content": tier.request(asked, remembered, session.history[-HISTORY:], shown)}]
        answer, st, got = "", {}, {}
        if asked:
            try:
                answer, st = translator.ask(turns)
            except tier.Down as e:
                return refuse(f"local server: {e}")
            got = tier.parse(answer, set(japanese))
            if got is None:
                return refuse("the answer did not parse")
        t["translate"] = time.perf_counter()
        # A block the API found no text in before has no Japanese and no translation: it is
        # left as it is (Pipeline.write).
        result = {"blocks": [{"block": g["block"], "part_of": g["block"], **known[g["block"]]} if known[g["block"]] else
                             {"block": g["block"], "part_of": g["block"], "keep": False,
                              "japanese": japanese.get(g["block"], ""), "speaker": "",
                              "translation_lines": got.get(g["block"], [])} for g in groups]}
        blank = len(groups) - len(asked) - sum(bool(v) for v in known.values())
        stats = {"tier": "local" if asked else "memory", "memory": len(groups) - len(asked) - blank, "local": len(asked),
                 "local_blocks": sorted(japanese)} | ({"no_text": blank} if blank else {}) | (
                {"local_seconds": st["seconds"], "local_first": st["first"], "local_tokens": st["output_tokens"],
                 "local_prompt_tokens": st["prompt_tokens"], "local_cached_tokens": st["cached_tokens"]} if asked else {})
        if trace is not None:
            trace_blocks(trace, groups, result, "local", seen["keys"], {b: bool(v) for b, v in known.items()})
            for b in trace["blocks"]:
                if known[b["block"]] or b["block"] not in japanese:
                    b["source"] = "memory"
            trace["tier"] = stats["tier"]
        self.remember(session, result, seen["keys"], local=True)
        if seen.get("sigs") and session.memory is not None:
            session.memory.put_inks({seen["keys"][b]: v[0] for b, v in seen["sigs"].items()
                                     if v[0] is not None and seen["keys"].get(b)})
            session.memory.save()

        def again(note):
            # Asked once more in the same conversation, for the blocks the writer found too long.
            turns2 = turns + [{"role": "assistant", "content": answer},
                              {"role": "user", "content": note + "\nAnswer in the same form, with these blocks only."}]
            try:
                more, st2 = translator.ask(turns2)
            except tier.Down:
                return None, {"seconds": 0}
            redone = tier.parse(more, set(japanese), every=False) or {}
            stats["local_retry_seconds"] = round(stats.get("local_retry_seconds", 0) + st2["seconds"], 3)
            return {"blocks": [{"block": b, "part_of": b, "keep": False, "japanese": japanese[b], "speaker": "",
                                "translation_lines": ls} for b, ls in redone.items()]} if redone else None, st2

        return groups, result, stats, erased, info, holes, marks, again

    def remember_lines(self, frame, session, scroll, answers):
        """The scrolling lines translated (`answers`: line index: {japanese, translation_lines}),
        in the memory of lines with their places, and in the next screens' context. A known line
        answered again was revised now that the lines after it are seen (a provisional one only)."""
        new = [l for l in scroll["lines"] if not l["cut"] and not l["known"] and l["index"] in answers]
        revised = [l for l in scroll["lines"] if l["known"] and l.get("entry") and l["index"] in answers]
        for l in new:
            a = answers[l["index"]]
            if a["japanese"]:
                session.said({"japanese": a["japanese"], "translation": plain(" ".join(a["translation_lines"]))})
        self.tell(session)
        if session.lines is None or not self.client:
            return
        known = [l for l in scroll["lines"] if l["known"]]
        seen = known + new  # known lines first: they give the new ones their places
        anchor = next(((l["entry"], l["box"][:2]) for l in known if l.get("entry")), None)
        number = session.lines.put([(l["key"], l["box"][:2]) for l in seen],
                                   [{} if l["known"] else {"w": l["box"][2], "h": l["box"][3],
                                                           "japanese": answers[l["index"]]["japanese"],
                                                           "slot": answers[l["index"]]["translation_lines"]} for l in seen],
                                   anchor=anchor)
        if session.lines.font(number) is None:
            session.lines.set_font(number, scroll["font"])  # the one the translator was given limits in
        session.lines.set_room(number, scroll["chars"], scroll["slot_lines"])
        # A line revised (or polished) since this screen was asked, by a newer screen's answer
        # that came first, keeps that version: an answer never undoes one made after it was asked.
        since = scroll.get("started")
        n = sum(session.lines.revise(l["entry"], answers[l["index"]]["translation_lines"], why="revised in play")
                for l in revised if since is None or (l["entry"].get("t") or 0) <= since + 0.1)  # t is kept to 0.1 s
        if n:
            scroll["revised"] = n
        session.lines.save()
        if not session.behind():  # a late answer does not take the passage back
            session.passage = number
        for l in new:
            l["entry"] = session.lines.get(l["key"])
            l["known"] = l["entry"] is not None

    def placed(self, frame, scroll, session, answers=None):
        """Where each scrolling line's slot is drawn, as (entry with w, h and slot, (x, y)): every
        line of the text the known lines place wholly on the screen over a line read there that
        is known as that same line (other text in the same slot is not that line). A
        line the screen's edge cuts (coming in, going out) is left as it is: a translated line
        shows whole or not at all. Without a memory of lines (offline), each answered line in
        its own place."""
        if session.lines is None or not self.client and answers is not None:
            return [({"w": l["box"][2], "h": l["box"][3], "slot": answers[l["index"]]["translation_lines"]}, l["box"][:2])
                    for l in scroll["lines"] if l["index"] in (answers or {})]
        out = []
        where = session.lines.place([(l["key"], l["box"][:2]) for l in scroll["lines"] if l["known"]],
                                    frame.shape, [(l["entry"], l["box"][:2]) for l in scroll["lines"]
                                                  if l["known"] and l.get("by_text")])
        where = self.ink_base(frame, session, where)
        for e, (x, y) in where:
            box = (x, y, e["w"], e["h"])
            read = next((l for l in scroll["lines"] if l.get("entry") is e
                         and overlap(l["box"], (x, y, x + e["w"], y + e["h"]))
                         >= 0.5 * min(e["w"] * e["h"], l["box"][2] * l["box"][3])), None)
            if not cut(box, frame.shape) and read is not None:
                if read["box"][2] > e["w"] + 2:
                    # Read wider than the memory has it (first read while it typed out, or cut):
                    # erased and drawn over what is read now, or its end stays in Japanese.
                    e = dict(e, w=read["box"][2], _of=e)
                # Where the offsets put it, all lines on one base: the box each look reads is a
                # pixel or a few off now and then (4 over a prologue's light map), and a
                # line drawn there jumps at the redraw. Where the line is read when that is
                # further off: a row MeikiOCR read in pieces gives its lines offsets some pixels
                # off across (a scrolling letter: the slot drawn 29 px to the left, cut by the
                # screen's edge, the line's end left bare).
                out.append((e, tuple(p if abs(r - p) <= READ_FAR else r for p, r in zip((x, y), read["box"][:2]))))
        return one_row(out)

    @staticmethod
    def entry_of(e):
        """The memory's own entry of a line placed (a copy made for this draw names it)."""
        return e.get("_of", e)

    def ink_base(self, frame, session, where):
        """The lines Lines.place put (entry, (x, y)), all moved by the same few pixels so that
        the ink of the lines placed last time lands where it is now: the passage's origin is found
        from the boxes the reader gives, a pixel off now and then, and the core, which follows the
        ink, would show the lines a pixel off at the next redraw. Within READ_OFF pixels of
        where the boxes put it, when half the ink at least holds there."""
        if not where:
            session.line_base = None
            return where
        e0, (x0, y0) = where[0]
        number, base = e0.get("scroll"), (x0 - e0["offset"][0], y0 - e0["offset"][1])
        last, best = session.line_base, (0, 0)
        if last is not None and last[0] == number and len(last[2][0]):
            h, w = frame.shape[:2]
            ys, xs, colours = last[2]
            top = -1.0
            for dy in range(-READ_OFF, READ_OFF + 1):
                for dx in range(-READ_OFF, READ_OFF + 1):
                    y = ys + base[1] + dy - last[1][1]
                    x = xs + base[0] + dx - last[1][0]
                    ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
                    if ok.sum() < 8:
                        continue
                    near = np.abs(frame[y[ok], x[ok]].astype(np.int16) - colours[ok]).sum(axis=1) <= INK_NEAR
                    held = float(near.mean())
                    if held > top or held == top and abs(dy) + abs(dx) < abs(best[0]) + abs(best[1]):
                        top, best = held, (dy, dx)
            if top < 0.5:
                best = (0, 0)
        where = [(e, (x + best[1], y + best[0])) for e, (x, y) in where]
        base = (base[0] + best[1], base[1] + best[0])
        whole = [(x, y, e["w"], e["h"]) for e, (x, y) in where if not cut((x, y, e["w"], e["h"]), frame.shape)]
        ys, xs = np.nonzero(text_ink(frame, whole)) if whole else (np.zeros(0, int), np.zeros(0, int))
        k = len(ys) // INK_SAMPLES + 1
        ys, xs = ys[::k], xs[::k]
        session.line_base = (number, base, (ys, xs, frame[ys, xs].astype(np.int16)))
        return where

    def erase_lines(self, frame, erased, placed, holes):
        """Frosted glass over each placed scrolling line, a little longer than its box; the
        erase's info for them, numbered from LINE_BLOCK."""
        h, w = frame.shape[:2]
        groups = []
        for i, (e, (x, y)) in enumerate(placed):
            column = e["h"] > e["w"]
            gx, gy = (0, WIDEN) if column else (WIDEN, 0)
            groups.append({"block": LINE_BLOCK + i, "lines": [0], "x0": max(0, x - gx), "y0": max(0, y - gy),
                           "x1": min(w, x + e["w"] + gx), "y1": min(h, y + e["h"] + gy)})
        groups = [g for g in groups if g["x1"] > g["x0"] and g["y1"] > g["y0"]]
        return erase(erased, groups, self.inpainter, self.frost, holes) if groups else (erased, [])

    def cover_glass(self, frame, erased, out, info, holes, found=()):
        """Each block's and scrolling line's glass grown to cover its translation too (erase.cover),
        kept off the text left as it is (the lines found that no pane of it holds: figures, a
        name in Latin letters, a block kept), off the in-game indicator's corner and inside the
        screen. Returns (erased, out)."""
        w = frame.shape[1]
        avoid = [(x, y, x + bw, y + bh) for x, y, bw, bh in (l["box"] for l in found)]
        avoid.append((w - INDICATOR[0], 0, w, INDICATOR[1]))
        return cover(frame, erased, out, info, holes, self.frost, avoid)

    def write_lines(self, frame, img, placed, session, inks=()):
        """Each placed line's slot written centred on the line, along a column turned a quarter
        clockwise, in the text's own colour with a one-pixel shadow, cut by the screen's edges.
        Every slot of a scrolling text is drawn in its font, wrapped to the slot's length; when
        one does not fit the space to the next line, the whole text steps to the ladder's next
        narrower font, and keeps it. Returns the frame, the font used, whether every slot fitted
        (if none of the ladder's fonts fits one, the narrowest is used and lines may overlap) and
        each slot's rectangle (x0, y0, x1, y1) on the frame and the rectangle its text's pixels
        fill (None for a slot left empty). The colour is the game's for its
        scrolling text (Lines.ink): the fill the erase read on the lines (`inks`, colours.py: the
        fill told from its outline or shadow by where its pixels are), else the colour most of
        their ink has, snapped to the palette the game's looks have taught."""
        h, w = frame.shape[:2]
        whole = [(x, y, e["w"], e["h"]) for e, (x, y) in placed if not cut((x, y, e["w"], e["h"]), frame.shape)]
        fills = [tuple(int(v) for v in i["fill"]) for i in inks if i and i.get("fill") is not None]
        if fills:
            colour = max(set(fills), key=fills.count)
        else:
            ink = frame[text_ink(frame, whole)] if whole else np.zeros((0, 3), np.uint8)
            values, counts = np.unique(ink.reshape(-1, 3), axis=0, return_counts=True)
            colour = tuple(int(v) for v in values[counts.argmax()]) if len(values) else (255, 255, 255)
        if session.lines is not None and (fills or whole):
            colour = session.lines.ink("scroll", colour)
        boxes = [(x, y, e["w"], e["h"]) for e, (x, y) in placed]
        column = sum(b[3] > b[2] for b in boxes) > len(boxes) / 2
        length = (h if column else w) - 2 * MARGIN
        number = next((e["scroll"] for e, _ in placed if "scroll" in e), None)
        known = session.lines is not None and number is not None
        font = (known and session.lines.font(number)) or self.scroll_font(whole or boxes)
        step = pitch(boxes, column)
        measure = ImageDraw.Draw(Image.new("L", (1, 1)))
        for f in [font] + self.writer.narrower(font):
            ft = self.writer.font(*f)
            room = self.slot_lines(ft, step)
            fit = lambda l: len(l) <= room and all(measure.textlength(t, font=ft) <= length for t in l)  # noqa: E731
            laid = []
            for e, _ in placed:
                # The translator's own lines when they fit, else the slot wrapped to its length.
                own = [self.writer.drawable(plain(t), ft) for t in e.get("slot") or [] if t.strip()]
                laid.append(own if fit(own) else self.writer.wrap(measure, ft, words(lines_joined(own, self.writer.cut), self.writer.cut), length))
            fits = all(fit(l) for l in laid)
            if fits:
                break
        if known and f != font:
            session.lines.set_font(number, f)
            session.lines.save()
        lead, top = sum(ft.getmetrics()), self.writer.top(ft, [("H", 0)])
        out = Image.fromarray(img)
        rects, inked = [], []
        for (e, (x, y)), slot in zip(placed, laid):
            rects.append(None)
            inked.append(None)
            if not slot:
                continue
            # The strip runs from the first line's ink to the last one's, so that centring it
            # centres the text on the line: from the top of a capital to the bottom of a
            # descender. Marks drawn higher (Thai tone marks, the Devanagari vowel signs over
            # the headline, a Vietnamese accent over another) or lower widen it by their rows,
            # `up` and `down`, which the centring leaves out: the text stays where it was.
            core = (len(slot) - 1) * lead + self.writer.bottom(ft) - top + 2
            up = max(0, top - self.writer.top(ft, [(slot[0], 0)]))
            down = max(0, self.writer.bottom(ft, [(slot[-1], 0)]) - self.writer.bottom(ft))
            strip = Image.new("RGBA", (length + 2 * MARGIN, core + up + down), (0, 0, 0, 0))
            d = ImageDraw.Draw(strip)
            d.fontmode = "1"
            for n, t in enumerate(slot):
                tx = round((strip.width - d.textlength(t, font=ft)) / 2)
                d.text((tx + 1, up + n * lead - top + 1), t, font=ft, fill=(0, 0, 0, 255))
                d.text((tx, up + n * lead - top), t, font=ft, fill=colour + (255,))
            cx, cy = x + e["w"] / 2, y + e["h"] / 2
            if e["h"] > e["w"]:  # turned a quarter clockwise: the rows above go to the right
                strip = strip.rotate(-90, expand=True)
                at = (round(cx - core / 2) - down, round(cy - strip.height / 2))
            else:
                at = (round(cx - strip.width / 2), round(cy - core / 2) - up)
            out.paste(strip, at, strip)
            rects[-1] = (max(0, at[0]), max(0, at[1]), min(w, at[0] + strip.width), min(h, at[1] + strip.height))
            ink = strip.getchannel("A").getbbox()
            if ink:
                ix0, iy0, ix1, iy1 = ink[0] + at[0], ink[1] + at[1], ink[2] + at[0], ink[3] + at[1]
                if ix1 > max(0, ix0) and iy1 > max(0, iy0) and ix0 < w and iy0 < h:
                    inked[-1] = [max(0, ix0), max(0, iy0), min(w, ix1), min(h, iy1)]
        return np.asarray(out), f, fits, rects, inked

    def spread(self, frame, erased, info, holes, groups, result, session):
        """Stage 8, between erasing and writing: each text the translator joined (part_of) is
        cut at word boundaries into one piece per block, in reading order. Each piece fits its
        block's slot (the joined blocks' width, its own line, or down to the next block's top
        when it needs more lines; the last block, one step of the text further) and the cuts
        follow the original, the Japanese of each block weighing its share, a cut after
        punctuation preferred. Each block is erased again over its slot and given its piece
        as its translation (in `info`, `holes` and `result`, in place). Returns the erased frame."""
        together = joins(result["blocks"])
        by_info, by_group = {i["block"]: i for i in info}, {g["block"]: g for g in groups}
        answers = {b["block"]: b for b in result["blocks"]}
        measure = ImageDraw.Draw(Image.new("L", (1, 1)))
        h = frame.shape[0]
        for first, members in together.items():
            if any(m not in by_info or m not in by_group for m in members):
                continue
            regions = [by_info[m]["region"] for m in members]
            x0, x1 = min(r[0] for r in regions), max(r[2] for r in regions)
            tops = [r[1] for r in regions]
            steps = [b - a for a, b in zip(tops, tops[1:]) if b > a]
            step = float(np.median(steps)) if steps else regions[0][3] - regions[0][1]
            others = [i["region"] for i in info if i["block"] not in members]
            slots = []
            for k, r in enumerate(regions):
                floor = min([o[1] for o in others if o[1] >= r[3] and min(o[2], x1) > max(o[0], x0)] + [h])
                # Down to the next text's top, less the margin the writer may start it in.
                # The last block: down to the next block below it, else one step of the text.
                below = (regions[k + 1][1] if k + 1 < len(regions) else floor if floor < h else r[1] + step) - PAD
                slots.append((x0, r[1], x1, int(max(r[3], min(below, floor - PAD)))))
            # One look for the whole text: the same width, centring and glyph height for every
            # block, so that the writer takes them for one window type, in one font.
            centred = all(by_info[m]["centred"] for m in members)
            glyph = float(np.median([l.get("glyph", l["height"]) for m in members for l in by_info[m].get("lines") or []]
                                    or [regions[0][3] - regions[0][1] - 2 * PAD]))
            r = regions[0]
            probe = dict(by_info[first], region=[x0, r[1], x1, r[3]], space=[x0, r[1], x1, r[3]], centred=centred,
                         lines=[dict(l, glyph=glyph) for l in by_info[first].get("lines") or []])
            font, leadings = self.drawn_font(probe, frame.shape, session)
            probe_font, width = font, x1 - x0 - PAD

            def fits(k, ws, height=None):  # as the writer will test it
                height = slots[k][3] - slots[k][1] - PAD if height is None else height
                return self.writer.layout(measure, [joined_words(ws)], width, height, None, [font], leadings)[3]

            text = lines_joined(answers[first]["translation_lines"], self.writer.cut)
            weights = [max(1, sum(len(r["text"] or "") for r in by_group[m]["readings"])) for m in members]
            # The window type's font when the text fits in it; else the first narrower one it
            # fits in, for every block of it (the narrowest when none does).
            own = leadings
            for f in [probe_font] + (self.writer.narrower(probe_font) if self.styled else []):
                font, leadings = f, (own if f == probe_font else LEADING)
                pieces = cut_text(words(text, self.writer.cut), weights, fits)
                if all(fits(k, p) for k, p in enumerate(pieces) if p):
                    break
            chosen = font != probe_font
            for k, (m, piece) in enumerate(zip(members, pieces)):
                many = not fits(k, piece, regions[k][3] - regions[k][1] - PAD)
                sx0, sy0, sx1, sy1 = slots[k] if many else (x0, regions[k][1], x1, regions[k][3])
                g = by_group[m]
                pane = {"block": m, "lines": g["lines"], "readings": g["readings"],
                        "x0": sx0 + PAD, "y0": sy0 + PAD, "x1": sx1 - PAD, "y1": sy1 - PAD}
                fresh, [new] = erase(frame, [pane], self.inpainter, self.frost, holes)
                rx0, ry0, rx1, ry1 = new["region"]
                erased[ry0:ry1, rx0:rx1] = fresh[ry0:ry1, rx0:rx1]
                # The erase may reach past the slot for a mark the lines left out; the text keeps
                # to the slot.
                by_info[m].update(new, region=[x0, ry0, x1, ry1], space=[x0, ry0, x1, ry1], centred=centred,
                                  lines=[dict(l, glyph=glyph) for l in new.get("lines") or []], joined=first,
                                  **({"font": list(font)} if chosen else {}))
                answers[m]["translation_lines"] = [joined_words(piece)] if piece else []
        return erased

    def write(self, frame, erased, info, result, session, stats, redo):
        """Stage 8, second half: the translation drawn over the erased frame. Blocks the
        translator kept (logos, credits) are put back as they were and not written over. With
        `redo` (a note to add to the translation request; None: not asked again), blocks too long
        for their window type's font are asked again once. Returns (frame or None, info)."""
        # A block the translator found no text in (a sprite the finder took for text) is kept too:
        # erasing it would take a character off the screen.
        # So is a block translated as itself (a title's name in its own letters): written again in
        # the writer's font it would only lose the game's drawing.
        kept = {b["block"] for b in result["blocks"] if b.get("keep") or not (b.get("japanese") or "").strip()
                and not any(b.get("translation_lines") or []) and b.get("part_of", b["block"]) == b["block"]
                or as_itself(b)}
        for i in info:
            if i["block"] in kept:
                x0, y0, x1, y1 = i["region"]
                erased[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
        info = [i for i in info if i["block"] not in kept]
        result["blocks"] = [b for b in result["blocks"] if b["block"] not in kept]
        if not info:
            return None, info
        memory = session.style if self.styled else None
        marks = [b for i in info for b in i.get("markers") or []]
        out = put_back(self.writer.write(erased, info, result["blocks"], memory), frame, marks)
        # A label of one line drawn whole in a narrower font is left so (a synonym would change
        # it for nothing): only text that runs on is asked shorter.
        # A block the memory gives was asked shorter once already: drawn as it is (served again
        # and again, it would be asked at every screen).
        shortened = {b["block"] for b in result["blocks"] if b.get("shortened")}
        long = [i for i in info if "shorter" in i and "joined" not in i and i["block"] not in shortened
                and not (i.get("fits") and len(i.get("lines") or []) <= 1)]
        if long and redo is not None:
            # Too long for the window type's font: shorter, rather than a smaller font.
            stats["shortened"] = [i["block"] for i in long]
            said = {b["block"]: " / ".join(b["translation_lines"]) for b in result["blocks"]}
            note = "\n".join(f"Block {i['block']} (\"{said.get(i['block'], '')}\"): at most "
                             f"{i['shorter']['max_lines']} lines of {i['shorter']['max_chars']} characters"
                             + (f" ({i['shorter']['smaller_chars']} in a smaller font)"
                                if i["shorter"].get("smaller_chars", 0) > i["shorter"]["max_chars"] else "")
                             for i in long)
            again, more = redo("These blocks came out too long for their window:\n" + note
                               + f"\nTranslate them again within those limits, keeping the meaning: {WHOLE}.")
            stats["shorten_seconds"] = more["seconds"]
            if again:
                redone = {b["block"]: b for b in again["blocks"] if b["block"] in stats["shortened"]}
                result["blocks"] = [redone.get(b["block"], b) for b in result["blocks"]]
                if session.memory is not None:
                    for b in redone.values():
                        session.memory.revise(b)
                    session.memory.save()
                for i in info:
                    i.pop("shorter", None)
                out = put_back(self.writer.write(erased, info, result["blocks"], memory), frame, marks)
        self.keep_window_styles(info, session)
        # Still too long once asked shorter and in the narrowest font: drawn as the writer lays it
        # out, and listed (trace, journal).
        texts = {b["block"]: " / ".join(b["translation_lines"]) for b in result["blocks"]}
        unfit = [{"block": i["block"], "translation": texts.get(i["block"], "")} for i in info
                 if i.get("fits") is False]
        if unfit:
            stats["unfit"] = unfit
        return out, info

    def run(self, frame, frame_block, session, require_japanese=False, parts=None, earlier=(), trace=None,
            memory_only=False, now=None, shown=None, api=True, settle=False, differ=None, gate=None, seq=None):
        """Returns (translated frame or None if no text, timings). With require_japanese, a
        screen with no Japanese at all is left alone without calling the API (automatic mode
        sees every screen, most of them without anything to translate). With `parts` (a dict),
        the erased frame, the blocks' info and their text masks are put there, for drawing
        the glass live, with the boxes of the text found (`text_boxes`). `earlier`: frames from just before this one (the
        wrapper core's), for the memory's keys. With `trace` (a dict), what each stage found and
        decided is put there, block by block, for the debug journal; nothing else changes. With
        memory_only, a screen the memory does not know entirely is left (None), with no reading
        and no call: the server redrawing scrolling text as it moves. Without `api` (the server's call
        limit reached), the memory and the local tier still translate, and a screen they leave stops
        where the API would be asked (stats' "stop" is LIMIT). With `now` (seconds), stage 3
        follows the session's last look (`look`): the 0.5 s loops. With `shown` ([{"japanese",
        "translation_lines"}]), the translation on screen of a text whose first lines only were
        there when it was made (automatic mode's --added-lines): the translator is asked to keep
        it, and it leaves the session's history, where the whole text takes its place. With
        `settle` (automatic mode's still text), a screen whose text is still typing out (a line
        read now whose ink the oldest of `earlier` lacks: the next line began as the probe
        fired) is left, stop TYPING, before any reading or call. With `differ` ([{"japanese",
        "translation_lines"}], the translation shown), the player asked for another: the API is
        asked, never the memory or the local tier, with that translation to depart from. With
        `gate` (a function), the model call is made through it: the server's, which lets go of
        its lock and holds a place among the translations in flight (flight.py) meanwhile, so
        other screens are read and asked at the same time; `seq`, the server's number of the
        request, puts what it says in the history in screen order (`Session.said`)."""
        t = {"start": time.perf_counter()}
        started = time.time()
        self.windows_seen = []
        asking = self.asking = bool(self.client) and api and not memory_only and differ is None
        session.order = seq
        if shown:
            said = {b["japanese"] for b in shown}
            session.history = [h for h in session.history if h["japanese"] not in said]
        found = self.find(frame, trace) if now is None else self.look(frame, session, now, trace)
        if settle and typing(frame, earlier, found):
            if trace is not None:
                trace["stop"] = TYPING
            return None, timings(t) | {"stop": TYPING}
        lines = [dict(l) for l in found]
        if lines:
            session.screens[japanese_screen(lines)] += 1
        seen = {}
        hit = None if differ else self.recall(frame, lines, session, earlier, trace, seen)
        if not hit and not differ and now is not None and session.looks.cheap:
            # Lines followed or read on a crop have boxes a pixel off what a reading of the whole
            # frame gives, which can miss the memory's key: before giving up, the full stage 3,
            # so that every screen it would draw from the memory is drawn.
            found = self.look(frame, session, now, trace, full=True)
            lines = [dict(l) for l in found]
            seen = {}
            hit = self.recall(frame, lines, session, earlier, trace, seen)
        if memory_only and not hit:
            return None, timings(t)
        scroll, answers, readings = None, None, None

        given = None  # with block_memory, the blocks the memory gave on a screen it knows in part

        def redo(note):
            return self.again(frame_block, lines, groups, session, marks, note, given, shown)

        # Blocks too long for their font are asked again once (`redo`): from the API with
        # shorten, from the local model on a screen it translated.
        again = redo if self.shorten and self.client and api and frame_block is not None and not memory_only else None
        local = None if hit or memory_only else self.local_tier(frame, session, seen, trace)
        if differ:  # another translation asked for: the API's, never the local tier's
            local = None
        if local and local[0] != "local":
            local, readings = None, local[1]  # an audit: the table's readings, to compare with the API's
        if hit:
            # Every block already seen: no other reader and no call.
            groups, result, scroll = hit
            if not memory_only:
                self.passage_at(session, scroll)
            self.gloss_blocks(session, result["blocks"], seen.get("keys") or {})
            t["ocr"] = time.perf_counter()
            erased, info, holes, marks = self.prepare(frame, groups, session)
            t["erase"] = time.perf_counter()
            stats = {"memory": len(groups)} | ({"memory_lines": sum(not l["cut"] for l in scroll["lines"])}
                                               if scroll else {})
            if trace is not None:
                trace_blocks(trace, groups, result, "memory", {r["block"]: r["key"] for r in trace["recall"]})
                trace["tier"] = "memory"
            stats["tier"] = "memory"
            self.remember(session, result)
            if self.translator() and session.glyphs is not None and not memory_only:
                # A remembered block still teaches the table its cells, with the text kept for it
                # (not at the redraws of scrolling text, every 0.5 s).
                self.later(session.glyphs.learn, frame, groups, teaching(result))
        elif local and (done := self.run_local(frame, session, seen, local[1], t, trace, shown)):
            groups, result, stats, erased, info, holes, marks, again = done
        else:
            lines = [l for l in self.read(frame, found) if l["meiki"] or l["paddle"] or l["vision"]]
            t["ocr"] = time.perf_counter()
            if trace is not None:
                kept = {l["index"] for l in lines}
                for l in trace["lines"]:
                    l["read"] = l["index"] in kept
            if not lines or require_japanese and not any(has_japanese(l) for l in lines):
                if trace is not None:
                    trace["stop"] = "no text read" if not lines else "no Japanese"
                return None, timings(t)
            session.at_size(frame)
            grouped = self.group(lines, session.japanese(lines), frame, session.templates,
                                 self.regions_for(frame, session), self.windows_seen)
            session.observe(frame, grouped, {l["index"]: l for l in lines})
            # Only blocks read as text (`readable`): scenery or sprites read as stray letters would
            # otherwise make windows of the maps shown most often. Blocks already in a window count
            # too: a box keeps showing its text, so a fuller view of it can replace it (boxlearn.py).
            by = {l["index"]: l for l in lines}
            session.seen_lines(frame, [[by[i]["box"] for i in g["lines"]] for g in grouped
                                       if readable([by[i] for i in g["lines"]])],
                               [[by[i]["box"] for i in g["lines"]] for g in grouped],
                               texts=[[by[i].get("meiki") or "" for i in g["lines"]] for g in grouped])
            if not grouped:
                if trace is not None:
                    trace["stop"] = "only Latin letters and figures"
                return None, timings(t)
            groups, scroll = self.split(frame, grouped, session, earlier)
            self.passage_at(session, scroll)
            self.box_mark(groups, lines, session)
            # Erasing needs no translation; it also measures each line's colours, which mark the
            # words in another colour for the translator.
            erased, info, holes, marks = self.prepare(frame, groups, session)
            t["erase"] = time.perf_counter()
            keys = self.keys(frame, groups, earlier)
            sigs = self.sigs(frame, groups, earlier)
            given = None if differ else self.partial(session, groups, keys, sigs)
            # Transcribed blocks are written from their reading, never asked (stage 5's transcribe).
            transcribed = transcribed_answers(groups)
            if transcribed:
                given = {**(given or {}), **transcribed}
            boxed = None if differ else self.box_whole(session, groups, keys, sigs)
            if boxed:
                result, stats = boxed, {"seconds": 0, "box_whole": True}  # nothing new in the box
            elif given and len(given) == len(groups) and not (scroll and any(not l["cut"] and not l["known"]
                                                                           for l in scroll["lines"])):
                result, stats = {"blocks": list(given.values())}, {"seconds": 0}  # nothing left to ask
            elif not api:
                if trace is not None:
                    trace["stop"] = LIMIT
                return None, timings(t) | {"stop": LIMIT}
            else:
                if scroll:
                    scroll["started"] = started  # a line revised since by another screen stays (remember_lines)
                result, stats = self.translate(frame_block, lines, groups, session, marks, scroll, given, shown, differ,
                                               gate=gate)
                # Other screens may have been read and kept while this one was asked.
                session.order, self.asking = seq, asking
            t["translate"] = time.perf_counter()
            if not result:
                if trace is not None:
                    trace["stop"] = f"no translation ({stats.get('stop')})"
                return None, timings(t) | {"stop": stats.get("stop")}
            if given:
                # The known blocks as the memory has them, the API's answer for the others; a block
                # it joined to a known one stands on its own.
                got = [b for b in result["blocks"] if b["block"] not in given]
                for b in got:
                    if b.get("part_of", b["block"]) in given:
                        b["part_of"] = b["block"]
                        stats["joined_known"] = stats.get("joined_known", 0) + 1
                result["blocks"] = sorted(list(given.values()) + got, key=lambda b: b["block"])
                stats.update(memory=len(given), asked=len(groups) - len(given))
            self.box_answer(groups, result, stats)
            unread = unread_blocks(groups, result["blocks"])
            room = in_slot(groups, unread, result["blocks"])
            if room:
                # The lines not read lie in the block's slot: erased with it (a line of dots
                # still typing out, which MeikiOCR does not find), and the block drawn.
                erased, info, holes, marks = self.prepare(frame, groups, session)
                unread, stats["unread_in_slot"] = unread - room, sorted(room)
            if unread:
                # Text read on the image beside the lines found: left as it is rather than drawn
                # over lines that stay.
                result, stats["unread"] = without(result, unread), sorted(unread)
            tier_name = "memory" if given and "asked" not in stats or stats.get("box_whole") else "api" if self.client else "offline"
            if trace is not None:
                trace_blocks(trace, groups, result, tier_name, keys,
                             {b: bool(session.memory and session.memory.get(k)) for b, k in keys.items()})
                for b in trace["blocks"]:
                    if b["block"] in (given or {}):
                        b["source"] = "memory"
                trace["tier"] = tier_name
            stats["tier"] = tier_name
            if self.translator() and session.glyphs is not None:
                # The API's reading is the table's teacher; an audit compares the table's with it.
                taught = teaching(result)
                if readings:
                    by_box = {(g["x0"], g["y0"], g["x1"], g["y1"]): taught.get(g["block"], "") for g in groups}
                    pairs = [(r, by_box[box]) for box, r in readings.items() if box in by_box]
                    stats["audit"] = {"blocks": len(pairs), "agree": sum(tier.norm(a) == tier.norm(b) for a, b in pairs),
                                      "fallback": session.glyphs.audited(pairs)}
                empty = nothing(result)
                session.glyphs.no_text(keys[g["block"]] for g in groups if g["block"] in empty)
                self.later(learn_and_save, session.glyphs, frame, groups, taught)
            self.remember(session, result, keys)
            box_history(session, groups, result)
            if sigs and session.memory is not None and self.client:
                session.memory.put_inks({keys[b]: sigs[b][0] for b in keys if sigs[b][0] is not None})
                session.memory.save()
            if session.memory is not None and self.client:
                figures, shapes = digits_of(groups), shapes_of(groups)
                if self.live_figures:
                    # Each block is kept under its key without the figures too, with the figures read.
                    free = {g["block"]: g["free"] for g in groups if g.get("free") and g["free"] != keys[g["block"]]}
                    together = joins(result["blocks"])
                    member = {b for m in together.values() for b in m}
                    for b in result["blocks"]:
                        if b["block"] in free and b["block"] not in member:
                            session.memory.put(free[b["block"]], b)
                    runs, bare = runs_of(groups), shapes_of(groups, figures=False)
                    session.memory.put_runs({k: runs[b] for ks in (keys, free) for b, k in ks.items()},
                                            {k: bare[b] for ks in (keys, free) for b, k in ks.items()})
                    by = {g["block"]: g for g in groups}
                    for b in result["blocks"]:
                        if b["block"] not in member and b["block"] not in (given or {}) and b["block"] in by:
                            for k in {keys[b["block"]], free.get(b["block"])} - {None}:
                                session.memory.confirm(k, b, runs[b["block"]])
                            # The digits MeikiOCR read where the translator read the same figures.
                            if runs[b["block"]] and figure_runs(b["japanese"]) == runs[b["block"]]:
                                session.memory.learn_digits(by[b["block"]].get("digits", ()))
                session.memory.put_figures({keys[b]: figures[b] for b in keys})
                session.memory.put_shapes({keys[b]: shapes[b] for b in keys})
                if self.block_memory:
                    session.memory.put_blank(keys[b] for b in nothing(result) if b not in (given or {}))
                session.memory.save()
            if scroll:
                answers = {a["line"]: a for a in result.get("scroll", [])}
                self.remember_lines(frame, session, scroll, answers)
                if scroll.get("revised"):
                    stats["lines_revised"] = scroll["revised"]

        result["blocks"] = held_to_lines(result["blocks"], info)
        erased = self.spread(frame, erased, info, holes, groups, result, session)
        erased, tabled = self.tabulate(frame, erased, info, holes, groups, result, session, again, stats) \
            if self.cells else (erased, {})
        if self.live_figures and tabled and stats.get("tier") == "api" and session.memory is not None:
            session.memory.put_cells(k for g in groups if g["block"] in tabled for k in (keys[g["block"]], g.get("free")))
            session.memory.save()
        self.transcribed_rooms(info, groups)  # after the spread, which sets every block's room
        out, info = self.write(frame, erased, info, result, session, stats, again)
        if stats.get("tier") in ("local", "api"):
            stats["fit"] = fit(info, stats.get("local_blocks"))
        session.slot_fonts(info)
        lines_drawn, line_parts = [], []
        if scroll:
            # The scrolling lines, each in its place, after the blocks (their regions do not meet).
            lines_drawn = self.placed(frame, scroll, session, answers)
            self.gloss_lines(session, [self.entry_of(e) for e, _ in lines_drawn])
            erased, linfo = self.erase_lines(frame, erased, lines_drawn, holes)
            if lines_drawn:
                base = erased.copy() if out is None else out.copy()
                # A block found on a scrolling line (the screen's memory knew a piece of the row:
                # a scrolling letter) is that line's: not drawn beside its translation.
                under = [i for i in info if any(share(i["region"], l["region"]) >= 0.3 for l in linfo)]
                for i in linfo + under:  # the other blocks' text stays; under the lines, the glass
                    x0, y0, x1, y1 = i["region"]
                    base[y0:y1, x0:x1] = erased[y0:y1, x0:x1]
                info = [i for i in info if not any(i is u for u in under)]
                out, font, fits, rects, inked = self.write_lines(frame, base, lines_drawn, session,
                                                                 [i.get("ink") for i in linfo])
                for i in linfo:  # where each line's glass must reach (cover_glass)
                    if inked[i["block"] - LINE_BLOCK]:
                        i["drawn"] = [inked[i["block"] - LINE_BLOCK]]
                # Each line's own number (its place in the memory of lines, stable from screen to
                # screen), its block in the erase's info and its slot's rectangle: the core shows,
                # morphs and takes down each line on its own.
                entries = session.lines.entries if session.lines is not None else []
                line_parts = [{"id": next((k + 1 for k, o in enumerate(entries) if o is self.entry_of(e)), LINE_ID + i),
                               "block": LINE_BLOCK + i, "slot": r, "text": list(e.get("slot") or ())}
                              for i, ((e, _), r) in enumerate(zip(lines_drawn, rects))]
                info = info + linfo
                stats["lines"] = len(lines_drawn)
                if trace is not None:
                    trace["lines_font"], trace["lines_fit"] = list(font), fits
                if trace is not None:
                    trace["lines_drawn"] = [{"box": [x, y, e["w"], e["h"]], "slot": e.get("slot")}
                                            for e, (x, y) in lines_drawn]
        self.box_note(session, groups, lines, result)
        if parts is not None and "regions" in parts:
            # Asked for (the bench): what stage 3 decided, in the format, and the provider's own answer.
            parts["regions"] = screen_regions.decided(
                info, groups, self.windows_seen, found, templates.size_of(frame), CELL_BLOCK, LINE_BLOCK,
                source=self.region_source.name)
            parts["provided"] = self.provided[1] if not isinstance(self.region_source, regionsource.Rules) else None
        if trace is not None:
            drawn, final = {i["block"] for i in info}, {b["block"]: b for b in result["blocks"]}
            for g in groups:
                if g.get("box") is not None:
                    trace.setdefault("boxes", []).append({"block": g["block"], "shown": len(g["box"]["shown"]),
                                                          "before": len(g["box"]["before"])})
            for b in trace["blocks"]:
                if b["block"] in final:
                    b.update(translation_lines=final[b["block"]]["translation_lines"])
                if b["block"] in tabled:
                    b["cells"] = tabled[b["block"]]
                elif b["block"] not in drawn:
                    b["dropped"] = "kept as it is" if b.get("keep") else "no region to draw in"
        if out is None:
            if trace is not None:
                trace["stop"] = "nothing to draw"
            # The call's stats still go back: it counts against the cap and in the spend (an
            # answer whose text is already in the destination language, kept as it is).
            return None, timings(t) | {k: v for k, v in stats.items() if k != "seconds"}
        # The glass reaches over the translation where it is wider or taller than the original.
        erased, out = self.cover_glass(frame, erased, out, info, holes, found)
        t["write"] = time.perf_counter()
        if parts is not None:
            # The core moves the whole overlay with the text (`scroll`) only when it is all
            # scrolling lines; with a still block too, it stays where it is drawn.
            parts.update(erased=erased, info=info, holes=holes, lines=line_parts, found=text_boxes(found),
                         scroll=bool(lines_drawn) and all(i["block"] >= LINE_BLOCK for i in info))
        return out, timings(t) | {k: v for k, v in stats.items() if k != "seconds"}


def runs_on(box, old):
    """Whether `box` (x, y, w, h) is the lines `old` it lies over run on further: reaching half a
    line's height or more past their end (below it, for text in columns), and starting no later."""
    if not old:
        return False
    x, y, w, h = box
    if sum(o[3] > o[2] for o in old) * 2 > len(old):  # columns
        size = sorted(o[2] for o in old)[len(old) // 2]
        return y <= min(o[1] for o in old) + size // 2 and y + h >= max(o[1] + o[3] for o in old) + size // 2
    size = sorted(o[3] for o in old)[len(old) // 2]
    return x <= min(o[0] for o in old) + size // 2 and x + w >= max(o[0] + o[2] for o in old) + size // 2


def as_itself(answer):
    """Whether the translator gave a block back as it was: its lines, spaces and line breaks
    aside, are its Japanese (which has some)."""
    same = lambda t: "".join(t.split())  # noqa: E731
    japanese = same(answer.get("japanese") or "")
    return bool(japanese) and JAPANESE.search(japanese) is not None \
        and same("".join(answer.get("translation_lines") or [])) == japanese


def typing(frame, earlier, lines):
    """Whether a line's characters (`text_boxes`: an icon blinking beside it is not text) gained
    ink since the oldest of the `earlier` frames: the line was not there, or all its ink then
    is still there and some of its ink now was not (text typing out). Ink that changed both ways
    is art moving under text, not typing; a line under LINE_MIN pixels high is a speck."""
    if not earlier:
        return False
    then = earlier[-1]
    for l in lines:
        if l["box"][3] < LINE_MIN:
            continue
        inside = np.zeros(frame.shape[:2], bool)
        for x, y, w, h in text_boxes([l]):
            inside[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1] = True
        ink, was = (text_ink(f, [l["box"]]) for f in (frame, then))
        if ink is None or not (ink := ink & inside).any():
            continue
        if was is None or not (was := was & inside).any():
            return True
        if frames.same_text(then, frame, was, noisy=False) and not frames.same_text(frame, then, ink, noisy=False):
            return True
    return False


def teaching(result):
    """{block: its Japanese} for the blocks an answer read on their own: the glyph table's
    teacher. A text joined over several blocks (part_of) and a block kept as it is teach nothing."""
    joined = {m for ms in joins(result["blocks"]).values() for m in ms}
    return {b["block"]: b["japanese"] for b in result["blocks"] if b["block"] not in joined and not b.get("keep")
            and b.get("part_of", b["block"]) == b["block"] and b.get("japanese")}


def nothing(result):
    """The blocks an answer found no text in: no Japanese, no translation, not part of a text."""
    return {b["block"] for b in result["blocks"] if not (b.get("japanese") or "").strip()
            and not any(b.get("translation_lines") or []) and b.get("part_of", b["block"]) == b["block"]}


def unread_text(japanese, readings):
    """Whether an answer's Japanese for a block has more lines than the block's lines read
    (`readings`, Pipeline.group's) and one of them is nowhere in what was read: text the
    translator saw on the image (or the memory kept) beside the lines found, which would be
    drawn over lines that are not erased. A line holding several items side by side, given one
    per line, reads each of them. A line counts as read when half of its characters come in
    order in the block's readings."""
    said = [norm(l) for l in (japanese or "").split("\n") if norm(l)]
    if len(said) <= len(readings):
        return False
    read = "".join(norm(t) for r in readings for t in [r["text"], *r.get("others", ())] if t)
    return any(2 * sum(m.size for m in SequenceMatcher(None, l, read, autojunk=False).get_matching_blocks())
               < len(l) for l in said)


def unread_blocks(groups, blocks):
    """The blocks of an answer whose text has a line that was not read (`unread_text`), a
    joined text judged over all its blocks: none of them is drawn or kept."""
    by = {g["block"]: g for g in groups}
    together = joins(blocks)
    out = set()
    for b in blocks:
        members = together.get(b["block"], [b["block"]])
        if b.get("part_of", b["block"]) != b["block"] or b.get("keep") or not all(m in by for m in members):
            continue
        if unread_text(b["japanese"], [r for m in members for r in by[m]["readings"]]):
            out.update(members)
    return out


def held_to_lines(blocks, info):
    """Centred text of several lines (a date and a place, a title) whose translation came in more
    lines than the original's: the shortest neighbours joined until it has as many, its lines
    then kept as they are (Writer.write). A line the translator broke off (\"n°2\" alone) would
    otherwise take a line of its own, or the block be laid out as a table of as many cells."""
    by = {i["block"]: i for i in info}
    out = []
    for b in blocks:
        i = by.get(b["block"])
        lines = [l for l in b.get("translation_lines") or [] if l.strip()]
        n = len((i or {}).get("lines") or [])
        if not i or not i.get("centred") or i.get("role") == "tag" or b.get("speaker") or n < 2 or len(lines) <= n:
            out.append(b)
            continue
        while len(lines) > n:
            k = min(range(len(lines) - 1), key=lambda k: len(lines[k]) + len(lines[k + 1]))
            lines[k:k + 2] = [lines[k].rstrip() + " " + lines[k + 1].lstrip()]
        out.append(dict(b, translation_lines=lines))
    return out


def in_slot(groups, unread, blocks):
    """The `unread` blocks that are a layout's text slot on their own (not part of a text the
    translator joined), grown down to the slot's bottom (`y1`), so that the lines the
    translator saw below the ones read are erased with them: the blocks grown."""
    out = set()
    joined = {m for members in joins(blocks).values() if len(members) > 1 for m in members}
    for g in groups:
        if g["block"] in joined:
            continue
        s = g.get("slot") or {}
        if g["block"] not in unread or not s.get("rect") or s.get("role") == "tag" or g.get("role") == "tag":
            continue
        bottom = int(s["rect"][3])
        if bottom > g["y1"]:
            g["y1"] = bottom
            out.add(g["block"])
    return out


def read_only(groups, known, part):
    """`known` (Pipeline.known's) less the memory's entries whose text has a line not read on
    screen now (`unread_text`): kept from an answer made before the guard, or for a block that
    held more lines then."""
    by = {g["block"]: g for g in groups}
    return {b: None if v and b not in part and b in by and unread_text(v.get("japanese"), by[b]["readings"]) else v
            for b, v in known.items()}


def without(result, unread):
    """The answer with the `unread` blocks left as they are on screen: kept, no Japanese (so
    neither the memory nor the history takes them), flagged."""
    result["blocks"] = [dict(b, keep=True, japanese="", part_of=b["block"], unread=True)
                        if b["block"] in unread else b for b in result["blocks"]]
    return result


def learn_and_save(glyphs, frame, groups, taught):
    glyphs.learn(frame, groups, taught)
    glyphs.save()


def fit(info, local=None):
    """How each block's text was drawn, from the writer's info: whole within its room (`fits`),
    in which font (name and size), and whether that is a narrower font than its window type's
    or table's first one (`shrunk`); `local` lists the blocks the local tier translated."""
    out = []
    for i in info:
        if "fits" not in i:
            continue
        style = i.get("style") or {}
        font = style.get("shrunk") or i.get("font") or style.get("font")
        first = i.get("first_font") or style.get("font")
        b = i.get("cell", i["block"])
        out.append({"block": b, **({"cell": i["block"]} if "cell" in i else {}), "fits": bool(i["fits"]),
                    "font": [Path(font[0]).stem, font[1]] if font else None,
                    "shrunk": bool(font and first and list(font) != list(first)), "local": b in (local or ())})
    return out


def joins(blocks):
    """{first block: its blocks in reading order} for each text the translator joined: blocks
    whose part_of names another block of the screen, before them, that stands as the first of
    its text (its own part_of) and is not kept as it is."""
    by = {b["block"]: b for b in blocks}
    out = {}
    for b in sorted(blocks, key=lambda b: b["block"]):
        first = b.get("part_of", b["block"])
        head = by.get(first)
        if first < b["block"] and head and head.get("part_of", first) == first and not head.get("keep") \
                and not b.get("keep"):
            out.setdefault(first, [first]).append(b["block"])
    return out


def cut_text(words, weights, fits):
    """`words` cut into len(weights) pieces in order, each piece's share of the characters close
    to its weight's share, a cut after punctuation preferred, piece k fitting its place
    (`fits(k, words)`) wherever it can. A piece is empty only when there are fewer words than
    pieces."""
    n, k = len(words), len(weights)
    at = np.cumsum([0] + [len(w) + 1 for w in words]) / max(1, sum(len(w) + 1 for w in words))
    goal = np.cumsum(weights) / sum(weights)
    tested = {}

    def cost(j, a, b):
        if (j, a, b) not in tested:
            tested[j, a, b] = b == a or fits(j, words[a:b])
        pause = b == n or words[b - 1].endswith((",", ".", ";", ":", "!", "?", "…", "»"))
        return 10 * (not tested[j, a, b]) + (at[b] - goal[j]) ** 2 + (0 if pause else 0.01) + (1 if b == a else 0)

    best = {(0, 0): (0.0, None)}  # (pieces made, words used): (cost, previous words used)
    for j in range(k):
        for b in range(n + 1):
            options = [(best[j, a][0] + cost(j, a, b), a) for a in range(b + 1) if (j, a) in best]
            if options and (j < k - 1 or b == n):
                best[j + 1, b] = min(options)
    cuts, b = [], n
    for j in range(k, 0, -1):
        a = best[j, b][1]
        cuts.append(words[a:b])
        b = a
    return cuts[::-1]


def trace_blocks(trace, groups, result, source, keys, known=None):
    """The debug journal's view of each block: where it is, what was read, where its
    translation came from (memory, api, offline), and with `known`, whether the memory knew
    its key before this screen."""
    answers = {b["block"]: b for b in result["blocks"]}
    trace["blocks"] = []
    for g in groups:
        a = answers.get(g["block"], {})
        trace["blocks"].append({
            "block": g["block"], "box": [g["x0"], g["y0"], g["x1"], g["y1"]], "lines": g["lines"],
            "readings": [{"box": list(r["box"]), "meiki": r["text"], "paddle": r["others"][0],
                          "vision": r["others"][1]} for r in g["readings"]],
            "key": keys.get(g["block"]), "source": source, "keep": a.get("keep", False),
            "japanese": a.get("japanese", ""), "speaker": a.get("speaker", ""),
            "translation_lines": a.get("translation_lines", [])}
            | ({"part_of": a["part_of"]} if a.get("part_of", g["block"]) != g["block"] else {})
            | ({"known": known.get(g["block"], False)} if known is not None else {})
            | ({"layout": "{}/{}".format(g["window"], (g.get("slot") or {}).get("name") or g.get("layout", "").split("/")[-1])}
               if g.get("window") else {})
            # What speech.py needs: the window's role, the slot's (a name plate), how it is said.
            | ({"window": g["window"], "kind": (g.get("slot") or {}).get("kind"), "role": (g.get("slot") or {}).get("role")}
               if g.get("window") else {})
            | {k: a[k] for k in ("say", "tone") if a.get(k)}
            | ({} if a else {"dropped": "no answer for it"}))


def served(known, part):
    """The answer the memory gives for blocks it knows (Pipeline.known's): each block's own
    entry; for a joined text, the whole of it in its first block, each other block its own
    Japanese."""
    out = []
    for b, v in known.items():
        if b not in part:
            out.append({"block": b, "part_of": b, **{k: x for k, x in v.items() if k != "near"}})
            continue
        first, n, j = v
        text = {k: j[k] for k in ("keep", "japanese", "speaker", "translation_lines")}
        out.append({"block": b, "part_of": first, **(text if n == 0 else
                    {"keep": j["keep"], "japanese": j["parts"][n], "speaker": "", "translation_lines": []})})
    return out


GROUND_FLAT = 0.5   # share of a line's box the commonest colour must cover for its ground to be flat
GROUND_APART = 48   # a channel this far apart between two flat grounds: two windows


# Marks a game draws at a line's start that are not text: a speech's diamond, a cursor.
MARKERS = "◆◇♦▶▷►▸●○■□★☆♪→⇒☞▼▽◎"
DOTS = ".・･…‥。、,"  # a first character read as dots is text, whatever another reader saw there


def markers(g):
    """{reading index: (width in pixels from the line's left, symbol)} of a mark that starts a
    line of the block without being a letter: a symbol a reader read there (another may read it
    as a letter: a diamond mark is "4" to MeikiOCR), given as that symbol; or, with None, a
    first character the readers disagree on standing at the cursor's column its slot learnt
    (`marker` pixels left of the text, at the slot's left edge)."""
    s = g.get("slot") or {}
    # The slot's room starts at the cursor's ink when it learnt one: the cursor's column.
    col = s["rect"][0] + 1 if s.get("marker") and s.get("rect") else None
    out = {}
    for k, r in enumerate(g["readings"]):
        chars = r.get("chars") or []
        if len(chars) < 2:
            continue
        first, second = chars[0], chars[1]
        said = [t.strip() for t in [r.get("text") or ""] + list(r.get("others") or []) if t and t.strip()]
        # Another reader's symbol counts where this one read a letter (a diamond mark as
        # "4"), not dots: a line opening on dots ("・・・・") is read as a square by one reader.
        symbol = first["char"] if first["char"] in MARKERS else next(
            (t[0] for t in said if t[0] in MARKERS and len(t) > 1 and first["char"] != t[1]), None) \
            if first["char"] not in DOTS else None
        # At the cursor's column, a shape the readers do not agree is a letter (the hand read "G"
        # and "盲"); a line of text merely starting there reads the same to all of them.
        odd = not JAPANESE.match(first["char"]) or any(t[:1] != first["char"] for t in said[1:])
        cursor = col is not None and odd and abs(first["box"][0] - col) <= 3 \
            and abs(second["box"][0] - first["box"][0] - s["marker"]) <= 3
        if symbol or cursor:
            out[k] = (max(1, second["box"][0] - r["box"][0] - 1), None if cursor else symbol)
    return out


def as_mark(r, symbol):
    """The reading with its first character read as the mark `symbol` (`markers`)."""
    chars = r.get("chars") or []
    text = r.get("text") or ""
    return dict(r, chars=[dict(chars[0], char=symbol)] + chars[1:],
                text=symbol + (text[1:] if chars and text[:1] == chars[0]["char"] else text))


def after_marker(r, start):
    """The reading without the mark starting it (`markers`): from x `start` on."""
    x, y, w, h = r["box"]
    chars = r.get("chars") or []
    text = r.get("text") or ""
    return dict(r, box=[start + 1, y, max(1, x + w - start - 1), h], chars=chars[1:],
                text=text[1:] if chars and text[:1] == chars[0]["char"] else text,
                others=[t.lstrip(MARKERS) for t in r.get("others") or []])


def put_back(img, frame, boxes):
    """`img` with the original's pixels in `boxes` ([x, y, w, h]) drawn back (in place when it is
    writable, else on a copy)."""
    if img is None or not boxes:
        return img
    if not img.flags.writeable:
        img = img.copy()
    for x, y, w, h in boxes:
        img[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
    return img


def ground(frame, box):
    """The flat colour a line lies on: the commonest colour of its box (the ink is the lesser
    part of a line), or None when that colour covers less than GROUND_FLAT of the box (text over
    artwork, a gradient)."""
    h, w = frame.shape[:2]
    x, y, bw, bh = (int(v) for v in box)
    patch = frame[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)].reshape(-1, 3).astype(np.int32)
    if not len(patch):
        return None
    values, counts = np.unique(patch >> 3, axis=0, return_counts=True)
    if counts.max() < GROUND_FLAT * len(patch):
        return None
    return values[counts.argmax()] << 3


def apart(frame, groups, lines):
    """The blocks cut where two lines one under the other lie on flat grounds of different
    colours: a name tag drawn on its own plate above a dialogue box, which the lines' places
    alone join to the box when the box's first line is a pixel taller (its opening mark).
    Renumbered in order."""
    out = []
    for g in groups:
        order = sorted(g["lines"], key=lambda i: lines[i]["box"][1])
        grounds = {i: ground(frame, lines[i]["box"]) for i in order}
        parts, cur = [], [order[0]]
        for a, b in zip(order, order[1:]):
            ga, gb = grounds[a], grounds[b]
            if ga is not None and gb is not None and np.abs(ga - gb).max() > GROUND_APART:
                parts.append(cur)
                cur = []
            cur.append(b)
        parts.append(cur)
        if len(parts) == 1:
            out.append(g)
            continue
        for p in parts:
            keep = [i for i in g["lines"] if i in p]
            boxes = [lines[i]["box"] for i in keep]
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
            out.append({**g, "lines": keep, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "max_lines": 2 * len(keep), "max_chars": max(4, (x1 - x0) // 6)})
    for i, g in enumerate(out):
        g["block"] = i
    return out


def line_text(line):
    """A line's text as box_mark compares it: MeikiOCR's reading, letters and figures only (a
    comma or an opening mark read or not)."""
    t = unicodedata.normalize("NFKC", line.get("meiki") or line.get("text") or "")
    return "".join(ch for ch in t if unicodedata.category(ch)[0] in "LN")


def same_line(a, b):
    """Two readings of one line: alike but for a character or two (an opening mark read as a
    kanji, a small kana read large)."""
    if len(a) < 2 or len(b) < 2:
        return False
    return a == b or SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8


def scrolled(before, now, whole=False):
    """How many lines `now` begins with that `before` ended with (0: none): the box moved its
    text up by the others. At least one line must be new, unless `whole`."""
    for k in range(min(len(before), len(now) - (0 if whole else 1)), 0, -1):
        if all(same_line(a, b) for a, b in zip(before[-k:], now[:k])):
            return k
    return 0


BOX_LEFT = 12  # pixels a dialogue box's text may start further left or right (an opening mark)


def box_near(a, b):
    """Two blocks' rectangles (x0, y0, x1, y1) at the same place in a dialogue box: lines
    starting at the same left edge (within BOX_LEFT), meeting over half the lower one's height.
    A box's text is ranged left; a panel drawn over the box is not the box."""
    h = min(a[3], b[3]) - max(a[1], b[1])
    return abs(a[0] - b[0]) <= BOX_LEFT and h > 0.5 * min(a[3] - a[1], b[3] - b[1])


BOX_BEFORE = 4  # lines scrolled away given with a box, at most
BOX_AGE = 3     # screens translated after which a block no longer counts as the last one at its place


def transcribed_groups(lines, by, first):
    """Stage 5's transcribed lines (a name-entry or password grid, the name being typed) as blocks
    of their own, numbered from `first`: one per cell of a grid row (kana spaced like columns),
    one for a name typed (kana side by side), each with its reading (docgroup.transcription), which
    is written in place with no model call. Their pieces are added to `lines` and `by`."""
    out, index = [], max([l["index"] for l in lines] + [-1]) + 1
    for l in [l for l in lines if l.get("content") == "transcribe" and l.get("chars")]:
        for chars, reading in docgroup.transcribed_runs(l["chars"]):
            p = dict(docgroup.piece(l, chars, index), content="transcribe", transcribed=reading)
            index += 1
            lines.append(p)
            by[p["index"]] = p
            x, y, w, h = p["box"]
            out.append({"lines": [p["index"]], "x0": x, "x1": x + w, "y0": y, "y1": y + h,
                        "block": first + len(out), "max_lines": 1, "max_chars": max(2, len(reading)),
                        "transcription": [reading]})
    return out


def transcribed_answers(groups):
    """{block: answer} for the transcribed blocks: their reading, as the translator would answer."""
    return {g["block"]: {"block": g["block"], "part_of": g["block"], "keep": False,
                         "japanese": " ".join(r["text"] for r in g.get("readings") or []), "speaker": "",
                         "translation_lines": list(g["transcription"])}
            for g in groups if g.get("transcription")}


def overlaps(box, x0, y0, x1, y1):
    """A box [x, y, w, h] meets the rectangle (x0, y0, x1, y1)."""
    return box[0] < x1 and box[0] + box[2] > x0 and box[1] < y1 and box[1] + box[3] > y0


def utterance(lines, opens=""):
    """The lines of the utterance still going on, from the last one opened by one of the game's
    `opens` characters (games.Game), at most BOX_BEFORE: [(japanese, translation)]."""
    start = max((n for n, (ja, _) in enumerate(lines) if opens and ja.lstrip()[:1] in opens), default=0)
    return lines[start:][-BOX_BEFORE:]


def content_with_frame(frame_block, lines, groups, history, marks=None, scroll=None, known=None, shown=None):
    """The translation request, with the frame as RetroArch sent it; with `scroll`, its
    scrolling lines apart (SCROLL), the known ones with their translation; with `known` (block:
    its answer from the memory), those blocks marked known with theirs (KNOWN); with `shown`,
    the translation on screen of a text's first lines (REVISE)."""
    parts = []
    if history:
        past = "\n".join(f"- {h['japanese']} → {h['translation']}" for h in history)
        parts.append({"type": "text", "text": "Earlier screens in this session (Japanese → translation):\n" + past})
    parts.append(frame_block)
    rows = [f"Line {l['index']}: " + " | ".join(f"{k}: {l[k] or '-'}" for k in ("meiki", "paddle", "vision"))
            for l in lines]
    blk = [f"Block {b['block']}: lines {b['lines']}, at most {b['max_lines']} lines of {b['max_chars']} characters"
           + (f" ({b['smaller_chars']} in a smaller font)" if b.get("smaller_chars", 0) > b["max_chars"] else "")
           + (f" ({b['joined_lines']} lines of {b['joined_chars']} characters joined)" if "joined_lines" in b else "")
           + (f"; coloured text: {' / '.join(marks[b['block']])}" if marks and b["block"] in marks else "")
           + ("; laid out in cells, one translation line each: "
              + ", ".join(f"\"{c['text']}\" (at most {c['limit']} characters"
                          + (f", {c['smaller']} in a smaller font" if c.get("smaller", 0) > c["limit"] else "") + ")"
                          for c in b["cells"] if c["kind"] == "text")
              if b.get("cells") else "")
           + (known_text(known[b["block"]]) if known and b["block"] in known else "")
           + (box_text(b["box"]) if b.get("box") is not None else "")
           + (f"; {LAYOUT_ROLES.get(b['layout'], '')}" if LAYOUT_ROLES.get(b.get("layout")) else "")
           + (f"; {NAME_NOTE}" if b.get("name") else "")
           for b in groups]
    text = "OCR readings:\n" + "\n".join(rows) + "\n\nText blocks:\n" + "\n".join(blk)
    if scroll:
        listed = []
        for l in scroll["lines"]:
            if l["cut"]:
                listed.append(f"Line {l['index']}: cut by the screen's edge, not translated yet")
            elif l.get("entry"):
                e = l["entry"]
                mark = "final" if lines_final(e) else "may be revised"
                listed.append(f"Line {l['index']}: known, {mark}: {e['japanese']} → {' / '.join(e['slot'])}")
            else:
                listed.append(f"Line {l['index']}: new")
        if scroll.get("before"):
            text += "\n\nPassage so far (gone off screen):\n" + "\n".join(
                f"- {e['japanese']} → {' / '.join(e['slot'])}" for e in scroll["before"])
        text += "\n\nScrolling lines, in reading order:\n" + "\n".join(listed)
    if shown:
        text += "\n\nShown now, translated before the new lines appeared:\n" + "\n".join(
            f"- {b['japanese']} → {' / '.join(b['translation_lines'])}" for b in shown)
    parts.append({"type": "text", "text": text})
    return parts


def newer_than(session):
    """How many of the history's last entries are of screens newer than the one being kept."""
    if session.order is None:
        return 0
    n = 0
    while n < len(session.history) and (session.history[-1 - n].get("seq") or -1) > session.order:
        n += 1
    return n


def box_history(session, groups, result):
    """In the session's history, a dialogue box's new lines only, not the lines shown before
    (they are there already): the history keeps more screens."""
    by = {b["block"]: b for b in result["blocks"]}
    for g in groups:
        b, box = by.get(g["block"]), g.get("box")
        if not b or not box or not box["shown"] or len(b["translation_lines"]) != len(g["lines"]):
            continue
        ja = [j for j in (b.get("japanese") or "").split("\n") if j.strip()]
        k = len(box["shown"])
        end = len(session.history) - newer_than(session)  # a late answer's entries lie before the newer screens'
        for n in range(end - 1, max(-1, end - len(groups) - 2), -1):
            h = session.history[n]
            if h["japanese"] == b["japanese"]:
                if k >= len(g["lines"]):
                    del session.history[n]  # nothing new in it
                    break
                h["japanese"] = "\n".join(ja[k:]) if len(ja) == len(g["lines"]) else h["japanese"]
                h["translation"] = plain(" ".join(b["translation_lines"][k:]))
                break


def box_text(box):
    """A dialogue box's part of its block's description (BOX)."""
    out = "; a dialogue box scrolling a line at a time: one translation line per Japanese line"
    if box["before"]:
        out += "; scrolled away above it: " + " / ".join(f"{ja} → {tr}" for ja, tr in box["before"])
    for n, (ja, slot) in enumerate(zip(box["japanese"], box["shown"])):
        out += f"; its line {n + 1} ({ja}) " + (f"shown as: {slot}" if slot else "was on the screen before, still to translate")
    return out


def digits_of(groups):
    """{block: the digits MeikiOCR read in it}."""
    return {g["block"]: digits_of_text("".join(r["text"] or "" for r in g["readings"])) for g in groups}


def runs_of(groups):
    """{block: the figures MeikiOCR read in it, one by one, in reading order}."""
    return {g["block"]: [f for r in g["readings"] for f in figure_runs(r["text"])] for g in groups}


def shapes_of(groups, figures=True):
    """{block: [its lines, width, height]}; without `figures`, the size of its characters but
    the figures (a figure one digit longer leaves the shape as it was)."""
    out = {}
    for g in groups:
        boxes = [c["box"] for r in g["readings"] for c in r.get("chars") or ()
                 if not figures and not figure_runs(c.get("char")) and (c.get("char") or "").strip()]
        if boxes:
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
            out[g["block"]] = [len(g["lines"]), x1 - x0, y1 - y0]
        else:
            out[g["block"]] = [len(g["lines"]), g["x1"] - g["x0"], g["y1"] - g["y0"]]
    return out


def digits_of_text(text):
    return re.sub(r"\D", "", unicodedata.normalize("NFKC", text or ""))


def known_text(answer):
    """How a block the memory knows is marked in the request (KNOWN)."""
    if not (answer["japanese"] or "").strip() and not any(answer["translation_lines"]):
        return "; known: no text, left as it is"
    if not any(answer["translation_lines"]):
        return f"; known: part of a text translated with a block before it ({answer['japanese']})"
    return f"; known: {answer['japanese']} → {' / '.join(answer['translation_lines'])}"


def pitch(boxes, column):
    """The usual step from one line to the next across them (x for columns, y for rows): the
    median of the steps between neighbours, two lines' depth with a single line."""
    at = sorted(b[0] + b[2] / 2 if column else b[1] + b[3] / 2 for b in boxes)
    steps = [b - a for a, b in zip(at, at[1:]) if b - a > 2]
    depth = np.median([min(b[2], b[3]) for b in boxes]) if boxes else 14
    return float(np.median(steps)) if steps else 2 * depth


def rows(pieces):
    """The classic finder's line pieces (x0, y0, x1, y1; cc and local find the same line) merged
    into rows (x, y, w, h): pieces whose rows overlap by half and that touch or nearly (8 px)."""
    out = []
    for x0, y0, x1, y1 in sorted(pieces):
        for r in out:
            if min(y1, r[3]) - max(y0, r[1]) >= 0.5 * min(y1 - y0, r[3] - r[1]) and x0 <= r[2] + 8 and x1 >= r[0] - 8:
                r[:] = [min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1)]
                break
        else:
            out.append([x0, y0, x1, y1])
    return [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in out]


def text_boxes(lines):
    """The boxes of the lines' characters that are letters, figures, kana or kanji (each whole
    line when MeikiOCR gave none): an icon beside a name, which it reads as a mark ("*"), is not
    text, and may blink."""
    out = []
    for l in lines:
        chars = [c["box"] for c in l.get("chars") or () if c.get("char", "").isalnum()]
        out += chars if l.get("chars") else [l["box"]]
    return out


def marquee(readings, shifts):
    """Whether a block that moves goes along its lines (a marquee: rows sideways, columns up or
    down) rather than across them, as scrolling text does. `shifts`: (dy, dx) to earlier frames."""
    column = sum(r["box"][3] > r["box"][2] for r in readings) > len(readings) / 2
    return all(abs(dy) > abs(dx) if column else abs(dx) > abs(dy) for dy, dx in shifts)


def same_rows(a, b):
    """Whether two line boxes (x, y, w, h) share half the height of the shorter."""
    return min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3], b[3])


def box_rect(box):
    x, y, w, h = box
    return (x, y, x + w, y + h)


def overlap(box, rect):
    """Area of a line box (x, y, w, h) inside a rectangle (x0, y0, x1, y1)."""
    x, y, w, h = box
    return max(0, min(x + w, rect[2]) - max(x, rect[0])) * max(0, min(y + h, rect[3]) - max(y, rect[1]))


def windowed(frame, line):
    """A line read on a crop of the classic finder's, less the characters at either end that sit
    in no window (erase.window) while most of the line does: a crop that reaches over a map
    beside a patterned window reads its artwork as text glued to the window's. Each
    character's window is measured on its own, roughly; only whether it has one counts."""
    chars = line.get("chars") or []
    if len(chars) < 2:
        return line
    inside = [window(frame, (x, y, x + w, y + h)) is not None for x, y, w, h in (c["box"] for c in chars)]
    if 2 * sum(inside) <= len(chars):
        return line
    first, last = inside.index(True), len(inside) - inside[::-1].index(True)
    if (first, last) == (0, len(chars)):
        return line
    kept = chars[first:last]
    x0, y0 = min(c["box"][0] for c in kept), min(c["box"][1] for c in kept)
    x1, y1 = max(c["box"][0] + c["box"][2] for c in kept), max(c["box"][1] + c["box"][3] for c in kept)
    return {"text": "".join(c["char"] for c in kept), "box": [x0, y0, x1 - x0, y1 - y0], "chars": kept}


def shifted(line, dx, dy):
    """A MeikiOCR line read on a crop, in the frame's pixels."""
    move = lambda b: [b[0] + dx, b[1] + dy, b[2], b[3]]  # noqa: E731
    return {"text": line["text"], "box": move(line["box"]),
            "chars": [{"char": c["char"], "box": move(c["box"])} for c in line.get("chars", [])]}


def timings(t):
    keys = list(t)
    return {k: round(t[k] - t[p], 3) for p, k in zip(keys, keys[1:])}
