# SPDX-License-Identifier: AGPL-3.0-only
"""Way B, `taught`: a vision model asked once at the first sight of a kind of screen in a game,
its answer kept in the game's memory so that the next sights cost nothing and take no time.

**A kind of screen** is the set of windows a model saw on one frame, each recognised again on
later frames by what the game draws for it and nothing else:

- a window with a drawn frame (two sides or more found at teaching, a side on the screen's border
  not counted) is on a frame when each of its sides is drawn there, at the same row or column
  (within a pixel), the colour changing across it over most of its length: the text inside, a
  portrait, the scene behind and the skin's colours do not matter (boxfind's rule for a found
  window);
- a window with no frame found (text on a plain background, a see-through box) is on a frame when
  the pixels just outside its rectangle are the colours they were at teaching (a ring);
- a frame shows a kind when every window of the kind is on it; of several, the one with the most
  windows. It is not that kind when it also shows a box (boxfind.boxes) that none of the kind's
  windows explains and that no teaching found to be no window: a menu opened over a dialogue box
  is a new kind, a dialogue box with another text is not.

The model's boxes are snapped to the drawn frame's edges at teaching (a few pixels off is common).
What is kept of a kind is what is stable: its windows (class, framed, rectangle, edges or ring)
and the labels to keep inside a panel, a menu or a plate; never the text, the speaker's name, a
sprite or the background's text of the first sight. The model's "leave as drawn" marks are given
only as LEFT_GIVEN says: none by default (measured on the still level, Haiku marks whole dialogue
lines to keep and leaves them untranslated).

**The memory**: `<seed folder>/regions-taught.json` (FILE), a file of its own beside the seed's,
read by nothing else: {"version", "kinds": [...], "ignored": [boxes found that were no window]}.
Removing it forgets what was taught; seedsync copies it like any file it does not know. Without a
seed folder (play with no memory) the kinds live in the process only.

**In play** a first sight answers None at once (stage 3 as today, the rules) and starts the
teaching in a thread, one at a time per game: the call takes about two seconds and never blocks a
frame. From the next sight on, the kind answers from memory in milliseconds. The frame that was
asked gets its whole answer when it is seen again (the kept answer, by its content).
**On the bench** (`replay=True`) nothing is called: a frame's kept answer is read, or None.

Every call goes through answerkeep (kept by frame, model and prompt, with its cost; the budget
holds). The errors of a call (no key, refused, over budget, a malformed answer, the network) go to
`on_error` (the server's indicator) and the provider goes on with None.
"""

import base64
import hashlib
import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from palimpsest import answerkeep
from palimpsest import boxfind
from palimpsest import regions as R
from palimpsest import regionsource
from palimpsest import screendoc as D

FILE = "regions-taught.json"
VERSION = 2               # 2: a kind's windows keep their rows and cells (the document without its text); 1 is read
MODEL = "claude-sonnet-5-5"  # the teacher; Haiku stays the cheap arm (model=)
ASKS = ("markup", "flat")
ASK = "markup"            # the question: the screen's document (markup), or brick 4's flat regions
LEFT_GIVEN = "none"       # what of a model's "leave as drawn" marks is given (trusted): all, fixed, none
SNAP_BOXES = True         # the windows given snapped to their drawn edges (the frame's own answer too)
MAX_TOKENS = 4000
INPUT_MOST = 8000         # input tokens counted at most for a call's dearest cost (an image is ~1,500)
BUDGET = 1.0              # US dollars a session may spend on teaching (Sonnet's markup: about 0.0073 a kind)

EDGE = boxfind.EDGE       # colour change across an edge (summed over the channels)
SNAP = 5                  # pixels a model's side is looked for around where it put it
SNAP_SHARE = 0.6          # share of a side's length the colour must change across to be an edge
SEEN_SHARE = 0.5          # the same, to find that edge again on a later frame
RING_GAP = 2              # pixels outside a frameless window's rectangle where its ring is read
RING_SAME = 40            # colour distance a ring's pixel may move and still be the same
RING_SHARE = 0.85         # share of the ring's pixels that must be the same
RING_POINTS = 240         # pixels of a ring kept at most
BAND = 0.5                # share of the screen a side must span to key a band by that side alone
EXTRA_FILL = 0.4          # share of a box's inside one colour must fill for it to be a window
EXTRA_AREA = 0.015        # share of the frame an unexplained box must cover to make a new kind
KINDS_MOST = 400          # kinds a game keeps at most (the oldest unseen go first)
IGNORED_MOST = 300

# The question: brick 4's first step's prompt and schema, word
# for word, so that its scores hold for this provider and its kept answers serve.
SCHEMA = {
    "type": "object",
    "properties": {
        "regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cls": {"type": "string", "enum": list(R.CLASSES)},
                    "box": {"type": "array", "items": {"type": "integer"}},
                    "framed": {"type": "boolean"},
                },
                "required": ["cls", "box", "framed"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["regions"],
    "additionalProperties": False,
}

PROMPT = """This is a screen of a Japanese video game, enlarged {k}x with nearest-neighbour: the image is {w}x{h} pixels.
List the screen's regions, each as a box [x0, y0, x1, y1] in pixels of this image (x1, y1 past the last pixel) with one class:
- dialogue: speech or narration the player reads, in its window (a speaker's name on the window's first row is part of it)
- name_plate: a speaker's name in a small plate of its own
- menu_list: commands, choices, or a list to pick from (items, spells, saves, names)
- panel: a status or information panel (stats, money, a description)
- caption: a card: a title, a place, a date, a chapter
- label_keep: text to leave exactly as drawn in a translation: Latin labels (HP, MP, LV), figures, pad inputs, the player's chosen name, a logo
- not_text: something that looks like writing but is not: a sprite, a pattern, an icon
- background_text: text that is part of the background picture (a tiled logo, a sign in the scene)
For the five window classes (dialogue, name_plate, menu_list, panel, caption): the box is the window as the game draws it, its frame included; framed says whether a frame or a plate is drawn around it. Text in no window: the box around its lines, framed false.
Two windows side by side are two regions. A label_keep region may lie inside a window. List nothing else; an empty list if the screen has no text."""


# The markup question (step 1's second prompt, word for word: its kept
# answers are this provider's): a screen's document, structure and roles only, read leniently by
# screendoc.parse. Its answer is the <screen> element as text; low effort; no server-side fallback,
# so every answer is the named model's.
MARKUP = """This is a screen of a Japanese video game, enlarged {k}x with nearest-neighbour: the image is {w}x{h} pixels.
Describe where its text is as a document in this markup. Every rect is "x0 y0 x1 y1" in pixels of this image (x1, y1 past the last pixel).

<screen width="{w}" height="{h}">
<window id="w1" class="menu_list" rect="..." framed>
  <tr rect="..."><td class="cursor" rect="..."></td><td class="text" rect="...">…</td><td class="value" rect="...">…</td></tr>
  <tr rect="..."><td class="name" rect="...">…</td><td class="keep" rect="..."></td></tr>
</window>
<window id="w2" class="name_plate" rect="..." framed for="w3"><p rect="...">…</p></window>
<window id="w3" class="dialogue" rect="..." framed><p rect="...">…</p></window>
<mark class="background_text" rect="..."></mark>
</screen>

window: a place where the game writes text, as the game draws it, its frame included; framed when a frame or a plate is drawn around it (text in no window: the rect around its lines, not framed). Its class is one of:
- dialogue: speech or narration
- name_plate: a speaker's name in a plate of its own
- menu_list: commands, choices, a list to pick from
- panel: status or information
- caption: a title, a place, a date
A window holds running text or rows, never both.
- Running text, sentences that flow from one line to the next: one <p> per paragraph, its rect around its lines.
- Rows, items that each keep their own place (a list, a menu, a table, a grid, a status): one <tr> per row as drawn, its <td> cells left to right, each with a class:
  text: words to translate; name: a name to translate as a name (a character, an item, a place); value: a figure or a quantity (12, 350G, 3/9); keep: to leave exactly as drawn (an icon, pad inputs such as arrows and buttons, a Latin label such as HP or LV, the kana of a name-entry grid); cursor: a pointer or a hand.
  Give every row, however long the list (twenty rows or more): one item per cell, never several items in one cell. An item drawn on two lines (a name, its inputs under it) is one row.
Links: for="id" on a name plate names the window it is the speaker's name of; of="id" on a window that belongs to another (a submenu to its menu, choices to their dialogue).
mark, outside every window: label_keep (as keep above), not_text (looks like writing but is not: a sprite, a pattern), background_text (drawn in the background picture: a tiled logo, a sign in the scene).
Japanese words are text to translate wherever they are: in a title, a logo, a single menu item, a credit. Only what a translation must not touch is keep, value, cursor or a mark.
Do not write the screen's words: put … in elements. Give no styles or sizes. Answer with the <screen> element only; an empty <screen> if there is no text."""
# Stage 5's question: whether Latin letters are a word, a name or a code. Asked
# outright of Sonnet, it agreed with the owner on 42 of 43 (latin-judge.json).
# The same question with one line more, so its answers are kept apart from the markup's (variant v3).
LATIN_LINE = """latin, inside or outside a window: around each run of Latin letters or figures the game writes (not kana, not kanji), its class one of: word (a word or phrase of the game, to translate: START, NEW GAME, SCORE, Save), name (a proper name, to leave as drawn: a character, a place, a brand, a console, a title drawn as a logo, a copyright line), code (a figure, a stat, a code, to leave as drawn: 120, HP, LV, ATK, 3/9, A-1). A Latin run in a cell keeps its cell too: <latin class="code" rect="..."></latin>."""
MARKUP_LATIN = MARKUP.replace("\nJapanese words are text", "\n" + LATIN_LINE + "\nJapanese words are text", 1)
# Off by default: asked of Sonnet on the still level's 275 stills (2026-11-25), it answered the
# Latin question on 38 only and kept more Japanese ("The question asked in the
# prompt"). True asks v3; v2 answers kept still answer then.
ASK_LATIN = False         # the markup question asks about Latin letters (v3), else the kept answers' question (v2)
# The question that carries the owner's rule on what is content (# variant v4): a cell's class is the rule's answer for it (text to translate, a figure, kept as
# drawn, transcribed, not text), a Japanese stat label or counter is text, a name-entry or
# password grid and the name being typed are transcribed, writing of the game's world is
# background text; Latin letters are told by the cell's class itself (a word is text, a name or an
# abbreviation is keep), with no question of their own. An answer to it is marked
# (`question` "rule") so that stage 5 reads its cells' word on Latin letters.
MARKUP_RULE = MARKUP.replace(
    "one <tr> per row as drawn, its <td> cells left to right, each with a class:\n",
    "one <tr> per row as drawn, its <td> cells left to right.\n").replace(
    "- name_plate: a speaker's name in a plate of its own\n",
    "- name_plate: a speaker's name in a plate of its own (a name written in Japanese: one row, its cell transcribe)\n").replace(
    '  <tr rect="..."><td class="name" rect="...">…</td><td class="keep" rect="..."></td></tr>',
    '  <tr rect="..."><td class="transcribe" rect="...">…</td><td class="keep" rect="..."></td></tr>').replace(
    "  text: words to translate; name: a name to translate as a name (a character, an item, a place); value: a figure or a quantity (12, 350G, 3/9); keep: to leave exactly as drawn (an icon, pad inputs such as arrows and buttons, a Latin label such as HP or LV, the kana of a name-entry grid); cursor: a pointer or a hand.\n",
    "  The player reads French and the Latin alphabet, not Japanese. Cut a row into cells where what a translation does changes (a label and its figure are two cells). A cell's class is what is done with it:\n"
    "  text: to translate. Anything the player is meant to read that is not in the Latin alphabet (kana, kanji), wherever it sits: a command, a menu item, an item's or a place's name, a stat's Japanese name (攻, 段, レベル), a counter or a unit attached to a figure (1段, 25ゴールド, 3かい), a prompt. A piece mixing Japanese and figures (腕力26) is text. Also a Latin word of the game's language written out (START, LIFE, NEW GAME, Attack point).\n"
    "  value: figures alone (105/110, 7:23, 350).\n"
    "  keep: already readable or a code, not a word: a Latin abbreviation (HP, MP, AT, EXP, L1, G), a pad button or an arrow (A, B, R1), a Latin proper name (GAME BOY, SEGA, Freege), a copyright line, a title drawn as a logo (a word in stylised kana inside it too), punctuation or dots alone.\n"
    "  transcribe: kana given a readable form, not translated: on a name-entry or password-entry screen, the kana grid's cells (one <tr> per row of the grid) and the name being typed; a character's name written in Japanese (a speaker, a party member). That screen's commands and prompt (confirm, back, end) are text.\n"
    "  cursor: what only looks like letters in a row: a pointer, a hand, an icon, a gauge.\n").replace(
    "mark, outside every window: label_keep (as keep above), not_text (looks like writing but is not: a sprite, a pattern), background_text (drawn in the background picture: a tiled logo, a sign in the scene).\n"
    "Japanese words are text to translate wherever they are: in a title, a logo, a single menu item, a credit. Only what a translation must not touch is keep, value, cursor or a mark.",
    "mark, outside every window: label_keep (as keep above), not_text (looks like writing but is not: a sprite, a pattern, a piece of scenery, a box edge), background_text (writing that belongs to the game's world, not its interface, translated discreetly: a shop sign, writing on a wall, a banner, a plaque, a caption drawn on a map picture).\n"
    "Japanese words are text to translate wherever they are: a title in plain text, a single menu item, a credit; an English subtitle written out is text too. Only a title drawn as a logo is keep.")
assert MARKUP_RULE.count("transcribe: kana") == 1 and MARKUP_RULE.count("its cell transcribe") == 1 \
    and MARKUP_RULE.count("cells left to right.\n") == 1 and MARKUP_RULE.count("world, not its interface") == 1 \
    and MARKUP_RULE.count('class="transcribe"') == 1, "the rule's question is the markup question with the rule"
# v5, not asked yet (the owner's yes first): the rule's question with the owner's clause 6 (a
# character's name in Japanese is a `name` cell, translated as a name, no longer transcribed) and a
# stat beside its figure told apart from a figure (魔力 4 kept as a value in v4).
MARKUP_RULE_NAMES = MARKUP_RULE.replace(
    "- name_plate: a speaker's name in a plate of its own (a name written in Japanese: one row, its cell transcribe)\n",
    "- name_plate: a speaker's name in a plate of its own (a name written in Japanese: one row, its cell name)\n").replace(
    "  value: figures alone (105/110, 7:23, 350).\n",
    "  value: figures alone (105/110, 7:23, 350), never with a Japanese label or unit. A stat drawn as a Japanese label and its figure (魔力 4, 正確さ 87) is two cells, the label text and the figure value; a figure with a Japanese counter or unit stuck to it (400ぎる, 51ポ, 0ひき, 1段) is one text cell.\n"
    "  name: a character's name written in Japanese (a speaker, a party member in a status window): translated as a name, in its consecrated form.\n").replace(
    " and the name being typed; a character's name written in Japanese (a speaker, a party member).",
    " and the name being typed; nothing else (a character's name shown elsewhere is name).")
assert MARKUP_RULE_NAMES.count("its cell name)") == 1 and MARKUP_RULE_NAMES.count("never with a Japanese label") == 1 \
    and MARKUP_RULE_NAMES.count("nothing else (a character's name") == 1, "v5 is the rule's question with clause 6"
ASK_RULE = False          # the markup question carries the owner's rule (v4, or "v5"); v2 answers kept still answer then
QUESTIONS = {"v2": MARKUP, "v3": MARKUP_LATIN, "v4": MARKUP_RULE, "v5": MARKUP_RULE_NAMES}


def markup_variant():
    """The markup question asked: v4 or v5 (the rule), v3 (the Latin line) or v2 (the kept answers')."""
    return "v5" if ASK_RULE == "v5" else "v4" if ASK_RULE else "v3" if ASK_LATIN else "v2"
MARKUP_MAX_TOKENS = 3000
MARKUP_INPUT_MOST = 4000  # input tokens counted at most for a markup call's dearest cost


class Malformed(ValueError):
    """A model's answer outside the schema."""


class Refused(RuntimeError):
    """The model declined to answer about a screen."""


# ---- the question -----------------------------------------------------------------------------

def scale_for(width, height, longest=1100):
    """The whole-number enlargement sent to the model: legible pixel fonts, the long side within `longest`."""
    return max(1, min(3, longest // max(width, height)))


def question(frame):
    """(the prompt as kept: its text, the schema and the effort; the enlargement)."""
    h, w = frame.shape[:2]
    k = scale_for(w, h)
    return {"text": PROMPT.format(k=k, w=w * k, h=h * k), "schema": SCHEMA, "effort": "low",
            "max_tokens": MAX_TOKENS}, k


def image_png(frame, k):
    from PIL import Image
    img = Image.fromarray(np.ascontiguousarray(frame[:, :, :3]).astype(np.uint8))
    if k > 1:
        img = img.resize((img.width * k, img.height * k), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def caller(client, model, frame, prompt, k):
    """`call()` for answerkeep: one request, the answer parsed (or kept as unparsed text, so that
    what was paid for is kept and told), and the usage."""
    def call():
        import anthropic
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_png(frame, k)}},
                   {"type": "text", "text": prompt["text"]}]
        try:
            r = client.messages.create(model=model, max_tokens=prompt["max_tokens"],
                                       messages=[{"role": "user", "content": content}],
                                       output_config={"effort": prompt["effort"],
                                                      "format": {"type": "json_schema", "schema": prompt["schema"]}})
        except anthropic.BadRequestError as e:  # a request the API refuses outright: nothing is billed
            raise Refused(f"the API refused the teaching request: {e.message}") from e
        usage = r.usage.to_dict() if hasattr(r.usage, "to_dict") else dict(r.usage)
        if r.stop_reason == "refusal":
            return {"regions": [], "refused": True}, usage
        text = next((b.text for b in r.content if b.type == "text"), "")
        try:
            return json.loads(text), usage
        except json.JSONDecodeError:
            return {"regions": [], "unparsed": text[:2000], "stop": r.stop_reason}, usage
    return call


def regions_of(answer, k, width, height, source="taught"):
    """A model's answer (boxes in the enlarged image's pixels) as regions in the frame's pixels,
    clipped to it; empty boxes dropped. A refusal or an answer outside the schema raises."""
    if not isinstance(answer, dict):
        raise Malformed(f"an answer is an object, not {type(answer).__name__}")
    if answer.get("refused"):
        raise Refused("the model declined to answer about this screen")
    if "unparsed" in answer:
        raise Malformed(f"the model's answer is not JSON (stop: {answer.get('stop')})")
    items = answer.get("regions")
    if not isinstance(items, list):
        raise Malformed("the answer has no list of regions")
    out = []
    for r in items:
        box = r.get("box") if isinstance(r, dict) else None
        if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box) \
                or r.get("cls") not in R.CLASSES:
            raise Malformed(f"a region outside the schema: {str(r)[:120]}")
        x0, x1 = sorted(max(0.0, min(width, v / k)) for v in box[0::2])
        y0, y1 = sorted(max(0.0, min(height, v / k)) for v in box[1::2])
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        out.append(R.region([x0, y0, x1, y1], r["cls"], bool(r.get("framed")), 0.9, source))
    return out


def markup_question(frame):
    """(the markup question as kept: the same key as the screen document's v2 question, so
    that its kept answers are this provider's; the enlargement)."""
    h, w = frame.shape[:2]
    k = scale_for(w, h)
    v = markup_variant()
    return {"task": "screen-document", "variant": v, "prompt": QUESTIONS[v], "k": k, "max_tokens": MARKUP_MAX_TOKENS}, k


def markup_caller(client, model, frame, k):
    """`call()` for answerkeep: the markup question (request), the
    answer as text."""
    def call():
        import anthropic
        h, w = frame.shape[:2]
        text = QUESTIONS[markup_variant()].format(k=k, w=w * k, h=h * k)
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_png(frame, k)}},
                   {"type": "text", "text": text}]
        t = time.time()
        try:
            r = client.messages.create(model=model, max_tokens=MARKUP_MAX_TOKENS,
                                       messages=[{"role": "user", "content": content}],
                                       output_config={"effort": "low"})
        except anthropic.BadRequestError as e:  # a request the API refuses outright: nothing is billed
            raise Refused(f"the API refused the teaching request: {e.message}") from e
        usage = r.usage.to_dict() if hasattr(r.usage, "to_dict") else dict(r.usage)
        out = "".join(b.text for b in r.content if b.type == "text")
        return {"text": out, "stop_reason": r.stop_reason, "seconds": round(time.time() - t, 2)}, usage
    return call


def doc_of(answer, k, width, height, source="taught", variant=None):
    """A model's markup answer as a screen's document in the frame's pixels (read leniently:
    screendoc.parse). A refusal raises Refused; an answer with no <screen> at all, Malformed. An
    answer to the rule's question (`variant` "v4") is marked `question` "rule"."""
    if not isinstance(answer, dict) or not isinstance(answer.get("text"), str):
        raise Malformed("a markup answer is an object with its text")
    if answer.get("stop_reason") == "refusal":
        raise Refused("the model declined to answer about this screen")
    if "<screen" not in answer["text"].lower():
        raise Malformed(f"the model's answer holds no <screen> (stop: {answer.get('stop_reason')})")
    try:
        doc, _ = D.parse(answer["text"], strict=False, scale=1 / k, size=(width, height), source=source)
    except ValueError as e:
        raise Malformed(f"the model's markup cannot be read: {e}") from e
    if variant in ("v4", "v5"):
        doc["question"] = "rule"
    return doc


def relative(rows, rect):
    """Rows with their rectangles relative to a window's top left corner (what a kind keeps)."""
    x, y = rect[0], rect[1]
    sh = lambda r: [round(r[0] - x, 2), round(r[1] - y, 2), round(r[2] - x, 2), round(r[3] - y, 2)]  # noqa: E731
    return [{"rect": sh(r["rect"]), "cells": [{"rect": sh(c["rect"]), "role": c["role"]} for c in r["cells"]]} for r in rows]


def absolute(rows, rect):
    x, y = rect[0], rect[1]
    sh = lambda r: [r[0] + x, r[1] + y, r[2] + x, r[3] + y]  # noqa: E731
    return [{"rect": sh(r["rect"]), "cells": [{"rect": sh(c["rect"]), "role": c["role"]} for c in r["cells"]]} for r in rows]


def doc_windows(doc):
    """A document's windows as version 1 window regions, each with its document window (the teaching's
    pairs: what is keyed, and what the kind keeps of its inside)."""
    return [(R.region(w["rect"], w["role"], w["framed"], 0.9, "taught"), w) for w in doc["windows"]]


# ---- the key: a window found again on a frame -----------------------------------------------------

def _across(img, horizontal, pos, a, b):
    """Share of the boundary at `pos` (between rows/columns pos-1 and pos), from a to b, where the
    colour changes across it and holds along it on one side (boxfind's edge)."""
    H, W = img.shape[:2]
    lim = H if horizontal else W
    if pos <= 0 or pos >= lim or b - a < 2:
        return 0.0
    if horizontal:
        p, q = img[pos, a:b + 1], img[pos - 1, a:b + 1]
    else:
        p, q = img[a:b + 1, pos], img[a:b + 1, pos - 1]
    across = np.abs(p - q).sum(-1)[:-1] > EDGE
    # and the colour holds along the edge on one side at least (a frame, a plate: not a texture)
    hold = (np.abs(p[1:] - p[:-1]).sum(-1) <= boxfind.FLAT) | (np.abs(q[1:] - q[:-1]).sum(-1) <= boxfind.FLAT)
    return float((across & hold).mean()) if len(across) else 0.0


def _span(lo, hi):
    """The inner part of a side (corners left out: rounded or broken by a plate)."""
    m = max(1, int(0.1 * (hi - lo)))
    return int(lo) + m, int(hi) - m


SIDES = (("top", True, 1, (0, 2)), ("bottom", True, 3, (0, 2)), ("left", False, 0, (1, 3)), ("right", False, 2, (1, 3)))


def snap(img, rect, reach=SNAP):
    """The window's sides found near where the model put them: {"rect", "edges": {side: pos or
    None or "border"}}. A side is an edge when the colour changes across it over SNAP_SHARE of
    its length; of several within `reach`, the outermost (a frame drawn two pixels thick has an
    edge on each side of it: the window, frame included, ends at the outer one)."""
    H, W = img.shape[:2]
    rect = [int(round(v)) for v in rect]
    out, edges = list(rect), {}
    for side, horizontal, i, (ia, ib) in SIDES:
        lim = H if horizontal else W
        pos0 = rect[i]
        if pos0 <= 1 or pos0 >= lim - 1:
            edges[side] = "border"
            continue
        a, b = _span(rect[ia], rect[ib])
        best = None
        for p in range(max(1, pos0 - reach), min(lim - 1, pos0 + reach) + 1):
            s = _across(img, horizontal, p, a, b)
            out_ward = -p if side in ("top", "left") else p  # a frame is two edges: the window is the outer one
            if s >= SNAP_SHARE and (best is None or out_ward > best[2]):
                best = (s, p, out_ward)
        if best is None:
            edges[side] = None
        else:
            edges[side] = best[1]
            out[i] = best[1]
    if out[2] - out[0] < 2 or out[3] - out[1] < 2:
        return {"rect": rect, "edges": {s: None for s, *_ in SIDES}}
    return {"rect": out, "edges": edges}


def _ring_points(rect, size, gap=RING_GAP, most=RING_POINTS):
    W, H = size
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    x0, y0, x1, y1 = x0 - gap, y0 - gap, x1 - 1 + gap, y1 - 1 + gap
    pts = [(x, y0) for x in range(x0, x1 + 1)] + [(x, y1) for x in range(x0, x1 + 1)] + \
          [(x0, y) for y in range(y0 + 1, y1)] + [(x1, y) for y in range(y0 + 1, y1)]
    pts = [(x, y) for x, y in pts if 0 <= x < W and 0 <= y < H]
    step = max(1, len(pts) // most)
    return pts[::step]


def window_key(img, region):
    """What a window is recognised by on later frames, and its rectangle snapped to its drawn edges."""
    H, W = img.shape[:2]
    s = snap(img, region["rect"])
    real = [v for v in s["edges"].values() if isinstance(v, int)]
    key = {"cls": region["cls"], "framed": region["framed"], "rect": s["rect"]}
    long_side = any(isinstance(s["edges"][side], int) and (s["rect"][ib] - s["rect"][ia]) >= BAND * (W if horizontal else H)
                    for side, horizontal, i, (ia, ib) in SIDES)
    if len(real) >= 2 or (real and long_side):
        key["edges"] = s["edges"]
        if len(real) < 2:  # a band across the screen, one edge of its own: its lining too
            key["lining"] = lining(img, s["rect"], s["edges"])
    else:
        pts = _ring_points(region["rect"], (W, H))
        if len(pts) < 8:
            return None  # nothing around it to recognise it by
        key["rect"] = [int(round(v)) for v in region["rect"]]
        key["ring"] = [[x, y, *[int(c) for c in img[y, x]]] for x, y in pts]
    return key


def present(img, key):
    """Whether a kept window is on this frame (its sides drawn where they were, or its ring the
    same colours)."""
    x0, y0, x1, y1 = key["rect"]
    H, W = img.shape[:2]
    if "edges" in key:
        taught = found = 0
        for side, horizontal, i, (ia, ib) in SIDES:
            pos = key["edges"].get(side)
            if not isinstance(pos, int):
                continue
            taught += 1
            a, b = _span(key["rect"][ia], key["rect"][ib])
            found += max(_across(img, horizontal, p, a, b) for p in (pos - 1, pos, pos + 1)) >= SEEN_SHARE
        # A see-through box over a scene loses a side where the scene matches its frame: half of
        # its sides and two at least (one for a band) are enough.
        if found < max(min(2, taught), (taught + 1) // 2):
            return False
        return True
    return _same(img, key["ring"])


def _same(img, points):
    """Whether pixels kept as [x, y, r, g, b] are mostly the same colours on this frame."""
    H, W = img.shape[:2]
    ring = np.asarray(points, np.int16)
    if not len(ring) or ring[:, 0].max() >= W or ring[:, 1].max() >= H:
        return False
    got = img[ring[:, 1], ring[:, 0]]
    return float((np.abs(got - ring[:, 2:5]).sum(-1) <= RING_SAME).mean()) >= RING_SHARE


def lining(img, rect, edges, depth=3):
    """The pixels just inside a band's own edge (its frame's colours), [x, y, r, g, b]."""
    x0, y0, x1, y1 = rect
    pts = []
    for side, horizontal, i, (ia, ib) in SIDES:
        pos = edges.get(side)
        if not isinstance(pos, int):
            continue
        a, b = _span(rect[ia], rect[ib])
        inward = 1 if side in ("top", "left") else -1
        for d in range(depth):
            q = pos + inward * d if inward > 0 else pos - 1 - d
            pts += [(t, q) if horizontal else (q, t) for t in range(a, b, max(1, (b - a) // 60))]
    return [[x, y, *[int(c) for c in img[y, x]]] for x, y in pts]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _inside(box, rect, share=0.9):
    ix = max(0.0, min(box[2], rect[2]) - max(box[0], rect[0]))
    iy = max(0.0, min(box[3], rect[3]) - max(box[1], rect[1]))
    area = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
    return ix * iy / area >= share


def explained(box, windows, ignored):
    """Whether a box found on a frame is one of the kind's windows, inside one (a portrait, a
    cursor), or a box a teaching found to be no window."""
    return any(_iou(box, w["rect"]) >= 0.6 or _inside(box, w["rect"]) for w in windows) or \
        any(_iou(box, g) >= 0.8 for g in ignored)


def windowlike(img, box, fill=None):
    """Whether a box looks like a window rather than a piece of the scene: one colour fills most
    of its inside (a window's ground under its text), not a texture or a picture."""
    fill = EXTRA_FILL if fill is None else fill
    if fill <= 0:
        return True
    x0, y0, x1, y1 = (int(v) for v in box)
    inner = img[y0 + 2:y1 - 1, x0 + 2:x1 - 1]
    if inner.size == 0:
        return False
    q = (inner[:, :, 0] // 16) * 256 + (inner[:, :, 1] // 16) * 16 + inner[:, :, 2] // 16
    counts = np.bincount(q.ravel())
    return counts.max() / q.size >= fill


def as_int16(frame):
    return np.asarray(frame)[:, :, :3].astype(np.int16)


# ---- the memory of a game ---------------------------------------------------------------------------

def stable(regions_, keys):
    """What a kind keeps of a teaching's regions: the windows (as keyed), and the labels to keep
    inside a panel, a menu or a plate (status labels stay; a name in a dialogue does not)."""
    fixed = [k for k in keys if k["cls"] in ("panel", "menu_list", "name_plate")]
    keep = [r["rect"] for r in regions_ if r["cls"] == "label_keep" and any(_inside(r["rect"], k["rect"], 0.8) for k in fixed)]
    return keep


class Memory:
    """A game's kinds: kept in `<folder>/regions-taught.json`, or in the process when no folder."""

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else None
        self.lock = threading.Lock()
        self.data = {"version": VERSION, "kinds": [], "ignored": []}
        if self.folder and (self.folder / FILE).exists():
            try:
                d = json.loads((self.folder / FILE).read_text(encoding="utf-8"))
                if d.get("version") in (1, VERSION) and isinstance(d.get("kinds"), list):  # 1: windows only
                    self.data = {"version": VERSION, "kinds": d["kinds"], "ignored": d.get("ignored", [])}
            except (OSError, ValueError):
                pass  # an unreadable file is taught again, not trusted

    def save(self):
        if not self.folder:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.folder, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False)
        os.replace(tmp, self.folder / FILE)

    def match(self, img):
        """(the kind this frame shows, or None; why: "known", "new" or "extra")."""
        H, W = img.shape[:2]
        best = None
        for kind in self.data["kinds"]:
            if kind["size"] != [W, H] or not kind["windows"]:
                continue
            if all(present(img, w) for w in kind["windows"]) and \
                    (sum(isinstance(v, int) for w in kind["windows"] for v in w.get("edges", {}).values()) >= 2
                     or all(_same(img, w["lining"]) for w in kind["windows"] if "lining" in w)):
                # (a kind whose only edge is a band's: the band's lining must be its colours too)
                score = (len(kind["windows"]), sum((w["rect"][2] - w["rect"][0]) * (w["rect"][3] - w["rect"][1])
                                                   for w in kind["windows"]))
                if best is None or score > best[0]:
                    best = (score, kind)
        if best is None:
            return None, "new"
        kind = best[1]
        ignored = self.data["ignored"]
        for box in boxfind.boxes(img):
            if (box[2] - box[0]) * (box[3] - box[1]) >= EXTRA_AREA * W * H and not explained(box, kind["windows"], ignored) \
                    and windowlike(img, box):
                return None, "extra"
        return kind, "known"

    def teach(self, img, regions_, frame_sha, model, insides=None):
        """A kind made from a teaching's regions; kept unless nothing of it can be recognised.
        `insides` (the markup's): each window region's document window, whose rows and cells the
        kind keeps relative to the window (never its text), or whether it holds running text."""
        H, W = img.shape[:2]
        keys = []
        wins = [r for r in regions_ if r["cls"] in R.WINDOWS]
        for n, r in enumerate(wins):
            k = window_key(img, r)
            if not k:
                continue
            inside = (insides or [None] * len(wins))[n]
            if inside is not None:
                if inside.get("rows"):
                    k["rows"] = relative(inside["rows"], k["rect"])
                elif inside.get("text"):
                    k["text"] = True
            keys.append(k)
        kind = {"id": hashlib.sha1(frame_sha.encode()).hexdigest()[:12], "size": [W, H], "windows": keys, "keep": stable(regions_, keys),
                "model": model, "taught": time.strftime("%Y-%m-%dT%H:%M:%S"), "seen": 0}
        boxes = [[int(v) for v in b] for b in boxfind.boxes(img)]
        with self.lock:
            stray = [b for b in boxes if not explained(b, keys, [])]
            self.data["ignored"] = (self.data["ignored"] + [b for b in stray if not any(_iou(b, g) >= 0.8 for g in self.data["ignored"])])[-IGNORED_MOST:]
            if keys and not any(k["id"] == kind["id"] for k in self.data["kinds"]):
                self.data["kinds"].append(kind)
                if len(self.data["kinds"]) > KINDS_MOST:
                    self.data["kinds"].sort(key=lambda k: k.get("seen", 0), reverse=True)
                    self.data["kinds"] = self.data["kinds"][:KINDS_MOST]
            self.save()
        return kind if keys else None

    def seen(self, kind):
        kind["seen"] = kind.get("seen", 0) + 1

    def keep_style(self, kind_id, window, style):
        """A kind's window's style ("Step 3"): the font it was first written
        in ("file stem:size") and the glyph height and pitch measured then, kept with the window
        (`window`: its place in the kind, 0 first) so that every later sight is written in that
        font. Kept once: a style already kept stays. Returns whether it was kept now."""
        with self.lock:
            kind = next((k for k in self.data["kinds"] if k["id"] == kind_id), None)
            if kind is None or not 0 <= window < len(kind["windows"]) or kind["windows"][window].get("style"):
                return False
            kind["windows"][window]["style"] = {k: style[k] for k in ("font", "glyph", "pitch") if style.get(k) is not None}
            self.save()
            return True


def kind_regions(kind, source="taught"):
    out = []
    for w in kind["windows"]:
        rect = [float(v) for v in w["rect"]]
        out.append(R.region(rect, w["cls"], w["framed"], 0.9, source, kind=kind["id"]))
    for rect in (kind.get("keep", ()) if LEFT_GIVEN != "none" else ()):
        out.append(R.region(rect, "label_keep", False, 0.9, source, kind=kind["id"]))
    return out


def kind_doc(kind, size, source="taught"):
    """A kind as a screen's document: its windows where they are kept, each with its rows laid back
    (`"relay": true`: the hook lays the rows' columns and height over the frame's lines, so a list of
    another length is still a list); a kind of version 1 (no rows kept) gives its windows alone."""
    wins = []
    for n, w in enumerate(kind["windows"]):
        rect = [float(v) for v in w["rect"]]
        more = {"kind": kind["id"]}
        if w.get("style"):  # the font the kind's window was first written in (Memory.keep_style)
            more["style"] = dict(w["style"])
        rows = None
        if w.get("rows"):
            rows = absolute(w["rows"], rect)
            more["relay"] = True
        win = D.window(f"w{n + 1}", w["cls"], rect, w["framed"], 0.9, source, rows=rows, more=more)
        wins.append(win)
    doc = {"version": D.VERSION, "size": list(size), "source": source, "windows": wins, "marks": []}
    try:
        return D.check(doc)
    except ValueError:  # rows that no longer fit their window (a snapped edge): the windows alone
        return D.document(size, [{k: v for k, v in w.items() if k != "rows"} for w in wins], source)


def given_doc(img, doc, snap_boxes=True):
    """What of a frame's own markup answer is given: its windows (snapped to their drawn edges) with
    their rows and cells; its marks are not (LEFT_GIVEN, as the flat answer's)."""
    wins = []
    for w in doc["windows"]:
        if snap_boxes:
            s = snap(img, w["rect"])
            if sum(isinstance(v, int) for v in s["edges"].values()) >= 2:
                w = dict(w, rect=[float(v) for v in s["rect"]])
        wins.append(w)
    # Stage 5 (docgroup.CONTENT) reads every mark and decides each place itself.
    from palimpsest import docgroup
    given = LEFT_GIVEN == "all" or docgroup.CONTENT
    out = dict(doc, windows=wins, marks=list(doc.get("marks", [])) if given else [])
    try:
        return D.check(out)
    except ValueError:  # a snapped edge left a row outside: the answer as the model gave it
        return D.check(dict(doc, marks=out["marks"]))


def trusted(regions_, mode=None):
    """What of a frame's own answer is given: its windows, and of what it says to leave as drawn
    (LEFT_GIVEN) all, only the labels inside a panel, a menu or a plate ("fixed": the HP of a
    status panel, not a line of a dialogue box), or none."""
    mode = LEFT_GIVEN if mode is None else mode
    wins = [r for r in regions_ if r["cls"] in R.WINDOWS]
    if mode == "all":
        return list(regions_)
    if mode == "none":
        return wins
    fixed = [w["rect"] for w in wins if w["cls"] in ("panel", "menu_list", "name_plate")]
    return wins + [r for r in regions_ if r["cls"] == "label_keep" and any(_inside(r["rect"], f, 0.8) for f in fixed)]


def snapped_regions(img, regions_):
    """A frame's own answer with its windows' rectangles snapped to their drawn edges."""
    out = []
    for r in regions_:
        if r["cls"] in R.WINDOWS:
            s = snap(img, r["rect"])
            if sum(isinstance(v, int) for v in s["edges"].values()) >= 2:
                r = dict(r, rect=[float(v) for v in s["rect"]])
        out.append(r)
    return out


# ---- the provider ------------------------------------------------------------------------------------

def load_key():
    """The API key from the environment, else from the main checkout's .env (never printed)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return True
    env = answerkeep.default_folder().parents[2] / ".env"
    try:
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY=") and line.split("=", 1)[1].strip():
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip()
                return True
    except OSError:
        pass
    return False


class Taught(regionsource.Provider):
    name = "taught"
    on_error = None  # the pipeline binds its error teller here (the player's indicator)

    def __init__(self, keep=None, model=None, replay=False, budget=BUDGET, client=None, on_error=None,
                 snap=None, wait=False, ask=None, **_):
        """`keep`: an answerkeep.Keep (by default <data>/kept/answers with `budget`, replaying
        when `replay`); `client`: an Anthropic client (made from the key when None and not
        replaying); `on_error(e)`: where a call's error is told (the player's indicator);
        `wait`: teach in the caller's thread (tests, scripts) instead of in the background."""
        model = model or MODEL
        snap = SNAP_BOXES if snap is None else snap
        self.asks = ask or ASK
        if self.asks not in ASKS:
            raise ValueError(f"taught: the question is one of {', '.join(ASKS)}, not {self.asks!r}")
        if model not in answerkeep.PRICES:
            raise regionsource.NotBuilt(f"the taught regions: no price known for {model}, so no budget can hold")
        self.model, self.replay, self.snap, self.wait = model, replay, snap, wait
        self.keep = keep or answerkeep.Keep(budget=budget, replay=replay)
        if replay:
            self.keep.replay = True
        self.client = client
        if self.client is None and not self.keep.replay:
            if not load_key():
                raise regionsource.NotBuilt("the taught regions need an API key (ANTHROPIC_API_KEY in .env), "
                                            "or replay=True to read kept answers only")
            import anthropic
            self.client = anthropic.Anthropic()
        self.on_error = on_error
        self.memories = {}           # game -> Memory
        self.teaching = set()        # games with a call in flight
        self.lock = threading.Lock()
        self.errors = []             # (time, kind of error, words): the last ones, for the journal
        self.stats = {"exact": 0, "known": 0, "new": 0, "extra": 0, "missing": 0, "asked": 0, "failed": 0}
        self.stopped = None          # why teaching stopped for the session (over budget)

    def memory_of(self, game, memory):
        key = str(memory) if memory else f"process:{game}"
        with self.lock:
            m = self.memories.get(key)
            if m is None:
                m = self.memories[key] = Memory(memory)
            return m

    def keep_style(self, game, memory, kind, window, style):
        """A known kind's window's style kept in the game's memory (Memory.keep_style); `window` is
        the document's id of it (kind_doc: "w1" the first)."""
        if not memory or not str(window).startswith("w") or not str(window)[1:].isdigit():
            return False
        return self.memory_of(game, memory).keep_style(kind, int(str(window)[1:]) - 1, style)

    def tell(self, e):
        self.stats["failed"] += 1
        self.errors = (self.errors + [(time.strftime("%H:%M:%S"), type(e).__name__, str(e)[:300])])[-20:]
        if self.on_error is not None:
            try:
                self.on_error(e)
            except Exception:
                pass

    def answer_for(self, frame):
        """The kept answer's regions for this very frame, or None; raises what a kept answer's
        reading raises (malformed, refused). With the markup question: (its document's window
        regions, the document), or None."""
        if self.asks == "markup":
            prompt, k = markup_question(frame)
            rec = self.keep.kept(frame, self.model, prompt)
            variant = prompt["variant"]
            if rec is None and variant != "v2":
                # An answer kept under the older question (v2) still answers: stage 5 then decides
                # Latin letters without Sonnet's word on them.
                old = {"task": "screen-document", "variant": "v2", "prompt": MARKUP, "k": k,
                       "max_tokens": MARKUP_MAX_TOKENS}
                rec, variant = self.keep.kept(frame, self.model, old), "v2"
            if rec is None:
                return None
            return doc_of(rec["answer"], k, frame.shape[1], frame.shape[0], variant=variant)
        prompt, k = question(frame)
        rec = self.keep.kept(frame, self.model, prompt)
        if rec is None:
            return None
        return regions_of(rec["answer"], k, frame.shape[1], frame.shape[0])

    def regions(self, frame, game=None, memory=None):
        """The frame's regions in the format (source "taught"), or None: a kind known answers from
        the game's memory; this very frame's kept answer answers whole; a first sight answers None
        and starts the teaching (not in replay)."""
        t0 = time.perf_counter()
        frame = np.asarray(frame)
        H, W = frame.shape[:2]
        img = as_int16(frame)
        remember = memory is not None or not self.replay  # the still level keeps no memory: each still on its own
        mem = self.memory_of(game, memory) if remember else None
        if mem is not None:
            kind, why = mem.match(img)
            if kind is not None:
                self.stats["known"] += 1
                mem.seen(kind)
                if self.asks == "markup":
                    return dict(kind_doc(kind, (W, H)), ms=round(1000 * (time.perf_counter() - t0), 2))
                return R.screen((W, H), kind_regions(kind), "taught", ms=1000 * (time.perf_counter() - t0))
        else:
            why = "new"
        try:
            got = self.answer_for(frame)
        except (Malformed, Refused) as e:
            self.tell(e)
            return None
        if got is not None and self.asks == "markup":
            self.stats["exact"] += 1
            if mem is not None:
                pairs = doc_windows(got)
                mem.teach(img, [r for r, _ in pairs], answerkeep.frame_digest(frame), self.model, [w for _, w in pairs])
            return dict(given_doc(img, got, self.snap), ms=round(1000 * (time.perf_counter() - t0), 2))
        if got is not None:
            self.stats["exact"] += 1
            if mem is not None:
                mem.teach(img, got, answerkeep.frame_digest(frame), self.model)
            got = trusted(got)
            got = snapped_regions(img, got) if self.snap else got
            return R.screen((W, H), got, "taught", ms=1000 * (time.perf_counter() - t0))
        self.stats[why] += 1
        if self.replay:
            self.stats["missing"] += 1
            return None
        if self.stopped is None:
            self.start(frame.copy(), game, mem)
        return None

    def start(self, frame, game, mem):
        """The teaching of a first sight, in the background (one call in flight per game)."""
        with self.lock:
            if game in self.teaching:
                return
            self.teaching.add(game)

        def work():
            try:
                self.ask(frame, mem)
            finally:
                with self.lock:
                    self.teaching.discard(game)
        if self.wait:
            work()
        else:
            threading.Thread(target=work, daemon=True, name="regions-taught").start()

    def ask(self, frame, mem):
        markup = self.asks == "markup"
        prompt, k = markup_question(frame) if markup else question(frame)
        call = markup_caller(self.client, self.model, frame, k) if markup else caller(self.client, self.model, frame, prompt, k)
        most = self.keep.dearest(self.model, *((MARKUP_INPUT_MOST, MARKUP_MAX_TOKENS) if markup else (INPUT_MOST, MAX_TOKENS)))
        try:
            answer = self.keep.ask(frame, self.model, prompt, call, most=most)
            self.stats["asked"] += 1
            if markup:
                doc = doc_of(answer, k, frame.shape[1], frame.shape[0], variant=prompt["variant"])
                pairs = doc_windows(doc)
                if mem is not None:
                    return mem.teach(as_int16(frame), [r for r, _ in pairs], answerkeep.frame_digest(frame), self.model,
                                     [w for _, w in pairs])
                return None
            got = regions_of(answer, k, frame.shape[1], frame.shape[0])
        except answerkeep.OverBudget as e:
            self.stopped = str(e)
            self.tell(e)
            return None
        except Exception as e:  # no key, refused, malformed, the network: told, and play goes on
            self.tell(e)
            return None
        if mem is not None:
            return mem.teach(as_int16(frame), got, answerkeep.frame_digest(frame), self.model)
        return None
