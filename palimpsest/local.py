# SPDX-License-Identifier: AGPL-3.0-only
"""The local tier, between the memory and the API.

Each game gets a glyph table (recommended reader:
cells cut from the ink, then ink pieces, then known glyphs swept along the line; labels learnt
line by line), taught by the API's readings: after every API answer, each block's Japanese
labels the cells of its ink. A screen the memory does not know entirely goes local only when
the table reads every new block whole (every cell matches a confirmed glyph); a small model on a
llama.cpp server (`llama-server`, OpenAI-style API) then translates those blocks from the exact
text, without the image, and answers in short free lines. Anything unsure goes to the API for
the whole screen: a cell unknown, a menu cell the reading does not cover, an audit's turn (every
AUDIT-th block read locally is checked against the API's reading), a fallback after failed
audits, the server not answering in time, or an answer that does not parse.

The table is kept next to the game's memory, in `<game>.glyphs.pkl` (the same for every target
language).
"""

import json
import os
import pickle
import re
import threading
import time
import unicodedata
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from palimpsest.glyphs import forced  # noqa: E402  (teacher-switch)
from palimpsest.glyphs import sweep  # noqa: E402  (teacher-switch)
from palimpsest.glyphs.leave_out import MARK_CODES, POLARITIES, UNKNOWN, grown_mask  # noqa: E402  (glyph-table)
from palimpsest.glyphs.simulate import BY_LINE, THRESHOLD, Memory as Taught, cut, norm  # noqa: E402  (teacher-switch)

AGREE = BY_LINE["n"]     # teacher labels that must agree on a glyph before it is read
AUDIT = BY_LINE["k"]     # every AUDIT-th block read locally goes to the API, and is compared
WINDOW = BY_LINE["w"]    # audits looked at for the table's health
HEALTH = BY_LINE["t"]    # share of failed audits over which the game goes back to the API ...
PAUSE = BY_LINE["f"]     # ... for this many screens
JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")

TIMEOUT = 1.0     # seconds the local server may stay silent before the screen goes to the API
DEADLINE = 3.0    # seconds an answer may take in all
DOWN = 30.0       # seconds the local tier is not tried after the server failed ...
SLOW = 3          # ... or after this many answers too slow in a row
MAX_TOKENS = 400  # an answer is a few dozen tokens; one that runs on stops here

SYSTEM = """You translate Japanese video game screens for a player, in place: each translation
will be drawn where the Japanese text was, in a small pixel font, so it must fit the space given.

You get the screen's text blocks, read exactly from the game's own font, each with a size limit.
For each block, give a translation into {language} that reads naturally for a game of that era
and fits the limit (at most the given number of lines, each at most the given number of
characters). Shorten or rephrase to fit; never cut a sentence off. Menu items and labels stay
short. Keep names consistent with earlier screens when they are given. Text in Latin letters
(HP, Lv, a marker such as E for an item worn) stays as it is.

Translate only what the screen says. Never add a name, a fact or anything else from what you
know of the game, even when you recognise it: a person the text leaves unnamed stays unnamed,
and what the text keeps vague stays vague. Japanese names are written in Latin letters."""

# Short answers: half of a JSON answer's tokens are its punctuation.
ANSWER = """

Answer with one line per translation line and nothing else, each starting with its block's
number and a colon: "0: first line", "0: second line", "1: ...". Translate every block whole,
each of its sentences, on as many lines as its limit allows. A block laid out in cells has one
such line per cell, in order."""


# A glyph table is kept pickled, its classes named by their modules. Tables kept before the
# product became a package name them by the flat names the spikes had: read as the package's.
OLD_MODULES = {name: f"palimpsest.glyphs.{name}" for name in ("glyphs", "leave_out", "forced", "simulate", "sweep", "score")}


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(OLD_MODULES.get(module, module), name)


def unpickled(data):
    """A kept glyph table's state from its bytes, whatever the names its classes were kept under."""
    import io
    return Unpickler(io.BytesIO(data)).load()


class Glyphs:
    """One game's glyph table, how its text is cut, and the audits' state."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.taught = Taught(BY_LINE["forced"], BY_LINE["by_line"])
        self.since, self.audits, self.pause = 0, deque(maxlen=WINDOW), 0
        # Ink keys of blocks the API found no text in (a sprite, a figure taken for text): the
        # memory keeps no entry for them, and without this they would send every screen they
        # are on to the API.
        self.blank = set()
        if self.path and self.path.exists():
            with open(self.path, "rb") as f:
                state = Unpickler(f).load()
            self.taught, self.since, self.pause = state["taught"], state["since"], state["pause"]
            self.audits = deque(state["audits"], maxlen=WINDOW)
            self.blank = state.get("blank", set())
        self.lock = threading.Lock()
        self.dirty = False

    @classmethod
    def of(cls, folder, label):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        return cls(Path(folder) / f"{name}.glyphs.pkl")

    def __len__(self):
        return len(self.taught.table)

    @staticmethod
    def block(image, g):
        """A block of the table's reader for a group of lines: its box and ink masks."""
        box = [g["x0"], g["y0"], g["x1"] - g["x0"], g["y1"] - g["y0"]]
        got = {p: grown_mask(image, box, p) for p in POLARITIES}
        return {"box": box, "masks": {p: m for p, (m, _) in got.items() if m is not None},
                "origin": {p: o for p, (m, o) in got.items() if m is not None}, "cells": {}}

    def learn(self, frame, groups, answers):
        """Labels the cells of each block the API read (`answers`: block: Japanese)."""
        image = frame.astype(np.float32)
        with self.lock:
            for g in groups:
                text = answers.get(g["block"]) or ""
                if JAPANESE.search(text):
                    self.taught.learn(self.block(image, g), text)
                    self.dirty = True

    def read(self, frame, groups):
        """Each group read with the table: {block: {lines, chars, whole}}; `chars` (label and
        box in the frame, per cell) only from cells cut at a fixed pitch or at gaps."""
        image = frame.astype(np.float32)
        with self.lock:
            return {g["block"]: self.read_block(self.block(image, g)) for g in groups}

    def read_block(self, block):
        """As teacher-switch's Memory.read (fixed cuts, then pieces, then the sweep), line by line."""
        t, m = self.taught.table, self.taught
        best = None
        for cfg in m.ways():
            for p in block["masks"]:
                ox, oy = block["origin"][p]
                rows, flat = [], []
                for line in cut(block, cfg, p):
                    row = []
                    for c in line["cells"]:
                        i, d = t.find(c["mask"])
                        ok = i >= 0 and d <= THRESHOLD and t.confirmed(i, AGREE)
                        label = t.label(i) if ok else UNKNOWN
                        if ok and c["dmask"] is not None:
                            j, dj = t.find(c["dmask"])
                            mark = t.label(j) if j >= 0 and dj <= THRESHOLD and t.confirmed(j, AGREE) else None
                            if mark in MARK_CODES:
                                label = unicodedata.normalize("NFC", label + MARK_CODES[mark])
                        row.append((label, c))
                        flat.append((ok, d))
                    if row:
                        rows.append((line, row))
                if not flat:
                    continue
                score = (sum(not ok for ok, _ in flat) / len(flat), np.mean([d for _, d in flat]), -len(flat))
                if best is None or score < best[0]:
                    best = (score, rows, all(ok for ok, _ in flat), (ox, oy))
        if best and best[2]:
            _, rows, _, (ox, oy) = best
            lines, chars = [], []
            for line, row in rows:
                width = np.median([c["x1"] - c["x"] for _, c in row])
                text, prev = "", None
                for label, c in row:
                    if prev is not None and c["x"] - prev["x1"] >= 0.75 * width:
                        text += "　"   # a blank cell: a space in a menu's row
                    text += label
                    prev = c
                    chars.append((label, (ox + c["x"], oy + line["top"], ox + c["x1"], oy + line["bottom"])))
                lines.append(text)
            return {"lines": lines, "chars": chars, "whole": True}
        pitch = m.pitch()
        for p in block["masks"]:
            got = forced.pieces(block, p, pitch)
            if got:
                read = [forced.read_pieces([line], t, THRESHOLD, lambda i: t.confirmed(i, AGREE)) for line in got]
                if read and all(whole and labels for labels, whole in read):
                    return {"lines": ["".join(labels) for labels, _ in read], "chars": None, "whole": True}
        for p in block["masks"]:
            read = [sweep.read([band], t, THRESHOLD, lambda i: t.confirmed(i, AGREE))
                    for band in sweep.lines(block, p, pitch)]
            if read and all(whole and labels for labels, whole in read):
                return {"lines": ["".join(labels) for labels, _ in read], "chars": None, "whole": True}
        return {"lines": [], "chars": None, "whole": False}

    def no_text(self, keys):
        with self.lock:
            self.blank |= {k for k in keys if k}
            self.dirty = True

    def turn(self, n):
        """What a screen with `n` blocks the table reads whole gets: "local", "audit" (it goes
        to the API, and the readings are compared with the API's) or "fallback"."""
        with self.lock:
            self.dirty = True
            if self.pause:
                self.pause -= 1
                return "fallback"
            self.since += n
            if self.since >= AUDIT:
                self.since = 0
                return "audit"
            return "local"

    def audited(self, pairs):
        """The readings of an audited screen against the API's (`pairs`: (reading, Japanese)).
        Returns whether the game goes back to the API for a while."""
        with self.lock:
            for reading, japanese in pairs:
                self.audits.append(norm(reading) != norm(japanese))
            self.dirty = True
            if len(self.audits) >= min(5, WINDOW) and sum(self.audits) / len(self.audits) > HEALTH:
                self.pause = PAUSE
                self.audits.clear()
                return True
        return False

    def save(self):
        if not self.dirty or not self.path:
            return
        with self.lock:
            state = {"taught": self.taught, "since": self.since, "pause": self.pause, "audits": list(self.audits),
                     "blank": self.blank}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(self.path)
            self.dirty = False


def grid(lines):
    """Whether a reading is a grid of characters to pick from (a name-entry keyboard), which
    the API keeps as it is (pipeline.KEEP) and the local model would translate: a row of four
    items or more, nearly all single characters."""
    for line in lines:
        items = line.replace("\u3000", " ").split()
        if len(items) >= 4 and sum(len(i) == 1 for i in items) >= 0.75 * len(items):
            return True
    return False


def cell_text(cell, chars):
    """The table's reading inside a menu cell's box, from the characters' boxes."""
    x, y, w, h = cell["box"]
    inside = [(b[0], label) for label, b in chars
              if x - 1 <= (b[0] + b[2]) / 2 <= x + w + 1 and y - 2 <= (b[1] + b[3]) / 2 <= y + h + 2]
    return "".join(label for _, label in sorted(inside))


class Down(Exception):
    """The local server did not answer in time, or not in the expected form."""


class Translator:
    """Requests to the local model's server, with its health: when it cannot be reached, or
    after SLOW answers in a row too slow, it is not tried for DOWN seconds, and those screens go
    to the API. One slow answer sends only its own screen there. Each time it is set aside, why
    ("unreachable" or "slow") waits in `fell` for the player's indicator (`fallen`)."""

    def __init__(self, url, language, rules):
        self.url = url
        self.system = SYSTEM.format(language=language) + rules + ANSWER
        self.down_until = 0.0
        self.last_error = None
        self.slow = 0
        self.fell = None

    def up(self):
        return time.monotonic() >= self.down_until

    def fallen(self):
        """Why the server was set aside since the last call ("unreachable", "slow"), or None."""
        fell, self.fell = self.fell, None
        return fell

    def ask(self, turns):
        """The model's answer to the conversation after the system prompt, and its timings."""
        body = {"messages": [{"role": "system", "content": self.system}] + turns,
                "max_tokens": MAX_TOKENS, "temperature": 0, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        headers = {"Content-Type": "application/json"}
        if os.environ.get("PALIMPSEST_LOCAL_KEY"):    # llama-server started with --api-key(-file)
            headers["Authorization"] = "Bearer " + os.environ["PALIMPSEST_LOCAL_KEY"]
        req = urllib.request.Request(self.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers)
        t0 = time.perf_counter()
        first, out, timings = None, "", {}
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                for line in r:
                    if time.perf_counter() - t0 > DEADLINE:
                        raise Down("answer too slow")
                    line = line.decode("utf-8").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    timings = chunk.get("timings") or timings
                    for c in chunk.get("choices", []):
                        piece = (c.get("delta") or {}).get("content") or ""
                        if piece and first is None:
                            first = time.perf_counter() - t0
                        out += piece
        except (OSError, ValueError, Down) as e:
            late = isinstance(e, (TimeoutError, Down)) or isinstance(getattr(e, "reason", None), TimeoutError)
            self.slow = self.slow + 1 if late else SLOW
            if self.slow >= SLOW:
                self.down_until, self.slow = time.monotonic() + DOWN, 0
                self.fell = "slow" if late else "unreachable"
            self.last_error = repr(e)
            raise Down(repr(e)) from e
        self.slow = 0
        return out, {"first": round(first or 0, 3), "seconds": round(time.perf_counter() - t0, 3),
                     "prompt_tokens": timings.get("prompt_n", 0) + timings.get("cache_n", 0),
                     "cached_tokens": timings.get("cache_n", 0), "output_tokens": timings.get("predicted_n", 0)}


def reachable(url):
    """Whether the llama.cpp server at `url` answers its health check now: (True, None) or
    (False, why)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=TIMEOUT) as r:
            return r.status == 200, None if r.status == 200 else f"status {r.status}"
    except (OSError, ValueError) as e:
        return False, str(getattr(e, "reason", None) or e)


def request(blocks, remembered, history, shown=None):
    """The user message: the session's history, the blocks already on screen with their
    translation, each block read locally with its room (cells for a menu) and its text, and with
    `shown`, the translation on screen of a text's first lines, to keep as it is."""
    parts = []
    if history:
        parts.append("Earlier screens in this session (Japanese → translation):\n"
                     + "\n".join(f"- {h['japanese']} → {h['translation']}" for h in history))
    if remembered:
        parts.append("Also on this screen, already translated:\n"
                     + "\n".join(f"- {j} → {t}" for j, t in remembered))
    out = []
    for b in blocks:
        line = f"Block {b['block']}: at most {b['max_lines']} lines of {b['max_chars']} characters" \
            + (f" ({b['smaller_chars']} in a smaller font)" if b.get("smaller_chars", 0) > b["max_chars"] else "")
        if b.get("cells"):
            line += "; laid out in cells, one translation line each: " + ", ".join(
                f"\"{c['text']}\" (at most {c['limit']} characters"
                + (f", {c['smaller']} in a smaller font" if c.get("smaller", 0) > c["limit"] else "") + ")"
                for c in b["cells"])
        out.append(line + "\n" + "\n".join(b["lines"]))
    parts.append("Text blocks:\n" + "\n\n".join(out))
    if shown:
        parts.append("A text box was translated when only its first lines were there, and that translation is "
                     "on screen now:\n" + "\n".join(f"- {b['japanese']} → {' / '.join(b['translation_lines'])}"
                                                    for b in shown)
                     + "\nMore lines have appeared since: translate the whole text again. Keep the translation "
                     "shown word for word for the lines it covers and continue it, unless the new lines change "
                     "how the first ones must be said: then change only what must change.")
    return "\n\n".join(parts)


def parse(text, wanted, every=True):
    """{block: translation lines} from free lines ("n: text"), only for the blocks `wanted`;
    with `every`, None unless each of them has a line."""
    got = {}
    for line in text.splitlines():
        n, sep, rest = line.partition(":")
        if sep and n.strip().isdigit() and int(n) in wanted and rest.strip():
            got.setdefault(int(n), []).append(rest.strip())
    return got if not every or all(b in got for b in wanted) else None
