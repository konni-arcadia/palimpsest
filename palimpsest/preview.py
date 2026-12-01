# SPDX-License-Identifier: AGPL-3.0-only
"""A screen already seen, drawn again with the seed's layouts as they are now, for the seed page's
preview: no API call, no local model, nothing learnt or kept.

The server's pipeline is used as it is (its readers, eraser and writer, shared), through a
shallow copy whose translator answers from translations already made: the journal record's own
blocks, then the game's memory files, matched on the Japanese without spaces or punctuation, then
on the closest text (a reading differs by a character between screens). A layout that cuts a
block another way than when it was translated still finds its parts: a name before the text, made
one block then, is found as the name and the text. A block with no translation made keeps its
Japanese, drawn as read.

The session is a fresh one with no seed (so nothing is written), holding a copy of the windows:
the writer's spacing is that of a first screen.
"""

import copy
import difflib
import json
import re
import threading
import unicodedata
from pathlib import Path

SPACE = re.compile(r"\s+")
CLOSE = 0.8  # least difflib ratio for the closest translated text
_lock = threading.Lock()  # one preview at a time: the readers and eraser are the server's


def norm(text):
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(c for c in SPACE.sub("", text) if not unicodedata.category(c).startswith("P"))


class Answers:
    """Translations already made: {normalised Japanese: translation lines}."""

    def __init__(self):
        self.known, self.kept = {}, set()

    def add(self, japanese, lines):
        if not japanese or not lines or not any(str(l).strip() for l in lines):
            return
        self.known.setdefault(norm(japanese), list(lines))
        parts = japanese.split("\n")
        # A name before the text, translated as one block: its text, and its name, when the
        # answer's first line is the name's (short: not the start of the sentence).
        name = norm(parts[0])
        if len(parts) >= 2 and 0 < len(name) <= 6 and len(lines) >= 2 and \
                0 < len(lines[0].strip()) <= 3 * len(name) + 3 and " " not in lines[0].strip():
            rest = list(lines[1:])
            while rest and not rest[0].strip():
                rest.pop(0)
            if rest:
                self.known.setdefault(norm("\n".join(p for p in parts[1:] if p.strip())), rest)
                self.known.setdefault(norm(parts[0]), [lines[0]])

    def record(self, r):
        for b in r.get("blocks") or ():
            if b.get("dropped"):
                continue
            if b.get("keep"):
                self.kept.add(norm(b.get("japanese") or ""))
            else:
                self.add(b.get("japanese"), b.get("translation_lines"))

    def memory(self, path):
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for v in d.values():
            if not isinstance(v, dict):
                continue
            if v.get("keep"):
                self.kept.add(norm(v.get("japanese") or ""))
            else:
                self.add(v.get("japanese"), v.get("translation_lines"))

    def get(self, japanese):
        k = norm(japanese)
        if not k:
            return None
        if k in self.known:
            return self.known[k]
        best = difflib.get_close_matches(k, list(self.known), n=1, cutoff=CLOSE)
        return self.known[best[0]] if best else None


def _translate(answers, counts):
    def translate(frame_png_block, lines, groups, session, marks=None, scroll=None, known=None, shown=None):
        by = {l["index"]: l for l in lines}
        out = []
        for g in groups:
            read = [by[i]["meiki"] or by[i].get("paddle") or "" for i in g["lines"] if i in by]
            japanese = "\n".join(read)
            got = answers.get(japanese)
            keep = got is None and norm(japanese) in answers.kept
            if got is None:
                counts["missed" if not keep else "kept"] += 1
                got = read
            else:
                counts["matched"] += 1
            out.append({"block": g["block"], "part_of": g["block"], "keep": keep, "speaker": "",
                        "japanese": japanese, "translation_lines": got})
        result = {"blocks": out}
        if scroll:
            result["scroll"] = [{"line": l["index"], "japanese": l["text"] or "",
                                 "translation_lines": answers.get(l["text"] or "") or [l["text"] or ""]}
                                for l in scroll["lines"] if not l["cut"] and not l["known"]]
        return result, {"seconds": 0}
    return translate


def draw(base, frame, earlier, windows, answers, label="preview"):
    """`frame` drawn by the server's pipeline `base` with `windows` (a seed's templates, stored),
    translating from `answers`. Returns (image or None, {"matched", "missed", "kept", "blocks"}),
    where blocks are [{"layout", "font", "fits", "box"}] as drawn."""
    counts = {"matched": 0, "missed": 0, "kept": 0}
    p = copy.copy(base)
    p.local, p.translators = False, {}
    p.client, p.shorten, p.recheck = "preview", False, False
    p.translate = _translate(answers, counts)
    p.again = lambda *a, **k: (None, {"seconds": 0})
    p.memory_dir = None
    p.seeds = None
    session = p.session(label)
    session.templates = json.loads(json.dumps(windows))
    trace = {}
    with _lock:
        drawn, stats = p.run(frame, None, session, earlier=earlier, trace=trace)
    fit = {f["block"]: f for f in stats.get("fit", [])}
    blocks = []
    for b in trace.get("blocks", []):
        if b.get("dropped"):
            continue
        f = fit.get(b["block"], {})
        font = f.get("font")
        blocks.append({"layout": b.get("layout"), "box": b.get("box"), "fits": f.get("fits"),
                       "font": f"{Path(font[0]).stem}:{font[1]}" if isinstance(font, (list, tuple)) and len(font) == 2 else font,
                       "shrunk": f.get("shrunk"), "translation": b.get("translation_lines")})
    return drawn, counts | {"blocks": blocks, "stop": trace.get("stop") or stats.get("stop")}
