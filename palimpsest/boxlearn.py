# SPDX-License-Identifier: AGPL-3.0-only
"""Layouts learnt box first during play: what boxfind.propose learns from a
game's screens offline, done by the server as the game is played.

Each screen with text adds its blocks' line boxes (those read as text and in no window yet, and
every line), its size and the boxes found on it (`boxfind.boxes`, about 10 ms a screen). From
LEARN_FROM screens on, every LEARN_EVERY screens, `boxfind.propose` reads them: a box found at
one place on boxfind.SEEN screens holding text there is a window, text in no box a virtual one.
A window that cuts no block found applies at once (`templates.merge`, with the settings page's
notice and undo); one that would cut some waits for the player's yes.

What learning needs is kept in the game's seed, `templates.screens.json`, so a restart carries
on where play left it:

    {"version": 1, "count": 212,
     "screens": [{"size": [240, 160], "blocks": [[[x, y, w, h], ...], ...],
                  "every": [[[x, y, w, h], ...], ...], "boxes": [[x0, y0, x1, y1], ...],
                  "facts": [{"box", "look", "face", "name"}, ...]}]}

`facts` are what the screen tells of each box holding text (boxmodel.facts: its look, the
portrait in it, whether its first row is a name), for the kinds of box (boxmodel.kinds): a box
seen at many places with one look is one window that moves, not a window per place.

`count` is every screen with text seen; `screens` the last KEEP of them (geometry only: no
image, no text). The images of the last FRAMES screens are kept in memory only, for
`boxfind.shown` (a box drawn there though the stricter search missed it); a screen loaded from
the seed counts a box only where it was found.
"""

import json
import threading
from pathlib import Path

import numpy as np

from palimpsest import boxfind
from palimpsest import boxmodel
from palimpsest import templates

FILE = "templates.screens.json"
VERSION = 1
LEARN_FROM = 3      # screens with text before layouts are first proposed (boxfind.SEEN)
LEARN_EVERY = 1     # then every this many screens while nothing applies, ...
LEARN_LATER = 10    # ... and every this many once a window applies
KEEP = 150          # screens' geometry kept (in the seed) to propose from
FRAMES = 40         # screens' images kept in memory for boxfind.shown


def _box(b):
    return [int(v) for v in b]


class Play:
    """A game's screens as learning needs them, kept in its seed folder (or nowhere)."""

    def __init__(self, folder=None, keep=KEEP):
        self.folder = Path(folder) if folder else None
        self.keep = keep    # screens kept (relearn.py keeps every recorded one)
        self.count = 0
        self.screens = []   # {"size", "blocks", "every", "boxes"}, oldest first
        self.frames = {}    # id(screen) -> image, for the last FRAMES screens
        self.lock = threading.Lock()
        self.writing = threading.Lock()  # the request's thread and the proposal's both save
        self.busy = False
        self.load()

    def load(self):
        p = self.folder / FILE if self.folder else None
        if p is None or not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.count = int(data.get("count", 0))
        self.screens = list(data.get("screens", []))[-self.keep:]

    def save(self):
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.lock:
            data = {"version": VERSION, "count": self.count, "screens": list(self.screens)[-KEEP:]}
        with self.writing:
            tmp = self.folder / (FILE + ".tmp")
            tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
            tmp.replace(self.folder / FILE)

    def add(self, frame, blocks, every_line, texts=None):
        """A screen with text: its blocks read as text in no window (lists of line boxes), every
        line's box by block (and, in `texts`, what was read on each, by block too), and its
        frame. Returns the screen kept."""
        img = np.asarray(frame)
        found = [_box(b) for b in boxmodel.boxes_on(img)]
        lines = [_box(l) for b in every_line for l in b]
        said = [t for b in texts for t in b] if texts else None
        screen = {"size": list(templates.size_of(img)),
                  "blocks": [[_box(l) for l in b] for b in blocks],
                  "every": [[_box(l) for l in b] for b in every_line],
                  "boxes": found, "facts": boxmodel.facts(img, found, lines, said)}
        with self.lock:
            self.screens.append(screen)
            del self.screens[:-self.keep]
            self.count += 1
            self.frames[id(screen)] = img.copy()
            alive = {id(s) for s in self.screens[-FRAMES:]}
            for k in [k for k in self.frames if k not in alive]:
                del self.frames[k]
        return screen

    def due(self, applied):
        """Whether to propose now: from LEARN_FROM screens on, every LEARN_EVERY screens while no
        window of the game applies (`applied`), every LEARN_LATER once one does."""
        if self.count < LEARN_FROM:
            return False
        step = LEARN_LATER if applied else LEARN_EVERY
        return (self.count - LEARN_FROM) % step == 0

    def propose(self, size):
        """Box-first windows (pixels at `size`) from the screens kept: {"windows", "screens",
        "dropped"} as templates.propose gives them, each window `auto` when it cuts no block."""
        with self.lock:
            screens = list(self.screens)
            frames = [self.frames.get(id(s)) for s in screens]
        size = tuple(size)
        sizes = [tuple(s["size"]) for s in screens]
        blocks = templates.scaled([s["blocks"] for s in screens], sizes, size)
        every = templates.scaled([s["every"] for s in screens], sizes, size)
        found = []
        for s, z in zip(screens, sizes):
            kx, ky = size[0] / z[0], size[1] / z[1]
            found.append([(round(b[0] * kx), round(b[1] * ky), round(b[2] * kx), round(b[3] * ky)) for b in s["boxes"]])
        frames = [f if f is not None and z == size else None for f, z in zip(frames, sizes)]
        waiting = []

        def text(loose):
            got = templates.propose(loose, every=0, least=boxfind.SEEN, every_line=loose)
            waiting.extend(w for w in got["windows"] if not w.get("auto"))
            return got

        windows = boxfind.propose(frames, [[[tuple(l) for l in b] for b in bs] for bs in blocks],
                                  propose_text=text, found=found)
        windows = kinds(windows, [s for s, z in zip(screens, sizes) if z == size], size)
        flat = [[l for b in bs for l in b] for bs in every]
        out, dropped = [], []
        for w in windows + [dict(w, box="virtual") for w in waiting]:
            where = [i for i in range(len(flat)) if templates.present(w, flat[i])]
            rate, touched = templates.cut_rate(w, every, where)
            w = dict(w, cut=round(rate, 3), blocks=touched, source="proposed")
            if rate > templates.CUT_MAX:
                dropped.append({**w, "why": f"cuts {rate:.0%} of the blocks it touches"})
                continue
            w["auto"] = bool(w.get("auto", True)) and rate <= templates.CUT_AUTO
            out.append(w)
        return {"windows": out, "screens": len(screens), "dropped": dropped}


def kinds(windows, screens, size):
    """The windows boxfind proposed, read against the kinds of box (boxmodel.kinds) over the
    screens kept at `size`: a found window whose box is of a kind gets the kind's model; the
    found windows of a kind that moves (or resizes) give way to one window for the kind,
    resolved on each screen where its box is found. Screens kept before boxes had facts add
    nothing to the kinds."""
    got = boxmodel.kinds(screens, size)
    if not got:
        return windows
    out, done = [], set()
    for w in windows:
        k = next((n for n, kd in enumerate(got) if w.get("box") == "found" and w.get("frame") and
                  any(boxmodel._near(b, w["frame"]) for _, b in kd["members"])), None)
        if k is None:
            out.append(w)
        elif not boxmodel.moving(got[k]["model"]):
            out.append(dict(w, model=got[k]["model"]))
        else:
            done.add(k)
            if not any(x.get("kind_of") == k for x in out):
                win = boxmodel.window_of(got[k], screens, len(out))
                # A plate boxfind found on the box stays its name slot (a fixed box's plate).
                dx, dy = win["frame"][0] - w["frame"][0], win["frame"][1] - w["frame"][1]
                tags = [dict(s, rect=[s["rect"][0] + dx, s["rect"][1] + dy, s["rect"][2] + dx, s["rect"][3] + dy],
                             anchors=[[a[0] + dx, a[1] + dy, a[2]] for a in s.get("anchors") or ()])
                        for s in w["slots"] if s.get("role") == "tag"]
                if tags and got[k]["model"]["name"]["kind"] != "first row":
                    win["slots"] = tags + win["slots"]
                    win["role"] = "dialogue"
                out.append(dict(win, kind_of=k))
    for k, kd in enumerate(got):  # a kind that moves and was never at one place long enough
        if k not in done and boxmodel.moving(kd["model"]) and kd["model"]["screens"] >= boxfind.SEEN \
                and kd["model"]["position"]["mode"] != "fixed":
            out.append(dict(boxmodel.window_of(kd, screens, len(out)), kind_of=k))
    for w in out:
        w.pop("kind_of", None)
    return out
