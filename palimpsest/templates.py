# SPDX-License-Identifier: AGPL-3.0-only
"""Layouts to fill: the windows a game draws in the same place every time, each recognised on
screen by where its lines sit, kept in its seed as `templates.json` (step 4).

    {"version": 2,
     "windows": [
       {"name": "dialogue-2", "role": "dialogue", "z": 0,
        "place": [0.004, 0.637, 0.979, 0.963], "seen_at": [[240, 160]],
        "slots": [{"name": "speaker", "role": "tag", "rect": [0, 0, 0.18, 0.21],
                   "anchors": [[0.03, 0.02, 0.18]], "by": "start",
                   "align": "center", "align_by": "play", "lines": 1,
                   "fonts": {"240x160": {"font": "ark-pixel-10px-proportional-latin:10", "by": "play"}},
                   "rect_by": "play", "variants": [], "rhythm": null},
                  {"name": "text", "role": "text", ...,
                   "variants": [{"name": "centred", "align": "center", "by": "middle",
                                 "anchors": [[0.5, 0.3, 0.29]], "fonts": {}, "source": "play", "seen": 3}]}],
        "source": "owner" | "proposed", "seen": 46, "cut": 0.0, "auto": true}],
     "rejected": [<windows undone by the player, never proposed again>],
     "rhythm": null}

**Places are relative**: a window's `place` is a fraction of the screen (x0, y0, x1, y1); its
slots' rectangles and anchors are fractions of the window (x across its width, y and line
heights down its height). A game that changes resolution (some PlayStation games do, between a
menu and a scene) is matched and written at the size of each screen (`at`). `seen_at` keeps the
resolutions the window was seen at. Fonts are still chosen in game pixels: a slot's font is kept
per resolution ("240x160"), and a resolution with none lets the writer pick by glyph height.

**Windows learnt from boxes** (`boxfind`): a window may be a box the game draws (a frame, a
plate, a band), found from the image on several screens: `"box": "found"`, its `place` the box,
its slots the zones the text is in, read as a style sheet would: the room inside the padding,
the alignment, `glyph` and `pitch` (shares of the window's height), an `indent` and a cursor's
column (`marker`, shares of its width). Text in no box gets a virtual window, `"box":
"virtual"`: the extent of its lines over every screen it is on (symmetric about their middle
when centred). A stack of rows whose count changes keeps its `anchor` ("top" or "bottom"), the
edge that stays put. A found window is on a screen only when its box is drawn there (its edges,
whatever their colours: a skin keeps its shapes); one whose frame is weak (fewer than three
sides drawn as a frame or on the screen's border: a see-through box, whose edges come and go
with the scene behind) is also on a screen that shows one of its sides at least, when every
line in its slots is on one of its anchor rows.

**A window is matched on its blocks' geometry**, never on colours or skins (a player may change
them): each slot keeps its anchor rows (where its lines start, or have their
middle for a centred card, and their height); a window is on a screen when one of its lines is
at an anchor, and every line in its slots has a slot's height. Slots may be empty. Windows may
overlap: they are taken from the top down (`z`, higher above; then smallest first), and lines a
window above has taken are not looked at for the ones under it (a court record and the question
asked over the same place, shown at different times; a menu over a dialogue box). A window
written by hand without anchors applies by position alone.

**Roles**:

- `dialogue`: a name `tag` slot and a `text` slot, each made one block whatever the grouping by
  place made of them; the writer writes each in its rectangle (a tag centred), in its font
  (given, or the one its glyphs' height calls for).
- `caption`: a card (a place and a date): its lines one block, centred in the slot.
- `menu`: its lines one block in the slot, which the menu-cells path
  writes cell by cell; the template only keeps the menu whole and apart from what is around it.
- `panel`: several slots shown together (a court record's title over its text), each one block.
- `text`: one slot, one block.

**A slot** is a rectangle, the role the writer gives its text (`tag` or `text`), its alignment,
its lines at most and its fonts. Its rectangle is its **capacity**: the room the game gives it,
learnt over every screen it is seen on (the ink of the longest line seen, and the plate or box
around it when the frame shows one, `extent`), not the tightest ink of the first screens: a name
plate learnt a pixel narrower than its longest name would push every name into a smaller font.

**Variants**: a slot has its standard form and variants (another alignment, width, lines or
font), each recognised by its own anchors: a testimony's title centred in the dialogue box. A
variant is learnt from play when VARIANT_FROM different texts are drawn that way in the slot
(`Learner`), or set by the player. The same text shown again and again tells nothing of
alignment (its lines start at the same place whether centred or not), so a slot whose
alignment rests only on such lines is `align_by: "unsure"`, for play or the player to settle.

**Who set what**: every learnt value says who set it (`"play"`, or `"owner"` for the player's
edits on the seed page, seedpage.py). Play never changes what the player set. A window or slot
`"kept": true` is the player's whole: play changes nothing in it (room, lines, fonts, variants)
and never replaces the window with a fuller one. A slot the player deleted is named in its
window's `slots_rejected`, a window undone is in `rejected`: neither is learnt again. A window
the player drew is `"box": "hand"`, its slots without anchors (they take the lines inside them
whenever the window applies, by position alone). Every hand edit keeps the file as it was in the
seed's history (history.py), for undo; play and the player write the file under one lock. A slot proposed from play
has no font at first: the writer picks one from its glyphs' height, which varies by a pixel or
two from screen to screen; after FONT_FROM screens the one picked most is kept for that
resolution. `rhythm` is the place for the slot's typing rhythm (how long a pause in the middle of
a text may last), learnt by the rhythm bench (palimpsest/rhythm.py), null until then, then
{"pauses": [the longest pause within each of the last 30 texts, seconds], "wait": seconds, "by":
"play" | "owner"}: the server derives the wait from the pauses (so it can follow a text speed that
changes); `wait` is kept for reading, and used as is when the player set it (`by: "owner"`, the
pauses then ignored). The top-level `rhythm`, of the same shape, is the game's own, for lines in
no slot and for a slot without one.

**Line pitch**: a slot learnt from its box writes its lines at the game's pitch
(`Writer.paced`), in the ladder's font whose line fits it. A window's `line_pitch` ("game", the
default, or "free", set by the player with `line_pitch_by: "owner"`) lets the writer take the
font the glyphs call for and space its lines as that font needs, when the box has room.

**A box that moves** (boxmodel.py): a window may carry a `model` of its box, learnt from play
with a confidence for each property (look, position fixed / set / free, size, portrait, name,
padding). A window fixed for sure (or with no model: every window learnt before it) applies at
its place as above; another is searched for on each screen by its look (`on_screen`), resolved
at each box of its kind found, its text slot placed against the box. A kind's window replaces
the windows play learnt for its places (`_kinds`), keeping them in `replaces`; undoing it puts
them back. The player may set its position (`edit`, "position"). The matching above, on lines'
geometry and never colours, stays that of fixed windows: a moving box is found by its frame.

Colours are never kept: they are read from the original on every screen (a line's own colour
before its slot's). Lines in no window keep the usual path.
"""

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from palimpsest import boxfind
from palimpsest import boxmodel
from palimpsest import history

FILE = "templates.json"
PROPOSED = "templates.proposed.json"  # proposed from play, waiting for the player's yes
VERSION = 2
FONT_FROM = 5     # screens a slot is drawn on before the font picked most there is kept for it
# The learner's version: what play learnt carries the version that learnt it (`learner`, on a
# window and on a slot's font); learning from an older version is re-checked (`refresh`).
LEARNER = 2
VARIANT_FROM = 3  # different texts drawn another way in a slot before that way is a variant
EXTENT_FROM = 3   # screens showing a slot's plate or box at one width before its room is that width
GROW_MAX = 24     # pixels a slot's room may reach past its ink, on either side
CUT_AUTO = 0.0    # a window proposed from play that cuts no block found applies on its own
CUT_MAX = 0.05    # one cutting more of the blocks it touches is not proposed at all
MIN_GLYPH = 8     # pixels: a recurring "line" lower than this is not text
# Off unless the player turns them on (the server's --weak-frames, --refresh-windows):
WEAK_FRAMES = False      # a box with a weak frame also matched on a side seen and its lines (`faint`)
REFRESH_WINDOWS = False  # a box's window in use brought up to more screens when proposed again (`_again`)


TALL = ("glyph", "pitch")   # a slot's measures kept as shares of its window's height
WIDE = ("indent", "marker")  # and of its width


def res(size):
    """A resolution's key: "240x160" for (240, 160)."""
    return f"{int(size[0])}x{int(size[1])}"


def size_of(frame):
    """(width, height) of a frame."""
    return (int(frame.shape[1]), int(frame.shape[0]))


# ---- stored and resolved --------------------------------------------------------------------

def _rect_box(rects):
    return [min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects)]


def at(window, size):
    """A stored window resolved on a screen of `size` (width, height): its slots' rectangles and
    anchors in pixels, each slot's font that of this resolution, its variants likewise, and
    `scale` (this height over the one it was learnt at) for the matching's tolerances. A window
    of a file not migrated yet (pixels, no `place`) is used as written."""
    if "place" not in window or size is None:
        return dict(window, scale=1.0)
    W, H = size
    p = window["place"]
    x0, y0, pw, ph = p[0] * W, p[1] * H, (p[2] - p[0]) * W, (p[3] - p[1]) * H
    X, Y = (lambda f: round(x0 + f * pw, 1)), (lambda f: round(y0 + f * ph, 1))
    rect = lambda r: [int(round(X(r[0]))), int(round(Y(r[1]))), int(round(X(r[2]))), int(round(Y(r[3])))]
    anchors = lambda a: [[X(x), Y(y), round(h * ph, 1)] for x, y, h in a or ()]
    key = res(size)

    def font(fonts):
        f = (fonts or {}).get(key) or {}
        return f.get("font"), f.get("by")

    slots = []
    for s in window.get("slots", []):
        f, fb = font(s.get("fonts"))
        variants = []
        for v in s.get("variants", []):
            vf, vb = font(v.get("fonts"))
            variants.append({k: x for k, x in v.items() if k not in ("anchors", "rect", "fonts")}
                            | {"anchors": anchors(v.get("anchors")), "font": vf, "font_by": vb}
                            | ({"rect": rect(v["rect"])} if v.get("rect") else {}))
        sizes = {k: round(s[k] * (ph if k in TALL else pw), 1) for k in TALL + WIDE if s.get(k) is not None}
        slots.append({k: x for k, x in s.items() if k not in ("rect", "anchors", "fonts", "variants", "under")}
                     | {"rect": rect(s["rect"]), "anchors": anchors(s.get("anchors")), "font": f, "font_by": fb,
                        "under": s["under"].get(key) if isinstance(s.get("under"), dict) else None, "variants": variants} | sizes)
    seen = (window.get("seen_at") or [[W, H]])[0]
    framed = {"frame": [int(round(x0)), int(round(y0)), int(round(x0 + pw)), int(round(y0 + ph))]} if window.get("box") else {}
    return {k: x for k, x in window.items() if k not in ("slots", "place")} | {"slots": slots, "scale": H / seen[1]} | framed


def stored(window, size, old=None):
    """A window in pixels (as `at` gives it, or as proposed) made relative to a screen of `size`,
    for the seed: its place the box around its slots, each slot's rectangle and anchors fractions
    of that place. Fonts are kept per resolution; those of `old` (the window as stored before)
    for other resolutions are kept, and so is what each slot does not hold (`under`)."""
    W, H = size
    rects = [s["rect"] for s in window.get("slots", [])] + \
        [v["rect"] for s in window.get("slots", []) for v in s.get("variants", []) if v.get("rect")]
    bx = list(window["frame"]) if window.get("frame") else _rect_box(rects)
    pw, ph = max(1, bx[2] - bx[0]), max(1, bx[3] - bx[1])
    fx, fy = (lambda x: round((x - bx[0]) / pw, 4)), (lambda y: round((y - bx[1]) / ph, 4))
    rect = lambda r: [fx(r[0]), fy(r[1]), fx(r[2]), fy(r[3])]
    anchors = lambda a: [[fx(x), fy(y), round(h / ph, 4)] for x, y, h in a or ()]
    key = res(size)
    olds = {s["name"]: s for s in (old or {}).get("slots", [])}

    def fonts(was, font, by):
        out = dict(was or {})
        if font:
            out[key] = {"font": font, "by": by or "play"}
        else:
            out.pop(key, None)
        return out

    slots = []
    for s in window.get("slots", []):
        o = olds.get(s["name"], {})
        ov = {v.get("name"): v for v in o.get("variants", [])}
        variants = []
        for v in s.get("variants", []):
            variants.append({k: x for k, x in v.items() if k not in ("anchors", "rect", "font", "font_by", "fonts")}
                            | {"anchors": anchors(v.get("anchors")),
                               "fonts": fonts(ov.get(v.get("name"), {}).get("fonts", v.get("fonts")), v.get("font"),
                                              v.get("font_by"))}
                            | ({"rect": rect(v["rect"])} if v.get("rect") else {}))
        slot = {k: x for k, x in s.items() if k not in ("rect", "anchors", "font", "font_by", "fonts", "variants", "under")}
        # What the slot does not hold (set_under), per resolution as its fonts are: the other
        # resolutions' kept, this one's as the window given has it.
        held = o.get("under", s.get("under"))
        held = dict(held) if isinstance(held, dict) else {}
        if isinstance(s.get("under"), (int, float)):
            held[key] = s["under"]
        elif not isinstance(s.get("under"), dict):
            held.pop(key, None)
        if held:
            slot["under"] = held
        slot.update({k: round(s[k] / (ph if k in TALL else pw), 4) for k in TALL + WIDE if s.get(k) is not None})
        slot.update(rect=rect(s["rect"]), anchors=anchors(s.get("anchors")),
                    fonts=fonts(o.get("fonts", s.get("fonts")), s.get("font"), s.get("font_by")), variants=variants)
        slot.setdefault("align", "left")
        slot.setdefault("align_by", "play")
        slot.setdefault("rect_by", "play")
        slot.setdefault("rhythm", None)
        slots.append(slot)
    seen = [list(x) for x in (old or window).get("seen_at") or []]
    if [W, H] not in seen:
        seen.append([W, H])
    return {k: x for k, x in window.items() if k not in ("slots", "scale", "seen_at", "place", "frame")} | {
        "place": [round(bx[0] / W, 4), round(bx[1] / H, 4), round(bx[2] / W, 4), round(bx[3] / H, 4)],
        "seen_at": seen, "z": window.get("z", 0), "slots": slots}


# ---- the seed's file ------------------------------------------------------------------------

# One writer of a seed's templates.json at a time: play (merge, Learner, the rhythm) and the
# player's edits read, change and write it under this lock, so neither overwrites the other.
lock = threading.RLock()
_rhythm_lock = lock

def _read(folder):
    p = Path(folder) / FILE if folder else None
    if p is None or not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load(folder, rejected=False, size=None):
    """The windows of a seed's templates.json (or those the player undid), or []. A file of the
    first version (pixels) is migrated when `size`, the game's screen, is known; else its windows
    are used as pixels until it is."""
    data = _read(folder)
    if data and data.get("version", 1) < VERSION and size is not None:
        data = migrate(folder, size)
    return data.get("rejected" if rejected else "windows", [])


def rhythm_of(folder):
    """The game's typing rhythm kept in its seed (the top-level "rhythm"), or None."""
    return _read(folder).get("rhythm")


def set_rhythm(folder, rhythm):
    """Writes the game's typing rhythm into its seed's templates.json, the windows as they are."""
    folder = Path(folder)
    with _rhythm_lock:
        data = _read(folder) or {"version": VERSION, "windows": [], "rejected": []}
        data["rhythm"] = rhythm
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / (FILE + ".rhythm.tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(folder / FILE)


def save(folder, windows, rejected, size=None, rhythm=None):
    """Writes a seed's templates.json; with `size`, windows and rejected ones still in pixels (as
    proposed) are made relative to a screen of that size."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if size is not None:
        windows = [w if "place" in w else stored(w, size) for w in windows]
        rejected = [w if "place" in w else stored(w, size) for w in rejected]
    with _rhythm_lock:  # the rhythm is written apart (set_rhythm): one writer at a time
        old = _read(folder)
        data = {"version": VERSION if all("place" in w for w in windows + rejected) else 1,
                "windows": windows, "rejected": rejected,
                "rhythm": rhythm if rhythm is not None else old.get("rhythm")}
        tmp = folder / (FILE + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(folder / FILE)


def migrate(folder, size):
    """A first-version templates.json (pixels, one font a slot) rewritten relative to a screen of
    `size`, its fonts kept for that resolution, its old text kept beside it as
    templates.v1.json. Returns the new file's content."""
    folder = Path(folder)
    data = _read(folder)
    if not data or data.get("version", 1) >= VERSION:
        return data
    (folder / "templates.v1.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    def one(w):
        w = json.loads(json.dumps(w))
        for s in w.get("slots", []):
            s.setdefault("variants", [])
            if s.get("font") and not s.get("font_by"):
                s["font_by"] = "owner" if w.get("source") == "owner" else "play"
        return stored(w, size)

    save(folder, [one(w) for w in data.get("windows", [])], [one(w) for w in data.get("rejected", [])])
    return _read(folder)


def refresh(folder):
    """Learning from an older learner (`learner` below LEARNER, or none) re-checked, the
    player's edits never touched: a font play or a default set is dropped (the writer chooses
    again, and keeps it again if it holds); a window play learnt and the player never touched
    is marked `stale`, so that the next window play proposes over its place replaces it, and
    one proposed again as it is makes it current (merge). A window the player kept is left as it
    is. Kept in the seed's history, undoable. Returns whether anything changed."""
    with lock:
        data = _read(folder)
        if not data:
            return False
        changed = False
        for w in data.get("windows", []):
            if w.get("kept") or (w.get("learner") or 1) >= LEARNER:
                continue
            for s in w.get("slots", []):
                if s.get("kept"):
                    continue
                for f in [s] + list(s.get("variants") or ()):
                    old = f.get("fonts") or {}
                    keep = {k: v for k, v in old.items() if (v or {}).get("by") == "owner"
                            or (v or {}).get("learner", 1) >= LEARNER}
                    if keep != old:
                        f["fonts"], changed = keep, True
            if by_play(w) and not w.get("stale"):
                w["stale"], changed = True, True
        if changed:
            history.keep(folder, FILE, f"learning from before learner {LEARNER} re-checked")
            save(folder, data.get("windows", []), data.get("rejected", []))
        return changed


def revert(folder):
    """The player's newest edit of templates.json undone (history.py). Returns the windows in use."""
    with lock:
        past = history.entries(folder)
        if past and past[-1]["file"] == FILE:
            history.undo(folder)
        return load(folder)


def _find(windows, window, slot=None, variant=None):
    """The window, slot and variant named (each None when absent)."""
    w = next((w for w in windows if w["name"] == window), None)
    s = next((s for s in (w or {}).get("slots", []) if s["name"] == slot), None) if slot else None
    v = next((v for v in (s or {}).get("variants", []) if v.get("name") == variant), None) if variant else None
    return w, s, v


def set_font(windows, window, slot, font, by="play", size=None, variant=None):
    """A slot's font ("file stem:size") at a resolution set in stored `windows`, with who chose it
    (`by`): "default" (the font the writer picked most on the slot's first screens, from its
    glyphs' height), "play" or "owner" (the player), which play never changes; play's carry the
    learner's version. A pixel window (not migrated) keeps one font. Returns
    whether it changed."""
    w, s, v = _find(windows, window, slot, variant)
    if s is None or variant and v is None:
        return False
    if by != "owner" and (w.get("kept") or s.get("kept")):
        return False  # kept by the player: play changes nothing in it
    s = v if variant else s
    if "place" not in w or size is None:
        if s.get("font") == font and s.get("font_by") == by or s.get("font_by") == "owner" and by != "owner":
            return False
        s["font"], s["font_by"] = font, by
        return True
    fonts = s.setdefault("fonts", {})
    was = fonts.get(res(size)) or {}
    if was.get("by") == "owner" and by != "owner" or {k: v for k, v in was.items() if k != "learner"} == {"font": font, "by": by}:
        return False
    if font:
        fonts[res(size)] = {"font": font, "by": by} | ({} if by == "owner" else {"learner": LEARNER})
    else:
        fonts.pop(res(size), None)
    return True


def set_under(windows, window, slot, cap, size=None):
    """The capitals (pixels) a slot was seen not to hold at a resolution, set in stored `windows`:
    a text fitted a lower font and not one that tall (the writer's taller fonts, Writer.styled),
    so the slot is drawn in a lower one from then on. Only ever lowered; a window or slot the
    player keeps is left as it is. Returns whether it changed."""
    w, s, _ = _find(windows, window, slot)
    if s is None or not cap or w.get("kept") or s.get("kept"):
        return False
    if "place" not in w or size is None:
        if s.get("under") and s["under"] <= cap:
            return False
        s["under"] = cap
        return True
    if not isinstance(s.get("under"), dict):
        s["under"] = {}
    under = s["under"]
    if under.get(res(size)) and under[res(size)] <= cap:
        return False
    under[res(size)] = cap
    return True


def fix_font(folder, window, slot, font, by="play", size=None, variant=None):
    """set_font in a seed's templates.json; returns its windows in use."""
    with lock:
        used = load(folder, size=size)
        if set_font(used, window, slot, font, by, size, variant):
            if by == "owner":
                history.keep(folder, FILE, f"{window}/{slot}: font")
            save(folder, used, load(folder, rejected=True))
        return used


def _shift(px, dx, dy):
    """A resolved window moved by (dx, dy) pixels: its frame, slots, anchors and variants."""
    if px.get("frame"):
        f = px["frame"]
        px["frame"] = [f[0] + dx, f[1] + dy, f[2] + dx, f[3] + dy]
    for s in px["slots"]:
        r = s["rect"]
        s["rect"] = [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy]
        s["anchors"] = [[x + dx, y + dy, h] for x, y, h in s["anchors"]]
        for v in s["variants"]:
            v["anchors"] = [[x + dx, y + dy, h] for x, y, h in v["anchors"]]
            if v.get("rect"):
                r = v["rect"]
                v["rect"] = [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy]


def _rect(value):
    r = [int(round(float(x))) for x in value]
    return r if len(r) == 4 and r[2] > r[0] and r[3] > r[1] else None


def _new_name(names, base):
    k = 1
    while f"{base}-{k}" in names:
        k += 1
    return f"{base}-{k}"


def _hand_slot(name, role, rect):
    """A slot drawn by the player (pixels): no anchors, so it takes the lines inside it whenever
    its window is on screen."""
    return {"name": name, "role": role, "rect": rect, "anchors": [], "by": "start", "source": "owner",
            "align": "center" if role == "tag" else "left", "align_by": "owner", "rect_by": "owner",
            "lines": 1 if role == "tag" else 2, "lines_by": "owner", "variants": [], "rhythm": None}


ROLES = ("dialogue", "caption", "menu", "panel", "text")
MEASURES = TALL + WIDE


def edit(folder, size, change):
    """A player's edit of a window, from the seed page; what it sets is theirs (`owner`), never
    changed by play, and the edit can be undone (history.py). `change`:

    - {"window", "action": "z", "value": n}: its order (higher drawn above);
    - {"window", "action": "line-pitch", "value": "game" | "free"}: its lines written at the
      game's pitch (the default), or as far apart as the font chosen needs when the box has room;
    - {"window", "action": "position", "value": "fixed" | "set" | "free" | "play"}: whether its
      box stays at its place or is searched for on each screen (boxmodel), or back to play's;
    - {"window", ["slot"], "action": "role", "value": role}: the window's or a slot's role;
    - {"window", "slot", ["variant"], "action": "rect", "value": [x0, y0, x1, y1]} in pixels of
      `size`: the slot (its anchors moving with it) or the variant's own rectangle;
    - {"window", "action": "window-rect", "value": [x0, y0, x1, y1]}: the window moved (as large
      as before: everything in it moves) or its box resized (its slots stay where they are; a
      window with no box gets one, `"box": "hand"`);
    - {"window", "slot", ["variant"], "action": "align", "value": "left" | "center"};
    - {"window", "slot", ["variant"], "action": "lines", "value": n};
    - {"window", "slot", ["variant"], "action": "font", "value": "stem:size" or ""};
    - {"window", "slot", "action": "measure", "value": {"glyph" | "pitch" | "indent" | "marker":
      pixels or null}}: the glyph height, line pitch, indent or cursor column the writer uses;
    - {"window", ["slot"], "action": "keep", "value": true | false}: kept by the player: play
      changes nothing in it (room, lines, fonts, variants) and never replaces the window;
    - {"window", "slot", "action": "delete-slot"}: gone, never learnt again in this window;
    - {"window", "action": "add-slot", "value": {"rect", "role"}}: a slot drawn by the player;
    - {"action": "add-window", "value": {"rect", "role"}}: a window drawn by the player, its box
      the rectangle and one slot filling it;
    - {"window", "slot", "action": "add-variant", "value": {"name", "align", "lines"}}: a
      variant set by the player (the slot's anchor rows, by their middle when centred);
    - {"window", "slot", "variant", "action": "delete-variant"}: gone, never learnt again;
    - {"window", "action": "accept"}: a proposed window put in use, or one in use made the
      player's; {"window", "action": "reject"}: undone, never proposed again; {"window",
      "action": "restore"}: an undone window put back in use.

    Returns (windows in use, error or None)."""
    with lock:
        return _edit(Path(folder), size, change)


def _edit(folder, size, change):
    used = load(folder, size=size)
    rejected = load(folder, rejected=True)
    name, action, value = change.get("window"), change.get("action"), change.get("value")
    where = "/".join(x for x in (name, change.get("slot"), change.get("variant")) if x) or "layouts"
    if action == "accept" and not change.get("slot"):
        history.keep(folder, FILE, f"{where}: accepted")
        if any(w["name"] == name for w in used):
            for w in used:
                if w["name"] == name:
                    w["source"] = "owner"
            save(folder, used, rejected)
            return used, None
        return accept(folder, name, size), None
    if action == "reject":
        history.keep(folder, FILE, f"{where}: undone")
        if not any(w["name"] == name for w in used) and (folder / PROPOSED).exists():
            # A window proposed, refused before it was used: remembered as rejected all the same.
            waiting = json.loads((folder / PROPOSED).read_text(encoding="utf-8")).get("windows", [])
            gone = [w for w in waiting if w["name"] == name]
            if not gone:
                return used, "no such window"
            save(folder, used, rejected + gone)
            rest = [w for w in waiting if w["name"] != name]
            if rest:
                history.write(folder / PROPOSED, {"windows": rest})
            else:
                (folder / PROPOSED).unlink()
            return used, None
        return undo(folder, name), None
    if action == "restore":
        back = [w for w in rejected if w["name"] == name]
        if not back:
            return used, "no such undone window"
        history.keep(folder, FILE, f"{where}: put back")
        names = {w["name"] for w in used}
        for w in back:
            if w["name"] in names:
                w["name"] = _new_name(names, w["name"])
        used += back
        save(folder, used, [w for w in rejected if w["name"] != name])
        return used, None
    if action == "add-window":
        value = dict(value or {})
        r = _rect(value.get("rect") or ())
        role = value.get("role") or "text"
        if r is None or role not in ROLES:
            return used, "a window needs a rectangle and a role"
        names = {w["name"] for w in used + rejected}
        wname = _new_name(names, f"{role}-mine")
        slot = _hand_slot("text", "text", list(r))
        px = {"name": wname, "role": role, "z": max([w.get("z", 0) for w in used] + [0]) + 1, "box": "hand",
              "frame": list(r), "source": "owner", "role_by": "owner", "slots": [slot], "seen": 0}
        history.keep(folder, FILE, f"{wname}: drawn")
        used.append(stored(px, size))
        save(folder, used, rejected)
        return used, None
    w, s, v = _find(used, name, change.get("slot"), change.get("variant"))
    if w is None or change.get("slot") and s is None or change.get("variant") and v is None:
        return used, "no such window, slot or variant"
    what = None
    if action == "z":
        w["z"], what = int(value), "order"
    elif action == "line-pitch" and not s:
        if value not in ("game", "free"):
            return used, "no such line pitch"
        w["line_pitch"], w["line_pitch_by"] = value, "owner"
        what = "line pitch"
    elif action == "position" and not s:
        if value not in ("fixed", "set", "free", "play"):
            return used, "no such position"
        m = boxmodel.default(w)
        p = dict(m.get("position") or {})
        if value == "play":  # back to what play learnt
            p.update(mode=p.pop("play_mode", p.get("mode")), confidence=p.pop("play_confidence", p.get("confidence")), by="play")
        else:
            if p.get("by") != "owner":
                p.update(play_mode=p.get("mode"), play_confidence=p.get("confidence"))
            p.update(mode=value, confidence=1.0, by="owner")
        if value in ("set", "free") and len(boxmodel.drawn(m.get("look"))) < 3:
            return used, "this window's box has no look learnt yet: it can only stay at its place"
        w["model"] = dict(m, position=p)
        what = "position"
    elif action == "role":
        if value not in (("text", "tag") if s else ROLES):
            return used, "no such role"
        (s or w)["role"] = str(value)
        (s or w)["role_by"] = "owner"
        what = "role"
    elif action == "keep":
        (s or w)["kept"] = bool(value)
        what = "kept" if value else "no longer kept"
    elif action == "rect" and s is not None:
        r = _rect(value)
        if r is None:
            return used, "empty rectangle"
        px = at(w, size)
        ps = next(x for x in px["slots"] if x["name"] == s["name"])
        target = next(x for x in ps["variants"] if x.get("name") == v.get("name")) if v else ps
        if v is None:  # the slot moved: its anchors move with it
            dx, dy = r[0] - ps["rect"][0], r[1] - ps["rect"][1]
            ps["anchors"] = [[x + dx, y + dy, h] for x, y, h in ps["anchors"]]
            for pv in ps["variants"]:
                pv["anchors"] = [[x + dx, y + dy, h] for x, y, h in pv["anchors"]]
        target["rect"], target["rect_by"] = r, "owner"
        used[used.index(w)] = stored(px, size, old=w)
        what = "room"
    elif action == "window-rect":
        r = _rect(value)
        if r is None:
            return used, "empty rectangle"
        px = at(w, size)
        old = px.get("frame") or window_box(px)
        if [r[2] - r[0], r[3] - r[1]] == [old[2] - old[0], old[3] - old[1]]:
            _shift(px, r[0] - old[0], r[1] - old[1])
            what = "moved"
        else:
            px["frame"] = r
            px.setdefault("box", "hand")
            if px["box"] is None:
                px["box"] = "hand"
            what = "box resized"
        px["place_by"] = "owner"
        used[used.index(w)] = stored(px, size, old=w)
    elif action == "measure" and s is not None:
        value = dict(value or {})
        px = at(w, size)
        ps = next(x for x in px["slots"] if x["name"] == s["name"])
        for k, x in value.items():
            if k not in MEASURES:
                return used, f"{k}: not a measure"
            if x in (None, ""):
                ps.pop(k, None)
            else:
                if float(x) <= 0:
                    return used, f"{k} must be positive"
                ps[k] = float(x)
            ps[f"{k}_by"] = "owner"
        new = stored(px, size, old=w)
        ns = next(x for x in new["slots"] if x["name"] == s["name"])
        for k in value:  # stored() keeps the measures it is given; one taken out is out
            if value[k] in (None, ""):
                ns.pop(k, None)
        used[used.index(w)] = new
        what = ", ".join(value)
    elif action == "delete-slot" and s is not None:
        if len(w["slots"]) == 1:
            return used, "its window's only slot: undo the window instead"
        w["slots"] = [x for x in w["slots"] if x is not s]
        w.setdefault("slots_rejected", []).append(s["name"])
        what = "deleted"
    elif action == "add-slot":
        value = dict(value or {})
        r = _rect(value.get("rect") or ())
        role = value.get("role") or "text"
        if r is None or role not in ("text", "tag"):
            return used, "a slot needs a rectangle and a role (text or tag)"
        px = at(w, size)
        sname = _new_name({x["name"] for x in px["slots"]} | set(w.get("slots_rejected") or ()),
                          "speaker" if role == "tag" else "text")
        px["slots"].append(_hand_slot(sname, role, r))
        used[used.index(w)] = stored(px, size, old=w)
        where, what = f"{name}/{sname}", "drawn"
    elif action == "align" and s is not None:
        if value not in ("left", "center"):
            return used, "align is left or center"
        (v or s)["align"], (v or s)["align_by"] = value, "owner"
        what = "alignment"
    elif action == "lines" and s is not None:
        (v or s)["lines"], (v or s)["lines_by"] = max(1, int(value)), "owner"
        what = "lines"
    elif action == "font" and s is not None:
        set_font(used, name, s["name"], value or None, "owner", size, change.get("variant"))
        what = "font"
    elif action == "add-variant" and s is not None:
        value = dict(value or {})
        vname = value.get("name") or value.get("align") or "variant"
        if any(x.get("name") == vname for x in s.get("variants", [])):
            return used, "a variant of that name exists"
        centred = value.get("align") == "center"
        px = at(w, size)
        ps = next(x for x in px["slots"] if x["name"] == s["name"])
        mid = (ps["rect"][0] + ps["rect"][2]) / 2
        anchors = []
        for x, y, h in ps["anchors"]:  # one a row: a centred line has its middle at the slot's
            if not any(abs(y - b) <= 3 and abs(h - c) <= 3 for _, b, c in anchors):
                anchors.append([mid if centred else x, y, h])
        ps["variants"].append({"name": vname, "align": value.get("align", s.get("align", "left")), "align_by": "owner",
                               "by": "middle" if centred else "start", "anchors": anchors,
                               "source": "owner", "seen": 0,
                               **({"lines": int(value["lines"])} if value.get("lines") else {})})
        used[used.index(w)] = stored(px, size, old=w)
        what = f"variant {vname} added"
    elif action == "delete-variant" and v is not None:
        s["variants"] = [x for x in s["variants"] if x is not v]
        s.setdefault("variants_rejected", []).append(v.get("name"))
        what = "variant deleted"
    else:
        return used, "unknown action"
    history.keep(folder, FILE, f"{where}: {what}")
    save(folder, used, rejected)
    return used, None


def accept(folder, name=None, size=None):
    """Windows proposed (all, or the one named) made the game's own. Returns the windows in use."""
    with lock:
        folder = Path(folder)
        proposed = folder / PROPOSED
        if not proposed.exists():
            return load(folder, size=size)
        waiting = json.loads(proposed.read_text(encoding="utf-8")).get("windows", [])
        take = [w for w in waiting if name is None or w["name"] == name]
        keep = [w for w in waiting if w not in take]
        used = load(folder, size=size) + take
        save(folder, used, load(folder, rejected=True))
        if keep:
            history.write(proposed, {"windows": keep})
        else:
            proposed.unlink()
        return used


def undo(folder, name):
    """A window in use taken out and remembered as rejected, never proposed again; a kind's window
    (one for a box that moves) puts back the windows it replaced."""
    with lock:
        used = load(folder)
        gone = [w for w in used if w["name"] == name]
        # A kind's window gives back the windows it replaced (boxmodel: one per place before).
        back = [dict(o, name=_new_name({w["name"] for w in used}, o["name"].rsplit("-", 1)[0]) if o["name"] != name and
                     any(u["name"] == o["name"] for u in used) else o["name"])
                for g in gone for o in g.get("replaces") or ()]
        left = [w for w in used if w["name"] != name] + back
        names = {w["name"] for w in left} | {w["name"] for w in load(folder, rejected=True)}
        gone = [{k: v for k, v in g.items() if k != "replaces"} for g in gone]
        for g in gone:  # a window put back under the undone one's name: the undone one is renamed
            if g["name"] in names:
                g["name"] = _new_name(names, g["name"].rsplit("-", 1)[0])
        save(folder, left, load(folder, rejected=True) + gone)
        return left


# ---- applying -------------------------------------------------------------------------------

def _within(rect, outer, slack=4):
    """Whether a rectangle lies in another, give or take `slack` pixels on each side."""
    return rect[0] >= outer[0] - slack and rect[1] >= outer[1] - slack and \
        rect[2] <= outer[2] + slack and rect[3] <= outer[3] + slack


def inside(box, rect):
    """Whether an OCR box (x, y, w, h) has its middle in a rectangle."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    return rect[0] <= cx <= rect[2] and rect[1] <= cy <= rect[3]


def _forms(s):
    """A resolved slot's standard form and its variants, each with its anchors and their "by"."""
    return [s] + list(s.get("variants") or ())


def _at_anchor(box, form, near, tall):
    x, y, w, h = box
    p = x + w / 2 if form.get("by") == "middle" else x
    return any(abs(p - ax) <= near and abs(y - ay) <= near and abs(h - ah) <= tall
               for ax, ay, ah in form.get("anchors") or ())


def present(window, boxes, near=3, tall=3, shown=False, rows=False):
    """Whether a (resolved) window is on a screen whose OCR lines are `boxes` (x, y, w, h), from
    geometry alone: a line starts (or, for a centred form, has its middle) at one of the anchor
    rows of a slot or of one of its variants, within `near` pixels, at its height within `tall`
    (both scaled with the screen); and every line lying in its slots has a slot's height (another
    window over the place, in another font, is not this one). Slots may be empty (a box still
    filling, a name plate with no name). A window written by hand, without anchors, applies by
    position alone. A window learnt from a box found on the screens and `shown` (its box drawn on
    this frame) needs no line at an anchor, only one in a slot, its name plate's too: the box
    drawn says where the text goes, though a line read in part (a bracket or dots missed) starts
    away from the anchors, and a name shown before its text is typed is in the plate's slot.
    With `rows` (a box with a weak frame, not seen on this frame: its lines are all there is to
    go by), every line in its slots must also be on one of the slot's anchor rows."""
    slots = window.get("slots", [])
    k = max(1.0, window.get("scale", 1.0))
    near, tall = near * k, tall * k
    if not any(f.get("anchors") for s in slots for f in _forms(s)):
        return True
    hit = shown and any(inside(b, s["rect"]) for s in slots for b in boxes)
    for s in slots:
        for f in _forms(s):
            if any(_at_anchor(b, f, near, tall) for b in boxes):
                hit = hit or s.get("role") != "tag" or len(slots) == 1
    if not hit:
        return False
    for s in slots:
        heights = [h for f in _forms(s) for _, _, h in f.get("anchors") or ()]
        for b in boxes:
            if heights and inside(b, s["rect"]) and min(abs(b[3] - h) for h in heights) > tall:
                return False
        if rows and any(inside(b, s["rect"]) and not any(abs(b[1] - y) <= near and abs(b[3] - h) <= tall
                                                         for f in _forms(s) for _, y, h in f.get("anchors") or ())
                        for b in boxes):
            return False
    return True


def area(window):
    rs = [s["rect"] for s in window.get("slots", [])]
    return (max(r[2] for r in rs) - min(r[0] for r in rs)) * (max(r[3] for r in rs) - min(r[1] for r in rs)) if rs else 0


def window_box(window):
    """The rectangle around all of a window's slots (a dialogue box with its name plate)."""
    return _rect_box([s["rect"] for s in window.get("slots", [])])


def plate_of(window, windows):
    """The name plate slot of another (resolved) window that a virtual window of one slot lies
    in, or None."""
    if window.get("box") != "virtual" or len(window.get("slots", [])) != 1:
        return None
    return next((s for o in windows if o is not window for s in o.get("slots", [])
                 if s.get("role") == "tag" and _within(window_box(window), s["rect"])), None)


def faint(window, size=None):
    """Whether a (resolved) window learnt from a box has a frame too weak to be looked for on
    every screen: its look known, fewer than three of its sides either drawn as a frame or on
    the screen's border (a see-through box over a moving scene: its edges come and go with what
    is behind it). A box across the bottom of the screen, three sides on the border and its top
    drawn, is not: its top says whether it is there."""
    look = (window.get("model") or {}).get("look")
    if window.get("box") != "found" or not look:
        return False
    sure = set(boxmodel.drawn(look))
    f = window.get("frame")
    if f and size:
        sure |= {side for side, out in (("left", f[0] <= 0), ("top", f[1] <= 0),
                                        ("right", f[2] >= size[0]), ("bottom", f[3] >= size[1])) if out}
    return len(sure) < 3


def on_screen(windows, boxes, size=None, frame=None, texts=None):
    """The windows on a screen whose lines are `boxes`, resolved at `size`, from the top down:
    by their order (`z`, higher first), then smallest first; the lines a window above has in its
    slots are not looked at for the windows under it. With the `frame`, a window learnt from a
    box found on the screens ("box": "found") is on it only when its box is drawn there; one
    whose frame is weak (`faint`) is also on it when only a side of its box is seen and its
    lines are where the window has them (a line at an anchor, every line in its slots on one of
    its anchor rows at its height, none of them taken by a window above). A window whose model
    says it moves or resizes (boxmodel.moving) is searched for instead, and resolved at each box
    of its kind found (several on one screen are told apart by name); a fixed one not found
    falls back to its place. `texts`, what was read on each line, tells a name row from speech."""
    if size is None and frame is not None:
        size = size_of(frame)
    pix, drawn = [], {}
    for w in windows or ():
        p = at(w, size)
        if frame is not None and size is not None and boxmodel.moving(w.get("model")):
            got = boxmodel.locate(w, frame, size)
            for k, b in enumerate(got):
                r = boxmodel.resolve(p, b, frame, boxes, texts)
                if k:
                    r["name"] = f"{w['name']}#{k + 1}"
                pix.append(r)
                drawn[id(r)] = True
            if got or (w["model"].get("position") or {}).get("mode") != "fixed":
                continue
        pix.append(p)
    # A box drawn on this frame comes before the windows that are not (a virtual window over the
    # same place, learnt from text shown without the box).
    for w in pix:
        if id(w) not in drawn:
            drawn[id(w)] = frame is not None and w.get("box") == "found" and boxfind.shown(frame, w["frame"])
    # A window resolved at a box of its kind found here comes first; an old window learnt for
    # that box at one place (before the kind) gives way to it: it would write over the portrait
    # the kind found there.
    moved = [w["frame"] for w in pix if w.get("moved")]
    pix = [w for w in pix if w.get("moved") or not (w.get("box") == "found" and w.get("frame") and drawn[id(w)]
                                                    and any(boxmodel._near(w["frame"], f, 2 * boxmodel.SAME) for f in moved))]
    pix.sort(key=lambda w: (-w.get("z", 0), not drawn[id(w)], not w.get("moved"), area(w)))
    # A found box that is another drawn window's name plate (a dialogue's plate, learnt alone before
    # its dialogue box was) gives way to that window: its name goes in the plate's slot.
    plates = [s["rect"] for w in pix if drawn[id(w)] for s in w.get("slots", []) if s.get("role") == "tag"]
    pix = [w for w in pix if not (drawn[id(w)] and len(w.get("slots", [])) == 1 and w["slots"][0].get("role") != "tag"
                                  and any(_within(window_box(w), r) for r in plates))]
    # A virtual window over another window's name plate (names learnt alone, on screens where
    # the box was not taken for shown) is that plate: it still holds the name apart from the
    # speech when the box is not, but the name is drawn as the plate draws it, in its font.
    plate = {id(w): plate_of(w, pix) for w in pix}
    pix = [dict(w, slots=[dict(w["slots"][0], **{k: p[k] for k in ("role", "font", "font_by", "align", "align_by")
                                                if k in p})]) if p else w
           for w in pix for p in [plate[id(w)]]]
    found = []
    for w in pix:
        rest = [b for b in boxes if not any(inside(b, s["rect"]) for f in found for s in f["slots"])]
        shown = drawn.get(id(w), False)
        unseen = frame is not None and w.get("box") == "found" and not shown
        if unseen and not (WEAK_FRAMES and faint(w, size) and boxfind.glimpsed(frame, w["frame"])):
            continue
        if present(w, rest, shown=shown, rows=unseen):
            found.append(w)
    return found


def form_of(slot, boxes, scale=1.0, near=3):
    """The variant of a (resolved) slot its lines (`boxes`) are drawn in: one whose anchors they
    are at, when none is at the slot's own; None for the standard form."""
    k = max(1.0, scale)
    if slot.get("anchors") and any(_at_anchor(b, slot, near * k, 3 * k) for b in boxes):
        return None
    for v in slot.get("variants") or ():
        if v.get("anchors") and any(_at_anchor(b, v, (2 if v.get("by") == "middle" else 1) * near * k, 3 * k)
                                    for b in boxes):
            return v
    return None


def apply(groups, lines, windows, frame=None, size=None, seen=None):
    """The blocks with the lines of each window on screen gathered one block per slot (`slot`
    set on it: its rectangle, alignment, lines and font, those of the variant its lines are drawn
    in), the others as they were; renumbered in reading order. `lines`: {index: line}. `size`
    (width, height), or the frame's, resolves the stored windows. `seen` (a list): the windows
    found on screen are put there, resolved (what regions.decided reads)."""
    if size is None and frame is not None:
        size = size_of(frame)
    boxes = [l["box"] for l in lines.values()]
    found = on_screen(windows, boxes, size, frame, [l.get("meiki") or l.get("text") or "" for l in lines.values()])
    if seen is not None:
        seen[:] = found
    if not found:
        return groups
    slots = [(w, s) for w in found for s in w.get("slots", [])]
    taken = {}
    for g in groups:
        for i in g["lines"]:
            for w, s in slots:
                # A slot made for given lines (a screen document's cell, docgroup.py) takes those.
                if i in s["only"] if s.get("only") is not None else inside(lines[i]["box"], s["rect"]):
                    taken.setdefault((w["name"], s["name"]), (w, s, []))[2].append(i)
                    break
    if not taken:
        return groups
    used = {i for _, _, ids in taken.values() for i in ids}
    out = []
    for g in groups:
        keep = [i for i in g["lines"] if i not in used]
        if not keep:
            continue
        if len(keep) == len(g["lines"]):
            out.append(g)
            continue
        boxes = [lines[i]["box"] for i in keep]
        out.append({**g, "lines": keep, "x0": min(b[0] for b in boxes), "y0": min(b[1] for b in boxes),
                    "x1": max(b[0] + b[2] for b in boxes), "y1": max(b[1] + b[3] for b in boxes)})
    for w, s, ids in taken.values():
        ids = sorted(ids, key=lambda i: (lines[i]["box"][1], lines[i]["box"][0]))
        boxes = [lines[i]["box"] for i in ids]
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
        v = form_of(s, boxes, w.get("scale", 1.0))
        form = {k: x for k, x in s.items() if k not in ("anchors", "variants", "rhythm", "variants_rejected", "only")}
        if v is not None:  # a variant: its own alignment, lines, rectangle and font where it has them
            form.update({k: v[k] for k in ("align", "lines", "rect") if v.get(k)})
            if v.get("font"):
                form.update(font=v["font"], font_by=v.get("font_by"))
            form["variant"] = v.get("name")
        slot = form | {"window": w["name"], "kind": w.get("role", "text"), "area": window_box(w),
                       "line_pitch": w.get("line_pitch", "game")}
        if w.get("role") == "caption":
            slot["align"] = "center"
        g = {"lines": ids, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
             "max_lines": form.get("lines") or 2 * len(ids), "max_chars": max(4, (form["rect"][2] - form["rect"][0]) // 6),
             "role": "tag" if s.get("role") == "tag" else "box", "window": w["name"],
             "layout": f"{w.get('role', 'text')}/{s['name']}"}
        if w.get("role") != "menu" or w.get("cells"):  # a menu is written by the menu-cells path, cell by
            # cell; a screen document's cell is a block of its own already, in its room
            g["slot"] = slot
        out.append(g)
    out.sort(key=lambda g: (g["y0"], g["x0"]))
    for i, g in enumerate(out):
        g["block"] = i
    return out


# ---- learning from play ---------------------------------------------------------------------

def extent(frame, rect, boxes, limit=None, grow=GROW_MAX, share=0.9, tol=24):
    """The room a slot's text has across on this frame: its ink (`boxes`) widened left and right
    over the plate or box it is drawn on, while the column next to it is of that ground's colour
    (`share` of its pixels within `tol`), by at most `grow` pixels and not past `limit` (x0, x1).
    The ground is the colour most of the slot's rectangle is. A slot over artwork, or a ground
    that does not reach past the ink on both sides, gives its ink. Returns (x0, x1)."""
    h, w = frame.shape[:2]
    y0, y1 = max(0, min(b[1] for b in boxes)), min(h, max(b[1] + b[3] for b in boxes))
    x0, x1 = max(0, min(b[0] for b in boxes)), min(w, max(b[0] + b[2] for b in boxes))
    if y1 <= y0 or x1 <= x0:
        return x0, x1
    lo, hi = limit or (0, w)
    region = frame[max(0, rect[1]):min(h, rect[3]), max(0, rect[0]):min(w, rect[2])].reshape(-1, 3).astype(int)
    if not len(region):
        return x0, x1
    values, counts = np.unique((region // 16) * 16, axis=0, return_counts=True)
    top = values[counts.argmax()]
    ground = np.median(region[np.abs(region - top - 8).max(axis=1) <= 16], axis=0)
    flat = lambda x: np.mean(np.abs(frame[y0:y1, x].astype(int) - ground).max(axis=1) <= tol) >= share
    left = x0
    while left - 1 >= max(lo, x0 - grow, 0) and flat(left - 1):
        left -= 1
    right = x1
    while right < min(hi, x1 + grow, w) and flat(right):
        right += 1
    return (left, right) if left < x0 and right > x1 else (x0, x1)


class Learner:
    """What play teaches a game's windows in use, screen after screen (`observe`), kept in the
    stored windows: each slot's room (its ink over every screen, and the plate or box around it
    once EXTENT_FROM screens show it at one width), its lines at most, its variants (another
    alignment drawn for VARIANT_FROM different texts) and, through `font`, its font at each
    resolution. Never what the player set."""

    def __init__(self):
        self.extents = {}   # (window, slot, res): {(x0, x1): screens}
        self.forms = {}     # (window, slot, form): {text: its rows}
        self.fonts = {}     # (window, slot, variant, res): {font: screens}

    def observe(self, windows, groups, lines, frame, size=None):
        """The blocks of a screen grouped with the windows (`apply`'s groups, `lines` by index):
        returns whether the stored `windows` changed."""
        size = size or size_of(frame)
        changed = False
        for g in groups:
            sl = g.get("slot")
            w = next((w for w in windows if sl and w["name"] == sl.get("window")), None)
            if w is None or "place" not in w or w.get("kept"):
                continue
            if boxmodel.moving(w.get("model")):
                continue  # its slots are placed against the box found on each screen, not learnt here
            px = at(w, size)
            ps = next((s for s in px["slots"] if s["name"] == sl["name"]), None)
            got = [lines[i] for i in g["lines"] if i in lines]
            if ps is None or not got or ps.get("kept"):
                continue
            boxes = [l["box"] for l in got]
            moved = self._room(px, ps, boxes, frame, size)
            moved = self._form(px, ps, boxes, got) or moved
            if moved:
                windows[windows.index(w)] = stored(px, size, old=w)
                changed = True
        return changed

    def _room(self, px, ps, boxes, frame, size):
        if ps.get("rect_by") == "owner":
            return False
        r = ps["rect"]
        changed = False
        ink = [min(b[0] for b in boxes) - 2, r[1], max(b[0] + b[2] for b in boxes) + 2, r[3]]
        others = [s["rect"] for s in px["slots"] if s is not ps]  # not over another slot of the window
        lo = max([o[2] for o in others if o[2] <= r[0] and o[1] < r[3] and o[3] > r[1]] + [0])
        hi = min([o[0] for o in others if o[0] >= r[2] and o[1] < r[3] and o[3] > r[1]] + [size[0]])
        x0, x1 = extent(frame, r, boxes, (lo, hi))
        if (x0, x1) != (min(b[0] for b in boxes), max(b[0] + b[2] for b in boxes)):
            seen = self.extents.setdefault((px["name"], ps["name"], res(size)), {})
            seen[(x0, x1)] = seen.get((x0, x1), 0) + 1
            best = max(seen, key=seen.get)
            if seen[best] >= EXTENT_FROM:
                # A text drawn from the left keeps its start; its room grows to the right only.
                ink[0] = ink[0] if ps.get("align") == "left" else min(ink[0], best[0])
                ink[2] = max(ink[2], best[1])
        new = [int(max(lo, min(r[0], ink[0]))), r[1], int(min(hi, max(r[2], ink[2]))), r[3]]
        if new != r:
            ps["rect"] = new
            changed = True
        rows = sorted(b[1] for b in boxes)
        n = 1 + sum(1 for a, b in zip(rows, rows[1:]) if b - a > 0.5 * min(x[3] for x in boxes))
        if ps.get("lines_by") != "owner" and n > (ps.get("lines") or 0):
            ps["lines"] = n
            changed = True
        return changed

    def _form(self, px, ps, boxes, lines, near=3):
        """A block drawn centred in its slot (every line's middle at the slot's middle, none
        starting at its anchors), counted by its text; VARIANT_FROM different texts make the
        centred variant. For a slot whose alignment is unsure, VARIANT_FROM different texts
        drawn centred, or at its left anchors, settle it."""
        k = max(1.0, px.get("scale", 1.0))
        r = ps["rect"]
        mid = (r[0] + r[2]) / 2
        starts_at = lambda b: any(abs(b[0] - ax) <= near * k for ax, _, _ in ps.get("anchors") or ())
        centred = ps.get("by") != "middle" and not any(starts_at(b) for b in boxes) \
            and all(abs(b[0] + b[2] / 2 - mid) <= 2 * near * k for b in boxes)
        left = all(starts_at(b) for b in boxes)
        text = "|".join(str(l.get("meiki") or l.get("text") or l["box"][2]) for l in lines)
        if centred and "centred" not in (ps.get("variants_rejected") or ()):
            seen = self.forms.setdefault((px["name"], ps["name"], "centred"), {})
            seen[text] = [[round(b[0] + b[2] / 2, 1), b[1], b[3]] for b in boxes]
            v = next((v for v in ps.get("variants") or () if v.get("name") == "centred"), None)
            if v is not None:
                if v.get("source") != "play":
                    return False
                fresh = [a for a in seen[text]
                         if not _at_anchor([a[0] - 1, a[1], 2, a[2]], v, 2 * near * k, 3 * k)]
                v["seen"] = len(seen)
                v["anchors"] = v["anchors"] + fresh
                return bool(fresh)
            if len(seen) < VARIANT_FROM:
                return False
            if ps.get("align_by") == "unsure":
                ps.update(align="center", align_by="play")
                return True
            anchors = []
            for rows in seen.values():
                anchors += [a for a in rows if a not in anchors]
            if ps.get("align") == "center":
                # Already centred (a name plate, first seen with one name): its own anchors become
                # middles, no variant of the same form.
                ps.update(by="middle", anchors=anchors)
                return True
            ps.setdefault("variants", []).append({"name": "centred", "align": "center", "align_by": "play",
                                                  "by": "middle", "anchors": anchors, "source": "play",
                                                  "seen": len(seen)})
            return True
        if left and ps.get("align_by") == "unsure":
            seen = self.forms.setdefault((px["name"], ps["name"], "left"), {})
            seen[text] = True
            if len(seen) >= VARIANT_FROM:
                ps.update(align="left", align_by="play")
                return True
        return False

    def font(self, windows, slot, font, size):
        """Counts the font the writer drew a block of a slot in (`slot`: the block's slot as
        `apply` set it), when the slot has none at this resolution; after FONT_FROM screens the
        one drawn most is the slot's (or its variant's) there. Returns the font set, or None."""
        if not slot or slot.get("font") or not font:
            return None
        key = (slot.get("window"), slot["name"], slot.get("variant"), res(size))
        picks = self.fonts.setdefault(key, {})
        picks[font] = picks.get(font, 0) + 1
        if sum(picks.values()) < FONT_FROM:
            return None
        best = max(picks, key=picks.get)
        return best if set_font(windows, key[0], key[1], best, "default", size, key[2]) else None


# ---- proposing ------------------------------------------------------------------------------

def _rows(screens, key, near):
    """Line positions (by `key`: the start or the middle of a line) gathered greedily across the
    screens, each with the screens it is on, its extent, height and widths."""
    rows = []
    for k, blocks in enumerate(screens):
        for b in blocks:
            for box in b:
                x, y, w, h = box
                p = key(box)
                r = next((r for r in rows if abs(r["x"] - p) <= near and abs(r["y"] - y) <= near), None)
                if r is None:
                    r = {"x": p, "y": y, "screens": set(), "x0": x, "x1": 0, "h": 0, "widths": [], "starts": []}
                    rows.append(r)
                r["screens"].add(k)
                r["x0"], r["x1"], r["h"] = min(r["x0"], x), max(r["x1"], x + w), max(r["h"], h)
                r["widths"].append(w)
                r["starts"].append(x)
    return rows


def _columns(rows, near, indent=16):
    """Rows under one another at about one left edge, a line's pitch apart and on the same screens. A row starting a
    little further in or out (an utterance mark ◆ before some lines, an indent) joins the column
    it is under when within `indent` pixels of its edge."""
    columns = []
    # Rows of one window are on the same screens: a row joins a column only when a good share
    # (30%) of the screens it is on show one of the column's rows too (a window below, shown at
    # other times, is another window).
    together = lambda r, c: any(len(r["screens"] & q["screens"]) >= 0.3 * min(len(r["screens"]), len(q["screens"]))
                                for q in c)
    for r in sorted(rows, key=lambda r: (r["y"], r["x"])):
        col = next((c for c in columns if abs(c[-1]["x"] - r["x"]) <= 2 * near and together(r, c)
                    and 0 < r["y"] - c[-1]["y"] <= 2 * c[-1]["h"] + 4), None) or \
            next((c for c in columns if any(abs(q["x"] - r["x"]) <= indent for q in c) and together(r, c)
                  and 0 <= r["y"] - c[-1]["y"] <= 2 * c[-1]["h"] + 4), None)
        if col:  # a row at the same height as one of the column's (◆ or not) counts as one line
            col.append(r)
        else:
            columns.append([r])
    return columns


def _distinct(widths, gap=6):
    """How many different texts a row's widths show: the same text has the same width, give or
    take the OCR's few pixels, so widths more than `gap` apart are different texts."""
    ws = sorted(widths)
    return 1 + sum(1 for a, b in zip(ws, ws[1:]) if b - a > gap) if ws else 0


def alignment(col, near):
    """How a column of rows is aligned, told by different texts only: ("left" | "center", by
    whom: "play", or "unsure" when each row shows one text, the same coming back word for word,
    whose lines start at the same place whether centred or not). Across rows, starts that differ
    while middles agree say centred; different widths starting at one place say left."""
    if len(col) >= 2:
        starts = [r["x0"] for r in col]
        middles = [(r["x0"] + r["x1"]) / 2 for r in col]
        if max(starts) - min(starts) > 2 * near and max(middles) - min(middles) <= 2 * near \
                and all(_distinct(r["widths"]) <= 2 for r in col):
            return "center", "play"
    if any(_distinct(r["widths"]) >= 2 for r in col):
        return "left", "play"
    return "left", "unsure"


def candidates(screens, every, least, near, tag_width):
    """Windows where lines recur: columns of rows at one left edge (a dialogue box with its name
    tag, a menu, text), and of rows centred on one middle that no left edge explains (a card)."""
    n = len(screens)
    need = max(least, every * n)
    # Rows of lines lower than the smallest kana drawn (8 pixels) are sprites or scenery the OCR
    # read as text, recurring wherever the same map is shown: not windows.
    # A row needs `least` screens; its column (its window), `need`: a menu's rows each start
    # with the cursor half the time and elsewhere the other half, a court record's lines change
    # with each item, so a row alone recurs less than its window.
    real = lambda r: len(r["screens"]) >= least and r["h"] >= MIN_GLYPH
    often = lambda col: len(set().union(*(r["screens"] for r in col))) >= need
    starts = [r for r in _rows(screens, lambda b: b[0], near) if real(r)]
    # A centred line's middle moves by a pixel or two with its glyphs' widths: twice the play.
    middles = [r for r in _rows(screens, lambda b: b[0] + b[2] / 2, 2 * near) if real(r)]
    out = []
    for col in filter(often, _columns(starts, near)):
        tag = None
        col = sorted(col, key=lambda r: r["y"])
        centred = alignment(col, near)[0] == "center"
        # Lines centred (starts apart, middles together: an opening shown in every session) have
        # no name plate over them, however short their first line.
        if not centred and len(col) >= 2 and max(col[0]["widths"]) <= tag_width and max(max(r["widths"]) for r in col[1:]) > tag_width \
                and col[1]["y"] - col[0]["y"] > near:
            tag, col = col[0], col[1:]
        if not tag and len(col) == 1 and max(col[0]["widths"]) <= tag_width:
            continue  # a short label alone: nothing to fill
        align, align_by = alignment(col, near)
        x0, y0 = min(r["x0"] for r in col), min(r["y"] for r in col)
        x1, y1 = max(r["x1"] for r in col), max(r["y"] + r["h"] for r in col)
        lines = len({round(r["y"] / (2 * near)) for r in col})
        widths = [w for r in col for w in r["widths"]]
        # Short lines: under half the window's width, or a few glyphs (a column of labels).
        short = np.median(widths) <= 0.45 * (x1 - x0) or np.median(widths) <= 4 * max(r["h"] for r in col)
        role = "dialogue" if tag else "menu" if lines >= 3 and short else "text"
        slots = [{"name": "text", "rect": [x0 - 2, y0 - 2, x1 + 2, y1 + 2], "role": "text", "align": align,
                  "align_by": align_by, "lines": lines, "anchors": [[r["x"], r["y"], r["h"]] for r in col],
                  "by": "start", "variants": []}]
        if tag:
            slots.insert(0, {"name": "speaker", "role": "tag", "align": "center", "align_by": "play", "lines": 1,
                             "rect": [tag["x0"] - 2, tag["y"] - 1, tag["x1"] + 2, tag["y"] + tag["h"] + 1],
                             "anchors": [[tag["x"], tag["y"], tag["h"]]], "by": "start", "variants": []})
        out.append({"role": role, "slots": slots, "first": (tag or col[0])["screens"]})
    covered = [s["rect"] for c in out for s in c["slots"]]
    # Lines a left edge already explains (a text's own middles) are no card: a title centred
    # over a text stays apart from it.
    middles = [r for r in middles if not any(inside((r["x0"], r["y"], r["x1"] - r["x0"], r["h"]), c) for c in covered)]
    for col in filter(often, _columns(middles, near)):
        x0, y0 = min(r["x0"] for r in col), min(r["y"] for r in col)
        x1, y1 = max(r["x1"] for r in col), max(r["y"] + r["h"] for r in col)
        # Centred lines of different widths start at different places (a row's own lines too);
        # lines most of which share one left edge are a text, whatever their middles, unless each
        # row is the same text every time, which says nothing of alignment.
        starts = [x for r in col for x in r["starts"]]
        edge = max(sum(abs(x - e) <= near for x in starts) for e in starts)
        same_text = all(_distinct(r["widths"]) <= 1 for r in col)
        across = len(col) >= 2 and max(r["x0"] for r in col) - min(r["x0"] for r in col) > 2 * near
        if not across and edge >= 0.5 * len(starts) and not same_text \
                or any(inside((x0, y0, x1 - x0, y1 - y0), c) for c in covered):
            continue
        out.append({"role": "caption", "first": col[0]["screens"],
                    "slots": [{"name": "text", "rect": [x0 - 4, y0 - 2, x1 + 4, y1 + 2], "role": "text",
                               "align": "center", "align_by": "play" if across or not same_text else "unsure",
                               "lines": len(col), "by": "middle", "anchors": [[r["x"], r["y"], r["h"]] for r in col],
                               "variants": []}]})
    # A centred title over a text (a court record's) joins it as one window.
    return _join(out)


def _join(cands, gap=10, share=0.6):
    """Candidates next to one another (within `gap` pixels) and shown on the same screens (their
    first rows' screens overlapping by `share`) are one window with several slots: a court
    record's title over its text, a panel's two parts. Candidates over one another but shown at
    other times (the question asked over the place of the court record) stay two windows."""
    box = lambda c: (min(s["rect"][0] for s in c["slots"]), min(s["rect"][1] for s in c["slots"]),
                     max(s["rect"][2] for s in c["slots"]), max(s["rect"][3] for s in c["slots"]))
    near = lambda a, b: (box(a)[0] - gap <= box(b)[2] and box(b)[0] - gap <= box(a)[2]
                         and box(a)[1] - gap <= box(b)[3] and box(b)[1] - gap <= box(a)[3])
    same = lambda a, b: len(a["first"] & b["first"]) >= share * min(len(a["first"]), len(b["first"]))
    def over(a, b):  # share of b's box inside a's
        x0, y0, x1, y1 = max(box(a)[0], box(b)[0]), max(box(a)[1], box(b)[1]), min(box(a)[2], box(b)[2]), min(box(a)[3], box(b)[3])
        bx = box(b)
        return max(0, x1 - x0) * max(0, y1 - y0) / max(1, (bx[2] - bx[0]) * (bx[3] - bx[1]))
    out = []
    for c in sorted(cands, key=lambda c: box(c)[1]):
        # One found twice (its lines starting a little further in on some screens, a title read
        # as a line of its text): its slots widen those it lies over. Only for one role, on the
        # same screens: a menu drawn over the dialogue box, or a window shown over the same
        # place at other times, is another window.
        w = next((w for w in out if w["role"] == c["role"] and (over(w, c) >= 0.5 or over(c, w) >= 0.5)
                  and same(w, c)), None)
        if w is not None:
            for s in c["slots"]:
                t = max(w["slots"], key=lambda t: over({"slots": [t]}, {"slots": [s]}) + over({"slots": [s]}, {"slots": [t]}))
                t["rect"] = [min(t["rect"][0], s["rect"][0]), min(t["rect"][1], s["rect"][1]),
                             max(t["rect"][2], s["rect"][2]), max(t["rect"][3], s["rect"][3])]
                if s.get("by") == t.get("by"):  # a centred line's anchor is its middle: not a left edge
                    t["anchors"] = t["anchors"] + [a for a in s["anchors"] if a not in t["anchors"]]
                t["lines"] = max(t["lines"], s["lines"])
            w["first"] = w["first"] | c["first"]
            continue
        w = next((w for w in out if near(w, c) and same(w, c)), None)
        if w is None:
            out.append(dict(c, slots=list(c["slots"])))
            continue
        for s in c["slots"]:
            name = s["name"] if all(s["name"] != t["name"] for t in w["slots"]) else f"{s['name']}{len(w['slots'])}"
            w["slots"].append(dict(s, name=name))
        w["first"] = w["first"] | c["first"]
        if "dialogue" not in (w["role"], c["role"]):
            w["role"] = "panel"
        elif c["role"] == "dialogue":
            w["role"] = "dialogue"
    for w in out:  # a panel's top slot of one line over another slot is its title
        if w["role"] == "panel" and len(w["slots"]) > 1:
            top = min(w["slots"], key=lambda s: s["rect"][1])
            if top["lines"] == 1 and top["name"] == "text":
                top["name"] = "title"
    return out


def cut_rate(window, screens, where):
    """(share of the blocks touching the window's slots that its edge would cut, blocks
    touching), on the screens `where` it is on: a block with lines in the window and a line out
    of it that carries on the window's column (`_continues`). A block over several of its slots (a name plate joined to its box, a title to its
    text) is what the window is there to part, not a cut."""
    slots = window["slots"]
    touched = cut = 0
    for k in where:
        for b in screens[k]:
            at_ = [any(inside(l, s["rect"]) for s in slots) for l in b]
            if not any(at_):
                continue
            touched += 1
            cut += any(not a and _continues(l, slots) for l, a in zip(b, at_))
    return (cut / touched if touched else 0.0), touched


def _continues(line, slots, indent=16):
    """Whether a line left out of the window carries on one of its slots' columns: at an anchor's
    left edge (or middle), a line's pitch above or below. A line elsewhere (a label the grouping
    by place joined to the window's text) is what the window parts from it, not a cut."""
    x, y, w, h = line
    for s in slots:
        r = s["rect"]
        for ax, _, ah in s.get("anchors") or ():
            p = x + w / 2 if s.get("by") == "middle" else x
            if abs(p - ax) <= indent and (r[1] - 2 * ah - 4 <= y <= r[1] or r[3] <= y + h <= r[3] + 2 * ah + 4):
                return True
    return False


def same_window(a, b):
    """Two (resolved) windows over the same place (one proposed again, one undone before): their
    boxes when both were learnt from one (a plate outside the box would make the same box look
    elsewhere), else the rectangles around their slots."""
    if a.get("box") and b.get("box") and a.get("frame") and b.get("frame"):
        p, q = a["frame"], b["frame"]
    else:
        p, q = window_box(a), window_box(b)
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix
    return union > 0 and ix / union >= 0.7


def scaled(screens, sizes, size):
    """Screens' line boxes (each screen's blocks, lists of (x, y, w, h)) seen at `sizes` brought
    to `size`: a game that changed resolution is proposed from all its screens at once."""
    out = []
    for blocks, s in zip(screens, sizes):
        if s is None or tuple(s) == tuple(size):
            out.append(blocks)
            continue
        kx, ky = size[0] / s[0], size[1] / s[1]
        out.append([[[round(x * kx), round(y * ky), round(w * kx), round(h * ky)] for x, y, w, h in b] for b in blocks])
    return out


def propose(screens, every=0.03, least=4, near=3, tag_width=80, every_line=None):
    """Windows proposed from a session's screens, from the geometry of their blocks alone:
    `screens` each screen's blocks as the usual path groups them, each a list of OCR line boxes
    (x, y, w, h), those read as text only; `every_line` the same with every line the OCR found.
    All at one resolution (`scaled` brings them to one).

    Candidates are where lines recur (`candidates`: on `every` of the screens and `least` of them
    at least), each with its anchor rows; the screens it is on are those `present` finds it on
    (every line counted), and there it must cut at most CUT_MAX of the blocks it touches. Each
    window is judged on its own: `auto` when it cuts none (it then applies, with a notice the
    player can undo), else waiting for the player's yes. Returns {"windows", "screens",
    "dropped"}, windows in pixels (`stored` makes them relative)."""
    every_line = every_line or screens
    n = len(screens)
    flat = [[l for b in bs for l in b] for bs in every_line]
    out, dropped = [], []
    for k, c in enumerate(candidates(screens, every, least, near, tag_width)):
        for s in c["slots"]:
            s.setdefault("rect_by", "play")
            s.setdefault("rhythm", None)
        window = {"name": f"{c['role']}-{k}", "role": c["role"], "z": 0, "slots": c["slots"]}
        where = [i for i in range(n) if present(window, flat[i])]
        rate, touched = cut_rate(window, every_line, where)
        first = set(c["first"])
        window.update(seen=len(where), recall=round(len(set(where) & first) / len(first), 2) if first else 0,
                      false=len(set(where) - first), cut=round(rate, 3), blocks=touched)
        if len(where) < least or not touched:
            dropped.append({**window, "why": "seen too rarely"})
        elif rate > CUT_MAX:
            dropped.append({**window, "why": f"cuts {rate:.0%} of the blocks it touches"})
        else:
            window["auto"] = rate <= CUT_AUTO
            out.append(window)
    return {"windows": out, "screens": n, "dropped": dropped}


def _iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix
    return ix / union if union > 0 else 0.0


def by_play(window):
    """A window play proposed that the player never touched (nothing in it set by "owner")."""
    if window.get("source") != "proposed" or window.get("kept") or window.get("slots_rejected") \
            or window.get("place_by") == "owner" or window.get("role_by") == "owner" \
            or window.get("line_pitch_by") == "owner" \
            or ((window.get("model") or {}).get("position") or {}).get("by") == "owner":
        return False
    for s in window.get("slots", []):
        if s.get("kept") or any(k.endswith("_by") and v == "owner" for k, v in s.items()):
            return False
        if any((f or {}).get("by") == "owner" for f in (s.get("fonts") or {}).values()):
            return False
        if any(v.get("source") == "owner" for v in s.get("variants") or ()):
            return False
    return True


def _shape(w):
    return w.get("role"), w.get("box"), [(s["name"], s.get("role")) for s in w.get("slots", [])]


def _within(inner, outer):
    """The share of rectangle `inner` lying in `outer`."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0])) * max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return ix / max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def supersedes(new, old):
    """Whether a (resolved) window proposed now is a fuller view of one play proposed before: over
    the same place with other slots or another role (a dialogue box that has since shown its
    name plate), a slot of it where the old window was (the plate first proposed on its own), or
    a found box around text first seen with no box (a virtual window inside one of its slots);
    over the same place, seen on as many screens at least (a window learnt on a long play
    stands); never losing a name plate the old one had."""
    tag = lambda w: any(s.get("role") == "tag" for s in w.get("slots", []))
    if tag(old) and not tag(new):
        return False  # a box seen lately with no name shown keeps the plate learnt before
    if same_window(new, old):
        return _shape(new) != _shape(old) and (new.get("seen") or 0) >= (old.get("seen") or 0)
    if area(new) <= area(old):
        return False
    if any(_iou(s["rect"], window_box(old)) >= 0.6 for s in new["slots"]):
        return True
    return old.get("box") == "virtual" and new.get("box") == "found" and \
        any(_within(window_box(old), s["rect"]) >= 0.8 for s in new["slots"])


def _covers(new, old, size=None):
    """Whether a moving window proposed now is the kind an old window is (or was a place of)."""
    return boxmodel.covers(new.get("model"), old)


def _kinds(used, rejected, proposal, replaced, renamed, size):
    """A window for a kind of box that moves (boxlearn.kinds) replaces the windows play learnt
    for it before (one per place it was seen at, or its own earlier view), under the name of the
    one seen most; the windows it replaces are kept in it (`replaces`), so undoing it puts them
    back. A kind the player touched (any of its windows) is left as the player has it, and so
    is a kind proposed again whose window is in use already with a newer model."""
    for w in [w for w in proposal["windows"] if boxmodel.moving(w.get("model")) and w.get("auto")]:
        if any(boxmodel.moving(o.get("model")) and _covers(w, o, size) for o in rejected):
            w["undone"] = True  # the player undid this kind: not learnt again
            continue
        mine = [k for k, o in enumerate(used) if k not in replaced and _covers(w, o, size)]
        if any(not by_play(used[k]) for k in mine):
            w["auto"] = False  # the player's own: proposed only, never put in use on its own
            continue
        if not mine:
            w["replaces"] = []
            continue
        before = []
        for k in mine:
            before += used[k].get("replaces") or ([] if used[k].get("model") and boxmodel.moving(used[k]["model"]) else [used[k]])
            replaced[k] = w
        w["replaces"] = before
        if all(boxmodel.moving(used[k].get("model")) for k in mine):
            w["_update"] = True  # the same kind learnt again: its window updated, nothing new to tell
        for k in mine:  # the fonts play learnt for the kind's slots stay
            if boxmodel.moving(used[k].get("model")):
                w["_old"] = used[k]
                po = {x["name"]: x for x in at(used[k], size)["slots"]} if size else {}
                for x in w["slots"]:
                    if po.get(x["name"], {}).get("font"):
                        x["font"], x["font_by"] = po[x["name"]]["font"], po[x["name"]].get("font_by")
        renamed[id(w)] = max((used[k] for k in mine), key=lambda o: (bool(o.get("model")), o.get("seen") or 0))["name"]


def _again(old, new, size):
    """A box's window in use (stored) brought up to what play proposes of it now (pixels at `size`),
    over the same place with the same slots and seen on more screens: its count of screens, its
    box's model and, slot by slot, the anchor rows (those seen now added to those learnt before),
    the glyphs' height and the line pitch (a box
    first learnt on three screens of one line has one anchor and no pitch; its second and third
    rows are seen later). Its place, its slots' room, alignment, variants and rhythm stay as play
    taught them since; a font kept before the pitch was known, or at another pitch, is dropped
    for the writer to choose again. Returns whether anything changed."""
    W, H = size
    p = old["place"]
    x0, y0, pw, ph = p[0] * W, p[1] * H, max(1, (p[2] - p[0]) * W), max(1, (p[3] - p[1]) * H)
    was = json.dumps(old, sort_keys=True)
    old["seen"] = new.get("seen")
    if new.get("model"):
        old["model"] = new["model"]
    fresh = {s["name"]: s for s in new.get("slots", [])}
    for s in old.get("slots", []):
        n = fresh.get(s["name"])
        if n is None or not n.get("anchors") or n.get("by") != s.get("by") or s.get("kept"):
            continue
        # The rows seen now, and those learnt before that none of them stands for (a row the
        # last screens did not show is still one of the window's).
        near = lambda a: any(abs(a[0] * pw + x0 - x) <= 3 and abs(a[1] * ph + y0 - y) <= 3 and abs(a[2] * ph - h) <= 3
                             for x, y, h in n["anchors"])
        s["anchors"] = [[round((x - x0) / pw, 4), round((y - y0) / ph, 4), round(h / ph, 4)] for x, y, h in n["anchors"]] \
            + [a for a in s.get("anchors") or () if not near(a)]
        pitch = s.get("pitch")
        for k in TALL:
            if n.get(k) is not None:
                s[k] = round(n[k] / ph, 4)
        if s.get("lines_by") != "owner" and (n.get("lines") or 0) > (s.get("lines") or 0):
            s["lines"] = n["lines"]
        if s.get("pitch") != pitch:
            s["fonts"] = {k: f for k, f in (s.get("fonts") or {}).items() if (f or {}).get("by") == "owner"}
    return json.dumps(old, sort_keys=True) != was


def merge(folder, proposal, now=None, size=None, revise=False, refreshed=None):
    with lock:  # not between a player's edit's reading and writing the file
        return _merge(folder, proposal, now, size, revise, refreshed)


def _merge(folder, proposal, now=None, size=None, revise=False, refreshed=None):
    """A proposal (pixel windows, at `size`) into a seed: windows that cut no block are put in
    use at once (`auto`, with the time, for the settings page's notice and undo), the others
    wait in templates.proposed.json; a window over the place of one in use or undone is left
    out, but a box's window play proposed and the player never touched, proposed again over its
    place with the same slots and seen on more screens, is brought up to them (`_again`; its name added to
    the list `refreshed` when one is given). With `revise`, a window play proposed earlier and
    the player never touched (`by_play`)
    gives way to a fuller one proposed now (`supersedes`), under its name when over the same
    place with the same role; its slots' fonts are learnt again (a font learnt on the first view
    of a box, its pitch not yet known, would stay). Returns the windows put in use."""
    folder = Path(folder)
    used, rejected = load(folder, size=size), load(folder, rejected=True)
    stamp = now or time.strftime("%Y-%m-%dT%H:%M:%S")
    replaced, renamed = {}, {}  # old window's index in `used` -> the new window; new id -> old name
    undone = [at(w, size) for w in rejected]
    _kinds(used, rejected, proposal, replaced, renamed, size)
    if revise:
        olds = {k: at(o, size) for k, o in enumerate(used)}
        # A window proposed again as it is in use stays as it is (with what play taught it); only
        # the others may give way, and only to windows not already in use.
        same = {k for k, o in olds.items() for w in proposal["windows"] if same_window(w, o) and _shape(w) == _shape(o)}
        again = {id(w) for w in proposal["windows"] for k, o in olds.items() if same_window(w, o) and _shape(w) == _shape(o)}
        for w in proposal["windows"]:
            if not w.get("auto") or id(w) in again or any(same_window(w, o) for o in undone):
                continue
            if w.get("replaces") is not None:
                continue  # a kind's window: it replaced what it covers (_kinds)
            for k, o in olds.items():
                stale = used[k].get("stale") and _iou(window_box(w), window_box(o)) >= 0.6
                if k not in replaced and k not in same and by_play(used[k]) and (stale or supersedes(w, o)):
                    replaced[k] = w
                    if same_window(w, o) and w.get("role") == o.get("role"):
                        renamed[id(w)] = o["name"]
    kept = [o for k, o in enumerate(used) if k not in replaced]
    olds = [at(w, size) for w in kept + rejected]
    fresh = [w for w in proposal["windows"] if not any(same_window(w, o) for o in olds) and not w.get("undone")]
    ids = {id(w) for w in fresh}
    for k in [k for k, w in replaced.items() if id(w) not in ids]:  # its place taken by another window
        del replaced[k]
    kept = [o for k, o in enumerate(used) if k not in replaced]
    names = {w["name"] for w in kept + rejected}
    for w in fresh:  # a name of its own in the seed (the one it replaces, when over its place)
        if id(w) in renamed and renamed[id(w)] not in names:
            w["name"] = renamed[id(w)]
        base, k = w["name"].rsplit("-", 1)[0], len(names)
        while w["name"] in names:
            w["name"], k = f"{base}-{k}", k + 1
        names.add(w["name"])
    keep = lambda w: (lambda old: stored(dict(w, learner=LEARNER), size, old=old) if size
                      else dict(w, learner=LEARNER))(w.pop("_old", None))
    # A window proposed again as it is in use, play's own: what the current learner says of it
    # (its box's model) is taken, and learning from an older learner is current again.
    # A box's window seen on more screens than when it was learnt is brought up to them
    # (`_again`): learnt on its first three screens, it would otherwise stay as those showed it.
    # Not text seen with no box: counted on more screens, it would stand against the box found
    # around it later (`supersedes`).
    renewed = False
    for k, o in enumerate(used):
        if k in replaced or not by_play(o):
            continue
        po = at(o, size) if size else o
        w = next((w for w in proposal["windows"] if same_window(w, po) and _shape(w) == _shape(po)), None)
        if w is None:
            continue
        if not (o.get("learner") == LEARNER and o.get("model")):
            o["learner"] = LEARNER
            o.pop("stale", None)
            if w.get("model"):
                o["model"] = w["model"]
            renewed = True
        if REFRESH_WINDOWS and size and "place" in o and o.get("box") == "found" and w.get("auto") \
                and (w.get("seen") or 0) > (o.get("seen") or 0) \
                and not boxmodel.moving(o.get("model")) and not boxmodel.moving(w.get("model")):
            if _again(o, w, size):
                renewed = True
                if refreshed is not None:
                    refreshed.append(o["name"])
    added, updated = [], []
    for w in fresh:
        if not w.get("auto"):
            continue
        if w.pop("_update", False):
            was = next((o for o in used if o["name"] == w["name"]), {})
            updated.append(keep(dict(w, source="proposed", added=was.get("added", stamp))))
            continue
        added.append(keep(dict(w, source="proposed", added=stamp)))
    waiting = [keep(dict(w, source="proposed")) for w in fresh if not w.get("auto")]
    if added or updated or replaced or renewed:
        save(folder, kept + updated + added, rejected)
    proposed = folder / PROPOSED
    if waiting:
        folder.mkdir(parents=True, exist_ok=True)
        proposed.write_text(json.dumps({"windows": waiting, "screens": proposal["screens"]}, indent=1), encoding="utf-8")
    elif proposed.exists():
        proposed.unlink()
    return added


if __name__ == "__main__":
    # python templates.py migrate SEED_FOLDER WIDTHxHEIGHT: a first-version file made relative.
    if len(sys.argv) == 4 and sys.argv[1] == "migrate":
        w, h = (int(v) for v in sys.argv[3].lower().split("x"))
        got = migrate(sys.argv[2], (w, h))
        print(json.dumps({"version": got.get("version"), "windows": len(got.get("windows", []))}))
    else:
        print("usage: python templates.py migrate SEED_FOLDER WIDTHxHEIGHT")
