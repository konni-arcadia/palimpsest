# SPDX-License-Identifier: AGPL-3.0-only
"""A screen's regions: the common format of every source of regions.

A **region** is a rectangle in the frame's own pixels with one class, whether the game draws a
frame around it, a confidence and where it came from:

    {"rect": [x0, y0, x1, y1], "cls": "dialogue", "framed": true, "confidence": 0.9, "source": "rules"}

`rect` is in pixels of the frame as the core gives it (x1, y1 past the last pixel), never of an
enlarged copy. The classes (CLASSES):

- windows, text the translation replaces in a place of its own (WINDOWS): `dialogue` (speech or
  narration), `name_plate` (a speaker's name in a plate of its own), `menu_list` (commands,
  choices, a list to pick from), `panel` (status or information), `caption` (a card: a title, a
  place, a date). For a window the rectangle is the window as the game draws it, its frame
  included; text in no drawn window has the rectangle around its lines and `framed` false;
- `label_keep`: text left exactly as the game draws it (Latin labels, figures, pad inputs, the
  player's name, a logo); it may lie inside a window;
- `not_text`: something a reader might take for text that is not (a sprite, a pattern);
- `background_text`: text drawn in the background picture (a tiled logo, a sign in the scene).

The three last are left as drawn by the product: never erased, never translated (LEFT).

A **screen** is the regions of one frame, with the frame's size:

    {"version": 1, "size": [width, height], "regions": [...], "source": "truth", "ms": 0.4}

`ms` is what the source took for this frame (optional). Reading and writing as JSON: `dumps`,
`loads`, `read`, `write`; `check` raises ValueError on anything outside the format.

**The older vocabularies** in the repository map here once, in `cls_of`:
`layout` (the layout bench's truth: dialogue, name-plate,
menu, item-list, caption, panel, other), `annotation` (the corpus's October annotations: dialogue,
narration, menu, choice, name, status, hud, title, system, scene, other) and `step1` (the classes
of the first labelling, which are these). A role with no class here ("other", "scene") maps to
None: the caller decides (the yardstick lets "other" match any window).
"""

import json
from pathlib import Path

VERSION = 1
WINDOWS = ("dialogue", "name_plate", "menu_list", "panel", "caption")
LEFT = ("label_keep", "not_text", "background_text")  # left as drawn: not erased, not translated
CLASSES = WINDOWS + LEFT
SOURCES = ("rules", "detector", "taught", "truth")  # the providers' names (regionsource.py); others allowed

VOCABULARIES = {
    "layout": {"dialogue": "dialogue", "name-plate": "name_plate", "menu": "menu_list", "item-list": "menu_list",
               "caption": "caption", "panel": "panel", "other": None},
    "annotation": {"dialogue": "dialogue", "narration": "dialogue", "menu": "menu_list", "choice": "menu_list",
                   "name": "name_plate", "status": "panel", "hud": "panel", "title": "caption", "system": "caption",
                   "scene": None, "other": None},
    "step1": {c: c for c in CLASSES},
}
# The product's own words for a window's kind (templates.py roles, the writer's block roles).
PRODUCT = {"dialogue": "dialogue", "name_plate": "dialogue", "menu_list": "menu", "panel": "panel",
           "caption": "caption"}


def cls_of(role, vocabulary):
    """A role of an older vocabulary (`layout`, `annotation`, `step1`) as a class, or None when
    it has none here. An unknown role or vocabulary raises KeyError: nothing is mapped twice."""
    return VOCABULARIES[vocabulary][role]


def region(rect, cls, framed=False, confidence=1.0, source="rules", **more):
    """One region, checked. `more`: anything a source wants to keep beside it (kept as is)."""
    r = {"rect": [float(v) for v in rect], "cls": cls, "framed": bool(framed), "confidence": float(confidence),
         "source": source, **more}
    check_region(r)
    return r


def screen(size, regions, source, ms=None):
    """A screen's regions, checked."""
    s = {"version": VERSION, "size": [int(size[0]), int(size[1])], "regions": list(regions), "source": source}
    if ms is not None:
        s["ms"] = round(float(ms), 2)
    check(s)
    return s


def check_region(r, size=None):
    if not isinstance(r, dict):
        raise ValueError(f"a region is an object, not {type(r).__name__}")
    rect = r.get("rect")
    if not isinstance(rect, (list, tuple)) or len(rect) != 4 or not all(isinstance(v, (int, float)) for v in rect):
        raise ValueError(f"a region's rect is [x0, y0, x1, y1]: {rect!r}")
    x0, y0, x1, y1 = rect
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"an empty or reversed rect: {list(rect)}")
    if size is not None and (x0 < 0 or y0 < 0 or x1 > size[0] or y1 > size[1]):
        raise ValueError(f"rect {list(rect)} outside the frame {list(size)}")
    if r.get("cls") not in CLASSES:
        raise ValueError(f"unknown class {r.get('cls')!r} (one of {', '.join(CLASSES)})")
    if not isinstance(r.get("framed"), bool):
        raise ValueError("framed is true or false")
    c = r.get("confidence")
    if not isinstance(c, (int, float)) or not 0 <= c <= 1:
        raise ValueError(f"confidence is a number from 0 to 1: {c!r}")
    if not isinstance(r.get("source"), str) or not r["source"]:
        raise ValueError("source names where the region came from")


def check(s):
    """Raises ValueError unless `s` is a screen's regions in this format."""
    if not isinstance(s, dict) or s.get("version") != VERSION:
        raise ValueError(f"not a screen's regions of version {VERSION}")
    size = s.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or not all(isinstance(v, int) and v > 0 for v in size):
        raise ValueError(f"size is [width, height]: {size!r}")
    if not isinstance(s.get("regions"), list):
        raise ValueError("regions is a list")
    if not isinstance(s.get("source"), str) or not s["source"]:
        raise ValueError("source names the provider")
    for r in s["regions"]:
        check_region(r, size)
    return s


def dumps(s):
    return json.dumps(check(s), ensure_ascii=False)


def loads(text):
    return check(json.loads(text))


def write(path, s):
    Path(path).write_text(dumps(s) + "\n", encoding="utf-8")


def read(path):
    return loads(Path(path).read_text(encoding="utf-8"))


def clipped(rect, size):
    """A rectangle clipped to the frame, or None when nothing of it is left."""
    x0, y0 = max(0.0, float(rect[0])), max(0.0, float(rect[1]))
    x1, y1 = min(float(size[0]), float(rect[2])), min(float(size[1]), float(rect[3]))
    return [x0, y0, x1, y1] if x1 - x0 >= 1 and y1 - y0 >= 1 else None


def windows(s):
    return [r for r in s["regions"] if r["cls"] in WINDOWS]


def left(s):
    return [r for r in s["regions"] if r["cls"] in LEFT]


def centre_in(box, rect):
    """Whether an OCR box (x, y, w, h) has its middle in a rectangle (x0, y0, x1, y1)."""
    x, y, w, h = box
    return rect[0] <= x + w / 2 < rect[2] and rect[1] <= y + h / 2 < rect[3]


# ---- what stage 3 decided, in the format --------------------------------------------------------

def decided(info, groups, windows_on_screen, lines, size, cell_block, line_block, source="rules"):
    """The regions the product gave a screen's blocks (Pipeline.run's `parts["regions"]`): one
    window per window of the game (or of a provider) holding written blocks, per table, or per
    block alone; its rectangle the one the layout measures take for it (the slot's plate for a name,
    the window's box, else the box drawn around the text, else the room the writer was given);
    and a `label_keep` region around each line read that no block holds (left as drawn).
    Nothing is changed: `info` (the erased blocks), `groups` and `lines` are only read.
    `cell_block` and `line_block`: the pipeline's numbering of a table's cells and of scrolling
    lines."""
    by_name = {w["name"]: w for w in windows_on_screen or ()}
    by_group = {g["block"]: g for g in groups}
    bunches = {}
    for i in info:
        if "fits" not in i:  # not written (kept as it is, nothing to draw)
            continue
        n = i["block"]
        cell = n >= cell_block
        g = by_group.get(i.get("cell")) if cell else by_group.get(n) if n < line_block else None
        slot = i.get("slot") or (g or {}).get("slot") or {}
        wname = slot.get("window") or (g or {}).get("window")
        w = by_name.get(wname) or {}
        tag = i.get("role") == "tag" or slot.get("role") == "tag"
        if tag and slot.get("rect"):
            rect, framed, key = slot["rect"], True, ("tag", wname, slot.get("name"))
        elif w.get("box") in ("found", "hand") and w.get("frame"):
            rect, framed, key = w["frame"], w.get("box") == "found" or bool(w.get("framed")), ("window", wname)
        elif w and w.get("slots"):
            rs = [s["rect"] for s in w["slots"]]
            rect = [min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)]
            framed, key = False, ("window", wname)
        elif cell:
            rect, framed, key = i.get("region"), False, ("table", i.get("cell"))
        else:
            rect = i.get("box") or i.get("region")
            framed, key = bool(i.get("box")), ("block", n)
        kind = slot.get("kind") or w.get("role")
        cls = "name_plate" if tag else "menu_list" if cell or kind == "menu" else \
            kind if kind in ("caption", "panel") else "dialogue"
        if rect is None:
            continue
        b = bunches.setdefault(key, {"rects": [], "cls": cls, "framed": framed})
        b["rects"].append([float(v) for v in rect])
    out = []
    for key, b in bunches.items():
        rs = b["rects"]
        rect = clipped([min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)], size)
        if rect:
            out.append(region(rect, b["cls"], b["framed"], 1.0, source))
    held = {k for g in groups for k in g.get("lines", ())}
    for l in lines or ():
        if l["index"] in held or not (l.get("meiki") or l.get("text")):
            continue
        x, y, w, h = l["box"]
        rect = clipped([x, y, x + w, y + h], size)
        if rect:
            out.append(region(rect, "label_keep", False, 1.0, source))
    return screen(size, out, source)


# ---- a provider's regions as stage 3 uses them --------------------------------------------------

def kind_from_lines(boxes, rect):
    """A window's class from its lines alone, for a provider that gives only a box (a region with
    `"kind_from": "lines"`): the rule the game memory uses for a window it learns
    (templates.candidates): three lines or more, short (under half the window's width, or a few
    glyphs), make a list; anything else running text."""
    rows = {round(b[1] / max(2, b[3])) for b in boxes}
    widths = sorted(b[2] for b in boxes)
    median = widths[len(widths) // 2]
    short = median <= 0.45 * (rect[2] - rect[0]) or median <= 4 * max(b[3] for b in boxes)
    return "menu_list" if len(rows) >= 3 and short else "dialogue"


def windows_for(regions_, lines, prefix="regions"):
    """A provider's window regions as windows of the game's kind (templates.py, `"box": "hand"`:
    no anchors, they take the lines whose middle lies in them), for this screen's `lines`
    ([{index, box}]). Each window has one slot: for a name plate, the plate; for the others, the
    room inside the window's margins: from where its lines start (left and top) to as far from
    the window's right and bottom edges, so that the writer starts where the original did and
    keeps the original's margins. A window with no line in it gives nothing. Windows come above
    the game's own (`z`), the smallest first (a plate inside a dialogue box takes its name)."""
    out = []
    for r in sorted((r for r in regions_ if r["cls"] in WINDOWS),
                    key=lambda r: (r["rect"][2] - r["rect"][0]) * (r["rect"][3] - r["rect"][1])):
        x0, y0, x1, y1 = (int(round(v)) for v in r["rect"])
        mine = [l["box"] for l in lines if centre_in(l["box"], (x0, y0, x1, y1))]
        if not mine:
            continue
        lx0, ly0 = min(b[0] for b in mine), min(b[1] for b in mine)
        lx1, ly1 = max(b[0] + b[2] for b in mine), max(b[1] + b[3] for b in mine)
        cls = kind_from_lines(mine, (x0, y0, x1, y1)) if r.get("kind_from") == "lines" else r["cls"]
        tag = cls == "name_plate"
        mids = [b[0] + b[2] / 2 for b in mine]
        if tag:  # a name centred in its plate when the original is, else from where it starts
            centred = all(abs(m - (x0 + x1) / 2) <= max(3, 0.08 * (x1 - x0)) for m in mids)
        else:
            centred = cls == "caption" or (
                all(abs(m - (x0 + x1) / 2) <= max(3, 0.02 * (x1 - x0)) for m in mids)
                and (max(b[0] for b in mine) - lx0 > 3 if len(mine) > 1 else lx0 - x0 > 0.25 * (x1 - x0)))
        if tag and centred:
            room = [x0, y0, x1, y1]
        elif tag:
            room = [lx0, y0, max(lx1, x1 - (lx0 - x0)), y1]
        else:
            room = [lx0, ly0, max(lx1, x1 - (lx0 - x0)), max(ly1, y1 - (ly0 - y0))]
        name = f"{prefix}:{cls}@{x0},{y0},{x1},{y1}"
        out.append({"name": name, "role": PRODUCT[cls], "z": 100, "box": "hand", "frame": [x0, y0, x1, y1],
                    "framed": bool(r.get("framed")), "source": r.get("source", prefix), "auto": True,
                    "slots": [{"name": "name" if tag else "text", "role": "tag" if tag else "text", "rect": room,
                               "anchors": [], "by": "start", "source": r.get("source", prefix),
                               "align": "center" if centred else "left", "align_by": "regions",
                               "rect_by": "regions", "lines": 1 if tag else None, "variants": [], "rhythm": None}]})
    return out


def kept_lines(regions_, lines):
    """The indices of the lines left as drawn: their middle in a `label_keep`, `not_text` or
    `background_text` region (whatever window holds them)."""
    keep = [r["rect"] for r in regions_ if r["cls"] in LEFT]
    return {l["index"] for l in lines if any(centre_in(l["box"], k) for k in keep)}
