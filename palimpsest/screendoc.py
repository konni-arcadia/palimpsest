# SPDX-License-Identifier: AGPL-3.0-only
"""A screen's document: its windows, their rows and cells with a role, the style measured on the
frame, and the links between windows. A superset of a screen's regions
(regions.py, version 1), which stays readable.

Two forms of one thing, converted both ways without loss:

- **canonical** (the code's): JSON, checked by `check`, version 2;
- **markup** (prompts, the game's memory read by a person, the owner's pages): a handful of
  HTML-like tags with CSS property names where one exists (`html`, `parse`).

The canonical form:

    {"version": 2, "size": [256, 224], "source": "taught",
     "windows": [
       {"id": "w1", "role": "menu_list", "rect": [8, 8, 120, 96], "framed": true,
        "confidence": 1.0, "source": "taught",
        "rows": [{"rect": [16, 14, 112, 24],
                  "cells": [{"rect": [16, 14, 22, 24], "role": "cursor"},
                            {"rect": [24, 14, 80, 24], "role": "text"},
                            {"rect": [90, 14, 112, 24], "role": "value"}]}],
        "style": {"font-size": 8, "line-height": 12, "padding": [6, 8, 6, 8],
                  "text-align": "left", "columns": [24, 90]}},
       {"id": "w2", "role": "name_plate", "rect": [8, 120, 60, 134], "framed": true,
        "confidence": 1.0, "source": "taught", "text": [[12, 123, 56, 131]], "for": "w3"},
       ...],
     "marks": [{"rect": [200, 4, 250, 12], "cls": "label_keep", "framed": false,
                "confidence": 1.0, "source": "taught"}]}

- a **window** has the role of a region window (regions.WINDOWS), its rectangle as the game draws
  it, `framed`, a confidence and a source; it holds **running text** (`text`: the rectangles of
  its paragraphs) or **rows** (`rows`), never both; neither when its inside is not known (a
  version 1 window);
- a **row** has its rectangle and its **cells**; a cell its rectangle and a role (CELL_ROLES):
  `text` to translate, `name` (translated as a name: a character, an item), `value` (a figure,
  a quantity: left as drawn), `keep` (an icon, pad inputs, a Latin label: left as drawn),
  `cursor` (left as drawn), `transcribe` (kana given a readable form: a name-entry grid, the
  name typed, a character's name; left as drawn until the transcription is written);
- `style` is measured on the frame, never asked of a model (STYLE: `font-size` the glyph cell's
  height, `line-height` the pitch from one line or row to the next, `padding` from the drawn
  frame to the first glyph, top right bottom left as in CSS, `text-align`, `columns` the starts
  of a list's columns), all in the frame's pixels;
- two links (LINKS): `for` (a name plate names that window, as HTML's label) and `of` (a window
  belongs to that one: a submenu to its menu, a choice to its dialogue);
- `marks` are a version 1 screen's regions left as drawn (regions.LEFT) that no cell holds;
- `more` (on a window or a mark): what a source keeps beside it, carried as it is;
- `latin` (optional): places where the game writes in Latin letters or figures, each with what a
  model says they are (LATIN: `word` to translate, `name` and `code` to keep), which stage 5 reads
  (docgroup.content); in the markup `<latin class="name" rect="..."></latin>`;
- `question` (optional): "rule" when the document answers the question that carries the owner's
  rule on what is content (regions_taught.MARKUP_RULE): stage 5 then reads its cells' word on
  Latin letters.

The markup of the same document:

    <screen width="256" height="224" source="taught">
    <window id="w1" class="menu_list" rect="8 8 120 96" framed
            style="font-size: 8px; line-height: 12px; padding: 6px 8px 6px 8px; text-align: left; columns: 24px 90px">
      <tr rect="16 14 112 24"><td class="cursor" rect="16 14 22 24"></td><td class="text" rect="24 14 80 24">…</td><td class="value" rect="90 14 112 24">…</td></tr>
    </window>
    <window id="w2" class="name_plate" rect="8 120 60 134" framed for="w3"><p rect="12 123 56 131">…</p></window>
    <mark class="label_keep" rect="200 4 250 12"></mark>
    </screen>

Text is never part of a document (the game's memory keeps a kind of screen, not its words): the
markup's elements hold a placeholder (PLACEHOLDER), ignored when read. `confidence` and `source`
are written in the markup only when they differ from 1 and from the screen's source. Rectangles
are (x0, y0, x1, y1) in the frame's own pixels (x1, y1 past the last pixel).

Version 1 reads as a document (`from_regions`, and `loads` of a version 1 screen): each window
region a window with no inside, each region left as drawn a mark. A document reads as version 1
(`to_regions`): its windows and marks as regions, and each cell left as drawn (value, keep,
cursor) a `label_keep` region (`"from": "cell"`), which is what today's hook at stage 3 knows.
Version 1 to a document and back gives the same regions (windows first).
"""

import html as _html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from palimpsest import regions as R

VERSION = 2
ROLES = R.WINDOWS                                    # a window's role: a region window's class
CELL_ROLES = ("text", "name", "value", "keep", "cursor", "transcribe")
TRANSLATED = ("text", "name")                        # the rest are left as drawn
MARKS = R.LEFT
LATIN = ("word", "name", "code")                     # what Latin letters are, as a model says (docgroup.content)
LINKS = ("for", "of")
STYLE = ("font-size", "line-height", "padding", "text-align", "columns")
ALIGN = ("left", "center", "right")
PLACEHOLDER = "…"


# ---- the canonical form --------------------------------------------------------------------------

def _rect(r, what, size=None):
    if not isinstance(r, (list, tuple)) or len(r) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r):
        raise ValueError(f"{what}: a rect is [x0, y0, x1, y1]: {r!r}")
    if not (r[2] > r[0] and r[3] > r[1]):
        raise ValueError(f"{what}: an empty or reversed rect {list(r)}")
    if size is not None and (r[0] < 0 or r[1] < 0 or r[2] > size[0] or r[3] > size[1]):
        raise ValueError(f"{what}: rect {list(r)} outside the frame {list(size)}")


def _centre_in(inner, outer):
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def check_style(s, what="style"):
    if not isinstance(s, dict):
        raise ValueError(f"{what} is an object")
    unknown = set(s) - set(STYLE)
    if unknown:
        raise ValueError(f"{what}: unknown properties {sorted(unknown)} (the properties: {', '.join(STYLE)})")
    for k in ("font-size", "line-height"):
        if k in s and (not isinstance(s[k], (int, float)) or isinstance(s[k], bool) or s[k] <= 0):
            raise ValueError(f"{what}: {k} is a number of pixels above 0: {s[k]!r}")
    if "padding" in s:
        p = s["padding"]
        if not isinstance(p, list) or len(p) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p):
            raise ValueError(f"{what}: padding is [top, right, bottom, left]: {p!r}")
    if "text-align" in s and s["text-align"] not in ALIGN:
        raise ValueError(f"{what}: text-align is one of {', '.join(ALIGN)}: {s['text-align']!r}")
    if "columns" in s:
        c = s["columns"]
        if not isinstance(c, list) or not c or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in c) \
                or any(b <= a for a, b in zip(c, c[1:])):
            raise ValueError(f"{what}: columns are the columns' starts, left to right: {c!r}")


def check(doc):
    """Raises ValueError unless `doc` is a screen's document in the canonical form; returns it."""
    if not isinstance(doc, dict) or doc.get("version") != VERSION:
        raise ValueError(f"not a screen's document of version {VERSION}")
    unknown = set(doc) - {"version", "size", "source", "windows", "marks", "latin", "question", "ms"}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}")
    size = doc.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or not all(isinstance(v, int) and v > 0 for v in size):
        raise ValueError(f"size is [width, height]: {size!r}")
    if not isinstance(doc.get("source"), str) or not doc["source"]:
        raise ValueError("source names where the document came from")
    if not isinstance(doc.get("windows"), list) or not isinstance(doc.get("marks", []), list):
        raise ValueError("windows and marks are lists")
    ids = [w.get("id") for w in doc["windows"] if isinstance(w, dict)]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and re.fullmatch(r"[A-Za-z][\w-]*", i) for i in ids):
        raise ValueError(f"each window has an id of its own (a letter, then letters, digits, - or _): {ids}")
    for w in doc["windows"]:
        what = f"window {w.get('id')}"
        known = {"id", "role", "rect", "framed", "confidence", "source", "text", "rows", "style", "more"} | set(LINKS)
        if set(w) - known:
            raise ValueError(f"{what}: unknown keys {sorted(set(w) - known)}")
        if w.get("role") not in ROLES:
            raise ValueError(f"{what}: unknown role {w.get('role')!r} (one of {', '.join(ROLES)})")
        _rect(w.get("rect"), what, size)
        if not isinstance(w.get("framed"), bool):
            raise ValueError(f"{what}: framed is true or false")
        c = w.get("confidence")
        if not isinstance(c, (int, float)) or isinstance(c, bool) or not 0 <= c <= 1:
            raise ValueError(f"{what}: confidence is a number from 0 to 1: {c!r}")
        if not isinstance(w.get("source"), str) or not w["source"]:
            raise ValueError(f"{what}: source names where it came from")
        if w.get("text") and w.get("rows"):
            raise ValueError(f"{what}: running text or rows, not both")
        for p in w.get("text", []):
            _rect(p, f"{what}'s paragraph", size)
            if not _centre_in(p, w["rect"]):
                raise ValueError(f"{what}: a paragraph {p} outside the window")
        if not isinstance(w.get("rows", []), list) or not isinstance(w.get("text", []), list):
            raise ValueError(f"{what}: text and rows are lists")
        for k, row in enumerate(w.get("rows", [])):
            rw = f"{what}'s row {k}"
            if not isinstance(row, dict) or set(row) - {"rect", "cells"}:
                raise ValueError(f"{rw}: a row is {{rect, cells}}")
            _rect(row.get("rect"), rw, size)
            if not _centre_in(row["rect"], w["rect"]):
                raise ValueError(f"{rw}: outside its window")
            if not isinstance(row.get("cells"), list) or not row["cells"]:
                raise ValueError(f"{rw}: a row holds one cell or more")
            for j, cell in enumerate(row["cells"]):
                cw = f"{rw}, cell {j}"
                if not isinstance(cell, dict) or set(cell) - {"rect", "role"}:
                    raise ValueError(f"{cw}: a cell is {{rect, role}}")
                _rect(cell.get("rect"), cw, size)
                if cell.get("role") not in CELL_ROLES:
                    raise ValueError(f"{cw}: unknown role {cell.get('role')!r} (one of {', '.join(CELL_ROLES)})")
                if not _centre_in(cell["rect"], row["rect"]):
                    raise ValueError(f"{cw}: outside its row")
        if "style" in w:
            check_style(w["style"], f"{what}'s style")
        for link in LINKS:
            if link in w and (w[link] not in ids or w[link] == w["id"]):
                raise ValueError(f"{what}: {link} names no other window: {w[link]!r}")
        if "for" in w and w["role"] != "name_plate":
            raise ValueError(f"{what}: only a name plate names a window (for)")
        if "more" in w and not isinstance(w["more"], dict):
            raise ValueError(f"{what}: more is an object")
    by = {w["id"]: w for w in doc["windows"]}
    for w in doc["windows"]:  # `of` never loops
        seen, at = {w["id"]}, w
        while "of" in at:
            at = by[at["of"]]
            if at["id"] in seen:
                raise ValueError(f"window {w['id']}: `of` goes round in a loop")
            seen.add(at["id"])
    for m in doc.get("marks", []):
        what = f"a mark {m.get('rect')}"
        if not isinstance(m, dict) or set(m) - {"rect", "cls", "framed", "confidence", "source", "more"}:
            raise ValueError(f"{what}: a mark is {{rect, cls, framed, confidence, source, more}}")
        if m.get("cls") not in MARKS:
            raise ValueError(f"{what}: unknown class {m.get('cls')!r} (one of {', '.join(MARKS)})")
        _rect(m.get("rect"), what, size)
        if not isinstance(m.get("framed"), bool) or not isinstance(m.get("source"), str) or not m["source"]:
            raise ValueError(f"{what}: framed true or false, and a source")
        c = m.get("confidence")
        if not isinstance(c, (int, float)) or isinstance(c, bool) or not 0 <= c <= 1:
            raise ValueError(f"{what}: confidence is a number from 0 to 1")
    if not isinstance(doc.get("latin", []), list):
        raise ValueError("latin is a list")
    for l in doc.get("latin", []):
        what = f"a latin place {l.get('rect') if isinstance(l, dict) else l!r}"
        if not isinstance(l, dict) or set(l) - {"rect", "cls"}:
            raise ValueError(f"{what}: a latin place is {{rect, cls}}")
        if l.get("cls") not in LATIN:
            raise ValueError(f"{what}: unknown class {l.get('cls')!r} (one of {', '.join(LATIN)})")
        _rect(l.get("rect"), what, size)
    return doc


def document(size, windows, source, marks=(), ms=None):
    """A document, checked."""
    d = {"version": VERSION, "size": [int(size[0]), int(size[1])], "source": source, "windows": list(windows),
         "marks": list(marks)}
    if ms is not None:
        d["ms"] = round(float(ms), 2)
    return check(d)


def window(id, role, rect, framed=False, confidence=1.0, source="rules", text=None, rows=None, style=None, **links):
    """One window (checked with its document). `links`: for=, of= (and more=)."""
    w = {"id": id, "role": role, "rect": [float(v) for v in rect], "framed": bool(framed),
         "confidence": float(confidence), "source": source}
    if text:
        w["text"] = [[float(v) for v in p] for p in text]
    if rows:
        w["rows"] = rows
    if style:
        w["style"] = dict(style)
    w.update({k: v for k, v in links.items() if v is not None})
    return w


def row(rect, cells):
    return {"rect": [float(v) for v in rect], "cells": [{"rect": [float(v) for v in c[0]], "role": c[1]} for c in cells]}


def dumps(doc):
    return json.dumps(check(doc), ensure_ascii=False)


def loads(text):
    """A document from its canonical JSON, or from a version 1 screen's regions (read as one)."""
    d = json.loads(text)
    if isinstance(d, dict) and d.get("version") == R.VERSION:
        return from_regions(R.check(d))
    return check(d)


def write(path, doc):
    Path(path).write_text(dumps(doc) + "\n", encoding="utf-8")


def read(path):
    return loads(Path(path).read_text(encoding="utf-8"))


# ---- version 1 -------------------------------------------------------------------------------------

_V1 = ("rect", "cls", "framed", "confidence", "source")


def from_regions(screen):
    """A version 1 screen's regions as a document: each window region a window with no inside
    (ids w1, w2, ... in order), each region left as drawn a mark; what a region keeps beside its
    five keys in `more`."""
    R.check(screen)
    windows, marks = [], []
    for r in screen["regions"]:
        more = {k: v for k, v in r.items() if k not in _V1}
        base = {"rect": list(r["rect"]), "framed": r["framed"], "confidence": r["confidence"], "source": r["source"]}
        if r["cls"] in R.WINDOWS:
            w = {"id": f"w{len(windows) + 1}", "role": r["cls"], **base}
            windows.append(dict(w, more=more) if more else w)
        else:
            m = {"cls": r["cls"], **base}
            marks.append(dict(m, more=more) if more else m)
    return document(screen["size"], windows, screen["source"], marks, screen.get("ms"))


def to_regions(doc):
    """A document as a version 1 screen's regions: its windows and marks, and each cell left as
    drawn (value, keep, cursor) a `label_keep` region (with `"from": "cell"`)."""
    check(doc)
    out = []
    for w in doc["windows"]:
        out.append(R.region(w["rect"], w["role"], w["framed"], w["confidence"], w["source"], **w.get("more", {})))
    for m in doc.get("marks", []):
        out.append(R.region(m["rect"], m["cls"], m["framed"], m["confidence"], m["source"], **m.get("more", {})))
    for w in doc["windows"]:
        for r in w.get("rows", []):
            for c in r["cells"]:
                if c["role"] not in TRANSLATED:
                    out.append(R.region(R.clipped(c["rect"], doc["size"]) or c["rect"], "label_keep", False,
                                        w["confidence"], w["source"], **{"from": "cell"}))
    return R.screen(doc["size"], out, doc["source"], doc.get("ms"))


def cells(doc, roles=CELL_ROLES):
    """Every cell of the document with these roles: [(window, row index, cell)]."""
    return [(w, k, c) for w in doc["windows"] for k, r in enumerate(w.get("rows", [])) for c in r["cells"]
            if c["role"] in roles]


def scaled(doc, by, size=None):
    """The document with every rectangle and measure multiplied by `by` (a model's answer about an
    enlarged image back to the frame's pixels: by = 1 / the enlargement), clipped to `size`."""
    size = list(size or doc["size"])

    def r(rect):
        x0, y0, x1, y1 = (float(v) * by for v in rect)
        return [round(max(0.0, min(size[0], x0)), 2), round(max(0.0, min(size[1], y0)), 2),
                round(max(0.0, min(size[0], x1)), 2), round(max(0.0, min(size[1], y1)), 2)]
    out = json.loads(json.dumps(doc))
    out["size"] = [int(v) for v in size]
    for w in out["windows"]:
        w["rect"] = r(w["rect"])
        w["text"] = [r(p) for p in w.get("text", [])] if "text" in w else None
        if w["text"] is None:
            del w["text"]
        for row_ in w.get("rows", []):
            row_["rect"] = r(row_["rect"])
            for c in row_["cells"]:
                c["rect"] = r(c["rect"])
        s = w.get("style")
        if s:
            for k in ("font-size", "line-height"):
                if k in s:
                    s[k] = round(s[k] * by, 2)
            if "padding" in s:
                s["padding"] = [round(v * by, 2) for v in s["padding"]]
            if "columns" in s:
                s["columns"] = [round(v * by, 2) for v in s["columns"]]
    for m in out.get("marks", []):
        m["rect"] = r(m["rect"])
    for l in out.get("latin", []):
        l["rect"] = r(l["rect"])
    return out


# ---- the markup ------------------------------------------------------------------------------------

def _num(v):
    v = float(v)
    return str(int(v)) if v == int(v) else f"{v:g}"


def _rect_attr(r):
    return " ".join(_num(v) for v in r)


def style_text(s):
    """A style as CSS: `font-size: 8px; line-height: 12px; padding: 6px 8px 6px 8px; ...`."""
    out = []
    for k in STYLE:
        if k not in s:
            continue
        v = s[k]
        if k in ("font-size", "line-height"):
            out.append(f"{k}: {_num(v)}px")
        elif k in ("padding", "columns"):
            out.append(f"{k}: " + " ".join(f"{_num(x)}px" for x in v))
        else:
            out.append(f"{k}: {v}")
    return "; ".join(out)


def style_from_text(text):
    s = {}
    for part in (text or "").split(";"):
        if ":" not in part:
            continue
        k, v = (x.strip() for x in part.split(":", 1))
        if k not in STYLE:
            raise ValueError(f"unknown style property {k!r} (the properties: {', '.join(STYLE)})")
        if k == "text-align":
            s[k] = v
            continue
        nums = [float(x[:-2] if x.endswith("px") else x) for x in v.split()]
        nums = [int(x) if x == int(x) else x for x in nums]
        if k in ("font-size", "line-height"):
            if len(nums) != 1:
                raise ValueError(f"{k} is one number: {v!r}")
            s[k] = nums[0]
        elif k == "padding":  # CSS's shorthands: 1, 2, 3 or 4 numbers
            n = {1: [0, 0, 0, 0], 2: [0, 1, 0, 1], 3: [0, 1, 2, 1], 4: [0, 1, 2, 3]}.get(len(nums))
            if n is None:
                raise ValueError(f"padding takes 1 to 4 numbers: {v!r}")
            s[k] = [nums[i] for i in n]
        else:
            s[k] = nums
    return s


def _attrs(pairs):
    out = []
    for k, v in pairs:
        if v is True:
            out.append(f" {k}")
        elif v is not None and v is not False:
            out.append(f' {k}="{_html.escape(str(v), quote=True)}"')
    return "".join(out)


def html(doc, indent="  "):
    """The document's markup (its normal form: `parse(html(doc)) == doc`)."""
    check(doc)
    src = doc["source"]

    def extra(x):
        return [("confidence", _num(x["confidence"]) if x["confidence"] != 1 else None),
                ("source", x["source"] if x["source"] != src else None),
                ("data-more", json.dumps(x["more"], ensure_ascii=False, sort_keys=True) if x.get("more") else None)]
    lines = [f"<screen{_attrs([('width', doc['size'][0]), ('height', doc['size'][1]), ('source', src), ('ms', _num(doc['ms']) if 'ms' in doc else None)])}>"]
    for w in doc["windows"]:
        attrs = [("id", w["id"]), ("class", w["role"]), ("rect", _rect_attr(w["rect"])), ("framed", w["framed"]),
                 ("for", w.get("for")), ("of", w.get("of")), *extra(w),
                 ("style", style_text(w["style"]) if w.get("style") else None)]
        inside = [f"{indent}<p rect=\"{_rect_attr(p)}\">{PLACEHOLDER}</p>" for p in w.get("text", [])]
        for r in w.get("rows", []):
            tds = "".join(f'<td class="{c["role"]}" rect="{_rect_attr(c["rect"])}">'
                          f'{PLACEHOLDER if c["role"] in TRANSLATED or c["role"] == "value" else ""}</td>' for c in r["cells"])
            inside.append(f'{indent}<tr rect="{_rect_attr(r["rect"])}">{tds}</tr>')
        if inside:
            lines += [f"<window{_attrs(attrs)}>", *inside, "</window>"]
        else:
            lines.append(f"<window{_attrs(attrs)}></window>")
    for m in doc.get("marks", []):
        lines.append(f"<mark{_attrs([('class', m['cls']), ('rect', _rect_attr(m['rect'])), ('framed', m['framed']), *extra(m)])}></mark>")
    for l in doc.get("latin", []):
        lines.append(f"<latin{_attrs([('class', l['cls']), ('rect', _rect_attr(l['rect']))])}></latin>")
    lines.append("</screen>")
    return "\n".join(lines)


class _Reader(HTMLParser):
    """The markup's elements in order, nested as screen > window > p | tr > td, and mark. An element
    opened where it cannot be closes what must be closed first (a <tr> after a <tr>, a <window>
    inside a <window>), as HTML's own parser does for <tr> and <td>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.screen, self.window, self.row = None, None, None
        self.windows, self.marks, self.latin, self.notes = [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = {k: (True if v is None else v) for k, v in attrs}
        if tag == "screen":
            self.screen = a
        elif tag == "window":
            self.window, self.row = {"attrs": a, "text": [], "rows": []}, None
            self.windows.append(self.window)
        elif tag == "p" and self.window is not None:
            self.window["text"].append(a)
        elif tag == "tr" and self.window is not None:
            self.row = {"attrs": a, "cells": []}
            self.window["rows"].append(self.row)
        elif tag == "td" and self.row is not None:
            self.row["cells"].append(a)
        elif tag == "mark":
            self.marks.append(a)
        elif tag == "latin":
            self.latin.append(a)
        elif tag not in ("td", "p", "tr", "br", "span", "table", "tbody"):
            self.notes.append(f"<{tag}> ignored")

    def handle_endtag(self, tag):
        if tag == "window":
            self.window, self.row = None, None
        elif tag == "tr":
            self.row = None


def _parse_rect(v):
    nums = [float(x) for x in re.split(r"[\s,]+", str(v).strip().strip("[]")) if x]
    if len(nums) != 4:
        raise ValueError(f"a rect is four numbers: {v!r}")
    return [int(x) if x == int(x) else x for x in nums]


def parse(text, strict=True, scale=1.0, size=None, source=None):
    """A document from its markup. `strict` (the code's own markup): anything outside the format
    raises ValueError. Not strict (a model's answer): what cannot be read is dropped and said in
    `notes` (the second value returned): a rectangle not given or empty, a role not known (a
    window's taken as a panel, a cell's as text), an element outside its parent; rectangles are
    clipped to the frame and rounded to its pixels, `scale` multiplies them (a model's enlarged
    image), ids are given to
    windows that have none, and links to no window are dropped. Returns the document when
    strict, else (document, notes)."""
    m = re.search(r"<screen\b.*?(</screen>|$)", text, re.S | re.I)
    if m is None:
        if strict:
            raise ValueError("no <screen> element")
        m = re.search(r".*", text, re.S)
    p = _Reader()
    p.feed(m.group(0))
    p.close()
    notes = list(p.notes)
    sa = p.screen or {}
    try:
        width, height = int(float(sa["width"])), int(float(sa["height"]))
    except (KeyError, ValueError):
        if strict or size is None:
            raise ValueError("<screen> has a width and a height")
        width, height = int(size[0]), int(size[1])
    if size is not None:
        width, height = int(size[0]), int(size[1])
    src = source or sa.get("source") or ("model" if not strict else None)
    if not src:
        raise ValueError("<screen> names its source")
    frame = (width, height)

    def rect_of(a, what):
        if "rect" not in a:
            raise ValueError(f"{what} has no rect")
        r = [v * scale for v in _parse_rect(a["rect"])]
        if not strict:  # on the frame's pixel grid, within the frame
            r = [max(0, min(width, r[0])), max(0, min(height, r[1])), max(0, min(width, r[2])), max(0, min(height, r[3]))]
            r = [int(round(v)) for v in r]
        _rect(r, what, frame)
        return r

    def soft(fn, what):
        try:
            return fn()
        except ValueError as e:
            if strict:
                raise
            notes.append(f"{what} dropped: {e}")
            return None

    def common(a, what):
        out = {"framed": bool(a.get("framed")) if a.get("framed") not in ("false", "0") else False,
               "confidence": float(a.get("confidence", 1)), "source": a.get("source") or src}
        out["confidence"] = int(out["confidence"]) if out["confidence"] == int(out["confidence"]) else out["confidence"]
        if a.get("data-more"):
            out["more"] = json.loads(a["data-more"])
        return out
    windows, ids = [], set()
    for k, w in enumerate(p.windows):
        a = w["attrs"]
        what = f"window {a.get('id') or k + 1}"
        role = a.get("class")
        if role not in ROLES:
            if strict:
                raise ValueError(f"{what}: unknown role {role!r}")
            notes.append(f"{what}: role {role!r} read as panel")
            role = "panel"
        rect = soft(lambda: rect_of(a, what), what)
        if rect is None:
            continue
        wid = a.get("id") if isinstance(a.get("id"), str) and re.fullmatch(r"[A-Za-z][\w-]*", a.get("id") or "") else None
        if wid is None or wid in ids:
            if strict:
                raise ValueError(f"{what}: an id of its own")
            wid = next(f"w{n}" for n in range(len(windows) + 1, 10 ** 6) if f"w{n}" not in ids)
        ids.add(wid)
        out = {"id": wid, "role": role, "rect": rect, **common(a, what)}
        text = [t for t in (soft(lambda t=t: rect_of(t, f"{what}'s paragraph"), f"{what}'s paragraph") for t in w["text"]) if t]
        rows = []
        for j, r in enumerate(w["rows"]):
            rr = soft(lambda r=r: rect_of(r["attrs"], f"{what}'s row {j}"), f"{what}'s row {j}")
            if rr is None:
                continue
            if not _centre_in(rr, rect):
                if strict:
                    raise ValueError(f"{what}'s row {j}: outside its window")
                notes.append(f"{what}'s row {j} dropped: outside its window")
                continue
            cs = []
            for c in r["cells"]:
                cr = soft(lambda c=c: rect_of(c, f"{what}'s row {j}'s cell"), f"{what}'s row {j}'s cell")
                if cr is None:
                    continue
                role_c = c.get("class")
                if role_c not in CELL_ROLES:
                    if strict:
                        raise ValueError(f"{what}: a cell's unknown role {role_c!r}")
                    notes.append(f"{what}: a cell's role {role_c!r} read as text")
                    role_c = "text"
                if not _centre_in(cr, rr):
                    if strict:
                        raise ValueError(f"{what}'s row {j}: a cell outside its row")
                    rr = [min(rr[0], cr[0]), min(rr[1], cr[1]), max(rr[2], cr[2]), max(rr[3], cr[3])]
                    notes.append(f"{what}'s row {j} grown to hold its cell")
                cs.append({"rect": cr, "role": role_c})
            if not cs:
                if strict:
                    raise ValueError(f"{what}'s row {j} holds no cell")
                cs = [{"rect": rr, "role": "text"}]
                notes.append(f"{what}'s row {j}: no cell, read as one text cell")
            rows.append({"rect": rr, "cells": cs})
        if text and rows:
            if strict:
                raise ValueError(f"{what}: running text or rows, not both")
            notes.append(f"{what}: both text and rows, the text dropped")
            text = []
        if text:
            out["text"] = text
        if rows:
            out["rows"] = rows
        if a.get("style"):
            st = soft(lambda: style_from_text(a["style"]), f"{what}'s style")
            if st:
                out["style"] = st
        for link in LINKS:
            if isinstance(a.get(link), str):
                out[link] = a[link]
        windows.append(out)
    for w in windows:
        for link in LINKS:
            if link in w and (w[link] not in ids or w[link] == w["id"] or (link == "for" and w["role"] != "name_plate")):
                if strict:
                    raise ValueError(f"window {w['id']}: {link} names no window it may name: {w[link]!r}")
                notes.append(f"window {w['id']}: {link}={w[link]!r} dropped")
                del w[link]
    marks = []
    for a in p.marks:
        cls = a.get("class")
        if cls not in MARKS:
            if strict:
                raise ValueError(f"a mark of unknown class {cls!r}")
            notes.append(f"a mark of class {cls!r} dropped")
            continue
        r = soft(lambda a=a: rect_of(a, "a mark"), "a mark")
        if r is not None:
            marks.append({"cls": cls, "rect": r, **common(a, "a mark")})
    latin = []
    for a in p.latin:
        cls = a.get("class")
        if cls not in LATIN:
            if strict:
                raise ValueError(f"a latin place of unknown class {cls!r}")
            notes.append(f"a latin place of class {cls!r} dropped")
            continue
        r = soft(lambda a=a: rect_of(a, "a latin place"), "a latin place")
        if r is not None:
            latin.append({"cls": cls, "rect": r})
    doc = {"version": VERSION, "size": [width, height], "source": src, "windows": windows, "marks": marks}
    if latin:
        doc["latin"] = latin
    if "ms" in sa:
        doc["ms"] = float(sa["ms"])
    if strict:
        return check(doc)
    try:
        check(doc)
    except ValueError as e:  # a loop of `of`, or a paragraph outside: the links go
        for w in windows:
            w.pop("of", None)
            w["text"] = [t for t in w.get("text", []) if _centre_in(t, w["rect"])] or None
            if w["text"] is None:
                del w["text"]
        notes.append(f"repaired: {e}")
        check(doc)
    return doc, notes


# ---- what the code measures (not asked of a model) ------------------------------------------------

SHORTEST_STEP = 0.8   # of a glyph's height: a step between two lines' tops shorter than this is no pitch


def _rows_of(boxes):
    """Boxes (x, y, w, h) bunched into rows: a box on the row whose middle band it overlaps."""
    rows = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3] / 2, b[0])):
        mid = b[1] + b[3] / 2
        for r in rows:
            if r["y0"] - 1 <= mid <= r["y1"] + 1:
                r["boxes"].append(b)
                r["y0"], r["y1"] = min(r["y0"], b[1]), max(r["y1"], b[1] + b[3])
                break
        else:
            rows.append({"y0": b[1], "y1": b[1] + b[3], "boxes": [b]})
    return sorted(rows, key=lambda r: r["y0"])


def _median(v):
    v = sorted(v)
    return (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2 if v else None


def measure(window_, lines, size=None):
    """The style of a window measured on what was read in it (never asked of a model): `lines`
    are the lines read on the frame, [{"box": (x, y, w, h), "glyph": glyph height}], as the
    writer reads the original (the reading's boxes; `glyph` from erase-and-write's
    style.glyph_height, the box's height when missing); those whose middle lies in the window
    count. A window's rows (a model's structure) tell which lines make one item; every number
    comes from the lines.

    - font-size: the glyphs' height, the median over the lines (the writer's own measure);
    - line-height: the step from one row's top to the next, the commonest (steps within two
      pixels bunched; of two as common the shorter: a gap between two groups is no pitch; a step
      shorter than SHORTEST_STEP glyphs is none, lines read over each other):
      the window's rows when it has them (an item drawn on two lines is one row: its first
      line's top), else the lines bunched by their middle; only with two rows or more;
    - padding: from the window's rectangle to the lines' extent (top right bottom left);
    - text-align: left when the rows start at one column (within half a glyph), else center when
      their middles line up, right when their ends do; one row: center when its middle is the
      window's and it starts past a quarter of the window (the hook's rule, regions.windows_for),
      else left;
    - columns: the starts of the columns, the lines' left edges bunched within half a glyph, on
      two rows or more; only when there are two or more.
    Returns {} when no line lies in the window."""
    rect = window_["rect"]
    mine = [l for l in lines if R.centre_in(l["box"], rect)]
    if not mine:
        return {}
    boxes = [tuple(float(v) for v in l["box"]) for l in mine]
    glyph = _median([float(l.get("glyph") or l["box"][3]) for l in mine])
    style = {"font-size": round(glyph, 1)}
    rows = _rows_of(boxes)
    tops = sorted(min(b[1] for b in boxes if R.centre_in(b, r["rect"]))
                  for r in window_.get("rows", []) if any(R.centre_in(b, r["rect"]) for b in boxes))
    if len(tops) < 2:
        tops = [r["y0"] for r in rows]
    # A step shorter than most of a glyph is no pitch: two lines read over each other, or one read
    # twice (a speech balloon measured 5 pixels for 8-pixel glyphs).
    steps = sorted(b - a for a, b in zip(tops, tops[1:]) if b - a >= max(1.0, SHORTEST_STEP * glyph))
    if steps:  # the commonest step (within 2 pixels), the shorter of two as common
        bunches = []
        for v in steps:
            if bunches and v - bunches[-1][0] <= 2:
                bunches[-1].append(v)
            else:
                bunches.append([v])
        style["line-height"] = round(_median(max(bunches, key=len)), 1)
    lx0, ly0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    lx1, ly1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    style["padding"] = [round(v, 1) for v in (ly0 - rect[1], rect[2] - lx1, rect[3] - ly1, lx0 - rect[0])]
    tol = max(3.0, glyph / 2)
    lefts = [min(b[0] for b in r["boxes"]) for r in rows]
    rights = [max(b[0] + b[2] for b in r["boxes"]) for r in rows]
    mids = [(a + b) / 2 for a, b in zip(lefts, rights)]
    if len(rows) >= 2:
        align = "left" if max(lefts) - min(lefts) <= tol else "center" if max(mids) - min(mids) <= tol else \
            "right" if max(rights) - min(rights) <= tol else "left"
    else:
        align = "center" if abs(mids[0] - (rect[0] + rect[2]) / 2) <= tol and lefts[0] - rect[0] > 0.25 * (rect[2] - rect[0]) \
            else "left"
    style["text-align"] = align
    groups = []
    for x in sorted(b[0] for b in boxes):
        if groups and x - groups[-1][-1] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    cols = [round(min(g), 1) for g in groups if len(g) >= 2]
    if len(cols) >= 2:
        style["columns"] = cols
    return style
