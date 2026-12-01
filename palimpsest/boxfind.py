# SPDX-License-Identifier: AGPL-3.0-only
"""Boxes on a game's screens found from the image alone (frames, plates, bands), and layouts
learnt from them: a window is a box found at the same place on several screens, its slots the
zones of it its text is in, read as a style sheet would (padding, alignment, indent, a cursor's
column, glyph height, line pitch, the lines that fit). Text in no box gets a virtual window: the
extent of its lines over every screen it is on, symmetric about their middle when centred.

A box is a rectangle edged on its four sides: along each side the colour changes across the
edge, and on one side of it the colour holds along the edge. The screen's own border counts as
an edge, so a band from side to side is a box. Text strokes are too short to make one.
"""
from collections import Counter, defaultdict

import numpy as np

EDGE = 60       # colour change across an edge (summed over the channels)
FLAT = 12       # colour change along it that still counts as one colour
H_MIN = 16      # shortest top or bottom edge, pixels
V_MIN = 0.7     # share of a box's height its left and right edges must cover
GAP = 0.4       # an edge broken by a label over it (a name on a frame) is joined across this share
SAME = 2        # pixels two boxes' sides may differ by to be one box
SEEN = 3        # screens a box must be found on to be kept
BROKEN = 0.8    # share of the longer edge a shorter one covers to stand for it (a broken edge)


def runs(mask, least):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= least]


def edges(img):
    """Boundary maps: hb[y, x] between rows y-1 and y, vb[y, x] between columns x-1 and x, each
    where the colour changes across and holds along on at least one side."""
    d = lambda a, b: np.abs(a - b).sum(-1)
    across_h = d(img[1:], img[:-1]) > EDGE
    hold_up = np.zeros_like(across_h); hold_dn = np.zeros_like(across_h)
    hold_up[:, :-1] = d(img[:-1, 1:], img[:-1, :-1]) <= FLAT
    hold_dn[:, :-1] = d(img[1:, 1:], img[1:, :-1]) <= FLAT
    hb = np.zeros(img.shape[:2], bool); hb[1:] = across_h & (hold_up | hold_dn)
    across_v = d(img[:, 1:], img[:, :-1]) > EDGE
    hold_l = np.zeros_like(across_v); hold_r = np.zeros_like(across_v)
    hold_l[:-1] = d(img[1:, :-1], img[:-1, :-1]) <= FLAT
    hold_r[:-1] = d(img[1:, 1:], img[:-1, 1:]) <= FLAT
    vb = np.zeros(img.shape[:2], bool); vb[:, 1:] = across_v & (hold_l | hold_r)
    return hb, vb


def segments(hb):
    """Horizontal edges (y, x0, x1), pieces of one edge broken by a label joined."""
    out = []
    for y in range(hb.shape[0]):
        rs = runs(hb[y], 4)
        joined = []
        for a, b in rs:
            if joined and a - joined[-1][1] <= GAP * (b - joined[-1][0]):
                joined[-1] = (joined[-1][0], b)
            else:
                joined.append((a, b))
        out += [(y, a, b) for a, b in joined if b - a >= H_MIN]
    return out


def boxes(img):
    """Rectangles (x0, y0, x1, y1), edges at their outer pixels, found on one screen. The
    screen's own edges count as edges: a band across the screen (a dialogue box from side to
    side, black at the bottom) is a box."""
    H0, W0 = img.shape[:2]
    img = np.pad(img, ((1, 1), (1, 1), (0, 0)), constant_values=-300)
    H, W = img.shape[:2]
    hb, vb = edges(img)
    segs = segments(hb)
    found = []
    for i, (yt, a0, a1) in enumerate(segs):
        for yb, b0, b1 in segs[i + 1:]:
            if yb - yt < 7:
                continue
            # The same extent, or one edge longer than the other (a plate sitting on a window
            # shares its bottom edge with the window's top): the box takes the shorter one's.
            side = lambda x: vb[yt:yb, max(0, x - 1):x + 2].any(1).mean()
            if abs(a0 - b0) <= SAME and abs(a1 - b1) <= SAME:
                x0, x1 = min(a0, b0), max(a1, b1)
            elif b0 <= a0 + SAME and b1 >= a1 - SAME or a0 <= b0 + SAME and a1 >= b1 - SAME:
                x0, x1 = max(a0, b0), min(a1, b1)
                # Or out to the nearest sides within the longer one, when the shorter covers most
                # of it and has no side there: an edge broken where the scene behind a
                # translucent box matches its frame.
                l0, l1 = min(a0, b0), max(a1, b1)
                if (x1 - x0) >= BROKEN * (l1 - l0):
                    if side(x0) < V_MIN:
                        x0 = next((x for x in range(x0 - 1, l0 - 1, -1) if side(x) >= V_MIN), x0)
                    if side(x1) < V_MIN:
                        x1 = next((x for x in range(x1 + 1, l1 + 1) if side(x) >= V_MIN), x1)
            else:
                continue
            if x1 - x0 < H_MIN or (x1 - x0) * (yb - yt) >= 0.6 * W * H:
                continue  # too narrow, or most of the screen (the scene, not a box on it)
            if side(x0) < V_MIN or side(x1) < V_MIN:
                continue
            # Two boxes stacked make a third around both: an edge right across its inside.
            across = hb[yt + 3:yb - 2, x0:x1].mean(1) if yb - yt > 6 else np.zeros(0)
            if len(across) and across.max() >= 0.75:
                continue
            found.append((max(0, x0 - 1), max(0, yt - 1), min(W0, x1 - 1), min(H0, yb - 1)))
    # One edge pair seen at a frame's several lines: keep the innermost of boxes a few pixels apart.
    found.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    kept = []
    for r in found:
        if not any(all(abs(r[k] - q[k]) <= 4 for k in range(4)) for q in kept):
            kept.append(r)
    return kept


def frame_path(folder, screen):
    for p in (folder / screen / "frame.png", folder / f"{screen}.png"):
        if p.exists():
            return p
    return None


def cluster(per_screen, seen=SEEN):
    """Boxes found at the same place (sides within SAME) on several screens: (box, screens)."""
    groups = []
    for s, rs in per_screen.items():
        for r in rs:
            g = next((g for g in groups if all(abs(r[k] - g["box"][k]) <= SAME for k in range(4))), None)
            if g is None:
                groups.append({"box": r, "all": [r], "screens": [s]})
            else:
                g["all"].append(r); g["screens"].append(s)
                g["box"] = tuple(int(np.median([q[k] for q in g["all"]])) for k in range(4))
    return [g for g in groups if len(set(g["screens"])) >= seen]


def inside(line, box, legend=True):
    x, y, w, h = line
    cx, cy = x + w / 2, y + h / 2
    if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
        return "in"
    if legend and box[0] <= cx <= box[2] and abs(cy - box[1]) <= h / 2 + 1:
        return "legend"  # a label drawn over the top edge (a name on a frame)
    return None


def describe(box, rows):
    """The box's text as a style sheet would put it, from its lines on each screen: rows is
    {screen: [(x, y, w, h), ...]} of lines inside it."""
    x0, y0, x1, y1 = box
    lines = [l for ls in rows.values() for l in ls]
    if not lines:
        return {"lines_seen": 0}
    glyph = int(np.median([l[3] for l in lines]))
    pitches = []
    for ls in rows.values():
        ys = sorted({l[1] for l in ls})
        pitches += [b - a for a, b in zip(ys, ys[1:]) if b - a > 0.6 * glyph]
    pitch = int(np.median(pitches)) if pitches else None
    left = Counter(l[0] - x0 for l in lines)
    right = [x1 - (l[0] + l[2]) for l in lines]
    top = min(l[1] for l in lines) - y0
    # The text's own left column: the most used start, OCR's pixel of jitter allowed.
    l0 = max(left, key=lambda g: sum(c for h, c in left.items() if abs(h - g) <= 1))
    near = lambda g, at: abs(g - at) <= 2
    at_left = sum(c for g, c in left.items() if near(g, l0))
    # One glyph further: a line indented by a character (a hanging indent, an opening bracket).
    indent = sum(c for g, c in left.items() if near(g, l0 + glyph) or near(g, l0 + glyph + 1))
    # A little to the left of it, on two screens at least: a cursor's column, or the first line of
    # a speech hanging out (one line a little to the left on one screen is a stray start).
    cursor = sorted({g for g in left if 4 <= l0 - g <= 20})
    if sum(any(l[0] - x0 in cursor for l in ls) for ls in rows.values()) < 2:
        cursor = []
    on_cursor = sum(left[g] for g in cursor)
    centred = sum(abs((l[0] - x0) - (x1 - l[0] - l[2])) <= 3 for l in lines)
    ws = [l[2] for l in lines]
    distinct = 1 if max(ws) - min(ws) <= 6 else 2  # texts of different widths (OCR's jitter aside)
    if distinct <= 1:
        align = "unsure (one text)"
    elif centred >= 0.7 * len(lines):
        align = "center"  # texts of different widths, equal margins: whatever their starts
    elif at_left + indent + on_cursor >= 0.8 * len(lines) and at_left >= 0.5 * len(lines):
        align = "left" + (", indent %d" % glyph if indent else "") + (", cursor column" if on_cursor else "")
    else:
        align = "mixed"
    pad = l0 if align.startswith("left") else min(left)
    room_w = (x1 - x0) - 2 * max(1, min(pad, top + 2))
    # Lines that fit: from the first line's top, at the pitch, down to the box's bottom less the
    # smallest gap any line left under it; never fewer than a screen showed.
    bottom = max(0, min(y1 - (l[1] + l[3]) for l in lines))
    most = max(len({round(l[1] / max(1, glyph * 0.6)) for l in ls}) for ls in rows.values())
    room_lines = 1 + int(((y1 - y0) - max(0, top) - bottom - glyph) // pitch) if pitch else 1
    room_lines = max(room_lines, most)
    return {"lines_seen": len(lines), "screens": len(rows), "align": align, "at_left": at_left, "indented": indent,
            "on_cursor": on_cursor, "centred": centred, "padding_left": pad,
            "padding_top": top, "glyph": glyph, "pitch": pitch, "room_width": room_w,
            "room_lines": max(1, room_lines), "left_gaps": dict(left.most_common(5)),
            "right_gap_min": min(right), "cursor_gaps": cursor}




def sides(frame, box, share=0.7, slack=1):
    """A box's four sides on this frame, {"top", "bottom", "left", "right"}: True when the colour
    changes across the edge over `share` of its length, within `slack` pixels of where it was
    found, False when it does not, None for a side on the screen's border (nothing to see)."""
    img = np.asarray(frame).astype(np.int16)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    d = lambda a, b: np.abs(a - b).sum(-1) > EDGE

    def row(y):
        if y <= 0 or y >= H:
            return None
        best = 0.0
        for k in range(-slack, slack + 1):
            yy = y + k
            if 0 < yy < H:
                best = max(best, d(img[yy, x0:x1], img[yy - 1, x0:x1]).mean() if x1 > x0 else 0)
        return bool(best >= share)

    def col(x):
        if x <= 0 or x >= W:
            return None
        best = 0.0
        for k in range(-slack, slack + 1):
            xx = x + k
            if 0 < xx < W:
                best = max(best, d(img[y0:y1, xx], img[y0:y1, xx - 1]).mean() if y1 > y0 else 0)
        return bool(best >= share)

    return {"top": row(y0), "bottom": row(y1), "left": col(x0), "right": col(x1)}


def shown(frame, box, share=0.7, slack=1):
    """Whether a box is drawn on this frame: along each of its four sides (a side on the screen's
    border counts) the colour changes across the edge over `share` of its length, within `slack`
    pixels of where it was found."""
    return all(v is not False for v in sides(frame, box, share, slack).values())


def glimpsed(frame, box, share=0.7, slack=1):
    """Whether one side at least of a box is seen on this frame (a side on the screen's border
    says nothing): a see-through box over a scene shows where the scene behind lets it."""
    return any(v is True for v in sides(frame, box, share, slack).values())


def _rows(ls, glyph):
    """A screen's lines in a zone, one entry per row (top to bottom): [(y, [lines])]."""
    out = []
    for l in sorted(ls, key=lambda l: l[1]):
        if out and abs(l[1] - out[-1][0]) <= 0.5 * glyph:
            out[-1][1].append(l)
        else:
            out.append((l[1], [l]))
    return out


def anchor(rows, glyph):
    """The edge a stack of rows keeps as their count changes: "top" when the first row stays put
    over screens with different counts, "bottom" when the last does, None when the count never
    changes or neither stays."""
    seen = [_rows(ls, glyph) for ls in rows.values()]
    seen = [r for r in seen if r]
    if len({len(r) for r in seen}) < 2:
        return None
    firsts, lasts = [r[0][0] for r in seen], [r[-1][0] for r in seen]
    top, bottom = max(firsts) - min(firsts) <= 3, max(lasts) - min(lasts) <= 3
    return "top" if top and not bottom else "bottom" if bottom and not top else None


def slot_of(name, zone, rows, role="text"):
    """A slot from the lines seen in a zone (x0, y0, x1, y1) over several screens (`rows`,
    {screen: [(x, y, w, h)]}): its room inside the padding, its alignment, the rows it holds at
    its line pitch (its anchors), an indent or a cursor's column when there is one."""
    d = describe(zone, rows)
    x0, y0, x1, y1 = zone
    glyph, pitch = d["glyph"], d["pitch"] or d["glyph"] + 2
    lines = [l for ls in rows.values() for l in ls]
    left_gaps = [l[0] - x0 for l in lines]
    right_gaps = [x1 - (l[0] + l[2]) for l in lines]
    if d["align"] == "center":
        align, by = "center", "play"
        m = max(1, min(min(left_gaps), min(right_gaps)))
        rx0, rx1 = x0 + m, x1 - m
    elif role == "tag" and not d["align"].startswith("left") or d["align"].startswith("unsure") and \
            sum(abs(a - b) <= 3 for a, b in zip(left_gaps, right_gaps)) >= 0.7 * len(lines):
        # One name says nothing; a plate's is centred, and so is one text always seen with equal
        # margins (a name set on its window's frame).
        align, by = "center", "unsure"
        m = max(1, min(min(left_gaps), min(right_gaps)))
        rx0, rx1 = x0 + m, x1 - m
    else:
        align, by = "left", "play" if d["align"].startswith("left") else "unsure"
        pad = max(1, min(d["padding_left"], (x1 - x0) // 3))
        rx0, rx1 = x0 + pad, x1 - max(1, min(pad, min(right_gaps)))
    # The room covers every ink seen in it (a cursor left of the text's column included).
    rx0, rx1 = min(rx0, min(l[0] for l in lines) - 1), max(rx1, max(l[0] + l[2] for l in lines) + 1)
    firsts = sorted(min(l[1] for l in ls) for ls in rows.values())
    first = firsts[len(firsts) // 2]
    ry0 = first - 1  # the usual first row, not a stray line read higher
    ry1 = max(y1 - 1, max(l[1] + l[3] for l in lines) + 1)
    n = d["room_lines"]
    mid = (rx0 + rx1) / 2
    col = x0 + d["padding_left"] if align == "left" else mid
    slot = {"name": name, "role": role, "rect": [int(rx0), int(ry0), int(rx1), int(ry1)], "align": align,
            "align_by": by, "lines": n, "by": "middle" if align == "center" else "start",
            "anchors": [[col, first + k * pitch, glyph] for k in range(n)],
            "glyph": glyph, "pitch": pitch, "variants": [], "rect_by": "play", "rhythm": None}
    if not d["pitch"] and (n > 1 or y1 - y0 >= 2 * glyph + 2):
        # Room for several lines but never two seen at once: the game's pitch is not known, and a
        # guessed one would choose the font (Writer.paced); the glyphs' height chooses it.
        del slot["pitch"]
    if "indent" in d["align"]:
        slot["indent"] = glyph
    if "cursor" in d["align"]:
        slot["marker"] = d["padding_left"] - min(d["cursor_gaps"])
    a = anchor(rows, glyph)
    if a:
        slot["anchor"] = a
    # Lines may start one indent further, or at the cursor's column: anchors there too.
    for dx in ([slot["indent"]] if slot.get("indent") else []) + ([-slot["marker"]] if slot.get("marker") else []):
        slot["anchors"] += [[x + dx, y, h] for x, y, h in slot["anchors"][:n]]
    return slot


def _area(r):
    return (r[2] - r[0]) * (r[3] - r[1])


def _rect_box(rects):
    rects = list(rects)
    return [min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects)]


def _overlap(a, b):
    """The share of the smaller rectangle inside the other."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, min(_area(a), _area(b)))


def propose(frames, screens, seen=SEEN, propose_text=None, found=None):
    """Windows in pixels from a session's frames and, for each, its blocks (lists of OCR line
    boxes (x, y, w, h), those read as text). A box found on `seen` screens or more and holding
    text on as many is a window ("box": "found", its "frame" the box); a small box sitting on a
    bigger one's top (a name plate on a dialogue box) is its speaker slot; a box holding a
    centred row over others is a title slot over a text slot; a box beside the text inside it
    (a portrait) is left out of the text's zone. The lines in no box are given to
    `propose_text` (templates.propose, on those lines alone), and each window it proposes becomes
    a virtual one ("box": "virtual"): its frame the extent of its lines over the screens it is
    on, symmetric about their middle when they are centred.

    `found`, when given, is each screen's boxes already found (`boxes`), and a frame may then be
    None (a screen kept from an earlier session, its image not kept): there a box counts only
    where it was found."""
    per = {i: [tuple(b) for b in found[i]] if found is not None else boxes(np.asarray(f).astype(np.int16))
           for i, f in enumerate(frames)}
    kept = sorted(cluster(per, seen), key=lambda g: _area(g["box"]))
    for g in kept:
        g["on"], g["rows"] = set(g["screens"]), defaultdict(list)
    loose, drawn = [], {}

    def there(i, g):
        """Found on this screen, or drawn there though the stricter search missed it."""
        if i in g["on"]:
            return True
        if frames[i] is None:
            return False
        if (i, id(g)) not in drawn:
            drawn[(i, id(g))] = shown(frames[i], g["box"])
        return drawn[(i, id(g))]

    for i, blocks in enumerate(screens):
        rest = []
        for b in blocks:
            free = []
            for l in b:
                g = next((g for g in kept if inside(l, g["box"]) and there(i, g)), None)
                if g is None:
                    free.append(l)
                else:
                    g["rows"][i].append(tuple(l))
            if free:
                rest.append(free)
        loose.append(rest)
    texts = [g for g in kept if len(g["rows"]) >= seen]
    out, used = [], set()
    # Name plates: a box one row high sitting on (or over) another's top edge.
    plates = {}
    for p in texts:
        d = describe(p["box"], p["rows"])
        if d.get("room_lines", 1) > 1 or (p["box"][3] - p["box"][1]) > 2.5 * d["glyph"]:
            continue
        # The box under it: its top a few pixels below the plate's bottom (or the plate over its
        # edge), the plate at its left or over it.
        under = [g for g in texts if g is not p and _area(g["box"]) > _area(p["box"])
                 and -4 <= g["box"][1] - p["box"][3] <= 12 and g["box"][0] - 8 <= p["box"][0] < g["box"][2]
                 and (p["box"][2] - p["box"][0]) <= 0.4 * (g["box"][2] - g["box"][0])]
        if under:
            g = min(under, key=lambda g: (-len(g["rows"]), g["box"][1] - p["box"][3]))
            if id(g) not in plates or len(p["rows"]) > len(plates[id(g)]["rows"]):
                plates[id(g)] = p
    used = {id(p) for p in plates.values()}
    for k, g in enumerate(texts):
        if id(g) in used:
            continue
        x0, y0, x1, y1 = g["box"]
        # Boxes inside it beside its text (a portrait): the text's zone starts after them.
        lines = [l for ls in g["rows"].values() for l in ls]
        for q in kept:
            b = q["box"]
            if q is not g and b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1 and _area(b) < _area(g["box"]):
                if all(l[0] >= b[2] for l in lines):
                    x0 = max(x0, b[2])
        zone = (x0, y0, x1, y1)
        slots = []
        d = describe(zone, g["rows"])
        # A centred title row over a text: two slots.
        title_rows, body_rows, centred = {}, {}, 0
        for s, ls in g["rows"].items():
            rs = _rows(ls, d["glyph"])
            if len(rs) >= 2:
                t = rs[0][1]
                col = min(l[0] for _, r in rs[1:] for l in r)
                # Centred in the zone, or between the text's column and the box's far edge.
                mid = lambda l: l[0] + l[2] / 2
                if all(min(abs(mid(l) - (x0 + x1) / 2), abs(mid(l) - (col + x1) / 2)) <= 4 for l in t):
                    centred += 1
                title_rows[s], body_rows[s] = t, [l for _, r in rs[1:] for l in r]
        if centred >= max(seen, 0.7 * len(title_rows)) and len(title_rows) >= seen:
            ty = max(l[1] + l[3] for ls in title_rows.values() for l in ls) + 1
            title = slot_of("title", (x0, y0, x1, ty), title_rows)
            # Centred, as found: about the middle its lines share, as wide as the zone allows.
            m = float(np.median([l[0] + l[2] / 2 for ls in title_rows.values() for l in ls]))
            half = min(m - x0, x1 - m) - 1
            title.update(align="center", align_by="play", by="middle", rect=[int(m - half), title["rect"][1], int(m + half), title["rect"][3]],
                         anchors=[[m, a[1], a[2]] for a in title["anchors"]])
            title.pop("marker", None)
            slots.append(title)
            slots.append(slot_of("text", (x0, ty, x1, y1), body_rows))
        else:
            slots.append(slot_of("text", zone, g["rows"]))
        role = "text"
        p = plates.get(id(g))
        frame = list(g["box"])
        if p is not None:
            speaker = slot_of("speaker", p["box"], p["rows"], role="tag")  # outside the box: its own place
            for s in slots:  # the text starts under the plate
                if s["rect"][1] < speaker["rect"][3] and s["rect"][0] < speaker["rect"][2]:
                    s["rect"][1] = speaker["rect"][3] + 1
                    s["anchors"] = [a for a in s["anchors"] if a[1] >= s["rect"][1] - 2]
            slots.insert(0, speaker)
            role = "dialogue"
        elif len(slots) == 2:
            role = "panel"
        elif slots[0]["align"] == "center" and slots[0]["lines"] == 1:
            role = "caption"
        out.append({"name": f"{role}-{len(out)}", "role": role, "box": "found", "frame": frame, "z": 0,
                    "slots": slots, "seen": len(g["on"]), "auto": True, "cut": 0.0})
    if propose_text is not None:
        got = [w for w in propose_text(loose)["windows"] if w.get("auto")]
        # Proposals over the same place (an opening's centred lines cut into several cards) make
        # one virtual window: the extent of all their lines.
        merged = []
        for w in got:
            r = _rect_box(s["rect"] for s in w["slots"])
            m = next((m for m in merged if _overlap(m["box"], r) >= 0.3), None)
            if m is None:
                merged.append({"box": r, "windows": [w]})
            else:
                m["box"] = _rect_box([m["box"], r]); m["windows"].append(w)
        for m in merged:
            if len(m["windows"]) == 1:
                continue
            rows = defaultdict(list)
            r = m["box"]
            for i, blocks in enumerate(loose):
                for b in blocks:
                    for l in b:
                        if r[0] - 2 <= l[0] + l[2] / 2 <= r[2] + 2 and r[1] - 2 <= l[1] + l[3] / 2 <= r[3] + 2:
                            rows[i].append(tuple(l))
            # Centred: the lines' middles agree far better than their starts do.
            q = lambda xs: (lambda s: s[int(0.9 * (len(s) - 1))] - s[int(0.1 * (len(s) - 1))])(sorted(xs))
            ls = [l for v in rows.values() for l in v]
            centre = q([l[0] + l[2] / 2 for l in ls]) < 0.5 * q([l[0] for l in ls])
            w = dict(m["windows"][0], role="caption" if centre else m["windows"][0]["role"],
                     seen=max(x.get("seen", 0) for x in m["windows"]))
            w["slots"] = [{"name": "text", "role": "text", "rect": list(r), "align": "center" if centre else "left",
                           "align_by": "play"}]
            m["windows"] = [w]
        got = [m["windows"][0] for m in merged]
        for w in got:
            slots = []
            for s in w["slots"]:
                r = s["rect"]
                rows = defaultdict(list)
                for i, blocks in enumerate(loose):
                    for b in blocks:
                        for l in b:
                            cx, cy = l[0] + l[2] / 2, l[1] + l[3] / 2
                            if r[0] - 2 <= cx <= r[2] + 2 and r[1] - 2 <= cy <= r[3] + 2:
                                rows[i].append(tuple(l))
                if not rows:
                    slots.append(s)
                    continue
                ls = [l for v in rows.values() for l in v]
                ex0, ey0 = min(l[0] for l in ls), min(l[1] for l in ls)
                ex1, ey1 = max(l[0] + l[2] for l in ls), max(l[1] + l[3] for l in ls)
                if s.get("align") == "center":
                    mid = float(np.median([l[0] + l[2] / 2 for l in ls]))
                    half = max(mid - ex0, ex1 - mid)
                    ex0, ex1 = mid - half, mid + half
                zone = (int(ex0) - 2, ey0 - 2, int(round(ex1)) + 2, ey1 + 2)
                v = slot_of(s["name"], zone, rows, role=s.get("role", "text"))
                if s.get("align_by") == "unsure" or v["align_by"] == "unsure":
                    v["align"], v["align_by"] = s.get("align", v["align"]), s.get("align_by", "unsure")
                    if v["align"] == "center":
                        v["by"] = "middle"
                        v["anchors"] = [[(v["rect"][0] + v["rect"][2]) / 2, a[1], a[2]] for a in v["anchors"]]
                slots.append(v)
            rects = [s["rect"] for s in slots]
            frame = [min(r[0] for r in rects) - 2, min(r[1] for r in rects) - 2, max(r[2] for r in rects) + 2, max(r[3] for r in rects) + 2]
            if len(slots) == 1 and rows and plate_on(out, slots[0], frame, zone, rows):
                continue
            out.append({**w, "name": f"virtual-{len(out)}", "box": "virtual", "frame": frame, "slots": slots})
    return out


def plate_on(windows, slot, frame, zone, rows):
    """A name plate whose own box was not found (its edge lost against a scene of its colour): one
    row of text sitting on a found box's top, at its left, narrow beside it. It becomes that box's
    speaker slot, as a plate found is (`propose`); returns whether it did."""
    if (slot.get("lines") or 1) > 1 or (frame[3] - frame[1]) > 2.5 * (slot.get("glyph") or frame[3] - frame[1]):
        return False
    under = [g for g in windows if g.get("box") == "found" and not any(s.get("role") == "tag" for s in g["slots"])
             and -4 <= g["frame"][1] - frame[3] <= 12 and g["frame"][0] - 8 <= frame[0] < g["frame"][2]
             and (frame[2] - frame[0]) <= 0.4 * (g["frame"][2] - g["frame"][0])]
    if not under:
        return False
    g = min(under, key=lambda g: g["frame"][1] - frame[3])
    speaker = slot_of("speaker", zone, rows, role="tag")
    for s in g["slots"]:  # the text starts under the plate
        if s["rect"][1] < speaker["rect"][3] and s["rect"][0] < speaker["rect"][2]:
            s["rect"][1] = speaker["rect"][3] + 1
            s["anchors"] = [a for a in s["anchors"] if a[1] >= s["rect"][1] - 2]
    g["slots"].insert(0, speaker)
    g["role"] = "dialogue"
    g["name"] = "dialogue-" + g["name"].rsplit("-", 1)[-1]
    return True
