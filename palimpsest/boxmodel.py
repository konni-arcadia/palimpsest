# SPDX-License-Identifier: AGPL-3.0-only
"""One box model for every window a game draws: a **kind** of box per style,
found anywhere on screen by its look, each property learnt from play with a confidence.

A window of templates.json may carry a `model`:

    "model": {"look": {"top": {"run": [[r, g, b], ...], "fill": [r, g, b] | null}, "bottom": ..,
                       "left": .., "right": ..},
              "at": [320, 216],                      # the screen size its pixels are measured at
              "position": {"mode": "fixed" | "set" | "free", "confidence": 0.99, "by": "play",
                           "places": [[[x0, y0, x1, y1], screens], ...],   # shares of the screen
                           "x": {"fixed": false, "edge": "end", "value": 306, "confidence": 0.5},
                           "y": {...}},
              "size": {"width": {"fixed": false, "value": 280, "range": [121, 293], "confidence": 0.8},
                       "height": {...}},
              "portrait": {"sides": ["left", "right"], "optional": true, "confidence": 0.99,
                           "left": 26, "right": 28, "none": 22},
              "name": {"kind": "plate" | "first row" | "none", "optional": true, "confidence": 0.99},
              "text": {"pad_left": 16, "pad_top": 5}, "border": 1, "screens": 82}

- **Look**: each side of a box read as layers from 2 px outside its edge to 5 px inside, its
  solid lines merged (`run`) and the fill under them. Two boxes look alike when three sides or
  more have the same lines inward by tone (grey or of one hue, lighter or darker in the same
  order: a skin's gradient shades its frame by height) and the fill under the top edge agrees.
- **Kind**: boxes at the same place (a fixed window, whatever its fill) or alike (a box that
  moves keeps its frame) over the screens play kept.
- **Position**: "fixed" (one place on nine screens in ten), "set" (two to four places, each
  seen twice), "free"; per axis the edge or middle that stays put. **Size**: width and height,
  fixed or variable. **Portrait**: a picture against the box's left or right inner edge. **Name**:
  a plate on the top edge (boxfind's speaker slot) or the first row ("first row": two rows or
  more, the second opening with a bracket the first does not). **Text**: the padding from the
  edge or the portrait, in pixels (it holds when the box resizes).
- **Confidence**: (agreeing screens + 1) / (screens + 2).

A window whose position is fixed with a confidence of FAST or more (every window learnt before
this model: `default`) applies as before, at its place, with no search. Another (moving, or not
sure) is searched for on each screen (`locate`: boxfind.boxes, about 10 ms, the boxes that look
like it and have its size) and resolved at each box found (`resolve`): its slots moved there,
the text area placed against the box, beside the portrait found, under a name row.
"""
import colorsys
import json
from collections import Counter, defaultdict

import numpy as np

from palimpsest import boxfind

DEPTH = 5        # layers read inside a box's edge
OUT = 2          # and outside it
SOLID = 0.85     # share of a layer near its colour for it to be part of a drawn frame
LAYER_TOL = 30   # colour difference (largest channel) for two layers to be one line
SAME = 3         # pixels two boxes' sides may differ by to be at one place
SEEN = 3         # screens a kind must hold text on
BUSY = 40        # colour difference from the fill for a pixel to be drawn on it
FAST = 0.9       # a fixed window at least this sure applies at its place, with no search
PLACES = 40      # places a kind keeps (the windows learnt for any of them are of it)
OPEN = "「『（(\"'"


# ---- look ---------------------------------------------------------------------------------

def _mode(px):
    """The most common colour of pixels (n, 3), quantised by 8, and the share near it."""
    if not len(px):
        return None, 0.0
    q = (px // 8) * 8
    vals, counts = np.unique(q, axis=0, return_counts=True)
    top = vals[counts.argmax()] + 4
    near = np.abs(px - top).max(1) <= 16
    return tuple(int(v) for v in np.median(px[near], 0)) if near.any() else tuple(int(v) for v in top), float(near.mean())


def _far(a, b):
    return max(abs(u - v) for u, v in zip(a, b)) > LAYER_TOL


def look_of(frame, box):
    """A box's look as stored: per side its run of solid lines inward and its fill."""
    img = np.asarray(frame)
    x0, y0, x1, y1 = [int(v) for v in box]
    w, h = x1 - x0, y1 - y0
    xs = slice(x0 + int(0.2 * w), max(x0 + int(0.2 * w) + 1, x1 - int(0.2 * w)))
    # Sides read near their top: a window's gradient (FF6's skin darkens downward) holds over a
    # few rows, not over the whole side.
    top = y0 + max(3, int(0.15 * h))
    ys = slice(top, max(top + 1, min(y1 - 2, top + 10)))
    H, W = img.shape[:2]
    cy, cx = (lambda v: min(H - 1, max(0, v))), (lambda v: min(W - 1, max(0, v)))
    out = {}
    for side in ("top", "bottom", "left", "right"):
        layers = []
        for k in range(-OUT, DEPTH + 1):
            px = {"top": lambda: img[cy(y0 + k), xs], "bottom": lambda: img[cy(y1 - k), xs],
                  "left": lambda: img[ys, cx(x0 + k)], "right": lambda: img[ys, cx(x1 - k)]}[side]()
            layers.append(_mode(px.reshape(-1, 3).astype(int)))
        run, ends = [], []
        for i, (c, f) in enumerate(layers):
            if c is None or f < SOLID:
                if run:
                    break
                continue
            if run and not _far(run[-1], c):
                ends[-1] = i
                continue
            run.append(list(c))
            ends.append(i)
        c, f = layers[-1]
        fill = list(c) if c is not None and f >= SOLID else None
        lined = [e for r, e in zip(run, ends) if fill is None or _far(r, fill)]
        out[side] = {"run": run, "fill": fill, "depth": max(0, lined[-1] - OUT) if lined else 0}
    return out


def drawn(look):
    """Sides drawn as a frame: two solid lines of different colours or more."""
    return [s for s, v in (look or {}).items() if len(v.get("run") or ()) >= 2]


def _seq(side):
    cs, fill = list(side.get("run") or ()), side.get("fill")
    if fill is not None and cs and not _far(cs[-1], fill):
        cs = cs[:-1]  # the fill is not the frame
    return cs


def _tone(c):
    r, g, b = c
    grey = max(c) - min(c) <= 30
    return grey, (r + g + b) / 3, None if grey else 360 * colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)[0]


def _alike(a, b):
    ga, _, ha = _tone(a)
    gb, _, hb = _tone(b)
    if ga or gb:
        return ga == gb
    return min(abs(ha - hb), 360 - abs(ha - hb)) <= 25


def _steps(cs):
    L = [_tone(c)[1] for c in cs]
    return [0 if abs(b - a) <= 20 else (1 if b > a else -1) for a, b in zip(L, L[1:])]


def _side_match(a, b):
    sa, sb = _seq(a), _seq(b)
    for x, y in ((sa, sb), (sa[1:], sb), (sa, sb[1:])):
        n = min(len(x), len(y))
        if n >= 2 and all(_alike(p, q) for p, q in zip(x[:n], y[:n])) and _steps(x[:n]) == _steps(y[:n]):
            return True
    return False


def same_look(p, q):
    """Two looks of one kind: three sides drawn on both and alike, and one fill under the top
    edge when both are solid there (of one hue, or greys of about one lightness)."""
    if not p or not q:
        return False
    both = set(drawn(p)) & set(drawn(q))
    if len(both) < 3 or sum(_side_match(p[s], q[s]) for s in both) < 3:
        return False
    fa, fb = p["top"].get("fill"), q["top"].get("fill")
    if fa is None or fb is None:
        return True
    return _alike(fa, fb) and (not _tone(fa)[0] or abs(_tone(fa)[1] - _tone(fb)[1]) <= 40)


def border_of(look):
    """How deep the frame goes inside the box: its innermost line past the edge, on the drawn
    sides."""
    ks = [look[s].get("depth", 1) for s in drawn(look)]
    return int(np.median(ks)) if ks else 1


# ---- one box on one screen ----------------------------------------------------------------

def centre_in(line, box):
    x, y, w, h = line
    return box[0] <= x + w / 2 <= box[2] and box[1] <= y + h / 2 <= box[3]


def holding(boxes, lines):
    """The boxes that hold text: a line's middle inside, the box larger than each of its lines
    (not one found in a glyph's own strokes), the outer of a frame found twice dropped."""
    out = []
    for b in boxes:
        b = tuple(int(v) for v in b)
        inner = [tuple(l) for l in lines if centre_in(l, b)]
        if not inner or b[2] - b[0] < 24 or b[3] - b[1] < 10:
            continue
        if any(l[3] + 3 > b[3] - b[1] or l[2] + 3 > b[2] - b[0] for l in inner):
            continue
        out.append((b, inner))
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    keep = []
    for b, ls in out:
        if any(c != b and c[0] >= b[0] and c[2] <= b[2] and c[1] >= b[1] and c[3] <= b[3]
               and set(cl) == set(ls) and area(c) > 0.7 * area(b) for c, cl in out):
            continue
        keep.append((b, ls))
    return keep


def _fill(img, box, lines, border):
    x0, y0, x1, y1 = box
    inner = img[y0 + border:y1 - border + 1, x0 + border:x1 - border + 1].astype(int)
    if not inner.size:
        return None, 0.0
    mask = np.ones(inner.shape[:2], bool)
    for x, y, w, h in lines:
        mask[max(0, y - y0 - border):max(0, y + h - y0 - border), max(0, x - x0 - border):max(0, x + w - x0 - border)] = False
    return _mode(inner[mask])


def portrait(frame, box, lines, border=1):
    """A picture against the box's left or right inner edge (a face beside the text): a band of
    columns drawn over the fill from that edge, at least 24 px and an eighth of the box wide,
    over most of its height, with no text in it. Only over a fill (not a translucent box over
    the scene). Returns [side, x0, x1] or None."""
    img = np.asarray(frame)
    x0, y0, x1, y1 = [int(v) for v in box]
    fill, share = _fill(img, (x0, y0, x1, y1), lines, border)
    if fill is None or share < 0.35:
        return None
    ys = slice(y0 + border + 1, y1 - border)
    region = img[ys, x0:x1 + 1].astype(int)
    if not region.size:
        return None
    busy = (np.abs(region - np.array(fill)).max(2) > BUSY).mean(0)
    text_x = [(l[0] - x0, l[0] + l[2] - x0) for l in lines]
    W = x1 - x0
    least = max(24, W // 8)

    def run(cols):
        end, gap, started = None, 0, False
        for c in cols:
            if busy[c] >= 0.3:
                end, gap, started = c, 0, True
            elif started:
                gap += 1
                if gap > 3:
                    break
            elif abs(c - cols[0]) > 6:
                return None
        return end

    for side in ("left", "right"):
        cols = list(range(border + 1, W - border)) if side == "left" else list(range(W - border - 1, border, -1))
        end = run(cols) if cols else None
        if end is None:
            continue
        a, b = (border + 1, end) if side == "left" else (end, W - border - 1)
        if b - a < least or b - a > 0.5 * W:
            continue
        if any(not (t1 <= a or t0 >= b) for t0, t1 in text_x):
            continue
        tall = (np.abs(img[ys, x0 + a:x0 + b + 1].astype(int) - np.array(fill)).max(2) > BUSY).any(1).mean()
        if tall >= 0.6:
            return [side, x0 + a, x0 + b]
    return None


def rows(lines):
    """Lines grouped by row, top to bottom: [(y, [lines left to right])]."""
    if not lines:
        return []
    g = float(np.median([l[3] for l in lines]))
    out = []
    for l in sorted(lines, key=lambda l: l[1]):
        if out and abs(l[1] - out[-1][0]) <= 0.5 * g:
            out[-1][1].append(l)
        else:
            out.append((l[1], [l]))
    return [(y, sorted(ls, key=lambda l: l[0])) for y, ls in out]


def name_row(lines, text):
    """Whether a box's first row holds a name: two rows or more, the second opening with a
    bracket the first does not (a name, then 「 speech). `text` maps a line box to
    what was read there. None when it cannot tell."""
    rs = rows(lines)
    if len(rs) < 2:
        return None
    first = "".join(text.get(tuple(l), "") or "" for l in rs[0][1])
    second = "".join(text.get(tuple(l), "") or "" for l in rs[1][1])
    if not first or not second:
        return None
    return second[0] in OPEN and first[0] not in OPEN and len(first) <= 12


def facts(frame, boxes, lines, texts=None):
    """What a screen tells of each box holding text, as kept with the screen (boxlearn): its
    look, the portrait in it and whether its first row is a name. `lines` are the screen's line
    boxes, `texts` what was read on each (or None). Returns [{"box", "look", "face", "name"}]."""
    text = {tuple(l): t for l, t in zip(lines, texts or ())}
    out = []
    for b, inner in holding(boxes, lines):
        look = look_of(frame, b)
        out.append({"box": list(b), "look": look, "face": portrait(frame, b, inner, border_of(look)),
                    "name": name_row(inner, text) if text else None})
    return out


# ---- kinds from the screens play kept ------------------------------------------------------

def _near(a, b, tol=SAME):
    return all(abs(a[k] - b[k]) <= tol for k in range(4))


def _conf(hits, n):
    return round((hits + 1) / (n + 2), 2)


def _axis(boxes, a, b):
    n = len(boxes)
    best = None
    for name, f in (("start", lambda r: r[a]), ("end", lambda r: r[b]), ("middle", lambda r: (r[a] + r[b]) // 2)):
        vals = Counter(f(r) for r in boxes)
        v = max(vals, key=lambda v: sum(c for u, c in vals.items() if abs(u - v) <= SAME))
        hits = sum(c for u, c in vals.items() if abs(u - v) <= SAME)
        if best is None or hits > best[2]:
            best = (name, v, hits)
    name, v, hits = best
    fixed = hits >= 0.9 * n
    return {"fixed": fixed, "edge": name, "value": int(v), "confidence": _conf(hits if fixed else n - hits, n)}


def position(boxes, size):
    """Where a kind goes, from its boxes (pixels at `size`) over the screens."""
    W, H = size
    places = []
    for r in boxes:
        p = next((p for p in places if _near(p[0], r)), None)
        if p is None:
            places.append([list(r), 1])
        else:
            p[1] += 1
    places.sort(key=lambda p: -p[1])
    n = len(boxes)
    if places[0][1] >= 0.9 * n:
        mode, hits = "fixed", places[0][1]
    else:
        rec = [p for p in places if p[1] >= 2]
        covered = sum(p[1] for p in rec)
        if 1 < len(rec) <= 4 and covered >= 0.9 * n:
            mode, hits = "set", covered
        else:
            mode, hits = "free", n - places[0][1]
    share = lambda r: [round(r[0] / W, 4), round(r[1] / H, 4), round(r[2] / W, 4), round(r[3] / H, 4)]
    return {"mode": mode, "confidence": _conf(hits, n), "by": "play",
            "places": [[share(r), k] for r, k in places[:PLACES]], "distinct": len(places),
            "x": _axis(boxes, 0, 2), "y": _axis(boxes, 1, 3)}


def _size(boxes):
    n = len(boxes)

    def one(vs):
        c = Counter(vs)
        best = max(c, key=lambda v: sum(k for u, k in c.items() if abs(u - v) <= SAME))
        hits = sum(k for u, k in c.items() if abs(u - best) <= SAME)
        fixed = hits >= 0.9 * n
        return {"fixed": fixed, "value": int(best), "range": [int(min(vs)), int(max(vs))],
                "confidence": _conf(hits if fixed else n - hits, n)}

    return {"width": one([r[2] - r[0] for r in boxes]), "height": one([r[3] - r[1] for r in boxes])}


def _portrait_rule(faces, n):
    sides = [s for s in ("left", "right") if faces[s] >= max(2, 0.1 * n)]
    optional = faces["none"] >= max(2, 0.1 * n)
    agree = sum(faces[s] for s in sides) + (faces["none"] if optional or not sides else 0)
    return {"sides": sides, "optional": bool(sides) and optional, "confidence": _conf(agree, n),
            "left": faces["left"], "right": faces["right"], "none": faces["none"]}


def kinds(screens, size, seen=SEEN):
    """The kinds of box over the screens play kept at `size` (each {"facts", "every"}: the
    boxes holding text with what was seen in them, and the screen's lines by block). Returns
    [{"model", "members": [(screen index, box)], "lines": {screen index: [lines in its box]}}],
    the kinds holding text on `seen` screens or more, most screens first."""
    obs = []
    for i, s in enumerate(screens):
        lines = [tuple(l) for b in s.get("every") or () for l in b]
        for f in s.get("facts") or ():
            obs.append({"i": i, "box": tuple(f["box"]), "look": f.get("look"), "face": f.get("face"),
                        "name": f.get("name"), "lines": [l for l in lines if centre_in(l, f["box"])]})
    parent = list(range(len(obs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    looks = [len(drawn(o["look"])) >= 3 for o in obs]
    for i in range(len(obs)):
        for j in range(i):
            if find(i) != find(j) and (_near(obs[i]["box"], obs[j]["box"]) or
                                       (looks[i] and looks[j] and same_look(obs[i]["look"], obs[j]["look"]))):
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for k, o in enumerate(obs):
        groups[find(k)].append(o)
    out = []
    for g in sorted(groups.values(), key=len, reverse=True):
        if len({o["i"] for o in g}) < seen:
            continue
        boxes = [o["box"] for o in g]
        n = len(g)
        faces = Counter(o["face"][0] if o["face"] else "none" for o in g)
        named = Counter(o["name"] for o in g if o["name"] is not None)
        name_n = sum(named.values())
        rep = max((o["look"] for o in g if o["look"]), key=lambda lk: len(drawn(lk)), default=None)
        border = border_of(rep) if rep else 1
        pads, glyphs, pitches = [], [], []
        for o in g:
            rs = rows(o["lines"])
            if not rs:
                continue
            body = rs[1:] if o["name"] else rs
            left = o["face"][2] if o["face"] and o["face"][0] == "left" else o["box"][0]
            if body:
                pads.append((min(l[0] for _, ls in body for l in ls) - left, rs[0][0] - o["box"][1]))
            glyphs += [l[3] for l in o["lines"]]
            ys = [y for y, _ in rs]
            pitches += [b - a for a, b in zip(ys, ys[1:]) if b - a > 4]
        med = lambda xs: int(np.median(xs)) if xs else None
        name = {"kind": "none", "confidence": _conf(named[False], name_n) if name_n else None}
        if named[True] >= max(2, 0.1 * name_n):
            name = {"kind": "first row", "optional": named[False] >= max(2, 0.1 * name_n),
                    "confidence": _conf(name_n, name_n)}
        model = {"look": rep, "at": list(size), "border": border, "screens": len({o["i"] for o in g}),
                 "position": position(boxes, size), "size": _size(boxes),
                 "portrait": _portrait_rule(faces, n), "name": name,
                 "text": {"pad_left": med([p[0] for p in pads]), "pad_top": med([p[1] for p in pads]),
                          "glyph": med(glyphs), "pitch": med(pitches)}}
        lines = defaultdict(list)
        for o in g:
            lines[o["i"]] += o["lines"]
        out.append({"model": model, "members": [(o["i"], o["box"]) for o in g], "lines": dict(lines)})
    return out


def moving(model):
    """Whether a window is searched for on each screen: its look known and its place not fixed
    for sure."""
    if not model or len(drawn(model.get("look"))) < 3:
        return False
    p = model.get("position") or {}
    return p.get("mode") != "fixed" or (p.get("confidence") or 0) < FAST


def window_of(kind, screens, k):
    """A window for a moving kind: its frame the place seen most, its text slot read from every
    screen's lines in the kind's box, moved to that place (boxfind.slot_of)."""
    m = kind["model"]
    by = Counter(tuple(b) for _, b in kind["members"])
    rep = max(by, key=lambda b: sum(c for q, c in by.items() if _near(q, b)))
    rows_ = defaultdict(list)
    for i, b in kind["members"]:
        dx, dy = rep[0] - b[0], rep[1] - b[1]
        rows_[i] += [(l[0] + dx, l[1] + dy, l[2], l[3]) for l in kind["lines"].get(i, []) if centre_in(l, b)]
    rows_ = {i: sorted(set(ls)) for i, ls in rows_.items() if ls}
    b = m["border"] + 1
    zone = (rep[0] + b, rep[1] + b, rep[2] - b, rep[3] - b)
    slot = boxfind.slot_of("text", zone, rows_)
    return {"name": f"text-{k}", "role": "text", "box": "found", "frame": list(rep), "z": 0, "slots": [slot],
            "seen": m["screens"], "auto": True, "cut": 0.0, "model": m}


def default(window):
    """The model of a window learnt before this one existed, or drawn by hand: fixed at its
    place, as sure as the screens it was seen on make it (a hand-drawn one sure)."""
    m = dict(window.get("model") or {})
    if "position" not in m:
        seen = window.get("seen") or 0
        hand = window.get("source") == "owner" or window.get("box") == "hand"
        m["position"] = {"mode": "fixed", "confidence": 1.0 if hand else _conf(seen, seen), "by": "owner" if hand else "play"}
    return m


def covers(model, window, tol=0.02):
    """Whether a stored window (shares of the screen) is of the kind a model describes: alike
    looks, or the window's box at one of the kind's places."""
    if not model:
        return False
    if (window.get("model") or {}).get("look") and same_look(window["model"]["look"], model.get("look")):
        return True
    p = window.get("place")
    if window.get("box") != "found" or not p:
        return False
    return any(all(abs(p[k] - q[0][k]) <= tol for k in range(4)) for q in (model.get("position") or {}).get("places") or ())


def _rest(model):
    """A model without its evidence (what `merge` reads again), to choose between two."""
    return json.dumps({k: v for k, v in model.items() if k not in ("screens", "position", "portrait")},
                      sort_keys=True)


def merge(a, b):
    """Two models of one kind learnt on two machines: their places unioned and the position and
    the portrait read again from them, the rest from the one seen on more screens. Each count
    (a place's screens, a portrait side's, the screens) is the larger of the two, never their
    sum: the second side may already hold the first's evidence from an earlier sync, and a sync
    made twice must change nothing. The same whichever model is given first. A position the
    player set (`by: owner`) is kept."""
    if not a or not b or a == b:
        return a or b
    if (a.get("screens") or 0, _rest(a)) < (b.get("screens") or 0, _rest(b)):
        a, b = b, a
    big, small = a, b
    out = dict(big)
    pa, pb = big.get("position") or {}, small.get("position") or {}
    if pa.get("by") == "owner" or pb.get("by") == "owner":
        out["position"] = pa if pa.get("by") == "owner" else pb
    else:
        places = [[p[0], p[1]] for p in (pa.get("places") or [])]
        for q in pb.get("places") or ():
            m = next((p for p in places if all(abs(p[0][k] - q[0][k]) <= 0.015 for k in range(4))), None)
            if m is None:
                places.append([q[0], q[1]])
            else:
                m[1] = max(m[1], q[1])
        places.sort(key=lambda p: (-p[1], p[0]))
        places = places[:PLACES]
        n = sum(p[1] for p in places)
        if places and places[0][1] >= 0.9 * n:
            mode, hits = "fixed", places[0][1]
        else:
            rec = [p for p in places if p[1] >= 2]
            covered = sum(p[1] for p in rec)
            mode, hits = ("set", covered) if 1 < len(rec) <= 4 and covered >= 0.9 * n else ("free", n - (places[0][1] if places else 0))
        out["position"] = dict(pa, mode=mode, confidence=_conf(hits, n), places=places,
                               distinct=max(pa.get("distinct") or 0, pb.get("distinct") or 0, len(places)))
    fa, fb = big.get("portrait") or {}, small.get("portrait") or {}
    faces = Counter({k: max(fa.get(k) or 0, fb.get(k) or 0) for k in ("left", "right", "none")})
    if sum(faces.values()):
        out["portrait"] = _portrait_rule(faces, sum(faces.values()))
    out["screens"] = max(a.get("screens") or 0, b.get("screens") or 0)
    return out


# ---- on a screen --------------------------------------------------------------------------

_cache = {"key": None, "boxes": []}


def boxes_on(frame):
    """boxfind.boxes of a frame, once per frame."""
    key = (id(frame), frame.shape, int(np.asarray(frame)[::17, ::13].sum()))
    if _cache["key"] != key:
        _cache["key"], _cache["boxes"] = key, [tuple(int(v) for v in b) for b in boxfind.boxes(np.asarray(frame).astype(np.int16))]
    return _cache["boxes"]


def _fits(model, box, k):
    """A box of the kind's size (a fixed side within a few pixels, a variable one within its
    range give or take a fifth), measured at the model's screen and scaled by `k` (kx, ky)."""
    s = model.get("size") or {}
    for key, v, kk in (("width", box[2] - box[0], k[0]), ("height", box[3] - box[1], k[1])):
        d = s.get(key)
        if not d:
            continue
        if d.get("fixed"):
            if abs(v - d["value"] * kk) > max(4, SAME * kk):
                return False
        elif not (0.8 * d["range"][0] * kk - 2 <= v <= 1.25 * d["range"][1] * kk + 2):
            return False
    return True


def locate(window, frame, size):
    """The boxes on this frame that are the window's kind: alike and of its size."""
    m = window.get("model") or {}
    at = m.get("at") or size
    k = (size[0] / at[0], size[1] / at[1])
    out = []
    for b in boxes_on(frame):
        if _fits(m, b, k) and same_look(look_of(frame, b), m.get("look")):
            if not any(c[0] <= b[0] and c[1] <= b[1] and c[2] >= b[2] and c[3] >= b[3] for c in out):
                out = [c for c in out if not (b[0] <= c[0] and b[1] <= c[1] and b[2] >= c[2] and b[3] >= c[3])] + [b]
    return out


def resolve(px, box, frame, lines=(), texts=None):
    """A window resolved at its place (templates.at) moved to a box found on this screen: its
    slots shifted with the box; for a box of another size, its text slot placed from the model's
    padding; beside the portrait found in the box; under a name row (a "tag" slot over it) when
    the model's name is the first row and this box's first row is one."""
    m = px.get("model") or {}
    at = m.get("at") or [1, 1]
    H, W = frame.shape[:2]
    kx, ky = W / at[0], H / at[1]
    f = px.get("frame") or box
    dx, dy = box[0] - f[0], box[1] - f[1]
    same = abs((box[2] - box[0]) - (f[2] - f[0])) <= SAME and abs((box[3] - box[1]) - (f[3] - f[1])) <= SAME
    shift = lambda r: [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy]
    slots = []
    for s in px.get("slots", []):
        s = dict(s, rect=shift(s["rect"]), anchors=[[a[0] + dx, a[1] + dy, a[2]] for a in s.get("anchors") or ()],
                 variants=[dict(v, anchors=[[a[0] + dx, a[1] + dy, a[2]] for a in v.get("anchors") or ()],
                                **({"rect": shift(v["rect"])} if v.get("rect") else {})) for v in s.get("variants") or ()])
        slots.append(s)
    inner = [tuple(l) for l in lines if centre_in(l, box)]
    border = int(m.get("border", 1)) + 1
    face = portrait(frame, box, inner, border - 1) if (m.get("portrait") or {}).get("sides") else None
    text = [s for s in slots if s.get("role") != "tag"]
    t = m.get("text") or {}
    if len(text) == 1:
        s = text[0]
        left = face[2] + 1 if face and face[0] == "left" else box[0]
        right = face[1] - 4 if face and face[0] == "right" else box[2] - border  # off the picture
        pad = t.get("pad_left")
        x0 = left + (round(pad * kx) - 2 if pad is not None else border)
        named = None
        if (m.get("name") or {}).get("kind") == "first row" and texts is not None:
            named = name_row(inner, {tuple(l): x for l, x in zip(lines, texts)})
        rs = rows(inner)
        body = [l for _, ls in (rs[1:] if named else rs) for l in ls]
        if body and (not face or all(l[0] >= (face[2] if face[0] == "left" else box[0]) for l in body)):
            # The text starts where the original's lines do (its own column, with or without a
            # name row); the learnt padding is for a box whose lines are not read.
            x0 = min(l[0] for l in body) - 1
        y0 = s["rect"][1] if same else box[1] + (round(t["pad_top"] * ky) - 1 if t.get("pad_top") is not None else border)
        x0 = min(max(x0, box[0] + border), right - 8)
        s["rect"] = [int(x0), int(y0), int(max(x0 + 1, right - 1)), int(box[3] - border + 1)]
        if face or not same:
            s["anchors"], s["variants"] = [], []  # where the box is says where the text goes
            pitch = s.get("pitch") or (t.get("pitch") or 0) * ky
            if pitch:
                s["lines"] = max(1, int((s["rect"][3] - s["rect"][1] + pitch * 0.3) // pitch))
        if named:
            # The name on the box's first row: where it starts, in the text's font and pitch.
            first = rs[0][1]
            fy0 = min(l[1] for l in first)
            fy1 = max(l[1] + l[3] for l in first)
            nx0 = min(l[0] for l in first) - 1
            slots.insert(0, {"name": "speaker", "role": "tag", "rect": [nx0, fy0 - 1, s["rect"][2], fy1 + 1],
                             "align": "left", "align_by": "play", "lines": 1, "by": "start", "anchors": [],
                             "variants": [], "font": s.get("font"), "font_by": s.get("font_by"), "as_text": True,
                             "pitch": s.get("pitch"), "glyph": s.get("glyph")})
            s["rect"] = [s["rect"][0], fy1 + 1, s["rect"][2], s["rect"][3]]
    return dict(px, slots=slots, frame=list(box), portrait=face, moved=True)
