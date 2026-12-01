# SPDX-License-Identifier: AGPL-3.0-only
"""Two machines' seeds merged into one: what each learnt, and what the player
corrected on either, brought together without either side losing anything.

A seed is a folder of files (seed.py). `merge_game` takes the files of one game on both sides
({relative path: bytes}) and returns what each side should hold after the sync; `merge_root`
does the same for the files at the seeds' root (labels.json). Nothing is ever removed: a side
gets files added or replaced, never deleted.

The rules, file by file:

- **Hand edits win.** Whatever the player set on the seed page (a layout value marked "owner",
  a window or slot "kept", a glossary entry chosen by anyone but the translator, a rhythm "by":
  "owner", the notes and utterance marks) beats what play learnt on the other side. When both
  sides edited the same thing by hand, the newer edit wins: its time is the newest line of that
  side's `history/index.json` naming it (the seed page keeps one before every edit).
- **A merge made twice changes nothing**, and it does not depend on which machine is given
  first: every tie (as many screens, pauses or glyphs, one edit time) is decided by the values
  themselves (`tie`), every count of evidence two sides both hold is the larger, never the sum
  (the other side may hold this one's from an earlier sync), and a file is written only where
  it holds something else (`same`: not for its keys' order or layout). The one exception: the
  scrolling lines keep the first side's frame (see below).
- **Windows** (templates.json) are matched across sides by place (the same role over 70% of the
  same rectangle, `same_place`), the closest pairs first, and unioned: a window on one side only
  is added; a window on both is taken whole, with its name, from the side that edited it by
  hand, else from the newer learner's (templates.LEARNER), the one not stale, the one seen on
  more screens. Two windows of one name: one is renamed. Rejected windows are unioned (one per
  place), and a window play proposed that either side's player rejected is not kept. A box that
  moves (boxmodel) is one window for its kind: two sides' windows of one kind (alike looks) are
  matched wherever each saw it last, their models' evidence merged (places unioned, each count
  the larger) unless the player set the position; a kind is never matched with a window of one
  place: one side learnt for one place of a moving kind goes into the kind's window
  (`replaces`, unioned, which undoing the kind puts back).
- **Glossary** terms are unioned per language; a person's entry beats a name agreed before play
  (names.py, `by: "names"`), which beats the translator's; between two of the translator's,
  more screens win; between two agreed names, the newer search. A name met in play on either
  side is met in the result (it is no longer masked). A term the player deleted stays deleted
  unless the other side's player set it later. The names search's state (`names.<t>`) takes
  the newer search, the larger count of each `seen` word.
- **The game's sheet** (`sheet.<t>`, story.py): the tone and the narrator as the owner set
  them, else the newer call's; characters and address rows unioned, a person's first, then the
  newer change of a row; met on either side, met in the result. **The story so far**
  (story.<t>.json: summary and last blocks) is taken from the side that translated more.
- **Translation memory** (memory.<t>.json, its joins and its keys file, lines.<t>.json) is
  unioned by key: where both have an entry, one of them (both are the API's translation of the
  same ink; the memory gives one Japanese text one translation anyway), unless one waits for a
  re-check (the glossary changed) the other side has done. A scrolling line both sides have
  keeps the better version: the owner's, then a final one (its passage polished, polish.py),
  then the newer; the other and both sides' earlier versions go into `was`. The lines keep the
  first side's frame: its passages, their numbers and the lines' places in them, a line read in
  pieces on one side and whole on the other as the first side has it; the other side's lines
  join them (`merge_lines`). A palette (`inks`) keeps each colour at its larger count.
- **Learnt values** with no union that makes sense take the side with more evidence: the
  game's rhythm (more pauses measured), the glyph table glyphs.pkl (more glyphs taught), the
  learning's screens templates.screens.json (more screens counted), the identity (higher
  confidence).
- **history/** is unioned (both sides' lines, ordered by time, the last history.KEEP kept in
  the index with their copies; an id both sides used for two edits renamed for one), and every
  file the sync changes on a side gets a line of its own there, its copy the file as it was:
  the seed page's Undo undoes the sync first, file by file, then the edits before it, whichever
  machine made them.
- Any other file on one side only is copied; on both and different, each side keeps its own.

`Hold` is the server's side of a sync (`/seed/hold`, `/seed/release`): see its docstring.
"""

import copy
import json
import re
import threading
import time
import uuid

from palimpsest import glossary as terms
from palimpsest import history
from palimpsest import names as agreed

GAME = "game.json"
TEMPLATES = "templates.json"
SCREENS = "templates.screens.json"
GLYPHS = "glyphs.pkl"
LABELS = "labels.json"
INDEX = f"{history.FOLDER}/{history.INDEX}"
SYNC = "seed sync"  # the `what` of a history line the sync adds
SAME_PLACE = 0.7
MEMORY = re.compile(r"^memory\.[a-z]{2}\.json$")
JOINS = re.compile(r"^memory\.[a-z]{2}\.joins\.json$")
SIDE = re.compile(r"^memory\.[a-z]{2}\.keys\.json$")
LINES = re.compile(r"^lines\.[a-z]{2}\.json$")
STORY = re.compile(r"^story\.[a-z]{2}\.json$")


def _load(data, default=None):
    if data is None:
        return default
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return default


def _dump(obj, indent=1):
    return json.dumps(obj, ensure_ascii=False, indent=indent).encode("utf-8")


# ---- when the player edited what ------------------------------------------------------------

def edited(entries, file, prefix):
    """The time of the newest history line of `file` whose `what` starts with `prefix`, or ""."""
    times = [e.get("time", "") for e in entries
             if e.get("file") == file and (e.get("what") or "").startswith(prefix) and e.get("what") != SYNC]
    return max(times, default="")


def canon(obj):
    """A value as one string, keys sorted: what a tie is decided by."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def tie(xa, xb):
    """Which of two values a tie keeps, "a" or "b": the same whichever side is given first, so
    that a merge does not depend on which machine runs it, and a seed merged again with either
    of its inputs keeps what it holds."""
    return "b" if canon(xb) > canon(xa) else "a"


def more(ka, kb, xa, xb):
    """"a" or "b": the side with the larger `k` (evidence), a tie decided by the values (`tie`)."""
    return "a" if ka > kb else "b" if kb > ka else tie(xa, xb)


def newer(ta, tb, xa=None, xb=None):
    """Which side's hand edit is newer: "a" or "b", a tie decided by the values (`tie`)."""
    return more(ta, tb, xa, xb)


# ---- windows --------------------------------------------------------------------------------

def _iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix
    return ix / union if union > 0 else 0.0


def same_place(a, b):
    """Two stored windows over the same place: the same role, their `place` (shares of the
    screen) overlapping by SAME_PLACE; windows still in pixels (no place) by name. Two windows of
    a box that moves (boxmodel) are the same when they are one kind (alike looks), wherever each
    side last saw it."""
    from palimpsest import boxmodel
    if boxmodel.moving(a.get("model")) or boxmodel.moving(b.get("model")):
        ma, mb = a.get("model") or {}, b.get("model") or {}
        if ma.get("look") and mb.get("look"):
            return boxmodel.same_look(ma["look"], mb["look"])
    if a.get("role") != b.get("role"):
        return False
    if a.get("place") and b.get("place"):
        return _iou(a["place"], b["place"]) >= SAME_PLACE
    return a.get("name") == b.get("name")


def by_hand(window):
    """Whether the player touched a window (templates.by_play's opposite, for any source)."""
    from palimpsest import templates
    if window.get("source") == "owner":
        return True
    return not templates.by_play({**window, "source": "proposed"})


def _unique(name, names):
    if name not in names:
        return name
    n = 2
    while f"{name}-{n}" in names:
        n += 1
    return f"{name}-{n}"


def merge_rhythm(ra, rb, ha, hb):
    """The game's rhythm: the player's (the newer if both set one), else more pauses measured."""
    oa, ob = (ra or {}).get("by") == "owner", (rb or {}).get("by") == "owner"
    if oa and ob:
        return rb if newer(edited(ha, TEMPLATES, "rhythm"), edited(hb, TEMPLATES, "rhythm"), ra, rb) == "b" else ra
    if oa or ob:
        return ra if oa else rb
    if not ra or not rb:
        return ra or rb
    return rb if more(len(ra.get("pauses") or []), len(rb.get("pauses") or []), ra, rb) == "b" else ra


def _play_rank(w):
    """Which of two windows play learnt a merge keeps: the newer learner's (templates.LEARNER),
    then one not stale, then the one seen on more screens."""
    return (w.get("learner") or 1, not w.get("stale"), w.get("seen") or 0)


def _bare(w):
    """A window without its box model and the windows it replaces (both merged on their own)
    and its name (`merge_templates` names), to break a tie between two."""
    return {k: v for k, v in w.items() if k not in ("model", "replaces", "name")}


def _replaces(wa, wb):
    """The place windows two sides' windows of one kind replace, unioned (one per place)."""
    out = []
    for w in list(wa.get("replaces") or []) + list(wb.get("replaces") or []):
        i = next((i for i, r in enumerate(out) if same_place(w, r)), None)
        if i is None:
            out.append(w)
        elif tie(out[i], w) == "b":
            out[i] = w
    return out


def _kind(w):
    """Whether a window is a kind of box (a box model with its look), which a window of one
    place never is."""
    return bool((w.get("model") or {}).get("look"))


def _kept_in(kind, w):
    """Whether a kind's window already holds the place window `w` in its `replaces`."""
    return any(same_place(w, r) for r in kind.get("replaces") or ())


def merge_templates(a, b, ha, hb, notes):
    """Two templates.json (parsed) merged; `notes` gets one line per choice made."""
    if not a or not b:
        return copy.deepcopy(a or b)
    out_windows = []
    rejected = []  # one per place, the same whichever side is given first
    for w in list(a.get("rejected", [])) + list(b.get("rejected", [])):
        i = next((i for i, r in enumerate(rejected) if same_place(w, r)), None)
        if i is None:
            rejected.append(w)
        elif tie(rejected[i], w) == "b":
            rejected[i] = w
    # Windows matched across sides. One side may hold two windows over one place (two kinds of
    # one look): the closest pairs are made first (the same window, then one of the same name,
    # then by their values), the same whichever side is given first, so that a seed merged again
    # with either side pairs each window with itself. A kind of box is never matched with a
    # window of one place: that one goes into the kind when the kind moves (`replaces`, below).
    wa_all, wb_all = a.get("windows", []), b.get("windows", [])
    pairs = sorted(((x != y, x["name"] != y["name"], sorted((canon(x), canon(y)))), i, k)
                   for i, x in enumerate(wa_all) for k, y in enumerate(wb_all)
                   if same_place(x, y) and _kind(x) == _kind(y))
    match, taken_b = {}, set()
    for _, i, k in pairs:
        if i not in match and k not in taken_b:
            match[i] = k
            taken_b.add(k)
    for i, wa in enumerate(wa_all):
        k = match.get(i)
        if k is None:
            out_windows.append(wa)
            continue
        wb = wb_all[k]
        if wa == wb:
            out_windows.append(wa)
            continue
        oa, ob = by_hand(wa), by_hand(wb)
        ta, tb = (edited(ha, TEMPLATES, wa["name"]), edited(hb, TEMPLATES, wb["name"])) if oa and ob else ("", "")
        if oa and ob and ta != tb:
            side, why = newer(ta, tb), "both edited by hand, the newer edit"
        elif oa != ob:
            side, why = ("a" if oa else "b"), "edited by hand"
        else:
            # Both by play, or both carrying the same hand edits (the history both sides share
            # since an earlier sync): what play learnt after decides.
            side = more(_play_rank(wa), _play_rank(wb), _bare(wa), _bare(wb))
            why = "learnt by the newer learner or seen on more screens"
        notes.append(f"window {wa['name']}: {side} ({why})")
        # The window keeps the name of the side it is taken from: a seed merged again with
        # either side keeps its names.
        w = wa if side == "a" else wb
        if not (oa or ob) and (wa.get("model") or wb.get("model")):
            from palimpsest import boxmodel  # one kind seen on both machines: its evidence added up
            w = {**w, "model": boxmodel.merge(wa.get("model"), wb.get("model"))}
        if wa.get("replaces") or wb.get("replaces"):
            w = {**w, "replaces": _replaces(wa, wb)}
        w = _under_kept(w, wb if side == "a" else wa)
        out_windows.append(w)
    for k, wb in enumerate(b.get("windows", [])):
        if k not in taken_b:
            notes.append(f"window {wb['name']}: added from b")
            out_windows.append(wb)
    # Two windows of one name: the first by its values keeps it, the other is renamed (the same
    # whichever side is given first).
    used, groups = {w["name"] for w in out_windows}, {}
    for i, w in enumerate(out_windows):
        groups.setdefault(w["name"], []).append(i)
    for name in sorted(groups):
        for i in sorted(groups[name], key=lambda i: canon(out_windows[i]))[1:]:
            new = _unique(name, used)
            used.add(new)
            notes.append(f"window {new}: renamed (was {name})")
            out_windows[i] = {**out_windows[i], "name": new}
    kept = []
    from palimpsest import boxmodel
    moving = [w for w in out_windows if boxmodel.moving(w.get("model"))]
    for w in out_windows:
        if not by_hand(w) and any(same_place(w, r) for r in rejected):
            notes.append(f"window {w['name']}: dropped, rejected by the player")
            continue
        # A window one side learnt for one place of a box the other side knows moves: the kind's
        # window replaces it (kept in it, so undoing the kind puts it back).
        k = next((m for m in moving if m is not w and not by_hand(w) and not boxmodel.moving(w.get("model"))
                  and boxmodel.covers(m["model"], w)), None)
        if k is not None:
            if not _kept_in(k, w):  # merged again: the kind holds it already
                k["replaces"] = (k.get("replaces") or []) + [w]
                notes.append(f"window {w['name']}: in {k['name']} (one box that moves)")
            continue
        kept.append(w)
    rhythm = merge_rhythm(a.get("rhythm"), b.get("rhythm"), ha, hb)
    if a.get("rhythm") != b.get("rhythm"):
        notes.append(f"rhythm: {'a' if rhythm == a.get('rhythm') else 'b'}")
    return {"version": max(a.get("version", 1), b.get("version", 1)), "windows": kept, "rejected": rejected,
            "rhythm": rhythm}


def _lower(x, y):
    """The lower of two `under` caps (either may be missing)."""
    return min((v for v in (x, y) if isinstance(v, (int, float))), default=None)


def _under_kept(w, other):
    """Window `w` (one side's, taken whole) with what the other side's same slots were seen not
    to hold (templates.set_under) kept too: a slot does not hold a font either side saw it not
    hold, so the lower cap, per resolution. A window or slot the player keeps is left as it is,
    as set_under leaves it."""
    if w.get("kept"):
        return w
    theirs = {s["name"]: s.get("under") for s in other.get("slots", []) if s.get("under")}
    if not theirs:
        return w
    slots = []
    for s in w.get("slots", []):
        mine, seen = s.get("under"), theirs.get(s["name"])
        if s.get("kept") or seen is None:
            slots.append(s)
        elif isinstance(seen, dict) and isinstance(mine, (dict, type(None))):
            both = dict(mine or {})
            for size, cap in seen.items():
                both[size] = _lower(both.get(size), cap)
            slots.append({**s, "under": both})
        elif isinstance(seen, (int, float)) and not isinstance(mine, dict):
            slots.append({**s, "under": _lower(mine, seen)})
        else:  # one side's pixel window, the other's migrated: the side taken
            slots.append(s)
    return {**w, "slots": slots}


# ---- game.json ------------------------------------------------------------------------------

UNDER_SAME = 2  # pixels of glyph height within which two window types are one (write.SAME)


def merge_under(ua, ub):
    """game.json's fonts.under from both sides: per window type (kind, narrow, glyphs within
    UNDER_SAME), the lowest capitals either side saw it not hold; the same whichever side is
    given first."""
    out = []
    for u in sorted({canon(u): u for u in list(ua or []) + list(ub or [])}.values(),
                    key=lambda u: (u.get("cap") or 0, canon(u))):
        if not any((v.get("kind"), v.get("narrow")) == (u.get("kind"), u.get("narrow"))
                   and abs((v.get("glyph") or 0) - (u.get("glyph") or 0)) <= UNDER_SAME for v in out):
            out.append(u)
    return sorted(out, key=canon)


def merge_fonts(fa, fb, notes):
    """game.json's fonts: `under` merged (merge_under), the texts that showed a window not to
    hold a font (`misses`, pipeline.Session.proven) unioned, the rest as any other part."""
    out = {}
    for k in list(fa) + [k for k in fb if k not in fa]:
        va, vb = fa.get(k), fb.get(k)
        if k == "under":
            out[k] = merge_under(va, vb)
            if va != vb:
                notes.append("fonts under: both sides' lowest")
        elif k == "misses":
            out[k] = sorted({canon(m): m for m in list(va or []) + list(vb or [])}.values(), key=canon)
        elif va == vb or vb is None:
            out[k] = va
        elif va is None:
            out[k] = vb
        else:
            side = tie(va, vb)
            out[k] = va if side == "a" else vb
            notes.append(f"fonts {k}: {side} (differs)")
    return out


def merge_glossary(ga, gb, ha, hb, target, notes, searched=None):
    searched = searched or {}
    out = {}
    for term in sorted(set(ga) | set(gb), key=lambda t: (t not in ga, t)):
        ea, eb = ga.get(term), gb.get(term)
        prefix = f"glossary {target}: {term}:"
        if ea is None or eb is None:
            e, other_h, here_h = (ea, hb, ha) if eb is None else (eb, ha, hb)
            # The side lacking it: deleted there by the player after the other side's edit?
            gone = [x for x in other_h if x.get("file") == GAME and x.get("what") == f"{prefix} deleted"]
            if gone and max(x["time"] for x in gone) > edited(here_h, GAME, prefix):
                notes.append(f"glossary {target} {term}: stays deleted")
                continue
            out[term] = e
            continue
        if ea == eb:
            out[term] = ea
            continue
        ra, rb = agreed.rank(ea), agreed.rank(eb)
        pa, pb = ra > 0, rb > 0
        if ra == rb == 2:
            side, why = newer(edited(ha, GAME, prefix), edited(hb, GAME, prefix), ea, eb), "both by hand, the newer"
        elif ra != rb:
            side, why = ("a" if ra > rb else "b"), "a person's" if max(ra, rb) == 2 else "agreed before play"
        elif ra == 1:
            side, why = more(searched.get("a") or 0, searched.get("b") or 0, ea, eb), "the newer search"
        else:
            side, why = more(ea.get("screens") or 0, eb.get("screens") or 0, ea, eb), "more screens"
        if ea.get("translation") != eb.get("translation") or pa != pb:
            notes.append(f"glossary {target} {term}: {side} ({why})")
        out[term] = dict(ea if side == "a" else eb)
        if (ea.get("met") or eb.get("met")) and not out[term].get("met"):
            out[term]["met"] = True  # met in play on one side: shown on both
    return out


def merge_names(na, nb, notes):
    """The names search's state per language: the newer search's, each word seen at its larger count."""
    out = {}
    for t in list(na or {}) + [t for t in (nb or {}) if t not in (na or {})]:
        a, b = (na or {}).get(t) or {}, (nb or {}).get(t) or {}
        side = b if more(a.get("at") or 0, b.get("at") or 0, {**a, "seen": None}, {**b, "seen": None}) == "b" else a
        out[t] = copy.deepcopy(side)
        seen = dict(a.get("seen") or {})
        for w, n in (b.get("seen") or {}).items():  # the larger count: a sync made twice changes nothing
            seen[w] = max(seen.get(w, 0), n)
        if seen:
            out[t]["seen"] = seen
        if a and b and a.get("at") != b.get("at"):
            notes.append(f"names {t}: {'b' if side is b else 'a'} (the newer search)")
    return out


def _unmet(v):
    """A sheet's entry without `met` (which a merge sets from either side), to break a tie."""
    return {k: w for k, w in v.items() if k != "met"} if isinstance(v, dict) else v


def merge_sheet(sa, sb, ha, hb, notes):
    """The game's sheet per language (story.py): the newer call's state; the tone and the
    narrator the owner's (both: the newer edit), else the newer call's; characters and address
    rows unioned, the owner's first, then for a row the newer change, a character or a row met
    on either side met."""
    out = {}
    for t in list(sa or {}) + [t for t in (sb or {}) if t not in (sa or {})]:
        a, b = (sa or {}).get(t) or {}, (sb or {}).get(t) or {}
        if not a or not b:
            out[t] = copy.deepcopy(a or b)
            continue
        rest = lambda d: {k: v for k, v in d.items() if k not in ("tone", "narrator", "characters", "address")}
        newer_call = more(a.get("at") or 0, b.get("at") or 0, rest(a), rest(b))
        o = copy.deepcopy(b if newer_call == "b" else a)

        def pick(x, y, what):
            if (x or {}).get("by") == "owner" and (y or {}).get("by") == "owner" and x != y:
                side = newer(edited(ha, GAME, f"sheet {t}: {what}"), edited(hb, GAME, f"sheet {t}: {what}"), x, y)
                notes.append(f"sheet {t} {what}: {side} (both by hand, the newer)")
                return copy.deepcopy(x if side == "a" else y)
            if (x or {}).get("by") == "owner" or (y or {}).get("by") == "owner":
                return copy.deepcopy(x if (x or {}).get("by") == "owner" else y)
            if x and y and (a.get("at") or 0) == (b.get("at") or 0):  # one call's time: by the values
                return copy.deepcopy(x if tie(_unmet(x), _unmet(y)) == "a" else y)
            return copy.deepcopy((y if newer_call == "b" else x) or x or y)
        for k in ("tone", "narrator"):
            v = pick(a.get(k), b.get(k), k)
            if v is not None:
                o[k] = v
        chars = {}
        ca, cb = a.get("characters") or {}, b.get("characters") or {}
        for c in list(ca) + [c for c in cb if c not in ca]:
            x, y = ca.get(c), cb.get(c)
            v = pick(x, y, f"character {c}") if x and y else copy.deepcopy(x or y)
            if (x or {}).get("met") or (y or {}).get("met"):
                v["met"] = True
            chars[c] = v
        o["characters"] = chars
        rows = {}
        ra, rb = a.get("address") or {}, b.get("address") or {}
        for k in list(ra) + [k for k in rb if k not in ra]:
            x, y = ra.get(k), rb.get(k)
            if x and y and "owner" not in (x.get("by"), y.get("by")):
                v = copy.deepcopy(y if more(x.get("at") or 0, y.get("at") or 0, _unmet(x), _unmet(y)) == "b" else x)
            else:
                v = pick(x, y, f"address {k}") if x and y else copy.deepcopy(x or y)
            if (x or {}).get("met") or (y or {}).get("met"):
                v["met"] = True
            rows[k] = v
        o["address"] = rows
        out[t] = o
    return out


def story_count(data):
    return (_load(data, {}) or {}).get("count", 0)


def merge_game_json(a, b, ha, hb, notes):
    if not a or not b:
        return copy.deepcopy(a or b)
    out = {}
    for k in list(a) + [k for k in b if k not in a]:
        va, vb = a.get(k), b.get(k)
        if k == "glossary":
            at = lambda d, t: ((d.get("names") or {}).get(t) or {}).get("at")
            out[k] = {t: merge_glossary((va or {}).get(t, {}), (vb or {}).get(t, {}), ha, hb, t, notes,
                                        searched={"a": at(a, t), "b": at(b, t)})
                      for t in list(va or {}) + [t for t in (vb or {}) if t not in (va or {})]}
        elif k == "names":
            out[k] = merge_names(va, vb, notes)
        elif k == "sheet":
            out[k] = merge_sheet(va, vb, ha, hb, notes)
        elif k == "fonts" and isinstance(va, dict) and isinstance(vb, dict) and va != vb:
            out[k] = merge_fonts(va, vb, notes)
        elif va == vb or vb in (None, "", {}, []):
            out[k] = va
        elif va in (None, "", {}, []):
            out[k] = vb
        elif k == "identity":
            out[k] = vb if more(va.get("confidence") or 0, vb.get("confidence") or 0, va, vb) == "b" else va
        elif k in ("notes", "opens"):
            what = "notes" if k == "notes" else "utterance marks"
            side = newer(edited(ha, GAME, what), edited(hb, GAME, what), va, vb)
            notes.append(f"{k}: {side} (the newer edit)")
            out[k] = va if side == "a" else vb
        else:
            side = tie(va, vb)
            out[k] = va if side == "a" else vb
            notes.append(f"{k}: {side} (differs)")
    return out


# ---- memory ---------------------------------------------------------------------------------

def merge_blocks(a, b, notes):
    out = dict(a)
    clash = 0
    for k, v in b.items():
        if k not in out:
            out[k] = v
        elif out[k] != v:
            if out[k].get("recheck") and not v.get("recheck"):
                out[k] = v  # b asked it again after the glossary changed; a still had it to do
            elif not (v.get("recheck") and not out[k].get("recheck")):
                clash += 1
                if tie(out[k], v) == "b":
                    out[k] = v
    if clash:
        notes.append(f"{clash} keys translated on both sides differently: one kept, the same either way")
    return out


def merge_joins(a, b):
    out, at = [], {}
    for j in list(a) + list(b):
        k = tuple(j.get("keys", []))
        if k not in at:
            at[k] = len(out)
            out.append(j)
        elif out[at[k]] != j and tie(out[at[k]], j) == "b":
            out[at[k]] = j
    return out


def merge_side(a, b):
    out = {}
    for k in list(a) + [k for k in b if k not in a]:
        va, vb = a.get(k), b.get(k)
        if k == "cells":
            out[k] = sorted(set(va or []) | set(vb or []))
        elif k == "blank":
            out[k] = {**(vb or {}), **(va or {})}
            for key in set(va or {}) & set(vb or {}):
                out[k][key] = max(va[key], vb[key])
        elif isinstance(va, dict) or isinstance(vb, dict):
            out[k] = {**(vb or {}), **(va or {})}
            for key in (set(va) & set(vb) if isinstance(va, dict) and isinstance(vb, dict) else ()):
                if va[key] != vb[key] and tie(va[key], vb[key]) == "b":
                    out[k][key] = vb[key]
        elif va is None or vb is None or va == vb:
            out[k] = va if va is not None else vb
        else:
            out[k] = va if tie(va, vb) == "a" else vb
    return out


_VERSION = ("slot", "state", "by", "t", "why", "recheck")


def _line_rank(e):
    """Which of two versions of a line a merge keeps: the owner's, then a final one (its passage
    polished), then one not waiting for a re-check, then the newer, then (the same whichever side
    is given first) by the version itself."""
    return (2 if e.get("by") == "owner" else 1 if e.get("state") == "final" else 0,
            not e.get("recheck"), e.get("t") or 0, canon({k: e.get(k) for k in _VERSION}))


def _version(e):
    return {k: e[k] for k in ("slot", "state", "by", "t") if k in e}


def _meet(into, other):
    """Two versions of one line: `into` takes `other`'s if it ranks higher (`_line_rank`); either
    way the other version and both lines' earlier versions are kept in its `was`."""
    if _line_rank(other) > _line_rank(into):
        _take(into, other)
    elif other.get("slot") != into.get("slot") or other.get("was"):
        _was(into, ([_version(other)] if other.get("slot") != into.get("slot") else []) + list(other.get("was") or []))


def _take(into, other):
    """`other`'s version of a line put in `into`, `into`'s kept in its earlier versions."""
    was = list(into.get("was") or [])
    mine = _version(into)
    if mine.get("slot") != other.get("slot"):
        was.append(mine)
    for k in _VERSION:
        into.pop(k, None)
        if k in other:
            into[k] = copy.deepcopy(other[k])
    into["was"] = was
    _was(into, list(other.get("was") or []), force=True)


def _was(into, more, force=False):
    """Earlier versions `more` added to a line's, each once, the newest 8 kept."""
    was = list(into.get("was") or [])
    keys = {canon(v) for v in was}
    if not force and all(canon(v) in keys for v in more):
        return  # nothing new: the line as it is (its versions' order too)
    seen, both = set(), []
    for v in was + more:
        key = json.dumps(v, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            both.append(v)
    into["was"] = sorted(both, key=lambda v: (v.get("t") or 0, canon(v)))[-8:]


def merge_lines(a, b):
    """lines.<t>.json. A line both sides have (one of its keys on both) keeps the better version
    (`_line_rank`: owner, final, re-checked, newer), the other in its earlier versions. b's other
    lines join a's passage when one of their passage's lines is a's (placed by it), a line there
    with the same text at the same place being that line; else b's passage is appended, its
    number after a's. A passage folded into another (`merged_into`) is taken folded."""
    if not a or not b:
        return copy.deepcopy(a or b)
    from palimpsest.memory import SAME_PLACE, same_text
    out = copy.deepcopy(a)
    out.setdefault("lines", [])
    out.setdefault("keys", {})
    la, lb = out["lines"], b.get("lines", [])

    def live(lines, i):
        while 0 <= i < len(lines) and "merged_into" in lines[i]:
            i = lines[i]["merged_into"]
        return i if 0 <= i < len(lines) else None

    pair = {}  # b's line: a's
    for key, ib in b.get("keys", {}).items():
        ib = live(lb, ib)
        if key in out["keys"] and ib is not None:
            ia = live(la, out["keys"][key])
            if ia is not None:
                pair.setdefault(ib, ia)
    for ib, ia in pair.items():
        _meet(la[ia], lb[ib])
    # b's passages: placed in a's where a line of them is a's.
    shift = max([out.get("scrolls", 0)] + [e.get("scroll", 0) + 1 for e in la])
    into = {}
    for ib, ia in pair.items():
        s = lb[ib].get("scroll", 0)
        if s not in into:
            oa, ob = la[ia].get("offset") or [0, 0], lb[ib].get("offset") or [0, 0]
            into[s] = (la[ia].get("scroll", 0), oa[0] - ob[0], oa[1] - ob[1])
    added = set()
    for ib, e in enumerate(lb):
        if "merged_into" in e or ib in pair:
            continue
        s = e.get("scroll", 0)
        if s in into:
            sa, dx, dy = into[s]
            ob = e.get("offset") or [0, 0]
            at = [ob[0] + dx, ob[1] + dy]
            same = next((i for i, o in enumerate(la) if "merged_into" not in o and o.get("scroll") == sa
                         and abs((o.get("offset") or [0, 0])[1] - at[1]) <= 2 * SAME_PLACE and same_text(o["japanese"], e["japanese"])),
                        None)
            if same is not None:
                pair[ib] = same
                _meet(la[same], e)
                continue
            n = dict(e, scroll=sa, offset=at)
        else:
            n = dict(e, scroll=s + shift)
            added.add(s)
        pair[ib] = len(la)
        la.append(n)
    for key, ib in b.get("keys", {}).items():
        ib = live(lb, ib)
        if key not in out["keys"] and ib is not None and ib in pair:
            out["keys"][key] = pair[ib]
    if added:
        for part in ("fonts", "rooms"):
            for s, v in (b.get(part) or {}).items():
                if s.isdigit() and int(s) in added:
                    out.setdefault(part, {})[str(int(s) + shift)] = v
        out["scrolls"] = shift + b.get("scrolls", 0)
    for s, (sa, _, _) in into.items():  # a passage a's lines took in: b's font for it if a has none
        for part in ("fonts", "rooms"):
            v = (b.get(part) or {}).get(str(s))
            if v is not None and str(sa) not in (out.get(part) or {}):
                out.setdefault(part, {})[str(sa)] = v
    for kind, palette in (b.get("inks") or {}).items():  # a kind's palette: the looks of both counted
        mine = out.setdefault("inks", {}).setdefault(kind, [])
        for p in palette:
            same = next((q for q in mine if q["fill"] == p["fill"]), None)
            if same is None:
                mine.append(dict(p))
            else:
                same["n"] = max(same["n"], p["n"])
    return out


# ---- evidence -------------------------------------------------------------------------------

def glyph_count(data):
    """Glyphs a glyph table taught (local.Glyphs), or its size when it cannot be read here."""
    try:
        from palimpsest import local  # the table's classes
        return len(local.unpickled(data)["taught"].table)
    except Exception:
        return len(data)


def screens_count(data):
    return (_load(data, {}) or {}).get("count", 0)


# ---- history --------------------------------------------------------------------------------

def own_line(entry):
    """A history line the sync added: its side's own, never carried to the other side (its copy
    is that side's file before the sync)."""
    return "-sync" in entry.get("id", "")


def merge_history(fa, fb):
    """Both sides' history/ files: the edits' lines unioned (by id, ordered by time), the copies
    both sides should hold. An id both sides used for different edits is kept by one of them and
    renamed for the other ("<id>b"), the same whichever side is given first. The sync's own
    lines are left out (`own_line`). Returns ({path: bytes}, lines)."""
    prefix = history.FOLDER + "/"

    def copies(side, eid):
        return {p: d for p, d in side.items() if p.startswith(prefix) and p[len(prefix):].startswith(eid + ".")}

    by_id = {}  # id: [(entry, its side's files)], one per different entry
    for side in (fa, fb):
        for e in _load(side.get(INDEX), []) or []:
            if own_line(e):
                continue
            found = by_id.setdefault(e["id"], [])
            if not any(x == e for x, _ in found):
                found.append((e, copies(side, e["id"])))
    def renamed(e, got, eid, new):
        e = dict(e, id=new)
        if e.get("copy"):
            e["copy"] = new + e["copy"][len(eid):]
        return e, {prefix + new + p[len(prefix) + len(eid):]: d for p, d in got.items()}

    files, merged, taken = {}, [], set(by_id)
    for eid, found in list(by_id.items()):
        found.sort(key=lambda x: canon(x[0]))
        for n, (e, got) in enumerate(found):
            if n:  # another edit under the same id: renamed, as an earlier sync renamed it
                new = eid + "b"
                while True:
                    e2, got2 = renamed(e, got, eid, new)
                    if any(x == e2 for x, _ in by_id.get(new, ())):
                        e = None  # renamed so already: that line is the one kept
                        break
                    if new not in taken:
                        taken.add(new)
                        e, got = e2, got2
                        break
                    new += "b"
                if e is None:
                    continue
            files.update(got)
            merged.append(e)
    merged.sort(key=lambda e: (e.get("time", ""), e["id"]))
    return files, merged


def sync_line(index, name, before, stamp, n):
    """A history line for `name` changed by the sync (its copy the file as it was, or None); its
    id never one the index has (two syncs within a second)."""
    ids = {e.get("id") for e in index}
    while f"{stamp}-sync{n}" in ids:
        n += 1
    eid = f"{stamp}-sync{n}"
    entry = {"id": eid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "file": name, "what": SYNC,
             "copy": f"{eid}.{name}" if before is not None else None}
    index.append(entry)
    return entry


# ---- a whole game ---------------------------------------------------------------------------

def _lines_view(d):
    """lines.<t>.json as what it says, not how it is laid out: each line (its text and
    versions), what each key finds, the palettes. Two files with one view hold the same lines;
    what may differ is the frame a merge keeps from its first side: the passages' numbers, how
    lines are grouped in them (and so a passage's font and rooms), the lines' places there."""
    lines = d.get("lines") or []

    def live(i):
        while 0 <= i < len(lines) and "merged_into" in lines[i]:
            i = lines[i]["merged_into"]
        return i if 0 <= i < len(lines) else None

    desc = [canon({k: v for k, v in e.items() if k not in ("scroll", "offset", "w", "h", "merged_into")
                   and not (k == "was" and not v)}) for e in lines]
    keys = {}
    for k, i in (d.get("keys") or {}).items():
        i = live(i) if isinstance(i, int) else None
        keys[k] = None if i is None else desc[i]
    rest = {k: v for k, v in d.items() if k not in ("lines", "keys", "scrolls", "fonts", "rooms", "inks")}
    return {"lines": sorted(desc[i] for i, e in enumerate(lines) if "merged_into" not in e), "keys": keys,
            "inks": {k: sorted(canon(p) for p in v) for k, v in (d.get("inks") or {}).items()}, "rest": rest}


def _templates_view(d):
    """templates.json with its windows, rejected windows and a kind's replaced windows in no
    particular order (a merge lists a's first)."""
    def window(w):
        return canon({**w, "replaces": sorted(canon(r) for r in w["replaces"])} if w.get("replaces") else w)
    return {**d, "windows": sorted(window(w) for w in d.get("windows") or []),
            "rejected": sorted(canon(w) for w in d.get("rejected") or [])}


def same(path, x, y):
    """Whether two versions of a seed file hold the same: equal bytes, or for a JSON file the
    same values, whatever the keys' order and the layout (and for windows, joins and lines, the
    lists' order and numbering, `_templates_view`, `_lines_view`). The sync writes a file only
    where it is not the same, so a sync made twice writes nothing."""
    if x == y:
        return True
    if x is None or y is None or not path.endswith(".json"):
        return False
    dx, dy = _load(x), _load(y)
    if dx is None or dy is None:
        return False
    base = path.rsplit("/", 1)[-1]
    if base == TEMPLATES and isinstance(dx, dict) and isinstance(dy, dict):
        return _templates_view(dx) == _templates_view(dy)
    if JOINS.match(base) and isinstance(dx, list) and isinstance(dy, list):
        return sorted(map(canon, dx)) == sorted(map(canon, dy))
    if LINES.match(base) and isinstance(dx, dict) and isinstance(dy, dict):
        return _lines_view(dx) == _lines_view(dy)
    return dx == dy


def merge_game(fa, fb):
    """One game's seed on both sides ({relative path: bytes}, "/" separated) merged. Returns
    (out_a, out_b, notes): the files to write on each side ({path: bytes}, only those that
    change), and the choices made ([(file, note)])."""
    if not fa or not fb:
        return ({} if fa else dict(fb)), ({} if fb else dict(fa)), [("*", "copied whole")]
    ha, hb = _load(fa.get(INDEX), []) or [], _load(fb.get(INDEX), []) or []
    merged, notes = {}, []
    names = sorted({p for p in list(fa) + list(fb) if not p.startswith(history.FOLDER + "/")})
    for p in names:
        da, db = fa.get(p), fb.get(p)
        if da is None or db is None or same(p, da, db):
            merged[p] = da if da is not None else db
            continue
        here = []
        base = p if "/" not in p else None  # a file in a subfolder (old/) is no seed file
        if base == GAME:
            merged[p] = _dump(merge_game_json(_load(da, {}), _load(db, {}), ha, hb, here))
        elif base == TEMPLATES:
            merged[p] = _dump(merge_templates(_load(da, {}), _load(db, {}), ha, hb, here))
        elif base and MEMORY.match(base):
            merged[p] = _dump(merge_blocks(_load(da, {}), _load(db, {}), here), indent=0)
        elif base and JOINS.match(base):
            merged[p] = _dump(merge_joins(_load(da, []), _load(db, [])), indent=0)
        elif base and SIDE.match(base):
            merged[p] = json.dumps(merge_side(_load(da, {}), _load(db, {}))).encode("utf-8")
        elif base and LINES.match(base):
            merged[p] = _dump(merge_lines(_load(da, {}), _load(db, {})), indent=0)
        elif base and STORY.match(base):  # the story so far: the side that translated more blocks
            ca, cb = story_count(da), story_count(db)
            side = more((ca, da), (cb, db), None, None)
            merged[p] = db if side == "b" else da
            here.append(f"{side} (blocks {ca} / {cb})")
        elif base == GLYPHS:
            ca, cb = glyph_count(da), glyph_count(db)
            side = more((ca, da), (cb, db), None, None)  # a tie: the same table whichever side is first
            merged[p] = db if side == "b" else da
            here.append(f"{side} (glyphs {ca} / {cb})")
        elif base == SCREENS:
            ca, cb = screens_count(da), screens_count(db)
            side = more((ca, da), (cb, db), None, None)
            merged[p] = db if side == "b" else da
            here.append(f"{side} (screens {ca} / {cb})")
        else:
            here.append("differs: each side keeps its own")
            merged[p] = None
        notes += [(p, n) for n in here]
    hist, shared = merge_history(fa, fb)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outs = []
    for side in (fa, fb):
        own = [e for e in (_load(side.get(INDEX), []) or []) if own_line(e)]
        out, n = {}, 0
        idx = sorted(shared + own, key=lambda e: (e.get("time", ""), e["id"]))
        for p, d in merged.items():
            if d is not None and not same(p, side.get(p), d):
                out[p] = d
                if "/" not in p:  # a seed file the page's Undo can put back
                    e = sync_line(idx, p, side.get(p), stamp, n)
                    n += 1
                    if e["copy"]:
                        out[f"{history.FOLDER}/{e['copy']}"] = side[p]
        idx = idx[-history.KEEP:]
        kept = {e["id"] for e in idx}
        for p, d in hist.items():  # the copies of the lines kept (history.keep drops the others')
            if p[len(history.FOLDER) + 1:].split(".", 1)[0] in kept and side.get(p) != d:
                out[p] = d
        if idx and (idx != (_load(side.get(INDEX), []) or [])):
            out[INDEX] = _dump(idx)
        outs.append(out)
    return outs[0], outs[1], notes


def merge_root(fa, fb):
    """The files at the seeds' root: labels.json unioned (where both name a label differently,
    one of them, the same whichever side is given first)."""
    la, lb = _load(fa.get(LABELS), {}) or {}, _load(fb.get(LABELS), {}) or {}
    both = {**lb, **la}
    for k in set(la) & set(lb):
        if tie(la[k], lb[k]) == "b":
            both[k] = lb[k]
    out_a = {LABELS: _dump(both)} if both and both != la else {}
    out_b = {LABELS: _dump(both)} if both and both != lb else {}
    return out_a, out_b


# ---- the server's side ----------------------------------------------------------------------

class Hold:
    """A sync's hold on a live server (`/seed/hold`, `/seed/release`).

    The server keeps each game's seed in memory while it is played (its memory, lines, glossary,
    glyph table, windows, rhythm, the learning's screens) and writes whole files from that state
    later: a file a sync wrote would be overwritten by the next save, and a sync reading while a
    save is under way could take a file from before it. So a sync first holds the server:

    - the translation lock is taken (a translation under way ends first; automatic mode skips
      its screens, a key press waits);
    - every session saves what it holds, the learning thread under way ends, the sessions are
      closed (each glossary's end-of-session pass) and cut from their seed, so a save still
      coming from a thread started before does nothing;
    - the seed page refuses edits.

    `release` (or SECONDS after the hold, whatever happens to the sync) gives the lock back; each
    game's next screen opens its seed again from disk, as merged."""

    SECONDS = 180
    WAIT = 30  # seconds to wait for a translation under way

    def __init__(self):
        self.token = None
        self.timer = None
        self.mutex = threading.Lock()

    @property
    def held(self):
        return self.token is not None

    def hold(self, lock, handler, seconds=None):
        """Holds the server (`handler`: the server's Handler class). Returns (token, closed
        labels, error)."""
        with self.mutex:
            if self.token is not None:
                return None, [], "a sync holds the server already"
            if not lock.acquire(timeout=self.WAIT):
                return None, [], "a translation is still under way"
            try:
                sessions = list(handler.sessions.items())
                for _, s in sessions:
                    flush(s)
                handler.close_sessions()
                for _, s in sessions:
                    cut(s)
            except Exception as e:
                lock.release()
                return None, [], f"could not save the sessions: {e!r}"
            self.token = uuid.uuid4().hex
            seconds = min(max(float(seconds or self.SECONDS), 5.0), 900.0)
            self.timer = threading.Timer(seconds, self.release, (lock, self.token))
            self.timer.daemon = True
            self.timer.start()
            return self.token, [label for label, _ in sessions], None

    def release(self, lock, token):
        """Ends the hold `token` (a later hold is never ended by an earlier one's timer)."""
        with self.mutex:
            if token is None or token != self.token:
                return False
            self.token = None
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            lock.release()
            return True


def flush(session):
    """Everything a session holds written to its seed now, its learning thread ended first."""
    play = getattr(session, "play", None)
    deadline = time.monotonic() + 20
    while play is not None and getattr(play, "busy", False) and time.monotonic() < deadline:
        time.sleep(0.1)
    for part in ("memory", "lines", "glyphs", "play", "glossary", "story"):
        obj = getattr(session, part, None)
        if obj is not None and hasattr(obj, "save"):
            obj.save()


def cut(session):
    """A closed session cut from its seed: nothing it still holds is written there again."""
    for part in ("memory", "lines", "glyphs", "play", "glossary", "story"):
        obj = getattr(session, part, None)
        if obj is not None:
            obj.save = lambda *a, **k: None
    for part in ("rhythm", "glossary", "story"):
        obj = getattr(session, part, None)
        if obj is not None and hasattr(obj, "seed"):
            obj.seed = None
    session.seed = None
