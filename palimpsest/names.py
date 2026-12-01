# SPDX-License-Identifier: AGPL-3.0-only
"""A game's proper names agreed before play, then kept from screen to screen (game onboarding).

The glossary (glossary.py) otherwise learns names only as translation meets them, so they drift:
one screen writes a hero "Kealin", the next "Kaelin"; a mayor is "Maire Taro", then "chef Taro".
Here, the first time a game is identified and its seed has no names yet (or on demand from the
seed page), one model call searches the web for the established names in the destination
language: characters, places, key items, factions and recurring terms, from

    1. the official localisation in the destination language (a court drama in French:
       星野 is "Kaelin Ward");
    2. else the official English localisation, its generic words put in the destination
       language (ミナト村, Minato Village: "village de Minato");
    3. else a recognised fan translation;
    4. else the usual romanization, with a low confidence.

The call goes through the "Model backend" setting like every other call (common.ask with
`web`): on the API, its web search and fetch tools; on the subscription, Claude Code's
WebSearch and WebFetch, at $0. It runs on its own thread and never holds up a screen.

Each name becomes a glossary entry (`glossary.<target>` of the seed's game.json):

    {"translation", "short", "by": "names", "kind", "source", "url", "confidence", "met": false}

`by: "names"` ranks above the translator's own entries ("api"), which it replaces, and below a
person's (owner, player, official), which it never touches (`rank`). `met` turns true when the
name is first on screen in play (Glossary.on_screen): until then the seed page masks it (a
name agreed in advance can be a spoiler) and nothing but the journal prints it. The call's
state is kept beside the glossary, in `names.<target>` of game.json:

    {"status": "running" | "done" | "failed", "at", "count", "searches", "cost", "journal",
     "error", "seen": {katakana: screens}}

`seen` counts the katakana words met in play that no entry covers (`unknown`); a search made
on demand is given them, the most frequent first, with the names the translator learnt (a
plate's katakana, ヤノ, where the game writes 矢野 in its dialogue), to resolve.

In play, `check` compares each translated block with the glossary's names its Japanese shows:
a near spelling of a single-word name (Kealin for Kaelin, same consonants) is corrected in
place, at no cost; a name whose form differs otherwise (chef Taro for Maire Taro, Minato
for village de Minato) is reported, and the pipeline asks the screen again once, naming it, when
the entry is not the translator's own.
"""

import json
import re
import threading
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from palimpsest import glossary as terms
from palimpsest.languages import DESTINATIONS

BY = "names"
KINDS = ("character", "place", "item", "faction", "term")
SOURCES = ("official", "official-en", "fan", "romanized")  # in the order they are preferred
MODEL = "claude-opus-5-5"
MOST = 80           # names asked at most
SEEN_ASKED = 40     # katakana words met in play given to a search made on demand
RETRY_AFTER = 3600  # seconds before a failed search is tried again at a game's start
KATAKANA = re.compile(r"[ァ-ヺー]{3,}")

SYSTEM = """You prepare the names glossary of a Japanese video game before it is translated into \
{language}, so that every name is written the same way on every screen, as the game's players know it.

Search the web for the game's established names. For each name, use the first of these that exists:
1. the official {language} localisation of this game (or of the same game on another platform);
2. the official English localisation; then write its generic words in {language} (a village, a \
mayor, a sword) and keep the proper name as the English release spells it;
3. a recognised fan translation (name the project in the url field or the source page);
4. otherwise the usual romanization of the Japanese, with a confidence of 0.3 at most.

List the main characters (with the title the game gives them, as in 村長タロウ), the places (towns, \
villages, regions, countries, as written on screen: ミナト村), key items, factions and recurring \
terms of the game's world. Early-game names first. At most {most} entries. The original is \
the name exactly as the Japanese game writes it on screen, in kana or kanji (a character known \
by his family name in the dialogue gets that form, 星野; add a second entry for a full name \
only if the game writes it). Never invent a name or a source: when unsure, lower the confidence. \
short: the shorter form the localisation itself uses where space is tight, or "". \
url: the page where you found the name (or "" for a romanization). confidence: 0 to 1, how sure \
it is that this is the form the {language} players know."""

SCHEMA = {"type": "object", "properties": {"names": {"type": "array", "items": {
    "type": "object",
    "properties": {"original": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)},
                   "name": {"type": "string"}, "short": {"type": "string"},
                   "source": {"type": "string", "enum": list(SOURCES)}, "url": {"type": "string"},
                   "confidence": {"type": "number"}},
    "required": ["original", "kind", "name", "short", "source", "url", "confidence"],
    "additionalProperties": False}}},
    "required": ["names"], "additionalProperties": False}


def rank(e):
    """Who wins a glossary term: the translator's entry 0, a name agreed in advance 1, a
    person's (owner, player, official) 2."""
    by = (e or {}).get("by", "api")
    return 0 if by in terms.MINE else 1 if by == BY else 2


def state(data, target):
    """The names call's state for `target` in a game.json's data ({} when never made)."""
    return ((data or {}).get("names") or {}).get(target) or {}


def needed(data, target, now=None):
    """Whether a game whose game.json holds `data` should have its names searched at start: an
    identified game, no names yet, no search running or failed in the last RETRY_AFTER s."""
    ident = (data or {}).get("identity") or {}
    if not ident.get("id") or not ident.get("title") or ident.get("how") in (None, "", "unknown") \
            or (ident.get("confidence") or 0) < 0.6:
        return False  # a game not identified for sure: its names could be another game's
    if any(e.get("by") == BY for e in ((data.get("glossary") or {}).get(target) or {}).values()):
        return False
    s = state(data, target)
    if s.get("status") == "done":
        return False
    if s.get("status") in ("running", "failed") and (now or time.time()) - s.get("at", 0) < RETRY_AFTER:
        return False
    return True


def request(ident, target, seen=()):
    """The user message of the call: what the game is, and the katakana words met in play."""
    lines = [f"Game: {ident.get('title')}" + (f" (Western release: {ident['family']})" if ident.get("family")
                                               and ident.get("family") != ident.get("title") else ""),
             f"System: {ident.get('system')}. Japanese release: {ident.get('dump') or ident.get('title')}.",
             f"Destination language: {DESTINATIONS[target]['name']}."]
    if seen:
        lines.append("Words met in play so far that may be names, as the game writes them (include those that "
                     "are, with this exact original, even when the game also writes the name otherwise): "
                     + "、".join(seen))
    return [{"type": "text", "text": "\n".join(lines)}]


def research(client, ident, target, seen=(), ask=None):
    """One call with the web: (entries [{original, kind, name, short, source, url, confidence}],
    stats). `ask` is common.ask (given, so tests need no client)."""
    if ask is None:
        from palimpsest.ask.common import ask
    system = SYSTEM.format(language=DESTINATIONS[target]["name"], most=MOST)
    got, stats = ask(client, system, request(ident, target, seen), SCHEMA, effort="medium", max_tokens=16000,
                     model=MODEL, web=True)
    return clean((got or {}).get("names")), stats


def clean(entries):
    """The entries kept from an answer: an original with Japanese in it, a name, one per original
    (the most confident)."""
    out = {}
    for e in entries or []:
        orig = unicodedata.normalize("NFKC", (e.get("original") or "").strip()).replace(" ", "")
        name = (e.get("name") or "").strip()
        if not orig or not name or not re.search(r"[぀-ヿ一-鿿]", orig) or terms.norm(orig) == terms.norm(name):
            continue
        try:
            conf = max(0.0, min(1.0, float(e.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        e = {**e, "original": orig, "name": name, "confidence": round(conf, 2)}
        if orig not in out or conf > out[orig]["confidence"]:
            out[orig] = e
    return list(out.values())


def apply(glossary, entries):
    """Puts the entries into one language's glossary ({term: entry}), in place: a new term, one
    the translator chose (its screens and `met` kept), or an agreed name the new one is not worse
    than (`better`); a person's entry stays. Returns (added, replaced, kept)."""
    added = replaced = kept = 0
    for n in entries:
        term = n["original"]
        old = glossary.get(term)
        if old is not None and (rank(old) > 1 or rank(old) == 1 and better(old, n)):
            kept += 1
            continue
        entry = {"translation": n["name"], "short": n.get("short") or "", "by": BY, "kind": n.get("kind"),
                 "source": n.get("source"), "url": n.get("url") or "", "confidence": n.get("confidence", 0.5),
                 "met": bool(old and old.get("met"))}
        if old is not None and old.get("screens"):
            entry["screens"] = old["screens"]
        if old is None:
            added += 1
        elif old.get("translation") != entry["translation"] or old.get("by") != BY:
            replaced += 1
        glossary[term] = entry
    return added, replaced, kept


def better(old, new):
    """Whether an agreed name already kept beats a new search's for the same term: a source
    earlier in SOURCES (the destination's localisation over the English one), else more
    confidence. A search made again does not trade an official name for a guess."""
    so = SOURCES.index(old.get("source")) if old.get("source") in SOURCES else len(SOURCES)
    sn = SOURCES.index(new.get("source")) if new.get("source") in SOURCES else len(SOURCES)
    return so < sn or so == sn and (old.get("confidence") or 0) > (new.get("confidence") or 0)


def summary(data, target):
    """What the log may say about a game's names: counts only, never a name not met."""
    g = ((data.get("glossary") or {}).get(target) or {})
    mine = [e for e in g.values() if e.get("by") == BY]
    return {"names": len(mine), "met": sum(bool(e.get("met")) for e in mine),
            "sources": dict(Counter(e.get("source") for e in mine))}


def run(seed, target, client, ident=None, journal=None, on_done=None, ask=None, log=print, close=False):
    """Searches the names of `seed`'s game and writes them in its game.json: the whole onboarding,
    meant for its own thread (`start`). `journal(record)` keeps the call's record (the journal
    may show the names); the log line has counts only. `on_done(glossary)` hands the new
    glossary to the running session. `close`: the client is the call's own, closed after.
    Returns the state written."""
    data = seed.read()
    ident = ident or data.get("identity") or {}
    # Words met in play to resolve: the names the translator learnt (a plate's katakana, ヤノ,
    # which the game may write in kanji elsewhere), then the katakana words no entry covers.
    learnt = [t for t, e in ((data.get("glossary") or {}).get(target) or {}).items()
              if rank(e) == 0 and terms.JAPANESE.search(t) and len(terms.letters(t)) <= 12]
    counted = [w for w, _ in sorted(state(data, target).get("seen", {}).items(), key=lambda kv: -kv[1])]
    seen = list(dict.fromkeys(learnt + counted))[:SEEN_ASKED]
    stamp = {"status": "running", "at": time.time()}
    seed.update(lambda d: d.setdefault("names", {}).setdefault(target, {}).update(stamp))
    from palimpsest import journal as journals
    rid = journals.new_id()
    t = time.perf_counter()
    try:
        entries, stats = research(client, ident, target, seen, ask=ask)
        error = None if entries else (stats.get("invalid") or stats.get("stop") or "no names found")
    except Exception as e:  # no answer: tried again at a later start (RETRY_AFTER)
        entries, stats, error = [], {"seconds": round(time.perf_counter() - t, 2)}, f"{type(e).__name__}: {e}"
    finally:
        if close and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
    cost = journals.cost(stats)
    counts = (0, 0, 0)

    def write(d):
        nonlocal counts
        g = d.setdefault("glossary", {}).setdefault(target, {})
        counts = apply(g, entries)
        s = d.setdefault("names", {}).setdefault(target, {})
        s.update(status="failed" if error else "done", at=time.time(), count=len(entries),
                 searches=stats.get("web_searches", 0), cost=cost, journal=rid)
        if error:
            s["error"] = error
        else:
            s.pop("error", None)
    seed.update(write)
    if journal is not None:
        try:
            journal({"id": rid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "names",
                     "label": ident.get("id") or str(seed.folder.name), "game": ident.get("title"),
                     "target": target, "errors": [error] if error else [], "stats": stats, "cost": cost,
                     "seen": seen, "names": entries,
                     "glossary": {"added": counts[0], "replaced": counts[1], "kept": counts[2]}})
        except OSError:
            pass
    after = seed.read()
    log(json.dumps({"names_search": ident.get("id"), "target": target, "id": rid, "error": error,
                    "added": counts[0], "replaced": counts[1], "kept": counts[2],
                    "searches": stats.get("web_searches", 0), "seconds": stats.get("seconds"), "cost": cost,
                    **summary(after, target)}, ensure_ascii=False), flush=True)
    if on_done is not None:
        on_done((after.get("glossary") or {}).get(target) or {})
    return state(after, target)


_running = set()
_lock = threading.Lock()


def start(seed, target, client, **kw):
    """`run` on its own thread, once at a time per seed and language. Returns the thread, or
    None when one is already running."""
    key = (str(seed.folder), target)
    with _lock:
        if key in _running:
            return None
        _running.add(key)

    def work():
        try:
            run(seed, target, client, **kw)
        finally:
            with _lock:
                _running.discard(key)
    th = threading.Thread(target=work, daemon=True, name="names")
    th.start()
    return th


def running(seed, target):
    return (str(seed.folder), target) in _running


# ---- in play ----------------------------------------------------------------------------------

def words(text):
    """The words of a translation with their places: [(start, end, word)]."""
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", text or "")]


def fold(w):
    return "".join(c for c in unicodedata.normalize("NFKD", w.lower()) if not unicodedata.combining(c))


def variant(a, b, loose=False):
    """Whether word `a` is another spelling of the name `b` (Kealin / Kaelin): not
    the same, both with a capital, the same consonants as romanizations differ, and close.
    `loose`: short names too, by their consonants alone (Lee / Li): enough to ask again, not to
    replace."""
    if fold(a) == fold(b) or not a[:1].isupper() or not b[:1].isupper() or min(len(a), len(b)) < (2 if loose else 3):
        return False
    ca, cb = terms.consonants(a), terms.consonants(b)
    if loose:  # the same first letter too: "Il" is not Lenny
        return bool(ca) and ca == cb and fold(a)[0] == fold(b)[0]
    return bool(ca) and ca == cb and SequenceMatcher(None, fold(a), fold(b)).ratio() >= 0.6


def holds(text, form):
    """Whether `form` is in `text` as whole words, case and accents aside."""
    t = " ".join(fold(w) for _, _, w in words(text))
    f = " ".join(fold(w) for _, _, w in words(form))
    return bool(f) and re.search(r"(^| )" + re.escape(f) + r"( |$)", t) is not None


def check(blocks, glossary):
    """Each answer block's translation against the glossary's names its Japanese shows (blocks
    as answered: japanese, translation_lines), in place. A single-word name spelt otherwise is
    corrected; a name whose form differs otherwise is reported. Returns (fixed, wrong):
    fixed [{block, term, was, now}], wrong {block: [(term, entry)]}."""
    fixed, wrong = [], {}
    for b in blocks or []:
        if b.get("keep") or not b.get("japanese"):
            continue
        lines = b.get("translation_lines") or []
        for term, e in glossary.on_screen([b["japanese"]]):
            want = e.get("translation") or ""
            forms = [f for f in (want, e.get("short")) if f]
            text = " ".join(lines)
            if not want or any(holds(text, f) for f in forms):
                continue
            ws = [w for _, _, w in words(want)]
            if len(ws) == 1:
                done = False
                for i, line in enumerate(lines):
                    for s, t, w in reversed(words(line)):
                        if variant(w, ws[0]):
                            line = line[:s] + ws[0] + line[t:]
                            fixed.append({"block": b.get("block"), "term": term, "was": w, "now": ws[0]})
                            done = True
                    lines[i] = line
                if done:
                    continue
            # The name is there in part (Taro of Maire Taro, Minato of village de Minato) or not at all.
            head = [w for w in ws if w[:1].isupper()] or ws
            if any(holds(text, w) or any(variant(x, w, loose=True) for _, _, x in words(text)) for w in head):
                wrong.setdefault(b.get("block"), []).append((term, e))
            elif terms.letters(b["japanese"]) == terms.letters(term):
                wrong.setdefault(b.get("block"), []).append((term, e))  # the block is the name alone
        b["translation_lines"] = lines
    return fixed, wrong


def note(wrong):
    """The re-ask's note for the names written otherwise than the glossary says."""
    rows = [f"Block {b}: write {term} as \"{e['translation']}\"" for b, items in wrong.items() for term, e in items]
    return ("The translation wrote names otherwise than this game's glossary:\n" + "\n".join(rows) +
            "\nTranslate these blocks again, writing each of these names exactly as given (a sentence may "
            "decline or lower-case a title word as the language wants: le maire Taro).")


def unknown(blocks, glossary):
    """The katakana words of the answer's Japanese that no glossary term covers: names, perhaps,
    for a later search (`state.seen`)."""
    known = [terms.norm(t) for t in glossary.terms]
    out = set()
    for b in blocks or []:
        for w in KATAKANA.findall(b.get("japanese") or ""):
            w = w.lstrip("ー")
            if len(w) >= 3 and not any(w in k or k in w for k in known if k):
                out.add(w)
    return sorted(out)
