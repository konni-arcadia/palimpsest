# SPDX-License-Identifier: AGPL-3.0-only
"""The polish of a scrolling passage, in the background.

Scrolling narration is translated as it comes, line by line, so that the player reads it as it
scrolls: each request has the passage so far and may revise the lines still on screen
(pipeline.SCROLL), but a line is often translated before the end of its sentence is seen. Those
lines are provisional (memory.Lines). Once the passage ends (its text stops or leaves the
screen, another screen is translated), one call through the model backend translates the whole
passage again at once, with the dialogue before it, the glossary's terms in it and the story's
context when it is on: an answer per line, coherent across the passage. Its lines become final:
served as they are from then on, live, in a replay or on the seed farm, never asked again.

What the polish never changes: an owner's line. What it keeps: each line's earlier versions
(the entry's `was`) and the lines file as it was before (history.py: the seed page's Undo).

When the glossary changes (names.py, the seed page), the lines and blocks whose Japanese has a
changed term are marked for a re-check (`mark`): a passage with such a line is polished again
the next time it ends, a block is asked again the next time it shows (Pipeline.recall).
"""

import json
import threading
import time
import traceback

from palimpsest import glossary as terms
from palimpsest import history
from palimpsest import names as agreed
from palimpsest.languages import DESTINATIONS
from palimpsest.memory import FINAL, final

MODEL = "claude-opus-5-5"
EFFORT = "medium"     # in the background: no one waits for it
MAX_TOKENS = 8000
HISTORY = 12          # earlier screens given before the passage
MOST = 80             # lines of a passage polished in one call

SYSTEM = """You translate the scrolling narration of a Japanese video game into {language}, for a
player reading it in place of the Japanese, line by line, as it scrolls up the screen.

The passage was first translated line by line as it came, each line before the end of its
sentence was seen; you get it whole now, with that first translation. Translate it again as one
text: coherent from start to end, sentences carried over lines the way the Japanese carries
them, the same word for the same thing throughout, names and terms as the glossary gives them.

Each Japanese line keeps its own slot of translation, drawn where that line is: give every line
of the passage in "lines", by its number, at most {slot_lines} lines of {chars} characters each.
The slots are read one after the other, in order, so a sentence may run on from one slot to the
next; keep in each slot what its own line says as far as the language allows, without an
ellipsis the Japanese does not have. Where the first translation of a line is right, keep it."""

SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object",
        "properties": {"line": {"type": "integer"},
                       "translation_lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["line", "translation_lines"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False,
}


def due(lines, scroll):
    """Whether a passage has lines to polish: provisional ones, or lines marked for a re-check,
    that are not the owner's."""
    return any(e.get("by") != "owner" and (not final(e) or e.get("recheck")) for e in lines.passage(scroll))


def request(entries, history_before, glossary=None, story_text="", game_text=""):
    """The polish's request: the context, then the passage numbered with its first translation."""
    parts = []
    if story_text:
        parts.append({"type": "text", "text": story_text, "cache_control": {"type": "ephemeral"}})
    if history_before:
        past = "\n".join(f"- {h['japanese']} → {h['translation']}" for h in history_before)
        parts.append({"type": "text", "text": "Earlier in this session, before the passage (Japanese → translation):\n"
                                              + past})
    if game_text:
        parts.append({"type": "text", "text": game_text})
    if glossary is not None:
        found = glossary.on_screen([e["japanese"] for e in entries])
        if found:
            parts.append({"type": "text", "text": terms.listed(found)})
    rows = []
    for n, e in enumerate(entries):
        mark = " (the player's own: keep it word for word)" if e.get("by") == "owner" else ""
        rows.append(f"Line {n}: {e['japanese']} → {' / '.join(e.get('slot') or ())}{mark}")
    parts.append({"type": "text", "text": "The passage, in reading order (Japanese → first translation):\n"
                                          + "\n".join(rows)})
    return parts


def answer(entries, result, glossary=None):
    """The polish's answer as {entry index in `entries`: slot}, with names spelt as the glossary
    has them where a near spelling is all that differs (names.check), and the names still
    written otherwise: ({n: slot}, [(n, term)])."""
    got = {}
    for a in (result or {}).get("lines") or ():
        n = a.get("line")
        slot = [s.strip() for s in a.get("translation_lines") or () if s and s.strip()]
        if isinstance(n, int) and 0 <= n < len(entries) and slot:
            got[n] = slot
    wrong = []
    if glossary is not None and got:
        blocks = [{"block": n, "japanese": entries[n]["japanese"], "translation_lines": list(slot)}
                  for n, slot in got.items()]
        _, bad = agreed.check(blocks, glossary)
        got = {b["block"]: b["translation_lines"] for b in blocks}
        wrong = [(n, t) for n, items in bad.items() for t, _ in items]
    return got, wrong


def run(pipeline, session, scroll, ask=None, log=print):
    """Polishes passage `scroll` of the session's memory of lines: one call, its lines made
    final. Returns the journal's record (also given to `pipeline.on_call`), or None when there
    was nothing to do."""
    lines = session.lines
    if lines is None or not due(lines, scroll):
        return None
    if ask is None:
        from palimpsest.ask.common import ask
    with lines.lock:
        entries = lines.passage(scroll)[:MOST]
        before = [dict(slot=list(e.get("slot") or ()), state=e.get("state"), by=e.get("by")) for e in entries]
    said = {e["japanese"] for e in entries}
    past = [h for h in session.history if h.get("japanese") not in said][-HISTORY:]
    story_text = ""
    if getattr(pipeline, "story", False) and getattr(session, "story", None) is not None:
        try:
            ident = (session.seed.read().get("identity") or {}) if session.seed is not None else {}
            story_text = session.story.context(ident.get("title"), reduced=not getattr(pipeline, "story_full", False))
        except Exception:  # the story is context: the polish goes on without it
            story_text = ""
    room = lines.room(scroll) or {"chars": 40, "slot_lines": 1}
    lang = DESTINATIONS[pipeline.target]
    system = SYSTEM.format(language=lang["name"], **room)
    game = getattr(session, "game", None)
    parts = request(entries, past, session.glossary, story_text, game.text() if game is not None and game.notes else "")
    from palimpsest import journal as journals
    rid = journals.new_id()
    t = time.perf_counter()
    error, result, stats = None, None, {}
    try:
        result, stats = ask(pipeline.client, system, parts, SCHEMA, effort=EFFORT, model=MODEL, max_tokens=MAX_TOKENS)
        if not result:
            error = f"no answer ({stats.get('stop')})"
    except Exception as e:
        error, stats = f"{type(e).__name__}: {e}", {"seconds": round(time.perf_counter() - t, 2)}
    got, wrong = answer(entries, result, session.glossary)
    changed = 0
    if got:
        lines.save()
        if session.seed is not None and lines.path.exists():
            history.keep(session.seed.folder, lines.path.name, f"lines: passage {scroll} polished")
        with lines.lock:
            for n, e in enumerate(entries):
                if e.get("by") == "owner":
                    continue
                if n in got:
                    changed += lines.revise(e, got[n], by="polish", state=FINAL, why="polished")
            lines.dirty = True
        lines.save()
    cost = journals.cost(stats)
    record = {"id": rid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "polish",
              "label": session.label, "game": ((session.seed.read().get("identity") or {}).get("title")
                                               if session.seed is not None else None),
              "target": pipeline.target, "errors": [error] if error else [], "stats": stats, "cost": cost,
              "scroll": scroll, "changed": changed, "names_wrong": len(wrong),
              "lines": [{"japanese": e["japanese"], "before": b["slot"], "after": got.get(n),
                         "owner": e.get("by") == "owner"} for n, (e, b) in enumerate(zip(entries, before))]}
    if pipeline.on_call is not None:
        try:
            pipeline.on_call(record)
        except OSError:
            pass
    log(json.dumps({"polish": session.label, "scroll": scroll, "id": rid, "lines": len(entries), "changed": changed,
                    "error": error, "seconds": stats.get("seconds"), "cost": cost}, ensure_ascii=False), flush=True)
    if error:
        raise RuntimeError(f"polish of the scrolling text failed: {error}")
    return record


_running = set()
_lock = threading.Lock()


def start(pipeline, session, scroll, on_error=None, **kw):
    """`run` on its own thread, once at a time per passage. Returns the thread, or None when
    there is nothing to polish or it is already running. An error goes to `on_error(e)` (the
    server's indicator), never only to the log."""
    lines = session.lines
    if lines is None or scroll is None or not pipeline.client or not due(lines, scroll):
        return None
    key = (str(lines.path), scroll)
    with _lock:
        if key in _running:
            return None
        _running.add(key)

    def work():
        try:
            run(pipeline, session, scroll, **kw)
        except Exception as e:
            traceback.print_exc()
            if on_error is not None:
                on_error(e)
        finally:
            with _lock:
                _running.discard(key)
    th = threading.Thread(target=work, daemon=True, name="polish")
    th.start()
    return th


def running(lines, scroll):
    return (str(lines.path), scroll) in _running


# ---- the glossary changed ----------------------------------------------------------------------

def changed_terms(old, new):
    """The Japanese terms whose translation differs between two glossaries ({term: entry}):
    added, changed or deleted."""
    out = set()
    for t in set(old or {}) | set(new or {}):
        a, b = (old or {}).get(t) or {}, (new or {}).get(t) or {}
        if (a.get("translation"), a.get("short")) != (b.get("translation"), b.get("short")):
            out.add(t)
    return sorted(out)


def mark(changed, lines=None, memory=None):
    """The lines (memory.Lines) and blocks (memory.Memory) whose Japanese has a changed term,
    marked for a re-check, and saved. Returns (lines marked, blocks marked)."""
    changed = [t for t in changed if t and terms.JAPANESE.search(t)]
    if not changed:
        return 0, 0
    nl = lines.mark(changed) if lines is not None else 0
    if lines is not None:
        lines.save()
    nb = 0
    if memory is not None:
        nb = memory.mark(changed)
        memory.save()
    return nl, nb


def mark_seed(seed, target, changed, session=None):
    """`mark` on the running session's memories when there is one for this seed and language,
    else on the seed's files."""
    from palimpsest.memory import Lines, Memory
    if session is not None and getattr(session, "seed", None) is not None \
            and str(session.seed.folder) == str(seed.folder) and session.lines is not None \
            and session.lines.path == seed.lines(target):
        session.glossed = set()
        return mark(changed, session.lines, session.memory)
    return mark(changed, Lines(seed.lines(target)), Memory(seed.memory(target)))
