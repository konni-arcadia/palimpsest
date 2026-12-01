# SPDX-License-Identifier: AGPL-3.0-only
"""The context a human translator would have: the game's sheet and its story so far.

The translation call otherwise sees the screen, the last 12 blocks, the speakers' plates and the
glossary's terms on screen: nothing of the game itself, nothing older than a dozen blocks, and
nothing after a restart. Here, per game and destination language:

1. **The sheet** (`sheet.<target>` of the seed's game.json), prepared once by one call with the
   web when the game is first identified, next to its names (names.py: the same trigger and the
   same route through the "Model backend" setting), or on demand from the seed page:

       {"status", "at", "cost", "journal", "error",
        "tone": {"genre", "era", "register", "humour", "darkness", "notes", "by"},
        "narrator": {"voice", "by"},
        "characters": {original: {"name", "also", "age", "register", "politeness", "tics", "dialect",
                                  "catchphrases", "notes", "sound", "by", "met"}},
        "address": {"A|B": {"a", "b", "form": "familiar" | "formal", "since", "at", "why", "by", "met"}}}

   `by` is "sheet" (the call), "story" (the summary's update in play) or "owner" (the seed
   page): the owner's edits always win, nothing else ever changes them. `address` is how A says
   "you" to B (tu or vous in French): it can change at a story point; the latest form is kept,
   with the block it changed at (`since`, `at`) and why.

   **Spoilers.** A character not met in play is masked on the seed page, an address row until
   both are met (`met`, set when the character's name or plate is on a screen translated:
   `Story.meet`). The tone and the narrator are written spoiler-free by the call. The log line
   gives counts only; the journal keeps the call.

2. **The story so far** (`story.<target>.json` in the seed): a rolling summary written every
   EVERY translated blocks by a cheap call through the same backend (SUMMARY_MODEL), which also
   updates the address table from what it read; and the last KEPT history blocks, so a reload or
   a restart resumes the context (`Story.resume`).

       {"count", "summary": {"text", "upto", "at", "journal", "cost"}, "history": [{"n", "japanese", "translation", "speaker"}]}

3. **In the request** (`Story.context`): one text block first in the message, before the history
   and the screen: the tone, the narrator, the characters met (with how they speak), the address
   rows between them, and the summary. It changes only when a character is met or a summary is
   written, so on the API it is a cache prefix (a cache mark of its own after the system prompt's):
   a screen pays a cache read for it, not its full price.

4. **The sheet feeds back.** Plates and names on screen mark characters met; an answer whose
   speaker says tu where the address table says vous (`check`: French only so far; vous where
   it says tu is not checked, vous being the plural too) is asked again once, naming the pairs,
   as the names check does.
"""

import json
import re
import threading
import time
import unicodedata
from pathlib import Path

from palimpsest import glossary as terms
from palimpsest.languages import DESTINATIONS

BY = "sheet"
MODEL = "claude-opus-5-5"          # the sheet: one call per game, with the web
SUMMARY_MODEL = "claude-haiku-5-5"  # the summary: every EVERY blocks, cheap
EVERY = 25                          # translated blocks between two summaries
KEPT = 60                           # history blocks kept in the seed
RESUME = 12                         # given back to a session at its start (translate.HISTORY)
CHARACTERS = 30                     # asked at most
GIVEN = 24                          # met characters given with a request at most (the most recent first)
SUMMARY_WORDS = 250
RETRY_AFTER = 3600
FILE = "story.{target}.json"
FORMS = ("familiar", "formal")
TONE = ("genre", "era", "register", "humour", "darkness", "notes")
VOICE = ("name", "also", "age", "register", "politeness", "tics", "dialect", "catchphrases", "notes")
SOUND = "sound"  # how a character would sound if voiced (speech.py casts by it); not in the request

# The second person's words per destination, to check an answer against the address table: a
# word of one form only. Languages without it here are not checked (the table is still given).
ADDRESS_WORDS = {
    "fr": {"familiar": {"tu", "te", "t", "toi", "ton", "ta", "tes", "tien", "tienne", "tiennes"},
           "formal": {"vous", "votre", "vos", "vôtre", "vôtres"}},
}

SHEET_SYSTEM = """You prepare the translator's sheet for a Japanese video game before it is \
translated into {language}: what a human translator would know of the game before starting, so \
that every screen keeps the game's tone and each character's voice.

Use what you know of the game and search the web (its localisations, wikis, reviews) to describe:
- tone: genre; era and setting; the register of its writing (literary, plain, slangy, archaic); \
its humour (none, puns, slapstick, dry); how dark it is; and notes for a translator (how the \
official localisation handled it, recurring wordplay). Never name a plot event, a twist or an \
ending, nor a character, place or term the player does not meet in the first hour: this is \
read by a player who has not played.
- narrator: the voice of the narration and of the game's own text to the player, when there is \
narration ("" when there is none).
- characters: at most {most}, the main ones and those met early first. original: the name exactly \
as the Japanese game writes it in its dialogue (kana or kanji). also: the other forms the game \
writes for them on screen, comma-separated: the name plate when it differs (a plate in katakana, \
ホシノ for 星野), a title with the name, a nickname ("" when none). name: as the \
{language} release writes it, else the English one, else a romanization; use the glossary given \
when it has the name. For each, how they speak in the Japanese and how to render it in \
{language}: age (as when first met), register, politeness, verbal tics, dialect or accent, \
catchphrases, notes; and sound: how they would sound if voiced, in a few words, gender first \
(a young woman, bright and quick; an old man, gravelly). Describe each one only as the player first meets them: no later identity, \
allegiance, relation revealed later or fate.
- address: for pairs of the characters above (a and b: their original, as above) who talk to \
each other early in the game, how A \
says "you" to B in {language} ({address}) at the start of the game: familiar or formal, with why \
(friends since childhood, a lawyer to a judge). At most 40 pairs; both directions when they differ."""

SHEET_SCHEMA = {"type": "object", "properties": {
    "tone": {"type": "object", "properties": {k: {"type": "string"} for k in TONE},
             "required": list(TONE), "additionalProperties": False},
    "narrator": {"type": "string"},
    "characters": {"type": "array", "items": {"type": "object", "properties": {
        "original": {"type": "string"}, **{k: {"type": "string"} for k in VOICE + (SOUND,)}},
        "required": ["original", *VOICE, SOUND], "additionalProperties": False}},
    "address": {"type": "array", "items": {"type": "object", "properties": {
        "a": {"type": "string"}, "b": {"type": "string"}, "form": {"type": "string", "enum": list(FORMS)},
        "why": {"type": "string"}}, "required": ["a", "b", "form", "why"], "additionalProperties": False}}},
    "required": ["tone", "narrator", "characters", "address"], "additionalProperties": False}

SUMMARY_SYSTEM = """You keep the "story so far" of a Japanese video game being played and \
translated into {language}, for its translator: a summary of what the player has seen, so that \
later screens are translated knowing who is who, where they are and what happened.

You get the summary so far (maybe empty), the characters known, how they say "you" to each \
other ({address}), and the screens translated since the summary (Japanese → translation, with \
the speaker when known). Answer:
- summary: the story so far, rewritten to include the new screens, at most {words} words, in \
English: who the player character is, where they are, who they met and how they relate, what is \
going on now. Only what the screens showed: nothing from what you may know of the game beyond them.
- address: every pair whose form of "you" the new screens show, as the translation wrote it or \
as it should be: a (the speaker) and b (the one spoken to), each as the Japanese name in the \
characters list (or as on screen), form familiar or formal, and changed: true only when the \
screens show the relation change (a promotion, a quarrel, a confession), with why. [] when the \
screens show none."""

SUMMARY_SCHEMA = {"type": "object", "properties": {
    "summary": {"type": "string"},
    "address": {"type": "array", "items": {"type": "object", "properties": {
        "a": {"type": "string"}, "b": {"type": "string"}, "form": {"type": "string", "enum": list(FORMS)},
        "changed": {"type": "boolean"}, "why": {"type": "string"}},
        "required": ["a", "b", "form", "changed", "why"], "additionalProperties": False}}},
    "required": ["summary", "address"], "additionalProperties": False}

RULES = """How to use what follows: it is what a translator knows of this game. Keep the tone \
and each character's voice as described, in every line they say; say "you" between two \
characters as the address list says (it is the latest form; a change the screen itself shows \
wins); the story so far and the sheet are context only: translate what is on screen, never add \
a name, a fact or a line from them."""


def norm(text):
    return unicodedata.normalize("NFKC", text or "").replace(" ", "").replace("　", "")


def words_of(code):
    """The destination's address words, (familiar, formal) as written: "tu", "vous"."""
    said = (DESTINATIONS[code].get("address") or "").split(" or ")
    return (said[0], said[1]) if len(said) == 2 else ("", "")


# ---- the sheet ----------------------------------------------------------------------------------

def sheet(data, target):
    return ((data or {}).get("sheet") or {}).get(target) or {}


def needed(data, target, now=None):
    """Whether the game's sheet should be prepared at a start: an identified game (as for its
    names), no sheet yet, none running or failed in the last RETRY_AFTER s."""
    ident = (data or {}).get("identity") or {}
    if not ident.get("id") or not ident.get("title") or ident.get("how") in (None, "", "unknown") \
            or (ident.get("confidence") or 0) < 0.6:
        return False
    s = sheet(data, target)
    if s.get("status") == "done" or s.get("characters") or s.get("tone"):
        return False
    if s.get("status") in ("running", "failed") and (now or time.time()) - s.get("at", 0) < RETRY_AFTER:
        return False
    return True


def request(ident, target, glossary=None):
    """The sheet call's message: the game, and the names already agreed (names.py) so the sheet
    writes them the same way."""
    lines = [f"Game: {ident.get('title')}" + (f" (Western release: {ident['family']})" if ident.get("family")
                                               and ident.get("family") != ident.get("title") else ""),
             f"System: {ident.get('system')}. Japanese release: {ident.get('dump') or ident.get('title')}.",
             f"Destination language: {DESTINATIONS[target]['name']}."]
    people = [f"{t} → {e['translation']}" for t, e in (glossary or {}).items()
              if e.get("translation") and (e.get("kind") == "character" or e.get("by") not in terms.MINE)]
    if people:
        lines.append("Glossary of this game's names (write the characters' names as given): " + "; ".join(people[:80]))
    return [{"type": "text", "text": "\n".join(lines)}]


def research(client, ident, target, glossary=None, ask=None):
    if ask is None:
        from palimpsest.ask.common import ask
    lang = DESTINATIONS[target]
    system = SHEET_SYSTEM.format(language=lang["name"], most=CHARACTERS, address=lang.get("address") or "one form")
    got, stats = ask(client, system, request(ident, target, glossary), SHEET_SCHEMA, effort="medium",
                     max_tokens=16000, model=MODEL, web=True)
    return got, stats


def resolve(chars, name):
    """The character (its original) a name stands for: its original, its name in full or its
    first word ("Citan" for Citan Uzuki), or a plate in kana inside a kanji name or a title
    (村長リー for 村長); None when none."""
    n = norm(name)
    if not n:
        return None
    if n in chars:
        return n
    low = n.lower()
    for orig, c in chars.items():
        full = c.get("name") or ""
        if low in (norm(full).lower(), norm(full.split(" ")[0]).lower()) or n in aliases(c):
            return orig
    if terms.JAPANESE.search(n) and len(n) >= 2:
        for orig in chars:
            if len(orig) >= 2 and (orig in n or n in orig):
                return orig
    return None


def aliases(c):
    """The other forms a character is written in on screen (its plate, a title)."""
    return [norm(x) for x in re.split(r"[,、，/]", (c or {}).get("also") or "") if norm(x)]


def mine(e):
    return (e or {}).get("by") == "owner"


def pair(a, b):
    return f"{norm(a)}|{norm(b)}"


def apply(old, got, now=None):
    """A new sheet's answer merged into the sheet kept (`old`, changed in place): the owner's
    entries stay as they are, a character's `met` is kept. Returns (characters added, kept)."""
    now = now or time.time()
    got = got or {}
    tone = {k: (got.get("tone") or {}).get(k, "") for k in TONE}
    if not mine(old.get("tone")):
        old["tone"] = {**tone, "by": BY}
    if not mine(old.get("narrator")):
        old["narrator"] = {"voice": got.get("narrator") or "", "by": BY}
    chars = old.setdefault("characters", {})
    added = kept = 0
    for c in (got.get("characters") or [])[:CHARACTERS]:
        orig = norm(c.get("original"))
        if not orig or not terms.JAPANESE.search(orig):
            continue
        there = chars.get(orig)
        if mine(there):
            kept += 1
            continue
        chars[orig] = {**{k: (c.get(k) or "").strip() for k in VOICE + (SOUND,)}, "by": BY,
                       "met": bool((there or {}).get("met"))}
        added += there is None
    rows = old.setdefault("address", {})
    for r in got.get("address") or []:
        # Asked as written in Japanese, a pair often comes back by the characters' names.
        a, b = resolve(chars, r.get("a")), resolve(chars, r.get("b"))
        if not a or not b or a == b or r.get("form") not in FORMS:
            continue
        key = pair(a, b)
        if (rows.get(key) or {}).get("by") in ("owner", "story"):
            continue  # play or the owner said otherwise since
        rows[key] = {"a": a, "b": b, "form": r["form"], "since": 0, "at": now, "why": r.get("why") or "", "by": BY,
                     "met": bool((rows.get(key) or {}).get("met"))}
    return added, kept


def counts(s):
    chars = s.get("characters") or {}
    return {"characters": len(chars), "met": sum(bool(c.get("met")) for c in chars.values()),
            "address": len(s.get("address") or {})}


def run(seed, target, client, ident=None, journal=None, on_done=None, ask=None, log=print, close=False):
    """Prepares the sheet of `seed`'s game and writes it into game.json (meant for its own thread:
    `start`). `journal(record)` keeps the call (with the sheet); the log line has counts only.
    `on_done(sheet)` hands it to the running session. Returns the sheet written."""
    data = seed.read()
    ident = ident or data.get("identity") or {}
    glossary = (data.get("glossary") or {}).get(target) or {}
    seed.update(lambda d: d.setdefault("sheet", {}).setdefault(target, {}).update(status="running", at=time.time()))
    from palimpsest import journal as journals
    rid = journals.new_id()
    t = time.perf_counter()
    try:
        got, stats = research(client, ident, target, glossary, ask=ask)
        error = None if got and (got.get("characters") or got.get("tone")) else (
            stats.get("invalid") or stats.get("stop") or "no sheet")
    except Exception as e:
        got, stats, error = None, {"seconds": round(time.perf_counter() - t, 2)}, f"{type(e).__name__}: {e}"
    finally:
        if close and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
    cost = journals.cost(stats)
    done = (0, 0)

    def write(d):
        nonlocal done
        s = d.setdefault("sheet", {}).setdefault(target, {})
        if not error:
            done = apply(s, got)
        s.update(status="failed" if error else "done", at=time.time(), cost=cost, journal=rid)
        if error:
            s["error"] = error
        else:
            s.pop("error", None)
    seed.update(write)
    if journal is not None:
        try:
            journal({"id": rid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "sheet",
                     "label": ident.get("id") or str(seed.folder.name), "game": ident.get("title"),
                     "target": target, "errors": [error] if error else [], "stats": stats, "cost": cost,
                     "sheet": got, "added": done[0], "kept": done[1]})
        except OSError:
            pass
    after = sheet(seed.read(), target)
    log(json.dumps({"sheet": ident.get("id"), "target": target, "id": rid, "error": error, "added": done[0],
                    "kept": done[1], "searches": stats.get("web_searches", 0), "seconds": stats.get("seconds"),
                    "cost": cost, **counts(after)}), flush=True)
    if on_done is not None:
        on_done(after)
    return after


_running = set()
_lock = threading.Lock()


def start(seed, target, client, **kw):
    """`run` on its own thread, once at a time per seed and language (None when one runs)."""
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
    th = threading.Thread(target=work, daemon=True, name="sheet")
    th.start()
    return th


def running(seed, target):
    return (str(seed.folder), target) in _running


# ---- in play --------------------------------------------------------------------------------------

class Story:
    """A session's sheet and story so far for one game and language: in its seed when it has
    one (game.json's sheet, story.<t>.json), else in memory only."""

    def __init__(self, seed=None, target="fr"):
        self.seed, self.target = seed, target
        self.lock = threading.Lock()
        self.busy = False      # a summary call running
        self.dirty = False
        self.sheet = {}
        self.count, self.summary, self.history = 0, {}, []
        if seed is not None:
            self.sheet = sheet(seed.read(), target)
            kept = self._file()
            self.count = kept.get("count", 0)
            self.summary = kept.get("summary") or {}
            self.history = kept.get("history") or []

    @property
    def path(self):
        return Path(self.seed.folder) / FILE.format(target=self.target) if self.seed is not None else None

    def _file(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        except (OSError, ValueError):
            return {}

    def resume(self, n=RESUME):
        """The history a new session starts from: the last blocks translated in this game."""
        return [{k: h[k] for k in ("japanese", "translation", "speaker") if k in h} for h in self.history[-n:]]

    def said(self, entry, newer=0):
        """A block translated: into the history kept, counted towards the next summary. `newer`:
        how many of the last blocks kept are of screens after this one's (a late answer of the
        translations in flight), which it goes before."""
        with self.lock:
            self.count += 1
            newer = max(0, min(newer, len(self.history)))
            self.history.insert(len(self.history) - newer, {"n": self.count, **entry})
            del self.history[:-KEPT]
            self.dirty = True

    def due(self):
        return not self.busy and self.count - (self.summary.get("upto") or 0) >= EVERY

    def save(self):
        if not self.dirty or self.seed is None:
            return
        from palimpsest import history as edits
        with self.lock:
            data = {"count": self.count, "summary": self.summary, "history": self.history}
            self.dirty = False
        edits.write(self.path, data)

    def reload(self):
        """The sheet as the seed holds it now (the seed page edited it, a search ended)."""
        if self.seed is not None:
            self.sheet = sheet(self.seed.read(), self.target)

    # -- characters met --------------------------------------------------------------------------

    def who(self, name):
        """The character a speaker's plate or name is ({original}), or None."""
        return resolve(self.sheet.get("characters") or {}, name)

    def on_screen(self, texts):
        """The characters whose name shows in these texts (Japanese readings or answers)."""
        seen = [norm(t) for t in texts if t]
        return [o for o, c in (self.sheet.get("characters") or {}).items()
                if any(len(f) >= 2 and any(f in s for s in seen) for f in [o] + aliases(c))]

    def plates(self, blocks):
        """Play teaches the sheet the plates it lacks: a block whose speaker is a Japanese plate
        no character has (チナツ where the sheet writes 千夏), translated on its first line as a
        character's name ("Nina « ..."), or a plate drawn as a block of its own (チナツ → "Nina"),
        adds the plate to that character's `also`. Returns
        [(plate, original)] learnt, written to the seed."""
        chars = self.sheet.get("characters") or {}
        learnt = []
        for b in blocks or []:
            lines = [t.strip() for t in b.get("translation_lines") or [] if t.strip()]
            ja = norm(b.get("japanese"))
            if not b.get("speaker") and len(lines) == 1 and 2 <= len(ja) <= 12 and terms.JAPANESE.search(ja) \
                    and not re.search(r"[。、！？!?…・「」（）()]", ja):
                sp, head = ja, lines[0]  # a plate of its own: the block is the name (チナツ → Nina)
            else:
                sp = norm(b.get("speaker"))
                if not sp or not lines:
                    continue
                cut = terms.QUOTES.search(lines[0])
                head = lines[0][:cut.start()] if cut and cut.start() > 0 else lines[0] if len(lines) > 1 else ""
            if not terms.JAPANESE.search(sp) or len(sp) > 12 or resolve(chars, sp) or any(sp == x for x, _ in learnt):
                continue
            o = resolve(chars, head.strip(" :")) if 0 < len(head.split()) <= 3 else None
            if o and not terms.JAPANESE.search(head):
                chars[o]["also"] = ", ".join(x for x in [chars[o].get("also"), sp] if x)
                learnt.append((sp, o))
        if learnt and self.seed is not None:
            def write(d):
                cs = d.setdefault("sheet", {}).setdefault(self.target, {}).get("characters") or {}
                for sp, o in learnt:
                    if o in cs and sp not in aliases(cs[o]):
                        cs[o]["also"] = ", ".join(x for x in [cs[o].get("also"), sp] if x)
            self.seed.update(write)
        return learnt

    def meet(self, texts=(), speakers=(), glossary=None):
        """Marks met the characters on screen, the speakers' plates and the glossary's names met;
        an address row is met with both its characters. Written to the seed when it changes.
        Returns the characters met now."""
        chars = self.sheet.get("characters") or {}
        new = set(self.on_screen(texts))
        for sp in speakers:
            o = self.who(sp)
            if o:
                new.add(o)
        if glossary is not None:
            for o in chars:
                e = glossary.terms.get(o)
                if e and e.get("met"):
                    new.add(o)
        now = [o for o in new if o in chars and not chars[o].get("met")]
        for o in now:
            chars[o]["met"] = True
            chars[o]["met_at"] = self.count
        rows = []
        for r in (self.sheet.get("address") or {}).values():
            if not r.get("met") and (chars.get(r["a"]) or {}).get("met") and (chars.get(r["b"]) or {}).get("met"):
                r["met"] = True
                rows.append(r)
        if (now or rows) and self.seed is not None:
            met_rows = {pair(r["a"], r["b"]) for r in rows}

            def write(d):
                s = d.setdefault("sheet", {}).setdefault(self.target, {})
                for o in now:
                    if o in (s.get("characters") or {}):
                        s["characters"][o].update(met=True, met_at=self.count)
                for k in met_rows:
                    if k in (s.get("address") or {}):
                        s["address"][k]["met"] = True
            self.seed.update(write)
        return now

    # -- the request -------------------------------------------------------------------------------

    def context(self, title=None, reduced=False):
        """The text block given first with each request ("" when there is nothing to give).
        `reduced`: the characters' voices and the address rows only (no tone, narrator, notes or
        summary: nothing that tells the model how to write)."""
        s = self.sheet
        lang = DESTINATIONS[self.target]
        out = []
        tone = {k: v for k, v in (s.get("tone") or {}).items() if k in TONE and v and not reduced}
        if title:
            out.append(f"Game: {title}.")
        if tone:
            out.append("Tone: " + "; ".join(f"{k}: {v}" for k, v in tone.items()) + ".")
        voice = None if reduced else (s.get("narrator") or {}).get("voice")
        if voice:
            out.append(f"Narration and the game's own words: {voice}")
        chars = s.get("characters") or {}
        met = sorted((o for o, c in chars.items() if c.get("met")), key=lambda o: -(chars[o].get("met_at") or 0))[:GIVEN]
        if met:
            rows = []
            for o in met:
                c = chars[o]
                said = "; ".join(f"{k}: {c[k]}" for k in VOICE[2:] if c.get(k) and not (reduced and k == "notes"))
                rows.append(f"- {o} ({c.get('name') or '?'}): {said}")
            out.append("Characters met so far, and how they speak:\n" + "\n".join(rows))
        fam, formal = words_of(self.target)
        if fam:
            addr = [r for r in (s.get("address") or {}).values() if r["a"] in met and r["b"] in met]
            if addr:
                rows = [f"- {r['a']} → {r['b']}: {fam if r['form'] == 'familiar' else formal}"
                        + (f" (since block {r['since']}: {r['why']})" if r.get("since") else
                           (f" ({r['why']})" if r.get("why") else "")) for r in addr]
                out.append(f'How they say "you" to each other ({lang["address"]}):\n' + "\n".join(rows))
        if self.summary.get("text") and not reduced:
            out.append("The story so far (before the earlier screens listed below):\n" + self.summary["text"])
        if not out:
            return ""
        return RULES + "\n\n" + "\n\n".join(out)

    # -- the summary ---------------------------------------------------------------------------------

    def summary_request(self):
        upto = self.summary.get("upto") or 0
        new = [h for h in self.history if h.get("n", 0) > upto]
        chars = self.sheet.get("characters") or {}
        known = [f"{o} ({c.get('name')})" for o, c in chars.items() if c.get("met")]
        fam, formal = words_of(self.target)
        addr = [f"{r['a']} → {r['b']}: {r['form']}" for r in (self.sheet.get("address") or {}).values() if r.get("met")]
        text = ("Summary so far:\n" + (self.summary.get("text") or "(none yet)") +
                "\n\nCharacters known: " + (", ".join(known) or "(none)") +
                ("\n\nAddress so far:\n" + "\n".join(addr) if addr and fam else "") +
                "\n\nScreens translated since:\n" +
                "\n".join(f"- {('[' + h['speaker'] + '] ') if h.get('speaker') else ''}{h['japanese']} → {h['translation']}"
                          for h in new))
        return [{"type": "text", "text": text}], (new[-1]["n"] if new else upto)

    def summarize(self, client, ask=None, journal=None, log=print):
        """One summary call over the blocks since the last one; the address table updated from
        it (an owner's row never). Returns the stats, or None when nothing was new."""
        if ask is None:
            from palimpsest.ask.common import ask
        content, upto = self.summary_request()
        if upto <= (self.summary.get("upto") or 0):
            return None
        lang = DESTINATIONS[self.target]
        system = SUMMARY_SYSTEM.format(language=lang["name"], words=SUMMARY_WORDS,
                                       address=lang.get("address") or "one form")
        from palimpsest import journal as journals
        rid = journals.new_id()
        try:
            got, stats = ask(client, system, content, SUMMARY_SCHEMA, effort="low", max_tokens=4000,
                             model=SUMMARY_MODEL)
        except Exception as e:
            got, stats = None, {"error": f"{type(e).__name__}: {e}"}
        cost = journals.cost(stats)
        changed = []
        if got and got.get("summary"):
            with self.lock:
                self.summary = {"text": got["summary"].strip(), "upto": upto, "at": time.time(), "journal": rid,
                                "cost": cost}
                self.dirty = True
            changed = self.take_address(got.get("address") or [], upto)
            self.save()
        if journal is not None:
            try:
                journal({"id": rid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "story",
                         "label": str(self.seed.folder.name) if self.seed is not None else "", "target": self.target,
                         "errors": [] if got else [stats.get("error") or stats.get("stop") or "no summary"],
                         "stats": stats, "cost": cost, "upto": upto, "answer": got})
            except OSError:
                pass
        log(json.dumps({"story_summary": upto, "id": rid, "words": len(((got or {}).get("summary") or "").split()),
                        "address_changed": len(changed), "seconds": stats.get("seconds"), "cost": cost}), flush=True)
        return stats

    def take_address(self, rows, upto):
        """The summary's address rows into the sheet: a new pair, or a form changed (the block it
        changed at kept); an owner's row stays. Returns the rows changed."""
        chars = self.sheet.get("characters") or {}
        changed = []
        table = self.sheet.setdefault("address", {})
        for r in rows:
            a, b = self.who(r.get("a")), self.who(r.get("b"))
            if not a or not b or a == b or r.get("form") not in FORMS:
                continue  # someone the sheet does not know: a row of theirs could not be checked
            key = pair(a, b)
            old = table.get(key)
            if mine(old) or old and old["form"] == r["form"]:
                continue
            table[key] = {"a": a, "b": b, "form": r["form"], "since": upto, "at": time.time(),
                          "why": r.get("why") or "", "by": "story",
                          "met": bool((chars.get(a) or {}).get("met") and (chars.get(b) or {}).get("met"))}
            if old:
                table[key]["was"] = old["form"]
            changed.append(table[key])
        if changed and self.seed is not None:
            def write(d):
                s = d.setdefault("sheet", {}).setdefault(self.target, {}).setdefault("address", {})
                for r in changed:
                    k = pair(r["a"], r["b"])
                    if not mine(s.get(k)):
                        s[k] = r
            self.seed.update(write)
        return changed


# ---- the address check -------------------------------------------------------------------------------

def form_of(text, target):
    """The address form a translation uses: "familiar", "formal", "both" or None."""
    table = ADDRESS_WORDS.get(target)
    if not table:
        return None
    ws = {w.lower() for w in re.findall(r"[^\W\d_]+", text or "")}
    fam, formal = bool(ws & table["familiar"]), bool(ws & table["formal"])
    return "both" if fam and formal else "familiar" if fam else "formal" if formal else None


def addressee(story, block, history, speaker):
    """Who a block speaks to: the one other character its Japanese names, else the last other
    speaker of the recent history."""
    named = [o for o in story.on_screen([block.get("japanese")]) if o != speaker]
    if len(named) == 1:
        return named[0]
    for h in reversed(history[-6:]):
        o = story.who(h.get("speaker"))
        if o and o != speaker:
            return o
    return None


def check(blocks, story, history):
    """The answer's blocks against the address table: {block: [(row, form written)]} for the
    blocks whose speaker says the familiar "you" to someone the table says they address
    formally (a form the language marks by words: ADDRESS_WORDS). Not the other way: the formal
    word is also the plural (vous to a group, "vous deux"), which the table cannot tell; the
    bench's two flags of that kind were both a plural."""
    if story is None or story.target not in ADDRESS_WORDS:
        return {}
    table = story.sheet.get("address") or {}
    wrong = {}
    for b in blocks or []:
        if b.get("keep") or not b.get("japanese"):
            continue
        a = story.who(b.get("speaker")) or story.who((b.get("japanese") or "").split("\n")[0])
        if not a:
            continue
        to = addressee(story, b, history, a)
        row = table.get(pair(a, to)) if to else None
        if not row:
            continue
        got = form_of(" ".join(b.get("translation_lines") or []), story.target)
        if got == "familiar" and row["form"] == "formal":
            wrong.setdefault(b.get("block"), []).append((row, got))
    return wrong


def note(wrong, story):
    fam, formal = words_of(story.target)
    chars = story.sheet.get("characters") or {}
    name = lambda o: (chars.get(o) or {}).get("name") or o
    rows = [f"Block {b}: {name(r['a'])} says \"{fam if r['form'] == 'familiar' else formal}\" to {name(r['b'])}"
            f" (the translation wrote \"{fam if got == 'familiar' else formal}\")"
            for b, items in wrong.items() for r, got in items]
    return ("The translation addressed someone otherwise than this game's address list:\n" + "\n".join(rows) +
            "\nTranslate these blocks again with that form, unless the screen itself shows the relation change "
            "or the speaker addresses several people.")
