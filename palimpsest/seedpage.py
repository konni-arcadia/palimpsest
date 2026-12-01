# SPDX-License-Identifier: AGPL-3.0-only
"""The seed page (`/seed`): everything the server keeps about a game, shown
and corrected by hand.

A game is named by its seed's folder under the memory folder ("gba/hoshi-no-saiban",
"unknown/core__mother3"). The page reads its state (`state`) and sends one change at a time
(`edit`):

    {"game", "kind": "layout", ...}     a window, slot or variant (templates.edit)
    {"game", "kind": "glossary", "target", "term", "action": "set" | "keep" | "delete", ...}
    {"game", "kind": "names", "action": "search"}   the game's names searched on the web again
    {"game", "kind": "sheet", "target", "action": "search" | "tone" | "narrator" | "character" | "address"
                                                  | "delete" | "forget", ...}   the game's sheet (story.py)
    {"game", "kind": "rhythm", "action": "set", "wait"} | {"action": "learnt"} | {"action": "forget"}
    {"game", "kind": "game", "notes", "opens"}
    {"game", "kind": "learning", "action": "forget"}
    {"game", "kind": "undo"}

Each change keeps the file as it was in the seed's history (history.py) before writing it, and
is taken by the game's running session at once (its windows, glossary, notes, rhythm, learning),
with no restart. What the player sets is theirs: a layout's values are marked "owner" (or the
whole window or slot "kept"), a glossary entry chosen by anyone but "api", a rhythm "by":
"owner"; play never changes them.
"""

import json
import re
import time
from pathlib import Path

from palimpsest import boxlearn
from palimpsest import boxmodel
from palimpsest import games
from palimpsest import glossary as terms
from palimpsest import names as agreed
from palimpsest import polish as polishing
from palimpsest import story as stories
from palimpsest import history
from palimpsest import relearn as relearning
from palimpsest import seed as seeds
from palimpsest import templates
from palimpsest.rhythm import FEW, MOST, Rhythm

SHOTS = 24  # screens of a game shown under its layouts
ID = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._ ()'&,+-]+$")


def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def font_name(font):
    """A writer's font (path, size) as the seed names it: "stem:size"."""
    return f"{Path(font[0]).stem}:{font[1]}" if font else None


class Page:
    def __init__(self, handler):
        self.h = handler  # the server's Handler class: its pipeline, sessions and journal

    # ---- finding ------------------------------------------------------------------------------

    def root(self):
        d = self.h.pipeline.memory_dir if self.h.pipeline else None
        return Path(d) if d else None

    def folder(self, game):
        """The seed folder of a game's id, or None (an id must name a folder under the root)."""
        root = self.root()
        if root is None or not game or not ID.match(game) or ".." in game:
            return None
        f = root / game
        return f if f.is_dir() and f.resolve().parent.parent == root.resolve() else None

    def session(self, folder):
        """The running session holding this seed, or None."""
        for s in list(self.h.sessions.values()):
            if s.seed is not None and Path(s.seed.folder).resolve() == Path(folder).resolve():
                return s
        return None

    def playing(self):
        """The id of the game played last, when it has a seed."""
        s = self.h.sessions.get(self.h.last_game) if self.h.last_game else None
        root = self.root()
        if s is None or s.seed is None or root is None:
            return None
        try:
            return Path(s.seed.folder).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return None

    def labels(self, game, folder):
        """RetroArch's labels this seed was found for: those labels.json maps to it, an unknown
        seed's own, and its session's."""
        out = [k for k, v in (_json(self.root() / seeds.LABELS, {}) or {}).items() if v == game]
        if game.startswith(seeds.UNKNOWN + "/"):
            out.append(folder.name)
        s = self.session(folder)
        if s is not None:
            out.append(s.label)
        return sorted(set(out))

    def games(self):
        """Every seed: {id, title, system, playing, windows, terms}."""
        root = self.root()
        if root is None or not root.is_dir():
            return []
        now = self.playing()
        out = []
        for f in sorted(root.glob("*/*")):
            if not f.is_dir() or f.name.startswith(".") or f.parent.name.startswith("."):
                continue
            gid = f"{f.parent.name}/{f.name}"
            data = _json(f / seeds.GAME, {}) or {}
            ident = data.get("identity") or {}
            out.append({"id": gid, "title": ident.get("title") or f.name, "system": ident.get("system") or f.parent.name,
                        "playing": gid == now,
                        "windows": len((_json(f / templates.FILE, {}) or {}).get("windows") or []),
                        "terms": sum(len(v) for v in (data.get("glossary") or {}).values())})
        out.sort(key=lambda g: (not g["playing"], -g["windows"], g["title"].lower()))
        return out

    # ---- reading ------------------------------------------------------------------------------

    def _frame(self, key):
        """A screen's image for the windows that move, or None; the last SHOTS kept."""
        cache = self.__dict__.setdefault("frames", {})
        if key not in cache:
            get = getattr(self.h, "layout_frame", None)
            try:
                cache[key] = get(key) if get else None
            except (OSError, ValueError):
                cache[key] = None
            while len(cache) > 2 * SHOTS:
                cache.pop(next(iter(cache)))
        return cache[key]

    def state(self, game):
        folder = self.folder(game)
        if folder is None:
            return {"error": "no such game", "games": self.games()}
        s = self.session(folder)
        data = _json(folder / seeds.GAME, {}) or {}
        labels = self.labels(game, folder)
        size = tuple(s.size) if s is not None and s.size else None
        shots = []
        for key, sz, boxes in self.h.layout_shots(labels, SHOTS):
            shots.append({"id": key, "size": list(sz), "boxes": boxes})
        if size is None and shots:
            size = tuple(shots[0]["size"])
        # Each window with its box model (boxmodel.default: fixed at its place for one learnt
        # before the model), for the page to show what play learnt and how sure it is.
        used = [dict(w, model=boxmodel.default(w)) for w in templates.load(folder, size=size)]
        waiting = (_json(folder / templates.PROPOSED, {}) or {}).get("windows", [])
        rejected = templates.load(folder, rejected=True)
        # A window whose box moves is on a screen where its box is found: those screens' images
        # are looked at (kept here, a screen's image never changes).
        moves = any(boxmodel.moving(w.get("model")) for w in used + waiting)
        for x in shots:
            frame = self._frame(x["id"]) if moves else None
            x["windows"] = sorted({w["name"].split("#")[0] for w in templates.on_screen(
                used + waiting, x["boxes"], tuple(x["size"]), frame)})
        sizes = {tuple(x["size"]) for x in shots} | ({size} if size else set())
        sizes |= {tuple(z) for w in used for z in w.get("seen_at") or ()}
        resolved = lambda ws: {templates.res(z): [templates.at(w, z) for w in ws] for z in sizes}
        target = self.h.pipeline.target
        ladder = [font_name(f) for f in self.h.pipeline.writer.ladder]
        rhythm = (_json(folder / templates.FILE, {}) or {}).get("rhythm")
        pauses = (rhythm or {}).get("pauses") or []
        learnt = Rhythm(folder).learnt() if pauses else None
        screens = _json(folder / boxlearn.FILE, {}) or {}
        kept = screens.get("screens") or []
        files = []
        for f in sorted(folder.iterdir()):
            if f.is_file() and not f.name.endswith(".tmp"):
                n = None
                if re.match(r"^(memory|lines)\.[a-z]{2}\.json$", f.name):
                    n = len(_json(f, {}) or {})
                files.append({"name": f.name, "kb": round(f.stat().st_size / 1024, 1), "entries": n})
        return {
            "game": {"id": game, "folder": str(folder), "labels": labels, "playing": s is not None,
                     "title": (data.get("identity") or {}).get("title") or folder.name},
            "games": self.games(),
            "identity": data.get("identity"), "notes": data.get("notes") or "", "opens": data.get("opens") or "",
            "files": files, "old": (folder / "old").is_dir(),
            "layouts": {"used": used, "proposed": waiting, "rejected": rejected, "size": list(size) if size else None,
                        "at": {"used": resolved(used), "proposed": resolved(waiting), "rejected": resolved(rejected)},
                        "shots": shots, "fonts": ladder},
            "fonts": {"ladder": ladder, "style": self.style(s)},
            # Names agreed in advance and not met in play yet are masked by the page (names.py).
            "glossary": {"target": target, "terms": data.get("glossary") or {},
                         "names": {**agreed.state(data, target),
                                   "running": agreed.running(seeds.Seed(folder), target),
                                   "can": bool(self.h.pipeline.client)}},
            # The game's sheet: characters not met in play are masked by the page (story.py).
            "sheet": {"target": target, **stories.sheet(data, target),
                      "story": self.story(folder, target),
                      "running": stories.running(seeds.Seed(folder), target),
                      "can": bool(self.h.pipeline.client), "on": bool(getattr(self.h.pipeline, "story", False)),
                      "words": list(stories.words_of(target))},
            "rhythm": {"kept": rhythm, "learnt": learnt, "few": FEW, "most": MOST,
                       "floor": getattr(self.h, "stable_seconds", None)},
            "learning": {"count": screens.get("count", 0), "kept": len(kept), "every": boxlearn.KEEP,
                         "from": boxlearn.LEARN_FROM,
                         "sizes": sorted({templates.res(x["size"]) for x in kept}),
                         "boxes": round(sum(len(x.get("boxes") or ()) for x in kept) / len(kept), 1) if kept else 0,
                         "notices": s.notices if s is not None else []},
            "history": list(reversed(history.entries(folder))),
            # Translations the player marked bad from the gamepad: never given
            # from the memory again.
            "rejected": _json(folder / f"memory.{target}.rejected.json", []) or [],
        }

    @staticmethod
    def style(s):
        """The writer's style memory of the running session (Session.style; not kept in the seed):
        the font and spacing each window type and slot was first drawn in."""
        if s is None or not s.style:
            return None
        types = [{"kind": t["kind"], "glyph": round(float(t["glyph"]), 1), "narrow": t["narrow"],
                  "font": font_name(t.get("font") or t.get("picked")), "leading": t.get("leading")}
                 for t in s.style.get("types", [])]
        slots = {k: {"font": font_name(v.get("font")), "leading": v.get("leading"), "pitch": v.get("pitch")}
                 for k, v in s.style.get("slots", {}).items()}
        return {"types": types, "slots": slots}

    # ---- changing -----------------------------------------------------------------------------

    def edit(self, change):
        """One change from the page. Returns an error or None. Under templates.lock from reading
        to the session taking the result, so play cannot write its older windows in between
        (Session.keep_templates)."""
        with templates.lock:
            return self._edit(change)

    def _edit(self, change):
        folder = self.folder(change.get("game"))
        if folder is None:
            return "no such game"
        kind = change.get("kind")
        s = self.session(folder)
        relearn = kind == "learning"
        if kind == "layout":
            size = tuple(change.get("size") or (s.size if s is not None and s.size else ()) or ())
            if len(size) != 2:
                return "no screen size yet"
            used, error = templates.edit(folder, tuple(int(x) for x in size), change)
            if error:
                return error
            if change.get("action") == "reject" and s is not None:
                s.notices = [n for n in s.notices if n["window"] != change.get("window")]
        elif kind == "glossary":
            error = self.glossary(folder, change)
            if error:
                return error
            # The lines and blocks with the term are looked at again (polish.py).
            target = change.get("target") or self.h.pipeline.target
            polishing.mark_seed(seeds.Seed(folder), target, [(change.get("term") or "").strip()],
                                s if s is not None and getattr(s, "glossary", None) is not None
                                and s.glossary.target == target else None)
        elif kind == "names":
            error = self.names(folder, change, s)
            if error:
                return error
        elif kind == "sheet":
            error = self.sheet(folder, change, s)
            if error:
                return error
        elif kind == "rhythm":
            error = self.rhythm(folder, change)
            if error:
                return error
        elif kind == "game":
            def change_game(d):
                for k in ("notes", "opens"):
                    if k in change:
                        v = str(change[k] or "").strip()
                        if v:
                            d[k] = v
                        else:
                            d.pop(k, None)
            with seeds._lock:
                history.keep(folder, seeds.GAME, "notes" if "notes" in change else "utterance marks")
            seeds.Seed(folder).update(change_game)
        elif kind == "learning" and change.get("action") == "relearn":
            # The windows play learnt rebuilt with today's code from the game's recorded screens
            # (the journal's when there is one), the player's kept; undoable (relearn.py).
            if s is not None and s.play.busy:
                return "play is learning right now: try again in a moment"
            j = getattr(self.h, "journal", None)
            screens = relearning.journal_screens(j.folder, self.labels(change.get("game"), folder)) if j else None
            got = relearning.relearn(folder, screens or None)
            if got.get("error"):
                return got["error"]
        elif kind == "learning":
            if change.get("action") != "forget":
                return "unknown action"
            if not (folder / boxlearn.FILE).exists():
                return "nothing learnt"
            history.keep(folder, boxlearn.FILE, "learning forgotten")
            (folder / boxlearn.FILE).unlink()
        elif kind == "undo":
            past = history.entries(folder)
            if not past:
                return "nothing to undo"
            name = past[-1]["file"]
            relearn = name == boxlearn.FILE
            if name in (templates.FILE, templates.PROPOSED):
                with templates.lock:
                    history.undo(folder)
            elif name == seeds.GAME:
                with seeds._lock:
                    history.undo(folder)
            else:
                history.undo(folder)
            if name.endswith(".rejected.json") and s is not None and s.memory is not None:
                s.memory.reload_rejected()
            if s is not None and getattr(s, "lines", None) is not None and s.lines.path.name == name:
                s.lines.reload()  # a passage's polish undone
        else:
            return "unknown change"
        self.refresh(folder, s, relearn)
        return None

    def glossary(self, folder, change):
        target, term = change.get("target") or self.h.pipeline.target, (change.get("term") or "").strip()
        action = change.get("action")
        if not term or not re.match(r"^[a-z]{2}$", target):
            return "a term and a language"
        there = ((seeds.Seed(folder).read().get("glossary") or {}).get(target) or {})
        if action in ("keep", "delete") and term not in there:
            return "no such term"
        if action == "set":
            translation = (change.get("translation") or "").strip()
            if not translation:
                return "a translation (or delete the term)"
            entry = {**there.get(term, {}), "translation": translation, "short": (change.get("short") or "").strip(),
                     "by": "owner", "confidence": 1.0, "met": True}
            entry.pop("kana_for_kana", None)
            what = f"{term}: {'changed' if term in there else 'added'}"
        elif action == "keep":
            entry = dict(there[term])
            if change.get("value"):
                entry.update(by="owner", confidence=1.0)
            else:  # given back to the translator: it may change it again
                entry["by"] = "api"
                entry["confidence"] = terms.confidence(entry)
            what = f"{term}: {'kept' if change.get('value') else 'given back to the translator'}"
        elif action == "delete":
            entry, what = None, f"{term}: deleted"
        else:
            return "unknown action"

        def write(d):
            mine = d.setdefault("glossary", {}).setdefault(target, {})
            if entry is None:
                mine.pop(term, None)
            else:
                mine[term] = entry
        with seeds._lock:
            history.keep(folder, seeds.GAME, f"glossary {target}: {what}")
        seeds.Seed(folder).update(write)
        return None

    def names(self, folder, change, s):
        """The game's names searched on the web again, in the background (names.py)."""
        if change.get("action") != "search":
            return "unknown action"
        p = self.h.pipeline
        if not p.client:
            return "offline: no model to search with"
        if s is not None and getattr(s, "seed", None) is not None:
            started = p.onboard(s, force=True)
        else:
            from palimpsest.ask.common import client
            seed, target = seeds.Seed(folder), p.target
            before = dict((seed.read().get("glossary") or {}).get(target) or {})
            started = agreed.start(seed, target, client(p.backend), journal=p.on_call, close=True,
                                   on_done=lambda after: polishing.mark_seed(
                                       seed, target, polishing.changed_terms(before, after))) is not None
        return None if started else "a search is already running"

    @staticmethod
    def story(folder, target):
        """The story so far kept in the seed: its summary and how many blocks it has seen."""
        kept = _json(Path(folder) / stories.FILE.format(target=target), {}) or {}
        return {"count": kept.get("count", 0), "summary": kept.get("summary") or {},
                "history": len(kept.get("history") or []), "every": stories.EVERY}

    def sheet(self, folder, change, s):
        """The owner's edit of the game's sheet (marked "owner": no call changes it again), a new
        search, or the story so far forgotten."""
        target, action = change.get("target") or self.h.pipeline.target, change.get("action")
        if not re.match(r"^[a-z]{2}$", target):
            return "a language"
        p = self.h.pipeline
        if action == "search":
            if not p.client:
                return "offline: no model to search with"
            if s is not None and getattr(s, "seed", None) is not None:
                started = p.prepare_sheet(s, force=True)
            else:
                from palimpsest.ask.common import client
                started = stories.start(seeds.Seed(folder), target, client(p.backend), journal=p.on_call,
                                        close=True) is not None
            return None if started else "a search is already running"
        if action == "forget":
            path = Path(folder) / stories.FILE.format(target=target)
            if not path.exists():
                return "nothing to forget"
            history.keep(folder, path.name, f"story {target}: forgotten")
            path.unlink()
            if s is not None and getattr(s, "story", None) is not None and s.story.target == target:
                s.story = stories.Story(s.seed, target)
            return None
        text = lambda k: str(change.get(k) or "").strip()
        if action == "tone":
            what, value = "tone", {**{k: text(k) for k in stories.TONE}, "by": "owner"}
        elif action == "narrator":
            what, value = "narrator", {"voice": text("voice"), "by": "owner"}
        elif action == "character":
            orig = stories.norm(change.get("original"))
            if not orig:
                return "the name as the game writes it"
            what, value = f"character {orig}", {**{k: text(k) for k in stories.VOICE}, "by": "owner", "met": True}
        elif action == "address":
            a, b = stories.norm(change.get("a")), stories.norm(change.get("b"))
            if not a or not b or a == b or change.get("form") not in stories.FORMS:
                return "two characters and a form"
            what = f"address {stories.pair(a, b)}"
            value = {"a": a, "b": b, "form": change["form"], "since": 0, "at": time.time(), "why": text("why"),
                     "by": "owner", "met": True}
        elif action == "delete":
            which, key = change.get("which"), stories.norm(change.get("key")) if change.get("which") == "character"                 else str(change.get("key") or "")
            if which not in ("character", "address") or not key:
                return "a character or an address row"
            what, value = f"{which} {key}: deleted", None
        else:
            return "unknown action"

        def write(d):
            sh = d.setdefault("sheet", {}).setdefault(target, {})
            if action in ("tone", "narrator"):
                sh[action] = value
            elif action == "character":
                old = (sh.get("characters") or {}).get(orig) or {}
                sh.setdefault("characters", {})[orig] = {**value, "met_at": old.get("met_at", 0)}
            elif action == "address":
                sh.setdefault("address", {})[stories.pair(a, b)] = value
            else:
                (sh.get("characters" if which == "character" else "address") or {}).pop(key, None)
        with seeds._lock:
            history.keep(folder, seeds.GAME, f"sheet {target}: {what}")
        seeds.Seed(folder).update(write)
        return None

    def rhythm(self, folder, change):
        with templates.lock:
            kept = dict(templates.rhythm_of(folder) or {})
            action = change.get("action")
            if action == "set":
                try:
                    wait = round(float(change.get("wait")), 3)
                except (TypeError, ValueError):
                    return "a wait in seconds"
                if not 0 < wait <= 5:
                    return "a wait between 0 and 5 seconds"
                kept.update(wait=wait, by="owner")
                what = f"wait set to {wait} s"
            elif action == "learnt":  # back to the wait play measures
                kept.update(by="play", wait=Rhythm(folder).learnt())
                what = "wait given back to play"
            elif action == "forget":
                kept = {"pauses": [], "wait": None, "by": "play"}
                what = "pauses forgotten"
            else:
                return "unknown action"
            kept.setdefault("pauses", [])
            history.keep(folder, templates.FILE, f"rhythm: {what}")
            templates.set_rhythm(folder, kept)
        return None

    def refresh(self, folder, s, relearn=False):
        """The running session takes what the seed now holds: windows, glossary, notes, rhythm,
        learning. The writer's spacing for the game's slots is measured again (a pitch changed)."""
        self.h.cache.clear()
        if s is None:
            return
        s.templates = templates.load(folder, size=s.size)
        s.style.pop("slots", None)
        if s.glossary is not None and s.glossary.seed is not None:
            s.glossary.terms = dict((s.seed.read().get("glossary") or {}).get(s.glossary.target) or {})
            s.glossary.dirty = False
            s.glossed = set()  # what was drawn is checked against the glossary as it is now
        s.game = games.Game(s.seed.game_path)
        s.rhythm = Rhythm(folder)
        if getattr(s, "story", None) is not None:
            s.story.reload()
        if relearn and not s.play.busy:
            s.play = boxlearn.Play(folder)
