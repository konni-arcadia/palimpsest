# SPDX-License-Identifier: AGPL-3.0-only
"""A seed: one folder per game, holding everything Palimpsest keeps about it.

The game is identified from its dump (identity.py), so every revision, re-release and fan
translation of it shares the folder: `<root>/<system>/<title>/`, for example
`data/memory/gba/mother-3/`. A game that cannot be identified gets `<root>/unknown/<label>/`.

    game.json               identity, notes to the translator, utterance markers, glossary
    memory.<target>.json    translations of blocks (memory.Memory; its side file next to it)
    lines.<target>.json     translations of scrolling lines (memory.Lines)
    glyphs.pkl              the glyph table (local.Glyphs; it reads the source, so one per game)

`game.json`, edited by hand or from the settings page:

    {"identity": {"id", "title", "system", "how", "confidence", "dump", ...},
     "notes": "A line opening with a diamond is a character speaking.",
     "opens": "◆◇",
     "glossary": {"fr": {"リュカ": {"translation": "Lucas", "short": "", "by": "names",
                                   "confidence": 0.6, "screens": 3}}}}

Each glossary entry keeps who chose it (`by`: api, names, official, owner or player) and how
sure that is; what anyone but the translator chose is never changed by it (glossary.py).

`labels.json` at the root maps RetroArch's labels to the seed they were found to be, so a label
seen once with its dump (the wrapper core gives the path) finds its seed again without it. A
game first kept under `unknown/<label>/` is moved into its seed once identified.

`Seeds.migrate` turns the earlier layout (flat `<label>.<target>.json` files in the memory folder)
into seeds; the server runs it at start, so every machine migrates on its own. The flat files
are copied to `.before-seeds/<time>/` first.
"""

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from palimpsest import identity

# The earlier layout's files, after the label: (pattern, the file in the seed; {t} the target).
FLAT = [
    (re.compile(r"^\.([a-z]{2})\.keys\.json$"), "memory.{t}.keys.json"),
    (re.compile(r"^\.([a-z]{2})\.lines\.json$"), "lines.{t}.json"),
    (re.compile(r"^\.([a-z]{2})\.glossary\.json$"), "glossary"),
    (re.compile(r"^\.([a-z]{2})\.json$"), "memory.{t}.json"),
    (re.compile(r"^\.glyphs\.pkl$"), "glyphs.pkl"),
    (re.compile(r"^\.game\.json$"), "game"),
]
FLAT_LABEL = re.compile(r"^(.+?)\.(?:[a-z]{2}\.|glyphs\.pkl$|game\.json$)")
GAME = "game.json"
LABELS = "labels.json"
UNKNOWN = "unknown"
_lock = threading.Lock()


def safe(label):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label)


class Seed:
    def __init__(self, folder, ident=None):
        self.folder = Path(folder)
        self.identity = ident

    @property
    def game_path(self):
        return self.folder / GAME

    def memory(self, target):
        return self.folder / f"memory.{target}.json"

    def lines(self, target):
        return self.folder / f"lines.{target}.json"

    def glyphs(self):
        return self.folder / "glyphs.pkl"

    def read(self):
        if self.game_path.exists():
            return json.loads(self.game_path.read_text(encoding="utf-8"))
        return {}

    def update(self, change):
        """Reads game.json, applies `change(data)` to it and writes it back, so the sections
        written by different parts (identity, glossary, notes) do not overwrite each other."""
        with _lock:
            data = self.read()
            change(data)
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = self.game_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.game_path)

    def record_identity(self):
        """Writes the identity into game.json when it is new or changed (a known dump replacing
        a guess)."""
        if not self.identity or not self.identity.id:
            return
        want = {k: v for k, v in vars(self.identity).items() if k not in ("candidates", "seconds")}
        want["how"] = re.sub(r"^cache \((.*)\)$", r"\1", want["how"])
        if self.read().get("identity") != want:
            self.update(lambda d: d.__setitem__("identity", want))


class Seeds:
    """The seeds' root folder: finds the seed of a label, with the dump's path when there is one."""

    def __init__(self, root, identifier=None):
        self.root = Path(root)
        self.identifier = identifier
        self.found = {}
        # (identity) -> (Western title or "", source): one model call per new disc game, or None
        self.ask_family = None

    def ider(self):
        if self.identifier is None:
            self.identifier = identity.Identifier()
        return self.identifier

    def labels(self):
        p = self.root / LABELS
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def remember(self, label, seed_id):
        with _lock:
            known = self.labels()
            if known.get(label) != seed_id:
                known[label] = seed_id
                self.root.mkdir(parents=True, exist_ok=True)
                (self.root / LABELS).write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")

    def of(self, label, path=None, core=None):
        """The seed of RetroArch's `label`: from the dump's `path` if given, else the seed this
        label was found to be before, else from the label's name; `unknown/<label>` otherwise."""
        key = (label, path)
        if key in self.found:
            return self.found[key]
        ident = None
        if path:
            ident = self.ider().identify(path=path, label=label, core=core)
        if not (ident and ident.id):
            seed_id = self.labels().get(label)
            if seed_id:
                seed = Seed(self.root / seed_id)
                known = seed.read().get("identity")
                if known:
                    seed.identity = identity.Identity(**known)
                self.found[key] = seed
                return seed
            ident = self.ider().identify(label=label, core=core)
        if ident.id and ident.system in identity.DISC_SYSTEMS and not ident.family and self.ask_family \
                and not identity.linked(ident.system, ident.title):
            # A disc game seen for the first time: its Western title asked once (Redump has no
            # parent/clone groups), kept for every later start; the seed is named after it.
            got = self.ask_family(ident)  # None: no answer (asked again next time)
            family, source = got or ("", "")
            if got is not None:
                identity.link(ident.system, ident.title, family, source)
            if family:
                ident.family = identity.base_title(family)
                ident.id = identity.seed_id(ident.system, family)
        if ident.id:
            seed = Seed(self.root / ident.id, ident)
            waiting = self.root / UNKNOWN / safe(label)
            if waiting.is_dir():  # kept unidentified before: it joins its seed
                adopt(waiting, seed)
            seed.record_identity()
            self.remember(label, ident.id)
        else:
            seed = Seed(self.root / UNKNOWN / safe(label), ident)
        self.found[key] = seed
        return seed

    def flat(self):
        """The earlier layout's files at the root, by label: {label: [path]}."""
        out = {}
        if self.root.is_dir():
            for f in sorted(self.root.iterdir()):
                m = FLAT_LABEL.match(f.name) if f.is_file() else None
                if m and f.name != LABELS:
                    out.setdefault(m.group(1), []).append(f)
        return out

    def migrate(self, dumps=None, log=print):
        """Moves the earlier layout's files into seeds: each label found from its dump
        (`dumps`: {label: path}) or its name, else kept under unknown/<label>/ until the wrapper
        core names its dump. A second label of a game already holding a file keeps its own under
        the seed's old/. Returns {label: seed folder}."""
        flat = self.flat()
        if not flat:
            return {}
        backup = self.root / ".before-seeds" / time.strftime("%Y%m%d-%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for files in flat.values():
            for f in files:
                shutil.copy2(f, backup / f.name)
        done = {}
        for label, files in flat.items():
            seed = self.of(label, (dumps or {}).get(label))
            seed.folder.mkdir(parents=True, exist_ok=True)
            for f in files:
                place(f, f.name[len(label):], seed, label)
                f.unlink()
            done[label] = seed.folder.relative_to(self.root).as_posix()
        log(json.dumps({"seeds_migrated": done, "backup": str(backup)}, ensure_ascii=False))
        return done


def place(f, rest, seed, label):
    """One file of the earlier layout into `seed`: the memory files under their new names (or
    old/ when the seed has one already), a glossary and a game file into game.json."""
    for pat, where in FLAT:
        m = pat.match(rest)
        if not m:
            continue
        if where == "glossary":
            terms = json.loads(f.read_text(encoding="utf-8"))
            target = m.group(1)
            seed.update(lambda d: [d.setdefault("glossary", {}).setdefault(target, {}).setdefault(k, v)
                                   for k, v in terms.items()])
        elif where == "game":
            given = json.loads(f.read_text(encoding="utf-8"))
            seed.update(lambda d: [d.__setitem__(k, v) for k, v in given.items() if not d.get(k)])
        else:
            dest = seed.folder / where.format(t=m.group(1)) if m.groups() else seed.folder / where
            if dest.exists():
                break
            shutil.copy2(f, dest)
        return
    (seed.folder / "old" / label).mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, seed.folder / "old" / label / f.name)


def adopt(src, seed):
    """An unknown/<label>/ folder into its seed, now identified: what the seed lacks is moved in,
    game.json's parts merged (the seed's own first), the rest kept under old/."""
    seed.folder.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if rel.as_posix() == GAME:
            given = json.loads(f.read_text(encoding="utf-8"))
            def change(d):
                for k, v in given.items():
                    if k == "glossary":
                        for t, terms in v.items():
                            mine = d.setdefault("glossary", {}).setdefault(t, {})
                            for term, e in terms.items():
                                mine.setdefault(term, e)
                    elif k != "identity" and not d.get(k):
                        d[k] = v
            seed.update(change)
        else:
            dest = seed.folder / rel
            if dest.exists():
                dest = seed.folder / "old" / src.name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), dest)
    shutil.rmtree(src, ignore_errors=True)
