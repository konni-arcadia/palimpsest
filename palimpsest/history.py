# SPDX-License-Identifier: AGPL-3.0-only
"""The player's edits of a seed, kept so each can be undone (the seed page).

Before a hand edit writes one of a seed's files (templates.json, game.json, the learning's
templates.screens.json), the file as it was is copied into the seed's `history/` folder, and a
line is added to `history/index.json`:

    [{"id": "20261117-101530-3", "time": "2026-11-17T10:15:30", "file": "templates.json",
      "what": "dialogue-0/text: room", "copy": "20261117-101530-3.templates.json"}]

(`copy` is null when the file did not exist yet). Undo takes the newest line off and puts its
copy back, so edits are undone newest first; the copy of the file before the undo is kept as
`<id>.undone.<file>` for a person to look at, never read back. KEEP edits are kept per seed.

Undo puts the whole file back: what play learnt between the edit and its undo goes with it,
and is learnt again.

Writes are atomic (`write`: a temporary file renamed over the file), so a reader, or a
server stopped mid-write, never sees half a file.
"""

import itertools
import json
import os
import shutil
import threading
import time
from pathlib import Path

FOLDER = "history"
INDEX = "index.json"
KEEP = 50
_lock = threading.Lock()
_count = itertools.count()


def write(path, data, compact=False):
    """Writes `data` as JSON at `path`, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    text = json.dumps(data, separators=(",", ":")) if compact else json.dumps(data, indent=1, ensure_ascii=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def entries(folder):
    """The edits kept for a seed folder, oldest first."""
    p = Path(folder) / FOLDER / INDEX
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    except ValueError:
        return []


def keep(folder, name, what):
    """Copies the seed's file `name` as it is now into its history, before a hand edit (`what`
    says which, for the page). Returns the entry."""
    folder = Path(folder)
    with _lock:
        h = folder / FOLDER
        h.mkdir(parents=True, exist_ok=True)
        eid = f"{time.strftime('%Y%m%d-%H%M%S')}-{next(_count)}"
        src = folder / name
        copy = None
        if src.exists():
            copy = f"{eid}.{name}"
            shutil.copy2(src, h / copy)
        entry = {"id": eid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "file": name, "what": what, "copy": copy}
        past = entries(folder) + [entry]
        for old in past[:-KEEP]:
            for f in h.glob(f"{old['id']}.*"):
                f.unlink()
        write(h / INDEX, past[-KEEP:])
        return entry


def undo(folder):
    """The newest edit undone: its file put back as it was before it. Returns the entry undone,
    or None when there is none."""
    folder = Path(folder)
    with _lock:
        past = entries(folder)
        if not past:
            return None
        entry = past.pop()
        h = folder / FOLDER
        target = folder / entry["file"]
        if target.exists():
            shutil.copy2(target, h / f"{entry['id']}.undone.{entry['file']}")
        if entry.get("copy") and (h / entry["copy"]).exists():
            tmp = target.with_name(target.name + ".undo.tmp")
            shutil.copy2(h / entry["copy"], tmp)
            os.replace(tmp, target)
            (h / entry["copy"]).unlink()
        elif target.exists():
            target.unlink()
        write(h / INDEX, past)
        return entry
