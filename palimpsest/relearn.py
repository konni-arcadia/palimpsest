# SPDX-License-Identifier: AGPL-3.0-only
"""A game's learnt layouts rebuilt with the current code from its recorded screens, offline (no
call), the player's edits kept.

What play learnt is only as good as the learner that learnt it, screen after screen: a font
chosen while a pitch was misread, a window per place before boxes that move were known. Here
the screens are read again, as play reads them (boxlearn.Play: the boxes, their looks, portraits
and name rows) and the windows proposed from all of them at once:

- the journal's records of the game (their frames, lines and readings) when there is a journal;
- else the screens play kept in the seed (templates.screens.json: geometry, and the boxes' looks
  for screens kept since the box model), with no image.

Windows the player touched (or kept, or drew) stay as they are, so do the windows the player
undid (never learnt again); every window play learnt is replaced by what the screens say now.
The seed's templates.json is kept in its history first: the seed page's Undo puts it back.

    python relearn.py SEED_FOLDER [--journal DIR ...] [--label LABEL ...] [--dry-run]

Several journals (one per run) are read in the order given.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from palimpsest import boxlearn
from palimpsest import history
from palimpsest import templates


def journal_screens(folder, labels):
    """The journal's records of a game (by RetroArch's label), in play order, as play saw them:
    [(frame, blocks of line boxes, every block's line boxes, their readings)]."""
    out = []
    labels = set(labels)
    for d in sorted(Path(folder).iterdir()):
        rec, png = d / "record.json", d / "frame.png"
        if not d.is_dir() or not rec.exists() or not png.exists():
            continue
        try:
            r = json.loads(rec.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if r.get("label") not in labels:
            continue
        by = {l["index"]: l for l in r.get("lines") or () if l.get("box")}
        blocks = [[i for i in b.get("lines") or () if i in by] for b in r.get("blocks") or ()]
        blocks = [b for b in blocks if b]
        if not blocks:
            continue
        out.append((np.asarray(Image.open(png).convert("RGB")),
                    [[list(by[i]["box"]) for i in b] for b in blocks],
                    [[by[i].get("meiki") or "" for i in b] for b in blocks]))
    return out


def relearn(folder, screens=None, dry_run=False):
    """The seed's play-learnt windows rebuilt from `screens` (journal_screens), or from the
    screens play kept in the seed. Returns {"screens", "kept", "dropped", "added", "windows"}."""
    folder = Path(folder)
    play = boxlearn.Play(None, keep=max(boxlearn.KEEP, len(screens or ())))
    if screens:
        for frame, blocks, texts in screens:
            play.add(frame, blocks, blocks, texts)
    else:
        play.screens = boxlearn.Play(folder).screens
        play.count = len(play.screens)
    if not play.screens:
        return {"screens": 0, "error": "no recorded screen of this game"}
    size = Counter(tuple(s["size"]) for s in play.screens).most_common(1)[0][0]
    got = play.propose(size)
    with templates.lock:
        used = templates.load(folder, size=size)
        rejected = templates.load(folder, rejected=True)
        mine = [w for w in used if not templates.by_play(w)]
        dropped = [w["name"] for w in used if templates.by_play(w)]
        if dry_run:
            return {"screens": len(play.screens), "kept": [w["name"] for w in mine], "dropped": dropped,
                    "proposed": [w["name"] for w in got["windows"]], "dry_run": True}
        history.keep(folder, templates.FILE, f"relearnt from {len(play.screens)} recorded screens")
        templates.save(folder, mine, rejected)
        added = templates.merge(folder, got, size=size, revise=True)
        if screens:
            play.folder = folder
            play.save()
    return {"screens": len(play.screens), "kept": [w["name"] for w in mine], "dropped": dropped,
            "added": [w["name"] for w in added], "windows": [w["name"] for w in templates.load(folder, size=size)]}


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        print(__doc__)
        sys.exit(1)
    labels = [a[i + 1] for i, x in enumerate(a) if x == "--label"]
    journals = [a[i + 1] for i, x in enumerate(a) if x == "--journal"]
    screens = [x for j in journals for x in journal_screens(j, labels)] or None
    print(json.dumps(relearn(a[0], screens, "--dry-run" in a), ensure_ascii=False))


if __name__ == "__main__":
    main()
