# SPDX-License-Identifier: AGPL-3.0-only
"""What is known of a game beforehand, written once per game (a seed): notes for the translator
and how the game marks an utterance's start in its dialogue boxes.

The game's `game.json` in its seed (seed.py; one for every destination language), edited by
hand, for example:

    {"notes": "A line opening with a diamond is a character speaking; a hollow one, narration.",
     "opens": "◆◇"}

`notes` is given with every request for the game; `opens` lists the characters that open an
utterance at the start of a dialogue box's line (Pipeline.box_mark: the lines scrolled away given
with a box start at the last line opened so). Without the file, nothing is given and a box gets
its last lines scrolled away, whoever said them.
"""

import json
import re
from pathlib import Path


class Game:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path and self.path.exists() else {}
        self.notes = (data.get("notes") or "").strip()
        self.opens = data.get("opens") or ""

    @classmethod
    def of(cls, folder, label):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        return cls(Path(folder) / f"{name}.game.json")

    def text(self):
        """The request's part for the game, or "" without notes."""
        return f"About this game: {self.notes}" if self.notes else ""
