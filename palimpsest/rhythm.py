# SPDX-License-Identifier: AGPL-3.0-only
"""A game's typing rhythm, measured while it is played.

Automatic mode translates text once it has stopped changing for a while. Too short a wait and a
pause in the typing (an ellipsis typed slowly, a comma held) is taken for the end: the
translation is made of half a sentence. Too long and every screen comes late. The right wait is
the game's, and some games let the player set the text speed or change it from scene to scene,
so it is measured as the game is played, not fixed once.

The probe sees each text grow from look to look. The longest pause inside a text (the time its
text stood still before growing again, once it has begun to type: the wait before the first
characters, a name plate shown before its line, is not the typing's; nor is a stillness longer
than twice MOST, which another window or a choice ends) is kept, for the last KEEP texts that
grew; the wait is that pause at QUANTILE, plus a look, between the floor (`--stable-seconds`)
and MOST. Until FEW texts were measured, the floor. A text the probe fired on too early (it grew
after) counts with the wait it fooled plus a look, so the wait rises a step where it was too
short; old texts drop out as new ones come, so it falls again when the text speeds up.

Kept in the game's seed (templates.json, its top-level "rhythm"), from one session to the next.
"""

import threading
from pathlib import Path

import numpy as np

KEEP = 30        # texts whose longest pause is kept
QUANTILE = 0.75  # of those pauses, the one the wait must outlast
FEW = 6          # texts measured before the wait is the game's own
MOST = 0.5       # seconds: the longest wait (measured on two dialogue-heavy games: 0.8 s left more
                 # texts untranslated than it saved; a longer pause is caught once the
                 # translation is shown, as a line typed on)


class Rhythm:
    """A game's rhythm, kept in its seed's templates.json (`seed`, a folder) as the top-level
    "rhythm": {"pauses": [...], "wait": seconds, "by": "play" | "owner"}, or for this session only
    (no seed). A wait the player set (`by: "owner"`) is used as it is, and play changes nothing."""

    def __init__(self, seed=None):
        self.seed = Path(seed) if seed else None
        self.pauses, self.owner = [], None
        self.frozen = False  # learns nothing more (a bench measuring what was learnt)
        self.lock = threading.Lock()
        if self.seed is not None:
            from palimpsest import templates
            kept = templates.rhythm_of(self.seed) or {}
            try:
                self.pauses = [float(p) for p in kept.get("pauses") or []][-KEEP:]
                if kept.get("by") == "owner" and kept.get("wait") is not None:
                    self.owner = float(kept["wait"])
            except (TypeError, ValueError):
                self.pauses = []

    def text(self, pause):
        """A text that grew, the longest it stood still before growing again (seconds)."""
        if self.frozen or self.owner is not None:
            return
        with self.lock:
            self.pauses = (self.pauses + [round(float(pause), 3)])[-KEEP:]
            if self.seed is not None:
                from palimpsest import templates
                templates.set_rhythm(self.seed, {"pauses": self.pauses, "wait": self.learnt(), "by": "play"})

    def learnt(self):
        """The wait the pauses call for, before the floor: None until FEW texts were measured."""
        if len(self.pauses) < FEW:
            return None
        return round(float(min(MOST, np.quantile(self.pauses, QUANTILE))), 3)

    def wait(self, floor, look):
        """Seconds text must stay still to be taken as done: the player's wait if they set one;
        else the floor until FEW texts were measured, then the game's pause at QUANTILE plus a
        look (`look` seconds), at most MOST."""
        if self.owner is not None:
            return self.owner
        with self.lock:
            if len(self.pauses) < FEW:
                return floor
            return float(max(floor, min(MOST, np.quantile(self.pauses, QUANTILE) + look)))
