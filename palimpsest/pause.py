# SPDX-License-Identifier: AGPL-3.0-only
"""The game paused by the wrapper core while the translation shows.

RetroArch's own pause stops the wrapper core too, and with it the drawing; the wrapper core
pauses the game itself instead (core/pad.h): it stops running the real core, shows
the last frame again with the overlay drawn on it, and fades the sound out. The frozen frame
still goes into the core's ring, so for the server a paused game is a still screen: automatic
mode goes on, and text the game's motion kept from holding still is translated. The player pauses
it with a chord on the gamepad, in every mode. The server pauses it too, by a small control file
next to the overlay (the overlay's path with "-control"):

    magic "PLMPCTL1", mode, pause_id, pause, taps_done, silent, one spare uint32

`silent` (the `--pause-sound` setting): 1, a paused game is silent; 0, its last second of sound
is held as a muffled granular cloud (core/freeze.h). RetroArch's core option can silence it too.

in the mode chosen on the settings page (`--pause`):

- `off`, `manual`: the server never pauses the game (the chord still does);
- `text`: automatic mode pauses the game as it starts translating new text in a window the game
  was learnt to show dialogue in (templates.py: dialogue, caption or text, not menus or panels
  of figures), and resumes it once the translation has been shown for its reading time
  (`Reading`), or at once when nothing is shown. A tap resumes it sooner (the core does it at
  once, and the server learns the player's pace from it);
- `wait`: the game is paused while a translation is being made, so it does not go on without
  the player while the call runs. On a tap the core pauses at once and waits for the server to
  say that the tap's translation is over (`taps_done`); in automatic mode the server pauses it
  as the translation starts.

The core holds a pause the server asked for PALIMPSEST_PAUSE_MAX_S at most (30 s), should the
server stop meanwhile.
"""

import json
import mmap
import os
import struct
import threading
import time
from pathlib import Path

CONTROL = struct.Struct("<8s4I2I")
MODES = ("off", "manual", "text", "wait")
SOUNDS = ("cloud", "silence")  # what a paused game sounds like
PAUSING_ROLES = ("dialogue", "caption", "text")  # windows whose new text pauses the game (`text`)
WORK_MOST = 60.0   # seconds a translation may take before the server stops waiting for it


class Control:
    """The control file, mapped and written in place (the core maps it too)."""

    def __init__(self, overlay_path):
        self.path = Path(f"{overlay_path}-control")
        self.lock = threading.Lock()
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size != CONTROL.size:
                os.ftruncate(fd, CONTROL.size)
            self.map = mmap.mmap(fd, CONTROL.size)
        finally:
            os.close(fd)
        old = CONTROL.unpack(self.map[:CONTROL.size])
        # A restarted server goes on from the core's numbers, never back.
        self.mode, self.pause_id, self.pause, self.taps_done = (0, old[2], 0, old[4]) if old[0] == b"PLMPCTL1" \
            else (0, 0, 0, 0)
        self.silent = 0
        self.write()

    def write(self):
        self.map[:CONTROL.size] = CONTROL.pack(b"PLMPCTL1", self.mode, self.pause_id, self.pause, self.taps_done, self.silent, 0)

    def set(self, **fields):
        with self.lock:
            for k, v in fields.items():
                setattr(self, k, v)
            self.write()


class Reading:
    """How long a translation stays on screen before a paused game resumes: a second, plus its
    letters at the player's pace (CPS letters a second until the player has tapped through a few
    translations; then the median pace of their last taps), between LEAST and MOST seconds."""

    CPS, LEAST, MOST, BASE, KEEP = 12.0, 1.5, 12.0, 1.0, 20

    def __init__(self):
        self.paces = []

    def seconds(self, letters):
        cps = sorted(self.paces)[len(self.paces) // 2] if len(self.paces) >= 3 else self.CPS
        return min(self.MOST, max(self.LEAST, self.BASE + letters / cps))

    def tapped(self, letters, seconds):
        """The player resumed after `seconds` with `letters` shown: their pace."""
        if letters and seconds > 0.2:
            self.paces = (self.paces + [letters / max(seconds - self.BASE, 0.3)])[-self.KEEP:]


class Pause:
    """What the server does with the pause, in the mode set (`mode`)."""

    def __init__(self, overlay_path, mode="off", log=print, poll=True, sound="cloud"):
        self.control = Control(overlay_path)
        self.waiting = []      # translations whose end lets a pause go (`after_work`), checked by `poll`
        self.lock = threading.Lock()
        self.reading = Reading()
        self.log = log
        self.timer = None
        self.shown_at = None   # (when the paused translation was shown, its letters)
        self.reason = None
        self.set_mode(mode)
        self.set_sound(sound)
        if poll:  # a bench calls `poll` itself, on its own clock
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            time.sleep(0.02)
            self.poll()

    def set_sound(self, sound):
        self.control.set(silent=int(sound == "silence"))

    def set_mode(self, mode):
        self.mode = mode if mode in MODES else "off"
        if self.mode not in ("text", "wait"):
            self.resume("mode")
        self.control.set(mode=MODES.index(self.mode))

    def hold(self, reason):
        """The game paused now."""
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.reason, self.shown_at = reason, None
        self.control.set(pause_id=(self.control.pause_id + 1) & 0xFFFFFFFF, pause=1)
        self.log(json.dumps({"pause": reason, "id": self.control.pause_id}))

    def resume(self, why):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.control.pause:
            self.control.set(pause=0)
            self.log(json.dumps({"resume": why, "id": self.control.pause_id}))

    def after_work(self, working, shown, letters_of, tap=None, lock=None):
        """Once the translation started is over (`working` cleared, seen by `poll`), the pause it
        held is let go, at once or after its reading time (`text`), and a tap's translation is
        said to be over (`taps_done`). `shown()` gives what is on screen, `letters_of` its letters;
        `lock`, the one under which the server clears `working` and shows the translation."""
        with self.lock:
            self.waiting.append((working, shown, letters_of, tap, lock, time.monotonic() + WORK_MOST))

    def poll(self):
        """The translations waited for that are over, done with."""
        with self.lock:
            now = time.monotonic()
            over = [w for w in self.waiting if not w[0].is_set() or now >= w[5]]
            self.waiting = [w for w in self.waiting if w not in over]
        for working, shown, letters_of, tap, lock, _ in over:
            if lock is not None:
                with lock:  # the translation is on screen once its writer lets go
                    pass
            if tap is not None:
                self.control.set(taps_done=tap)
            if not self.control.pause:
                continue
            if self.mode == "text" and shown() is not None:
                letters = letters_of()
                wait = self.reading.seconds(letters)
                self.shown_at = (time.monotonic(), letters)
                if self.timer:
                    self.timer.cancel()
                self.timer = threading.Timer(wait, self.resume, args=("read",))
                self.timer.daemon = True
                self.timer.start()
                self.log(json.dumps({"pause": "reading", "letters": letters, "seconds": round(wait, 2)}))
            else:
                self.resume("done" if shown() is not None else "nothing shown")

    def tapped(self):
        """The player resumed the game with a tap (the core resumed it already)."""
        if self.shown_at is not None:
            self.reading.tapped(self.shown_at[1], time.monotonic() - self.shown_at[0])
        self.resume("tap")


def pausing_window(windows, boxes, size, frame):
    """The window, among a game's learnt ones, whose text is on screen in lines `boxes` (x, y, w,
    h) and pauses the game (`PAUSING_ROLES`), or None. The window on screen as templates.on_screen
    finds it; or, since a line read in part (dots or a bracket missed) starts away from its slot's
    anchors, every line inside a text slot of such a window at one of the slot's line heights."""
    from palimpsest import templates
    if not windows or not boxes:
        return None
    boxes = [tuple(b) for b in boxes]
    for w in templates.on_screen(windows, boxes, size, frame):
        if w.get("role") in PAUSING_ROLES and any(templates.inside(b, s["rect"]) for s in w.get("slots", [])
                                                  if s.get("role") != "tag" for b in boxes):
            return w
    for w in windows:
        if w.get("role") not in PAUSING_ROLES:
            continue
        w = templates.at(w, size)
        k = max(1.0, w.get("scale", 1.0))
        slots = [s for s in w.get("slots", []) if s.get("role") != "tag"]

        def fits(b):
            for s in slots:
                heights = [h for f in templates._forms(s) for _, _, h in f.get("anchors") or ()]
                if templates.inside(b, s["rect"]) and (not heights or min(abs(b[3] - h) for h in heights) <= 3 * k):
                    return True
            return False
        if slots and all(fits(b) for b in boxes):
            return w
    return None
