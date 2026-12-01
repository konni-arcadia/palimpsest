# SPDX-License-Identifier: AGPL-3.0-only
"""Subtitles for what a game says (docs/recipes/voice-subtitles.md), run by the server beside the screen's
translation. Experimental, off by default (the settings' `voice_subs`).

When on, a thread runs the spike's `Live` (palimpsest/voice/live.py) on the wrapper core's audio
ring: the voice service on the GPU host (services/voice/voice_server.py) cuts the sound into spoken lines and
transcribes them, the configured backend translates them with the game's glossary, and the
subtitle is drawn at the bottom of the screen through the server's own overlay. Each line is
kept in the game's seed, `voice.json` beside `game.json`, with an audio fingerprint
(voiceseed.py): the next time it is heard, it is shown at its start, with no recognition and no
translation.

One overlay, two writers (`SubtitledOverlay`): the screen's translation always comes first. A
subtitle is shown only while no translation of the screen is; a translation shown replaces it,
and once the translation is taken down, the subtitle still running comes back. The screen
pipeline's hides while nothing of its own is shown leave a subtitle alone.

Where it goes (`Screen.avoid`): at the bottom, unless that covers the game's text: a box drawn
on the frame (boxfind: a band, not the scene above it), a framed window the game's seed learnt
that shows now (by its edges), the glass of a translation shown. Text with no box (a caption
on the scene) is not seen until a translation of it shows. Then at the top,
or in the free rows between (subtitles.place); placed again every half second while it shows.
A line the game also shows in a box, translated on screen now, is not subtitled at all
(`Screen.on_screen`): the player reads it there.

Every failure shows on the in-game indicator (the voice service unreachable: ERR_NET, a line that
cannot be recognised or translated: ERR_FAIL, a subtitle later than 6 s: ERR_SLOW) and in the
log.
"""

import json
import threading

import numpy as np
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
from palimpsest.overlay import Overlay  # noqa: E402

SEED_FILE = "voice.json"
SCREEN_TEXTS = 40  # the game's latest screens given with each line to translate, for their names
WIDE = 0.3        # a box found narrower than this share of the screen is not a text window
TALL = 0.45       # nor one taller than this share (the scene above a dialogue box, cut by its edge)

def fonts_from(ladder, font):
    """The subtitles' fonts, the largest first: the ladder's of 10 px and up, one per size (the
    first the ladder gives), else the main font at 12."""
    by = {}
    for f in ladder:
        path, size = f.rsplit(":", 1)
        if int(size) >= 10:
            by.setdefault(int(size), f"{path}:{size}")
    return [by[k] for k in sorted(by, reverse=True)] or [f"{font}:12"]


class SubtitledOverlay(Overlay):
    """The server's overlay, with a subtitle layer under the screen's translation."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.screen = False   # a translation of the screen is shown (the server's show)
        self.screen_boxes = []  # its glass
        self.sub = None       # (rgba, boxes) of the subtitle running, or None
        self.sub_lock = threading.Lock()

    def show(self, rgba, roles=None, boxes=(), *a, **kw):
        with self.sub_lock:
            self.screen = True
            self.screen_boxes = [tuple(int(v) for v in b) for b in boxes]
            super().show(rgba, roles, boxes, *a, **kw)

    def hide(self, animate=None):
        with self.sub_lock:
            was, self.screen = self.screen, False
            if self.sub is None:
                return super().hide(animate)
            if was:  # the translation taken down: the subtitle under it comes back
                super().show(self.sub[0], boxes=self.sub[1], sigma=3.0)

    def subtitle(self, rgba, boxes, sigma=3.0):
        with self.sub_lock:
            self.sub = (rgba, boxes)
            if not self.screen:
                super().show(rgba, boxes=boxes, sigma=sigma)

    def unsubtitle(self):
        with self.sub_lock:
            had, self.sub = self.sub, None
            if had is not None and not self.screen:
                super().hide()


class Screen:
    """What the voice subtitles must not cover, and the text a translation shows, from the
    server's state: `seed_folder()`, the game's seed folder; `shown_japanese()`, the Japanese of
    the translation shown, if any."""

    def __init__(self, overlay, seed_folder, shown_japanese, frames_path):
        self.overlay, self.seed_folder, self.shown_japanese = overlay, seed_folder, shown_japanese
        self.frames_path = frames_path
        self.windows, self.windows_of = [], None

    def newest_frame(self):
        from palimpsest import frames
        ring = frames.read(self.frames_path)
        return ring[max(ring)] if ring else None

    def avoid(self, w, h):
        out = []
        if self.overlay.screen:
            out += self.overlay.screen_boxes
        frame = self.newest_frame()
        if frame is None or frame.shape[:2] != (h, w):
            return out
        from palimpsest import boxfind
        out += [b for b in boxfind.boxes(frame.astype(np.int16))
                if b[2] - b[0] >= WIDE * w and b[3] - b[1] <= TALL * h]
        folder = self.seed_folder()
        if folder != self.windows_of:
            from palimpsest import templates
            self.windows = templates.load(folder) if folder else []
            self.windows_of = folder
        for win in self.windows:
            place = win.get("place")
            if not place or len(place) != 4:
                continue
            box = (int(place[0] * w), int(place[1] * h), int(place[2] * w), int(place[3] * h))
            # A window with a frame, drawn now; a window without one (text on the scene) cannot be
            # told from the scene's art by its pixels, and is left to the boxes found.
            if win.get("box") != "virtual" and boxfind.shown(frame, box):
                out.append(box)
        return out

    def on_screen(self, japanese):
        """Whether `japanese` is (most of) the text a translation shows now."""
        shown = self.shown_japanese() if self.overlay.screen else ""
        return bool(japanese and shown) and alike(japanese, shown)


def alike(a, b, least=0.5):
    """Most of the shorter text's character pairs are in the other (punctuation and spaces aside)."""
    import re
    norm = lambda t: re.sub(r"[\W_]+", "", t)
    a, b = norm(a), norm(b)
    pairs = lambda t: {t[i:i + 2] for i in range(len(t) - 1)} or {t}
    pa, pb = pairs(a), pairs(b)
    small, big = (pa, pb) if len(pa) <= len(pb) else (pb, pa)
    return bool(small) and len(small & big) >= least * len(small)


class OverlayLayer:
    """What `Live` draws with (show, hide, tell), turned to the subtitle layer."""

    def __init__(self, overlay):
        self.overlay = overlay

    def show(self, rgba, boxes=(), sigma=3.0, **_):
        self.overlay.subtitle(rgba, boxes, sigma)

    def hide(self, animate=None):
        self.overlay.unsubtitle()

    def tell(self, event):
        self.overlay.tell(event)


class VoiceSubs:
    """The subtitles' thread: started when the setting goes on, stopped when it goes off."""

    def __init__(self, url, overlay, context, fonts, backend, target, frames, log=print, journal=None, screen=None):
        """context: () -> (seed folder or None, glossary terms {}, target) of the game played.
        journal: a file every event is written to as a JSON line (the server's --log folder)."""
        from palimpsest.voice import live
        self.url = url.rstrip("/")
        self.screen_of, self.screen = None, []
        self.log = log

        def game():
            folder, terms, lang = context()
            return (Path(folder) / SEED_FILE if folder else None), terms, lang, self.screen_text(folder, lang)

        args = SimpleNamespace(voice=self.url, target=target, glossary=None, seed=None, learn=True,
                               backend=backend, log=journal, audio=None, frames=frames, overlay=None,
                               font=fonts, overlay_obj=OverlayLayer(overlay), context=game, say=self.say,
                               avoid=screen.avoid if screen else None,
                               on_screen=screen.on_screen if screen else None)
        self.live = live.Live(args)
        self.thread = threading.Thread(target=self.live.run, daemon=True, name="voice-subs")
        self.thread.start()
        log(f"voice subtitles on, voice service {self.url}")

    def screen_text(self, folder, lang, most=SCREEN_TEXTS):
        """[(Japanese, translation)] of the game's screens kept in its seed (the memory, the latest
        `most`), for the names and terms the screen wrote: a misheard word is restored only
        towards those or the glossary's. Read again when the file changes."""
        path = Path(folder) / f"memory.{lang}.json" if folder else None
        try:
            stamp = path.stat().st_mtime if path else None
        except OSError:
            stamp = None
        if (path, stamp) != self.screen_of:
            self.screen_of, self.screen = (path, stamp), []
            if stamp is not None:
                try:
                    memory = json.loads(path.read_text(encoding="utf-8"))
                    pairs = [(e.get("japanese") or "", " ".join(e.get("translation_lines") or ()))
                             for e in memory.values() if isinstance(e, dict)]
                    self.screen = [p for p in pairs if p[0] and p[1]][-most:]
                except (OSError, ValueError, AttributeError):
                    self.screen = []
        return self.screen

    def say(self, event):
        """One line of the log per event worth reading (not each skipped cry)."""
        kind = event.get("event")
        if kind in ("live", "seed", "error", "game", "learn_skipped"):
            text = event.get("translation") or event.get("text") or event.get("detail") or event.get("seed") or ""
            when = (f" {event['late']:+.1f} s" if kind == "live" else
                    f" {event['ahead']:+.1f} s ahead" if kind == "seed" else "")
            self.log(f"voice {kind}{when}: {text}")

    def stop(self):
        self.live.stop()
        self.live.queue.put({"text": "", "start": 0, "end": 0})  # wakes the translating thread to end
        self.log("voice subtitles off")
