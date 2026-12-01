# SPDX-License-Identifier: AGPL-3.0-only
"""Write the overlay file read by palimpsest_core: a header, the boxes of frosted glass, RGBA
pixels and a byte of roles per pixel, at native size.

Each overlay is a new file renamed over the old one, so the core never reads a half-written
overlay, and a file shrinking under its mapping cannot stop RetroArch. On Windows the core opens
the file for a moment on each frame, which the rename can fall on: it is tried again.
"""

import os
import struct
import threading
import time

import numpy as np

# magic, version, width, height, visible, boxes, fade in, fade out, text in, sigma, feather, morph
HEADER = struct.Struct("<8sIIIIIIIIfII")
MORPH_AT = HEADER.size - 4  # offset of the header's last word: bit 4 and the bits from 64 up are the indicator's
LIVE = 0xFFFFFFFF & ~(1 | 2 | 8 | 16 | 32)  # the bits flipped in place, whatever is shown (indicator.h)

# The in-game indicator's events (core/indicator.h, IND_*): the core plays one when its
# count in the header changes. A seal for the translation's source, nothing found, warnings (an
# icon alone), errors (an icon and a word in the player's language).
SEAL_MEMORY, SEAL_LOCAL, SEAL_API, SEAL_OFFLINE, NOTHING, WARN_WAIT, WARN_BUDGET = range(1, 8)
ERR_KEY, ERR_NET, ERR_SLOW, ERR_BUSY, ERR_FAIL = range(8, 13)
ERR_VOICE = 15  # the spoken translation failed; 13 and 14 are the gamepad's feedbacks
SEALS = {"memory": SEAL_MEMORY, "local": SEAL_LOCAL, "api": SEAL_API, "offline": SEAL_OFFLINE}
LANGUAGES = {"en": 0, "fr": 1, "es": 2, "de": 3, "it": 4, "pt": 5}  # the error words' languages; others: English
BEAT = 1.0  # seconds between two heartbeats: the core greys its scroll out after three without one
TEMP = os.path.join(os.environ.get("TEMP", "."), "") if os.name == "nt" else "/tmp/"  # the core's default folder
DEFAULT = os.environ.get("PALIMPSEST_OVERLAY", TEMP + "palimpsest-overlay")

HOLE, GUARD, TEXT = 1, 2, 4  # roles: original text (left out of the glass), watched, translated text

# Frames at 60 fps: the glass's blur grows in 9 (150 ms), the text fades in over the last 3,
# all goes in 5.
APPEAR, TEXT_IN, DISAPPEAR = 9, 3, 5
FEATHER = 10  # pixels around each box of glass over which it fades out


class Overlay:
    def __init__(self, path=DEFAULT, animate=True, appear=APPEAR, text_in=TEXT_IN, auto=False):
        # Start from the clock so a restarted writer never repeats a version the core has seen.
        self.path, self.version, self.animate = path, int(time.time()) & 0x7FFFFFFF, animate
        self.appear, self.text_in = appear, min(text_in, appear)
        self.auto = auto  # automatic mode: the core keeps its scroll open in a corner of the screen
        self.busy = False  # a translation is being made: the core's quill writes
        self.watch = False  # automatic mode saw text and waits for it to be finished
        self.event, self.seq, self.lang, self.beats = 0, 0, 0, 0
        self.flight = 0  # translations being asked at once: the core's drops of ink beside the scroll
        self.voice = False  # the voice subtitles are on: the core's speech bubble
        self.lock = threading.Lock()

    def show(self, rgba, roles=None, boxes=(), sigma=4.0, animate=None, feather=FEATHER, morph=None,
             reference=None, scroll=False, lines=None, revise=False):
        """rgba: (h, w, 4) uint8, blended over the frame. roles: (h, w) uint8 of HOLE, GUARD and
        TEXT bits; the core hides the overlay once the game changes the GUARD pixels. boxes:
        (x0, y0, x1, y1) of frosted glass, recomputed by the core from every frame, fading out
        over `feather` pixels around each. morph: (from, to, colour from, colour to) of
        layers.morph(), to melt the original text into the translation as it appears. reference:
        (h, w, 3) uint8, the frame the translation was made from; the core then follows the
        game's changes to the original text (a fade) from that frame, not from the one the
        overlay arrives on. scroll: the overlay is scrolling text; the core moves all of it with
        the original's ink (its GUARD pixels) from frame to frame, from the reference frame.
        lines: (h, w) uint16, each line's number on its pixels (its original's, its glass, its
        translation; 0 elsewhere): each line shows only while its original is wholly on the
        screen, and with `morph`, morphs in from the original and melts away on its own.
        revise: the overlay replaces the translation shown on the same text (lines were added to
        it); each line of `lines` morphs from the morph planes' first shape, there (what was
        shown, or the original of a line added), and shows wherever it is."""
        h, w = rgba.shape[:2]
        roles = np.zeros((h, w), np.uint8) if roles is None else roles
        animate = self.animate if animate is None else animate
        fade = (self.appear, DISAPPEAR, self.text_in) if animate else (0, 0, 0)
        boxes = np.asarray(boxes, np.uint32).reshape(-1, 4)
        body = (boxes.tobytes() + np.ascontiguousarray(rgba, np.uint8).tobytes()
                + np.ascontiguousarray(roles, np.uint8).tobytes())
        if morph is not None:
            body += b"".join(np.ascontiguousarray(m).tobytes() for m in morph)
        if reference is not None:
            body += np.ascontiguousarray(reference[..., :3], np.uint8).tobytes()
        if lines is not None:
            body += np.ascontiguousarray(lines, "<u2").tobytes()
        self._write(HEADER.pack(b"PLMPSST2", self._next(), w, h, 1, len(boxes), *fade, sigma, feather,
                                (morph is not None) | (reference is not None) << 1 | self.auto << 2
                                | bool(scroll) << 3 | (lines is not None) << 4
                                | (bool(revise) and lines is not None) << 5), body)

    def hide(self, animate=None):
        animate = self.animate if animate is None else animate
        self._write(HEADER.pack(b"PLMPSST2", self._next(), 0, 0, 0, 0, 0, DISAPPEAR if animate else 0, 0, 0, 0,
                                self.auto << 2), b"")

    def set_auto(self, on):
        """Automatic mode's mark on or off at once, whatever is shown: the header's bit is flipped
        in place, with no new version, so the core neither reads again nor animates again what
        it shows (it reads that bit on every frame)."""
        with self.lock:
            self.auto = on
            if self._flip():
                return
        self.hide(animate=False)

    def set_busy(self, on):
        """The quill writing on or off (a translation being made, what is shown kept or not),
        flipped in place like automatic mode's mark."""
        with self.lock:
            self.busy = on
            self._flip()

    def set_watching(self, on):
        """Automatic mode saw text and waits for it to be finished (one dot of ink), or not."""
        if on != self.watch:
            with self.lock:
                self.watch = on
                self._flip()

    def tell(self, event):
        """An event for the core to play once (a seal, a warning, an error: SEAL_*, WARN_*, ERR_*)."""
        with self.lock:
            self.event, self.seq = event, (self.seq + 1) & 15
            self._flip()

    def set_flight(self, n):
        """How many translations are being asked at once (0 to 31), flipped in place."""
        n = max(0, min(31, int(n)))
        if n != self.flight:
            with self.lock:
                self.flight = n
                self._flip()

    def set_voice(self, on):
        """The voice subtitles on or off (the core's speech bubble), flipped in place."""
        if bool(on) != self.voice:
            with self.lock:
                self.voice = bool(on)
                self._flip()

    def set_language(self, code):
        """The language of the error words, from the target language's code."""
        with self.lock:
            self.lang = LANGUAGES.get(code, 0)
            self._flip()

    def heartbeat(self):
        """Count a beat every BEAT seconds, on a thread of its own, for as long as the writer runs:
        the core knows the server is gone when the beats stop."""
        def beat():
            while True:
                time.sleep(BEAT)
                with self.lock:
                    self.beats = (self.beats + 1) & 127 or 1
                    self._flip()
        threading.Thread(target=beat, daemon=True).start()

    def _live(self):
        return (self.auto << 2 | self.busy << 6 | self.watch << 7 | self.event << 8 | self.seq << 12
                | self.lang << 16 | self.flight << 19 | self.beats << 24 | self.voice << 31)

    def _flip(self):
        try:
            with open(self.path, "r+b") as f:
                head = f.read(HEADER.size)
                if len(head) == HEADER.size and head[:8] == b"PLMPSST2":
                    morph = struct.unpack_from("<I", head, MORPH_AT)[0]
                    f.seek(MORPH_AT)
                    f.write(struct.pack("<I", morph & ~LIVE | self._live()))
                    return True
        except OSError:
            pass
        return False

    def _next(self):
        self.version += 1
        return self.version

    def _write(self, header, body):
        with self.lock:  # with the live bits as they are now, whatever the header was made with
            morph = struct.unpack_from("<I", header, MORPH_AT)[0] & ~LIVE | self._live()
            self._put(header[:MORPH_AT] + struct.pack("<I", morph), body)

    def _put(self, header, body):
        # A new file renamed over the old one: the core may be reading the old one's pages, and a
        # file cut shorter under its mapping would stop RetroArch (SIGBUS). The core follows the name.
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(body)
        for wait in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, None):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:  # Windows: the core has the old file open
                if wait is None:
                    raise
                time.sleep(wait)
