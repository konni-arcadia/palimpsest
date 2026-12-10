# SPDX-License-Identifier: AGPL-3.0-only
"""A RetroArch AI Service server that translates game screens in place.

Usage: python -m palimpsest.server --font FONT [--lama MODEL] [--port 4404] [--offline] [--log DIR] [--max-calls N]
                                    [--in-frame [--auto [--retroarch-auto]] [--no-animation]] [--journal DIR]

RetroArch, in image mode, posts the frame (base64 PNG) with a label naming the game; the
reply is the whole translated frame, opaque and upscaled with nearest-neighbour so RetroArch's
smoothing keeps it sharp. With --alpha and `png-a` in `output`, only the changed pixels are
opaque instead; that only lines up when no shader changes the game's geometry.
Errors are drawn into the image too, since RetroArch only logs them.

--offline skips the Claude API: the OCR reading is written in place of a translation, which
checks the whole chain without spending anything.

Text is erased with frosted glass unless --lama is given. With --in-frame, the wrapper core
recomputes the glass from every frame over gradients, translucent boxes and artwork, so what
moves behind them stays visible, and the translation appears with a short animation.

Automatic mode asks RetroArch for a frame after each reply. RetroArch encodes each one (PNG,
base64) on its main thread, which stops the game for about 60 ms per request. So automatic mode looks at the wrapper core's ring of frames by itself
instead, and RetroArch is never asked; --retroarch-auto asks RetroArch as before.

Every screen handled gets an ID (`1031-144315`), in the log line and, with --journal, in a
folder of that name with what each stage did; the server shows them at /journal (journal.py).
Its options are shown and, for some, changed while it runs at /settings (settings.py). The home
page, at /, shows at a glance what the server is doing and the options most players change.
"""

import argparse
import base64
import collections
import hashlib
import io
import json
import os
import re
import signal
import socket
import sys
import threading
import time
import traceback
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw

from palimpsest import frames
from palimpsest import history
from palimpsest import memory
from palimpsest import pause as pauses
from palimpsest import journal
from palimpsest import keys
from palimpsest import runrecord
from palimpsest import preview
from palimpsest import corenet
from palimpsest import seed as seeds
from palimpsest import flight
from palimpsest import secretstore
from palimpsest import seedpage
from palimpsest import seedsync
from palimpsest import local
from palimpsest import settings
from palimpsest import speech
from palimpsest import voicesubs
from palimpsest import templates
from palimpsest.languages import DESTINATIONS
from palimpsest.pipeline import JAPANESE, LIMIT, TYPING, Looks, Pipeline, box_rect, overlap, text_boxes
from palimpsest.rhythm import MOST as RHYTHM_MOST
from palimpsest.ask.common import load_env  # noqa: E402  (context-translation)
from palimpsest.draw.layers import GUARD, TEXT, _nearest_colour, _signed_distance, layers, morph  # noqa: E402
from palimpsest.overlay import (APPEAR, ERR_BUSY, ERR_FAIL, ERR_KEY, ERR_NET, ERR_SLOW, NOTHING, SEALS,  # noqa: E402
                     TEXT_IN, WARN_BUDGET, WARN_WAIT, Overlay)

# One reading or keeping of a screen at a time: the session's history, memory and glossary are
# shared. The model call, the slow part, is made without it (`gate`): several screens are asked
# at once, as many as the "Translations at once" setting (flight.py).
LOCK = threading.Lock()
SHOW = threading.Lock()  # one writer of the overlay at a time: the dots never cover a translation
NOTICE_SECONDS = 3  # a notice has no text to watch, so it goes by itself
FOLLOW_SECONDS = 0.5  # how often scrolling text on screen is redrawn from the memory as lines come and go
RESEND_SECONDS = 2.0  # at most this long between two overlays of the same lines of scrolling text: the core may have lost them
GAME_GONE = 3.0       # seconds without a new frame in the core's ring: the game stopped (RetroArch closed)
SCROLL_SEARCH = 64    # pixels a scrolling translation may have moved when F10 is pressed over it
REVISION_ID = 40000   # line numbers of a revised translation's lines in the core's plane, past the memory's


def png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def overlay(original, translated):
    """RGBA image: translated pixels where they differ from the original, transparent elsewhere."""
    changed = np.any(original != translated, axis=2)
    rgba = np.zeros(original.shape[:2] + (4,), np.uint8)
    rgba[..., :3] = translated
    rgba[..., 3] = changed * 255
    return rgba


AUTO_INTERVAL = 0.1   # seconds between automatic requests
AUTO_SLOTS = 14       # frames of the core's ring automatic mode looks at: the newest and the 12 before it, one over
remote_core = None    # corenet.Remote when the wrapper core is reached over HTTP, else None
PROBE = 0.5           # seconds between two looks for text in automatic mode (--probe-every)
AUTO_GAP = 1.0        # seconds: a request this soon after the one before is RetroArch sending frames
STABLE_SECONDS = 1.0  # text unchanged for this long has finished typing out (--stable-seconds)
SAME_PLACE = 0.9     # share of a text's inked cells next to the other's for the probe to see the same text
CELL = 8             # pixels square of those cells
SCROLL_GONE = 4       # follow steps with text that does not scroll before automatic mode takes it down
START_TRIES = 4       # AI_SERVICE commands sent at most for RetroArch's automatic requests to start
START_WAIT = 2.0      # seconds a request may take to come after the command, or after the one before


def rgba_of(translated, frame):
    rgba = np.zeros(frame.shape[:2] + (4,), np.uint8)
    rgba[..., :3] = translated
    rgba[..., 3] = np.any(frame != translated, axis=2) * 255
    return rgba


def start_work(shape, mark=True):
    """A new request: the core's quill writes at once and until its translation (or an event of
    the indicator) is shown; any request still being made is forgotten. With `mark`, what is
    shown goes (another screen); without, it stays (scrolling text going on while its new lines
    are translated). Returns the request's number."""
    with SHOW:
        Handler.request += 1
        Handler.working.set()
        if mark:
            Handler.overlay.hide(animate=False)
    threading.Thread(target=busy_mark, args=(shape, Handler.request), daemon=True).start()
    return Handler.request


def text_ink(frame, boxes):
    """The text's ink in line boxes (x, y, w, h), as the memory's key takes it: on a window all
    but the window's colour, over art the text's colour (palimpsest/memory.py)."""
    readings, cands = [{"box": b} for b in boxes], []
    ink = memory.ink_full(frame, readings, candidates=cands)
    ink = ink if ink is not None else (cands[0] if cands else None)
    if ink is None:
        return None
    # Only the ink in the lines themselves (a pixel of margin): over art, the strokes connected
    # to them can run into the scenery, which would outweigh a line of text that changes.
    inside = np.zeros(ink.shape, bool)
    for x, y, w, h in boxes:
        inside[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1] = True
    return ink & inside


def lines_ink(frame, lines):
    """The text's ink in stage 3's `lines`, in their characters only (`text_boxes`): an icon
    that blinks beside a name is not text."""
    ink = text_ink(frame, [l["box"] for l in lines])
    if ink is None:
        return None
    inside = np.zeros(ink.shape, bool)
    for x, y, w, h in text_boxes(lines):
        inside[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1] = True
    return ink & inside


def still(frame, then, ink, noisy=True):
    """Whether `frame` shows the text `then` showed at the pixels `ink`, a fade aside (and with
    `noisy`, its ink's noise: frames.same_text)."""
    return ink is not None and ink.any() and frames.same_text(then, frame, ink, noisy)


def same_text(frame, then, trace):
    """Whether the game's `frame` shows the text of the request made from `then`: by the ink in
    its lines once they are found; until then (a fraction of a second), a second press is taken
    as on the same text."""
    boxes = [l["box"] for l in trace.get("lines") or []]
    return not boxes or still(frame, then, text_ink(then, boxes))


def same_both(a, b):
    """Whether two (frame, ink) show the same text: each frame's ink is in the other (text that
    types out or goes adds or loses ink one way only), and their inks lie in the same places
    (`same_place`). Pixel for pixel: the probe waits for text to stop changing at all before it
    is translated."""
    return same_place(a[1], b[1]) and still(b[0], *a, noisy=False) and still(a[0], *b, noisy=False)


GROWN = 6  # pixels a line's box must grow by, end or start, for its text to be typing on


def typed_on(boxes, before):
    """Whether lines read now (x, y, w, h) are more or longer than `before`: text typing on,
    which the ink alone misses where a line's ink is mostly its window's shades (a character
    more is a few % of it: a PC-FX game's see-through windows)."""
    if before is None:
        return False
    if len(boxes) > len(before):
        return True
    for x, y, w, h in boxes:
        same = [b for b in before if abs(b[1] - y) <= 4 and abs(b[0] - x) <= GROWN]
        if same and all(x + w > b[0] + b[2] + GROWN for b in same):
            return True
    return False


def same_place(a, b):
    """Whether two ink masks lie in the same places, cell by cell (CELL pixels square: art moving
    under text over a picture changes its ink pixel by pixel, not where the text is): SAME_PLACE
    of each one's inked cells next to one of the other's. The colour fit of `frames.same_text`,
    made band by band, takes a line's ink on a plain background for a fade: a whole line typed
    out below another, or a text somewhere else on a black screen (the PC-98's start-up text,
    then a game's), passed for the same text. Masks of two frame sizes (another game, a game
    changing resolution) are never the same place: a new screen."""
    if a is None or b is None:
        return a is b
    if a.shape != b.shape:
        return False
    cells = []
    for m in (a, b):
        h, w = m.shape
        m = np.pad(m, ((0, -h % CELL), (0, -w % CELL)))
        cells.append(m.reshape(m.shape[0] // CELL, CELL, m.shape[1] // CELL, CELL).any(axis=(1, 3)))
    grown = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)  # noqa: E731
    return all(m.any() and (m & grown(o)).sum() >= SAME_PLACE * m.sum() for m, o in (cells, cells[::-1]))


def text_of(trace):
    """What --added-lines needs of a still translation, from the pipeline's trace: each block
    drawn, its room (x, y, w, h) and its lines' boxes, and the translation shown of each, to be
    given back to the translator when lines are added to it."""
    boxes = {l["index"]: l["box"] for l in trace.get("lines") or ()}
    every = [b for b in trace.get("blocks") or () if not b.get("dropped")]
    drawn = [b for b in every if not b.get("cells")]
    # A block drawn cell by cell (a dialogue box whose short lines, typing still, were taken for a
    # table) has its lines watched too; its translation is not revised in place but made again.
    return {"blocks": [{"box": b["box"], "lines": [boxes[i] for i in b.get("lines") or () if i in boxes]}
                       for b in every],
            "shown": [{"japanese": b["japanese"], "translation_lines": b["translation_lines"]}
                      for b in drawn if b.get("japanese") and b.get("translation_lines")],
            "cells": any(b.get("cells") for b in every),
            "tried": set()}


def added(found, text):
    """The lines of `found` (Pipeline.look) that came in a text box of the translation shown
    (`text_of`) after it was made: Japanese, the size of the box's lines, over none of them, and
    inside the box's room or right after its last line (below it, or left of it for columns),
    across from the lines; or one of its lines typed on further (`longer`). Text elsewhere on screen (a panel's figures, another window) is not
    the box's."""
    out, every = [], [o for b in text["blocks"] for o in b["lines"]]
    for l in found:
        x, y, w, h = l["box"]
        # Over the lines already there, all together (MeikiOCR may read one line in pieces), in
        # whichever box: a line of one box is not one added after its neighbour.
        if not JAPANESE.search(l.get("meiki") or ""):
            continue
        if sum(overlap(l["box"], box_rect(o)) for o in every) >= 0.3 * w * h:
            # Over lines already there: added only if it is one of them typed on further, a
            # character or more past its end (a sentence that goes on after a pause).
            if any(longer(l["box"], [o for o in b["lines"] if overlap(l["box"], box_rect(o))])
                   for b in text["blocks"]):
                out.append(l)
            continue
        for b in text["blocks"]:
            old = b["lines"]
            if not old:
                continue
            columns = sum(o[3] > o[2] for o in old) * 2 > len(old)
            size = sorted(o[2] if columns else o[3] for o in old)[len(old) // 2]
            # A speaker's tag is often drawn smaller than its text, which may come under it alone.
            if not 0.5 * size <= (w if columns else h) <= 2 * size:
                continue
            bx, by, bw, bh = b["box"]
            inside = bx - 2 <= x and by - 2 <= y and x + w <= bx + bw + 2 and y + h <= by + bh + 2
            # Right after the last line, across from the lines (centred text may start further out).
            if columns:
                edge = min(o[0] for o in old)
                after = 0 <= edge - (x + w) <= 1.5 * size and y < max(o[1] + o[3] for o in old) \
                    and y + h > min(o[1] for o in old)
            else:
                edge = max(o[1] + o[3] for o in old)
                after = 0 <= y - edge <= 1.5 * size and x < max(o[0] + o[2] for o in old) \
                    and x + w > min(o[0] for o in old)
            if inside or after:
                out.append(l)
                break
    return out


def longer(box, old):
    """Whether line `box` is the lines `old` it lies over, typed on further: as tall (or as wide,
    in columns), reaching past their end by half a character or more, and starting no later."""
    if not old:
        return False
    x, y, w, h = box
    columns = sum(o[3] > o[2] for o in old) * 2 > len(old)
    size = sorted(o[2] if columns else o[3] for o in old)[len(old) // 2]
    if not 0.6 * size <= (w if columns else h) <= 1.6 * size:
        return False
    if columns:
        return y <= min(o[1] for o in old) + size // 2 and y + h >= max(o[1] + o[3] for o in old) + size // 2
    return x <= min(o[0] for o in old) + size // 2 and x + w >= max(o[0] + o[2] for o in old) + size // 2


def bands(mask, x0, y0, x1, y1):
    """Row ranges of `mask`'s pixels within the rectangle, one per line of text."""
    rows = np.nonzero(mask[y0:y1, x0:x1].any(axis=1))[0]
    out, start = [], None
    for i, r in enumerate(rows):
        if start is None:
            start = r
        if i + 1 == len(rows) or rows[i + 1] > r + 1:
            out.append((y0 + start, y0 + r + 1))
            start = None
    return out


def cropped(mask, colours):
    """`mask` cut to its bounding box, with its pixels' colours."""
    ys, xs = np.nonzero(mask)
    box = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return box, colours[ys.min():ys.max() + 1, xs.min():xs.max() + 1][box]


def revision(old, frame, translated, roles, regions, first_id, morph_in):
    """A translation that replaces `old` (Handler.shown) on the same text, lines added to it:
    (morph planes, plane of line numbers, count of lines kept, moved, changed and added), line by
    line in each block's region. A line drawn as before stays as it is; a line with the same
    words drawn elsewhere (the block grew, centred text moved) slides there; a line whose words
    changed morphs from what was shown into them; a line added appears from its original (with
    `morph_in`, morphing from its ink, else at once). Planes are None when no line moves."""
    before, was = old[2] if old[2] is not None else np.zeros(roles.shape, bool), old[1]
    now, ink = (roles & TEXT) > 0, (roles & GUARD) > 0
    plane = np.zeros(roles.shape, np.uint16)
    source = np.zeros(roles.shape, bool)
    colours = frame.copy()
    count = collections.Counter()
    for x0, y0, x1, y1 in regions:
        for r0, r1 in bands(before | now, x0, y0, x1, y1):
            b, n = before[r0:r1, x0:x1], now[r0:r1, x0:x1]
            if not n.any():
                continue  # nothing drawn there any more: the glass stays
            src = np.zeros(roles.shape, bool)
            if b.any():
                if np.array_equal(b, n) and np.array_equal(was[r0:r1, x0:x1][n], translated[r0:r1, x0:x1][n]):
                    count["kept"] += 1
                    continue
                (sb, sc), (nb, nc) = cropped(b, was[r0:r1, x0:x1]), cropped(n, translated[r0:r1, x0:x1])
                count["moved" if sb.shape == nb.shape and np.array_equal(sb, nb) and np.array_equal(sc, nc)
                      else "changed"] += 1
                src[r0:r1, x0:x1] = b
                colours[src] = was[src]
            else:
                count["added"] += 1
                if not morph_in:
                    continue
                src[r0:r1, x0:x1] = ink[r0:r1, x0:x1]
                if not src.any():
                    continue
            plane[r0:r1, x0:x1] = first_id + sum(count.values())
            source |= src
    count = {k: count[k] for k in ("kept", "moved", "changed", "added")}
    if not plane.any():
        return None, None, count
    target = now & (plane > 0)
    return ((_signed_distance(source), _signed_distance(target), _nearest_colour(source, colours),
             _nearest_colour(target, translated)), plane, count)


def gate(call):
    """A translation's model call (Pipeline.run's `gate`), made by a thread holding LOCK: the lock
    is let go meanwhile, so other screens are read and asked at the same time, and taken back
    once the answer is in. The call waits for a place among the translations in flight and is
    made again after a rate limit (flight.Flight)."""
    LOCK.release()
    try:
        return Handler.flight.call(call)
    finally:
        LOCK.acquire()


def in_flight(n):
    """The indicator's dots: how many translations are being asked."""
    if Handler.overlay is not None:
        Handler.overlay.set_flight(n)


def backing_off():
    """A rate limit met: the hourglass once, while the calls in flight slow down by themselves."""
    if Handler.overlay is not None:
        Handler.overlay.tell(WARN_WAIT)


def calls_spent():
    """Whether the call limit is reached, the calls in flight counted."""
    return Handler.calls + Handler.flight.active >= Handler.max_calls


def let_go(keep):
    """The translation kept on screen (scrolling text whose new lines were being translated) is
    taken down with the request's: forgotten too, or automatic mode, which never looks while
    something is shown, and whose follow ended when it started the request, would never look
    again. Called holding SHOW."""
    if keep is not None and Handler.shown is keep:
        Handler.shown = Handler.watch = None


def current(request):
    """Whether `request` is still the one the player waits for."""
    return Handler.working.is_set() and Handler.request == request


def busy_mark(shape, request):
    """While `request` is being made, the core's quill writes in its corner (over what is shown,
    when it is kept), so the player knows a translation is coming."""
    Handler.busy = request
    Handler.overlay.set_busy(True)
    try:
        while current(request):
            time.sleep(0.05)
    finally:
        with SHOW:
            if Handler.busy == request:  # not taken over by a later request of the same kind
                Handler.busy = None
                Handler.overlay.set_busy(False)


def showing(frame, original, translated, changed=None, scroll=False):
    """Whether the frame RetroArch sent has our translation in it: most of the pixels we
    changed (or of `changed`, the translated text, when the glass moves) have the translated
    colours. With `scroll`, the translation moves with its text: wherever it went, up to
    SCROLL_SEARCH pixels along either axis."""
    if changed is None:
        changed = np.any(original != translated, axis=2)
    if frame.shape != original.shape or not changed.any():
        return False
    ys, xs = np.nonzero(changed)
    want = translated[ys, xs].astype(np.int16)
    h, w = frame.shape[:2]
    moves = [(0, 0)] + ([(d, 0) for d in range(-SCROLL_SEARCH, SCROLL_SEARCH + 1) if d]
                        + [(0, d) for d in range(-SCROLL_SEARCH, SCROLL_SEARCH + 1) if d] if scroll else [])
    for dy, dx in moves:
        y, x = ys + dy, xs + dx
        ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        if ok.sum() * 2 < len(ys):
            continue
        close = np.abs(frame[y[ok], x[ok]].astype(np.int16) - want[ok]).sum(axis=1) <= 24
        if close.mean() > 0.6:
            return True
    return False


ERROR_REPEAT = 10  # seconds: an error that repeats at every look is shown again this often


def trouble(e):
    """What went wrong, in words the player can act on (the exception's own text stays in the
    journal), and the indicator's event for it (overlay.py): (words, event). A notice's band, on
    RetroArch's image, holds about 60 characters; the indicator says it in a word or an icon."""
    name, text = type(e).__name__, str(e).lower()
    if name == "FinderError":  # the DBNet text finder (dbfind.py): its model missing, or an error
        return "Palimpsest: DBNet text finder failed (see the journal)", ERR_FAIL
    if "auth" in text or "api_key" in text or name in ("AuthenticationError", "PermissionDeniedError"):
        return "Palimpsest: no valid API key (see .env)", ERR_KEY
    if name in ("RateLimitError",) or "rate limit" in text or "429" in text:
        return "Palimpsest: too many requests, wait a moment", WARN_WAIT
    if name in ("APIConnectionError", "ConnectionError", "ConnectError") or "connection" in text:
        return "Palimpsest: translation service unreachable", ERR_NET
    if "timeout" in name.lower() or "timed out" in text:
        return "Palimpsest: translation took too long", ERR_SLOW
    if name in ("InternalServerError", "OverloadedError", "APIStatusError") or "overloaded" in text:
        return "Palimpsest: translation service busy, try again", ERR_BUSY
    return "Palimpsest: translation failed (details in the journal)", ERR_FAIL


def notice(frame, text):
    from palimpsest.draw.textlayout import default  # (erase-and-write) the layout every machine draws alike
    img = Image.fromarray(frame.copy())
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, img.width, 12), fill=(120, 0, 0))
    d.text((2, 1), text[:60], fill=(255, 255, 255), font=default())
    return np.asarray(img)


PAGE = Path(__file__).with_name("journal.html")
SETTINGS_PAGE = Path(__file__).with_name("settings.html")
SEED_PAGE = Path(__file__).with_name("seed.html")
HOME_PAGE = Path(__file__).with_name("home.html")
# The pages' shared style and header (the navigation, expert mode, the theme).
SHARED = {"/app.css": (Path(__file__).with_name("app.css"), "text/css; charset=utf-8"),
          "/app.js": (Path(__file__).with_name("app.js"), "text/javascript; charset=utf-8"),
          # The in-game indicator's icons for the help page, drawn by the core's own code
          # (core/export_icons.py).
          "/indicator.json": (Path(__file__).with_name("indicator.json"), "application/json")}
HELP_PAGE = Path(__file__).with_name("help.html")
LOCAL_CHECK = 10.0  # seconds between two health checks of the local model's server, for the home page
RECENT = 6          # journal screens the home page shows


def record(label, frame, stats, entry):
    """The journal's record of a screen: the request, the timings, the API call and what each
    stage found and decided, block by block (Pipeline.run's trace)."""
    system, _, game = label.partition("__")
    trace = entry.get("trace") or {}
    errors = list(entry.get("errors", []))
    if "error" in stats:
        errors.append(stats["error"])
    if stats.get("stop") and stats["stop"] != "end_turn":
        errors.append(f"API stop: {stats['stop']}")
    if trace.get("stop", "").startswith("no translation"):
        errors.append(trace["stop"])
    core = os.environ.get("PALIMPSEST_CORE")
    return {"id": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label,
            "game": game or label, "core": re.sub(r"_libretro\.\w+$", "", Path(core).name) if core else system,
            "size": list(frame.shape[:2]), "mode": entry["mode"], "in_frame": Handler.in_frame,
            "earlier": len(entry.get("earlier", ())), "earlier_looked": entry.get("earlier_looked", False),
            "seq": entry.get("seq"),
            "cached": bool(stats.get("cached")), "same_as": entry.get("same_as"),
            "cancelled": entry.get("cancelled", False), "errors": errors, "traceback": entry.get("traceback"),
            "stats": stats, "cost": journal.cost(stats), **trace}


def note_call(rec):
    """A call that is not a screen (the search for a game's names, names.py): its cost counted
    in the session's spend, its record in the journal (the only place its names are shown)."""
    Handler.spend += rec.get("cost") or 0.0
    if Handler.journal:
        Handler.journal.note(rec)


def tell_trouble(e):
    """A background task's error (the polish of a scrolling passage) on the player's indicator."""
    if Handler.overlay is not None:
        Handler.overlay.tell(trouble(e)[1])


def polish_call():
    """Whether the call limit allows the polish of a passage, the call counted if so."""
    if Handler.calls >= Handler.max_calls:
        return False
    Handler.calls += 1
    return True


def ring_seq(frame):
    """The core's number of the newest ring frame with `frame`'s pixels, or None: the frame's
    place in game time (counted from the game's start, fast-forward included), by which a
    recording of the play is cut."""
    return frames.matching(frames.read(), frame)


class Handler(BaseHTTPRequestHandler):
    pipeline: Pipeline
    sessions: dict
    cache: dict
    fonts_lack = {}  # per font, the characters of the language translated into it cannot draw
    log_dir: Path | None
    journal = None                # journal.Journal with --journal
    run = None                    # runrecord.Run: this server start's record
    ids = {}                      # frame key: the ID of the record that translated it
    max_calls: int
    alpha: bool
    upscale: int
    in_frame = False
    morph = False
    overlay = None
    shown = None                  # (original, translated, text pixels, scrolls) of the translation on screen
    speech = None                 # the spoken translation (speech.Speech), when on
    voice_subs = None             # the subtitles of what the game says (voicesubs.VoiceSubs), when on
    working = threading.Event()   # set while a translation is being made
    busy = None                   # the request whose dots the core draws over what is shown
    local_checking = threading.Event()  # set while the home page's health check of the local model runs
    request = 0                   # number of the latest request: only its result is shown
    flight = flight.Flight()      # the model calls in flight, their number a setting (`--parallel`)
    pending = None                # (game frame, pipeline trace) of the request being made
    watch = None                  # (game frame, original text's ink) of the translation shown
    text = None                   # (Handler.shown, text_of) of a still translation, for --added-lines
    texts = {}                    # frame key: its text_of, for the cached translations
    added_lines = False           # automatic mode retranslates a text box whose lines come one after another
    revisions = 0                 # revised translations shown, for their lines' numbers in the core
    auto = False
    auto_state = {}
    leaving_auto = False          # automatic mode switched off: RetroArch's frames still coming are not presses
    last_request = 0.0            # when RetroArch's latest request came (time.monotonic)
    last_label = None             # the game RetroArch named in its latest request
    retroarch = None              # RetroArch's network command port, host:port
    ring_auto = False             # automatic mode reads the core's ring itself, without RetroArch's requests
    trace_requests = False        # one log line per request RetroArch sends, image left out
    trace_probe = False           # one log line per look of automatic mode's probe, with its decision
    work_looks = {}               # per game, the looks made while a translation is being made (watch_work)
    ring_seen = (None, 0.0)       # the ring's newest frame number the scrolling follow saw, and when
    shown_lines = (None, {}, 0.0)  # scrolling text followed: what is shown, its lines' slots by number, when sent
    probe_every = PROBE           # seconds between two looks for text in automatic mode
    stable_seconds = STABLE_SECONDS  # text unchanged for this long has finished typing out
    calls = 0
    spend = 0.0                   # dollars of the API's main calls in this run, from their tokens
    last_game = None              # the label of the latest screen handled
    seed_hold = seedsync.Hold()   # a seed sync's hold on the server (/seed/hold, /seed/release)
    tiers = collections.Counter()  # screens translated by the memory, the local tier, the API
    ring_status = (None, 0.0)     # the ring's newest frame number the home page saw, and when it changed
    local_status = (None, None, None, 0.0)  # the local server's URL, whether it answered, why not, when checked
    settings = None               # settings.Settings, shown and changed at /settings
    page = None                   # seedpage.Page, the seed page at /seed
    pause = None                  # pause.Pause: the game paused by the wrapper core
    last = None                   # the translation shown, for the gamepad's chords: label, frame, key, png,
                                  # earlier frames, blocks ([{"japanese", "translation_lines"}])

    access = None                 # corenet.Access: who may call, when the server listens beyond this machine
    remote = None                 # corenet.Remote: the wrapper core's files over HTTP (/core/)

    def refused(self):
        """Whether the request was refused (and answered): from an address or without a token
        the server does not accept."""
        if self.access is None:
            return False
        why = self.access.check(self)
        if why is None:
            return False
        if self.command == "POST":
            self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        self.send(json.dumps({"error": why[1]}).encode(), "application/json", why[0])
        return True

    def do_GET(self):
        if self.refused():
            return
        path = urlparse(self.path).path.rstrip("/")
        if path.startswith("/core/") and self.remote and self.remote.handle_get(self, path, parse_qs(urlparse(self.path).query)):
            return
        if path == "/login":
            return self.login()
        if path == "":
            return self.send(HOME_PAGE.read_bytes(), "text/html; charset=utf-8")
        if path in SHARED:
            f, kind = SHARED[path]
            return self.send(f.read_bytes(), kind)
        if path == "/status.json":
            return self.send(json.dumps(self.status()).encode(), "application/json")
        if path == "/settings":
            return self.send(SETTINGS_PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/help":
            return self.send(HELP_PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/settings/state.json":
            return self.send(json.dumps(self.settings.state()).encode(), "application/json")
        if path in ("/seed", "/layouts"):
            return self.send(SEED_PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/seed/state.json":
            game = (parse_qs(urlparse(self.path).query).get("game") or [""])[0] or self.page.playing() \
                or next((g["id"] for g in self.page.games()), None)
            return self.send(json.dumps(self.page.state(game), ensure_ascii=False).encode(), "application/json")
        if path.startswith("/seed/shot/"):
            png = self.layout_png(path.rsplit("/", 1)[1].removesuffix(".png"))
            return self.send(png, "image/png") if png else self.send(b"not found", "text/plain", 404)
        if not self.journal or not path.startswith("/journal"):
            return self.reply({"text": "Palimpsest is running."})
        parts = path.split("/")[2:]
        if parts == ["index.json"]:
            return self.send(json.dumps(self.journal.index()).encode(), "application/json")
        if len(parts) <= 1 and (not parts or journal.ID.match(parts[0])):
            return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if len(parts) == 2 and journal.ID.match(parts[0]) and journal.FILE.match(parts[1]):
            f = self.journal.folder / parts[0] / parts[1]
            if f.exists():
                return self.send(f.read_bytes(), "image/png" if f.suffix == ".png" else "application/json")
        self.send(b"not found", "text/plain", 404)

    allow_hosts = ()              # host names besides 127.0.0.1, localhost and [::1] the pages may be reached at

    def foreign(self):
        """Why a request that changes something is refused, or None: its Host must be this
        machine at this port (a page on another site that rebinds its name to 127.0.0.1 sends
        its own name), and its Origin, or else its Referer, when there is one, the same (a form
        or script on another site sends its own). RetroArch and the bot send no Origin."""
        port = self.server.server_address[1]
        allowed = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]", *self.allow_hosts)}
        host = (self.headers.get("Host") or "").lower()
        if host not in allowed:
            return "this server answers changes only at 127.0.0.1 or localhost"
        origin = self.headers.get("Origin") or self.headers.get("Referer")
        if origin is not None:
            u = urlparse(origin)
            if u.scheme not in ("http", "https") or (u.netloc or "").lower() != host:
                return "a change from another site is refused"
        return None

    def login(self):
        """/login?token=...: the token as a cookie, for the pages in a browser."""
        token = (parse_qs(urlparse(self.path).query).get("token") or [""])[0]
        if not self.access or not self.access.token or token != self.access.token:
            return self.send(b"a token is needed", "text/plain", 401)
        self.send_response(303)
        self.send_header("Set-Cookie", f"{self.access.COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict")
        self.send_header("Location", "/")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if self.refused():
            return
        path = urlparse(self.path).path
        if path.startswith("/core/") and self.remote and self.remote.handle_post(self, path, parse_qs(urlparse(self.path).query)):
            return
        why = self.foreign()
        if why:
            self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            return self.send(json.dumps({"error": why}).encode(), "application/json", 403)
        if urlparse(self.path).path.startswith("/settings/"):
            return self.settings_post()
        if urlparse(self.path).path.startswith("/seed/"):
            return self.seed_post()
        query = parse_qs(urlparse(self.path).query)
        output = ",".join(query.get("output", ["image,png"]))
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            body = json.loads(raw)  # RetroArch sends JSON with a form content type
            frame_png = base64.b64decode(body["image"])
        except (ValueError, KeyError):
            return self.reply({"error": "Palimpsest: unreadable request."})
        label = body.get("label") or "unknown"
        if self.trace_requests:
            print(json.dumps({"request": round(time.time(), 2), "path": self.path,
                              **{k: v for k, v in body.items() if k != "image"}}), flush=True)
        frame = np.asarray(Image.open(io.BytesIO(frame_png)).convert("RGB"))
        key = hashlib.blake2b(frame.tobytes(), digest_size=8).hexdigest()
        previous, now = Handler.last_request, time.monotonic()
        Handler.last_request, Handler.last_label = now, label
        if self.in_frame and self.auto and not self.ring_auto:
            Handler.leaving_auto = False
            return self.auto_request(frame, frame_png, label, key)
        if self.leaving_auto:
            # The first request after automatic mode was switched off: if it comes right after the
            # one before, it is RetroArch still sending frames, and this reply, without automatic
            # mode, stops it; else it is a press, and is one.
            Handler.leaving_auto = False
            if now - previous < AUTO_GAP:
                return self.reply({"error": "Palimpsest draws in the game's frames."})
        if self.in_frame:
            return self.in_frame_request(frame, frame_png, label, key)
        entry = {"id": self.new_id(), "mode": "F10", "frame_png": frame_png, "trace": {}, "key": key}
        with LOCK:
            if key in self.cache:
                translated, stats = self.cache[key], {"cached": True}
            else:
                # Past the limit, the memory and the local tier still translate: they cost no call.
                spent = bool(self.pipeline.client) and Handler.calls >= self.max_calls  # counted before the call
                Handler.calls += bool(self.pipeline.client) and not spent
                session = self.session_of(label)
                block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": base64.b64encode(frame_png).decode()}}
                try:
                    translated, stats = self.pipeline.run(frame, block, session, trace=entry["trace"], api=not spent,
                                                          gate=gate)
                except Exception as e:  # an error must reach the player, not only the log
                    translated, stats = notice(frame, trouble(e)[0]), {"error": repr(e)}
                    entry["traceback"] = traceback.format_exc()
                if stats.get("tier") == "local" and self.pipeline.client and not spent:
                    Handler.calls -= 1  # the local tier made no API call
                if stats.get("stop") == LIMIT:
                    limit = notice(frame, f"Palimpsest: {LIMIT}")
                    self.reply({"image": png_b64(limit)})
                    return self.log(label, frame, limit, {"error": LIMIT}, entry)
                self.cache[key] = translated
        if translated is None:
            translated = notice(frame, "Palimpsest: no text found")
            entry["errors"] = [entry["trace"].get("stop") or "no text found"]
        if self.alpha and "png-a" in output:
            image = overlay(frame, translated)
        else:
            # The whole frame, opaque: RetroArch draws the overlay without the shader and
            # stretched with smoothing, so a partial overlay lets the original show beside it.
            image = translated
        k = self.upscale
        image = np.asarray(Image.fromarray(image).resize((image.shape[1] * k, image.shape[0] * k), Image.NEAREST))
        self.reply({"image": png_b64(image)})
        self.log(label, frame, translated, stats, entry)

    def status(self):
        """What the home page shows at a glance: whether the core's ring is moving (a game
        running in the wrapper core), automatic mode, the local model, calls and spend in this
        run, and the journal's latest screens."""
        now = time.monotonic()
        seq = frames.newest()
        seen, since = Handler.ring_status
        if seq != seen:  # the first look may find a ring left by a game played before: not moving yet
            Handler.ring_status = (seq, now if since else now - GAME_GONE)
        seq, since = Handler.ring_status
        p = self.pipeline
        url, ok, why, checked = Handler.local_status
        if p.local_url and (url != p.local_url or now - checked >= LOCAL_CHECK) and not Handler.local_checking.is_set():
            Handler.local_checking.set()
            self.spawn(Handler.check_local, p.local_url)
        t = p.translator()
        s = self.sessions.get(Handler.last_game) if Handler.last_game else None
        ident = s.seed.identity if s is not None and s.seed is not None else None
        return {"title": ident.title if ident else None, "ring": None if seq is None else {"moving": now - since < GAME_GONE},
                "in_frame": Handler.in_frame, "auto": Handler.auto, "working": Handler.working.is_set(),
                "game": Handler.last_game, "target": p.target, "fonts_lack": Handler.fonts_lack,
                "memory": bool(p.memory_dir),
                "api": bool(p.client), "key": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "calls": Handler.calls, "max_calls": Handler.max_calls, "spend": round(Handler.spend, 4),
                "tiers": dict(Handler.tiers),
                "local": {"on": bool(p.local), "url": p.local_url,
                          "reachable": ok if url == p.local_url else None, "error": why if url == p.local_url else None,
                          "resting": bool(t and not t.up())},
                "journal": bool(self.journal),
                "pad": {"button": keys.button(Handler.overlay.path + "-keys") if Handler.overlay is not None else None,
                        "pause": Handler.pause.mode if Handler.pause is not None else None},
                "recent": self.journal.index(RECENT) if self.journal else []}

    @staticmethod
    def check_local(url):
        try:
            ok, why = local.reachable(url)
            Handler.local_status = (url, ok, why, time.monotonic())
        finally:
            Handler.local_checking.clear()

    def settings_post(self):
        """The settings page's changes: {"name", "value"} at /settings/set, {"file"} at /settings/flush."""
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self.send(b'{"error": "unreadable"}', "application/json", 400)
        action = urlparse(self.path).path
        if action == "/settings/set":
            error = self.settings.set(body.get("name"), body.get("value"))
            if not error:
                print(json.dumps({"setting": body.get("name"), "value": body.get("value")}), flush=True)
            result = {"error": error}
        elif action == "/settings/secret":
            # Write-only: the answer and the log line name the secret, never its value.
            name, value = body.get("name"), None if body.get("clear") else body.get("value")
            var, error = secretstore.store(name, value)
            if not error:
                settings.secret_changed(self, var)
                print(json.dumps({"secret": name, "action": "cleared" if value is None else "set"}), flush=True)
            result = {"error": error, "secrets": secretstore.status()}
        elif action == "/settings/flush":
            backup, error = self.settings.flush(body.get("file"))
            if backup:
                print(json.dumps({"memory_flushed": body.get("file"), "backup": backup}), flush=True)
            result = {"backup": backup, "error": error}
        else:
            return self.send(b"not found", "text/plain", 404)
        self.send(json.dumps(result).encode(), "application/json", 400 if result["error"] else 200)

    def in_frame_request(self, frame, frame_png, label, key):
        """Answer RetroArch at once with nothing for it to draw, and draw into the game's own frames
        through the wrapper core: first a "working" mark, then the translation."""
        # No image in the reply: RetroArch would count even a transparent one as an overlay on
        # screen and use the next hotkey press to clear it, without asking us. An `error` is
        # only logged by RetroArch, which is what we want here.
        transparent = {"error": "Palimpsest draws in the game's frames."}
        sent = frame
        # What the game shows, and its frames from just before, read at once: the core's ring only
        # goes back so far. RetroArch's frame may still have some of our drawing in it (a
        # translation going, or following a fade it no longer looks like): then the ring's newest
        # frame, which never has, is translated instead, so our French never reaches the API.
        frame, earlier, clean = frames.game(frame)
        # The hotkey on the text being translated or shown means "take it away"; on other text,
        # "translate this instead" (the earlier request is forgotten, the dots stay).
        if Handler.working.is_set() and (Handler.pending is None or same_text(frame, *Handler.pending)):
            with SHOW:
                Handler.working.clear()
                Handler.overlay.hide()
            return self.reply(transparent)
        if not Handler.working.is_set() and Handler.shown is not None and (
                showing(sent, *Handler.shown) or Handler.watch and still(frame, *Handler.watch)):
            with SHOW:
                Handler.overlay.hide()
                Handler.shown = Handler.watch = None
            return self.reply(transparent)
        Handler.shown = Handler.watch = None
        if not clean:
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, format="PNG")
            frame_png, key = buf.getvalue(), hashlib.blake2b(frame.tobytes(), digest_size=8).hexdigest()
        request = start_work(frame.shape)
        self.reply(transparent)
        entry = {"id": self.new_id(), "mode": "F10", "frame_png": frame_png, "trace": {}, "key": key,
                 "earlier": earlier, "earlier_looked": True, "seq": ring_seq(frame)}
        Handler.pending = (frame, entry["trace"])
        threading.Thread(target=self.in_frame_translate,
                         args=(frame, frame_png, label, key, earlier, not clean, entry, request),
                         daemon=True).start()

    def auto_request(self, frame, frame_png, label, key):
        """Automatic mode: RetroArch sends frames back to back. A screen is translated once it
        has stayed still for STABLE_SECONDS (text finished typing out, from the text-completion
        probes), and only once; scrolling text as soon as a whole line of it is on screen, then
        each new line as it comes in (`probe`, `auto_miss`). Everything is judged on the game's own frames (the core's ring),
        never on RetroArch's, which have our drawing in them (a translation, the dots, the mark
        of this mode)."""
        time.sleep(AUTO_INTERVAL)  # RetroArch asks again as soon as it has the reply
        self.auto_step(frame, frame_png, label, key, time.monotonic())
        return self.reply({"auto": "auto", "error": "Palimpsest draws in the game's frames."})

    def auto_step(self, frame, frame_png, label, key, now, ring=None):
        """What automatic mode does with one of RetroArch's frames, at `now` (seconds), or with
        the newest frame of the core's `ring` (the default; `frame_png` and `key` are then None).
        While scrolling text is shown, its follow does the looking (and starts the translation of
        lines that come in), so the probe and the follow never look at the same time. While a
        translation is being made, with --added-lines, the text is watched as it grows
        (`watch_work`); once that text has gone, and while there is room for another translation
        in flight (the "Translations at once" setting), the probe looks for the next text: a
        new translation starts at once, without waiting for the one before (whose answer goes
        to the memory, not on screen)."""
        if Handler.working.is_set() and not (self.added_lines and self.auto) and not Handler.flight.room():
            return
        if ring is None:
            frame, earlier, clean = frames.game(frame)
        else:
            frame, earlier, clean = frame, frames.back_from(ring, max(ring)), frame_png is not None
        if Handler.working.is_set():
            done = Handler.auto_state.get("done")
            there = done is not None and done[1] is not None and still(frame, *done, noisy=False)
            if there or not Handler.flight.room():
                # The text being translated is still on screen (or no room for another): watched
                # as it grows, with --added-lines.
                return self.watch_work(frame, label, now) if self.added_lines and self.auto else None
        if Handler.watch is not None:
            if still(frame, *Handler.watch):
                # The translation shown still stands for the screen; with --added-lines, lines that
                # come in its text box have it translated again, whole.
                text = Handler.text
                if self.added_lines and text is not None and text[0] is Handler.shown \
                        and self.grown(frame, label, now, text[1]):
                    cells = text[1].get("cells")  # drawn cell by cell: translated again whole, as new
                    self.start_auto(frame, label, earlier, None if not clean else (frame_png, key), ring=not clean,
                                    keep=None if cells else Handler.shown, mode="added",
                                    shown=None if cells else text[1], settle=True)
                return
            with SHOW:  # its text went: so does the translation
                if not Handler.working.is_set():
                    Handler.overlay.hide()
                    Handler.shown = Handler.watch = None
            if self.added_lines and label in self.sessions:
                # The probe starts again from a whole look, as when nothing looked meanwhile: the
                # lines --added-lines followed are those of the text gone.
                self.sessions[label].looks.frame = None
        elif Handler.shown is not None:
            return  # a notice until it goes, or scrolling text while it is followed
        if self.probe(frame, label, now, earlier, busy=Handler.working.is_set()):
            self.start_auto(frame, label, earlier, None if not clean else (frame_png, key), ring=not clean,
                            settle=Handler.auto_state.get("fired") == "still")

    def start_auto(self, frame, label, earlier, png=None, ring=True, keep=None, mode="auto", shown=None,
                   settle=False):
        """Automatic mode's translation of `frame`, on its own thread. `png`: (PNG bytes, key) of
        the frame as RetroArch sent it, else made from `frame`. `keep`: the translation shown,
        which stays on screen while its new lines are translated: scrolling text is followed
        again if nothing comes of it. `shown`: with --added-lines, the still text whose box got
        new lines (`text_of`), its translation given to the translator to keep. `settle`: text
        the probe found still, left if it turns out to be typing out still (Pipeline.run)."""
        if png is None:
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, format="PNG")
            png = buf.getvalue(), hashlib.blake2b(frame.tobytes(), digest_size=8).hexdigest()
        frame_png, key = png
        before = Handler.shown
        request = start_work(frame.shape, mark=keep is None)
        entry = {"id": self.new_id(), "mode": mode, "frame_png": frame_png, "trace": {}, "key": key,
                 "earlier": earlier, "earlier_looked": True, "seq": ring_seq(frame)}
        Handler.pending = (frame, entry["trace"])
        p = Handler.pause
        if p is not None and (p.mode == "wait" or p.mode == "text" and mode == "auto" and self.pauses_for(label, frame)):
            p.hold(mode)
            p.after_work(Handler.working, lambda: Handler.shown if Handler.shown is not before else None,
                         Handler.letters_shown, lock=SHOW)
        self.spawn(self.in_frame_translate, frame, frame_png, label, key, earlier, ring, entry, request, keep, shown,
                   settle)

    def pauses_for(self, label, frame):
        """Whether the text automatic mode fired on is in a window the game was learnt to show
        dialogue in (pause.pausing_window): its new text pauses the game with --pause text."""
        session = self.sessions.get(label)
        boxes = Handler.auto_state.get("fired_boxes")
        return session is not None and pauses.pausing_window(session.templates, boxes, templates.size_of(frame),
                                                             frame) is not None

    @staticmethod
    def letters_shown():
        """The letters of the translation shown (Handler.last), for its reading time."""
        return sum(len(" ".join(b.get("translation_lines") or ())) for b in (Handler.last or {}).get("blocks") or ())

    @staticmethod
    def spawn(target, *args):
        def run():
            try:
                target(*args)
            except Exception as e:  # no error stays in the log only: the indicator shows it
                traceback.print_exc()
                Handler.overlay.tell(trouble(e)[1])
        threading.Thread(target=run, daemon=True).start()

    def scroll_lines(self, frame, found, session, earlier, moving=None):
        """The lines of scrolling text among stage 3's `found`, as `Pipeline.split` keys them
        (key, cut, known), or [] when nothing scrolls. With `moving` (a list), the boxes of a
        marquee's lines are put there."""
        lines = [dict(l, paddle="", manga="", vision="") for l in found]
        _, scroll = self.pipeline.split(frame, self.pipeline.group(lines, session.japanese(lines), frame, session.templates), session, earlier,
                                        moving)
        return scroll["lines"] if scroll else []

    def probe(self, frame, label, now, earlier=(), busy=False):
        """Whether the text on `frame` is ready to translate: still for STABLE_SECONDS, whatever
        the background does (narration over a scrolling landscape), and not handled yet; or
        scrolling (`earlier`: the frames just before, the text's motion), with a whole line that
        the memory knows (drawn at no cost) or that no translation was started for yet. The
        lines of stage 3 every PROBE seconds (`Pipeline.look`, shared with the scrolling follow:
        the lines already read followed by their ink, a full stage 3 every few seconds),
        compared by their ink. A marquee (text that moves along its lines, looping) is never
        still: the rest of the screen is judged without it, and it is left as it is. `busy`: a
        translation is in flight already; only still text starts another, never scrolling text,
        which is most likely the passage being translated (a request for each look would each
        be overtaken before its answer, and none drawn: measured on a scrolling prologue
        at twice its speed, 13 lines of 24 drawn against 24 of 25 one at a time)."""
        a = Handler.auto_state
        if now - a.get("probed", 0) < self.probe_every:
            return False
        a["probed"] = now
        if not LOCK.acquire(blocking=False):
            return self.probed(now, frame, "busy")
        try:
            session = self.session_of(label)
            found = self.pipeline.look(frame, session, now)
            # Text that just came, or changed since the last look and came back moved, may be
            # scrolling: never still, so it is taken as soon as a whole line of it is on screen.
            # So may a screen that has not stopped changing for STABLE_SECONDS: a marquee, cut by
            # the screen's edges, is not followed from look to look.
            boxes = [l["box"] for l in found]
            here = (frame, lines_ink(frame, found)) if boxes else None
            changed = here is not None and (a.get("seen") is None or not same_both(here, a["seen"]))
            if not changed or a.get("calm") is None:
                a["calm"] = now  # the last look at which nothing had changed
            restless = now - a["calm"] >= self.stable_seconds
            moving = []
            whole = [l for l in self.scroll_lines(frame, found, session, earlier, moving) if not l["cut"]] \
                if changed and earlier and (a.get("seen") is None or session.looks.moved or a.get("moving")
                                            or restless) else []
        finally:
            LOCK.release()
        a["moving"] = moving
        if not boxes:
            a["seen"] = None
            self.paused(session, frame, now)
            return self.probed(now, frame, "no lines")
        if changed:
            a["seen"], a["stale_retry"] = here, False
            sent = a.setdefault("sent", set())
            if any(l["known"] or l["key"] not in sent for l in whole):
                if busy:
                    a["seen"] = None  # looked at again once the translation in flight is in
                    return self.probed(now, frame, "scrolling, one in flight", boxes)
                a["since"] = now
                sent.update(l["key"] for l in whole)
                return self.probed(now, frame, "scrolling", boxes, True)
            rest = [l for l in found if l["box"] not in moving]
            if not moving:
                self.paused(session, frame, now)
                a["held"], a["since"] = here, now
                return self.probed(now, frame, "changed", boxes)
            if not rest:
                a["held"] = None
                return self.probed(now, frame, "marquee", boxes)
            # The marquee moves on its own: the rest of the screen is judged without it.
            here, boxes = (frame, lines_ink(frame, rest)), [l["box"] for l in rest]
            if a.get("held") is None or not same_both(here, a["held"]):
                a["held"], a["since"] = here, now
                return self.probed(now, frame, "changed", boxes)
        if now - a["since"] < self.wait(session):
            return self.probed(now, frame, "settling", boxes)
        if a.get("done") is not None and same_both(here, a["done"]):
            return self.probed(now, frame, "handled", boxes)
        a["done"] = here  # this text is handled, whatever comes of it
        a["early"] = a["ready"] = None
        a["waited"] = (now - a["since"], now)  # how long it had been still, and when it was fired
        a["fed"] = False  # whether this text, grown after the fire, told the game's rhythm
        return self.probed(now, frame, "still", boxes, True)

    def wait(self, session):
        """Seconds text must stay still to be taken as done: the game's rhythm, measured as it is
        played (palimpsest/rhythm.py), never under --stable-seconds."""
        rhythm = getattr(session, "rhythm", None)
        return self.stable_seconds if rhythm is None else rhythm.wait(self.stable_seconds, self.probe_every)

    def paused(self, session, frame, now):
        """At a look where the text changed: whether it grew (the text held is still there, more
        beside it), and how long it stood still before (`pause`, the longest of the text's);
        otherwise the text before is over, and its longest pause goes to the game's rhythm."""
        a = Handler.auto_state
        held = a.get("held")
        if held is not None and held[1] is not None and held[1].any() and still(frame, *held, noisy=False):
            # Only once it has begun to type: the wait before the first characters (a name plate
            # shown before its line, a window before its text) is not the typing's.
            # A text still for longer than any wait grew by something else (a window opened, a
            # choice shown): not a pause in its typing.
            if a.get("typing") and now - a["since"] <= 2 * RHYTHM_MOST:
                a["pause"] = max(a.get("pause") or 0.0, now - a["since"])
            a["typing"] = True
            return True
        a["typing"] = False
        pause = a.pop("pause", None)
        if pause is not None and getattr(session, "rhythm", None) is not None:
            session.rhythm.text(pause)
        return False

    def grew_after(self, label, now):
        """The text fired on grew afterwards (seen while it was translated or shown): the pause
        that fooled the probe tells the game's rhythm, once per text."""
        a = Handler.auto_state
        session = self.sessions.get(label)
        if a.get("fed") is False and a.get("typing") and a.get("waited") is not None and session is not None \
                and getattr(session, "rhythm", None) is not None and now - a["waited"][1] <= 2 * RHYTHM_MOST:
            a["fed"] = True
            # The pause outlasted the wait, by how much is not known (it was seen late): the wait
            # it fooled, a look longer. Grown long after: another window, not the sentence.
            session.rhythm.text(a["waited"][0] + self.probe_every)

    def watch_work(self, frame, label, now):
        """While automatic mode's translation of a text is being made (with --added-lines): looks
        as often as the probe, on looks of its own (the translation's reading keeps the session's),
        whether that text grew (its ink still there, more beside it) and has stayed still for
        STABLE_SECONDS since: auto_state's "ready", which `grown` takes as settled once the
        translation is shown, so the lines added meanwhile are sent at its first look, not after
        STABLE_SECONDS more of looking."""
        a = Handler.auto_state
        done = a.get("done")
        if now - a.get("probed", 0) < self.probe_every or done is None:
            return
        a["probed"] = now
        looks = Handler.work_looks.setdefault(label, types.SimpleNamespace(looks=Looks()))
        found = self.pipeline.look(frame, looks, now)
        here = (frame, lines_ink(frame, found)) if found else None
        if here is None or here[1] is None or same_both(here, done) or not still(frame, *done, noisy=False):
            a["early"] = a["ready"] = None
            return self.probed(now, frame, "working")
        if a.get("early") is None or not same_both(here, a["early"][0]):
            a["early"], a["ready"] = (here, now), None
            self.grew_after(label, now)
            return self.probed(now, frame, "working, grown, changing")
        if now - a["early"][1] < self.wait(self.sessions.get(label)):
            return self.probed(now, frame, "working, grown, settling")
        a["ready"] = here
        return self.probed(now, frame, "working, grown, still")

    def grown(self, frame, label, now, text):
        """With --added-lines, while a still translation is shown: whether lines came in one of
        its text boxes (`added`) and have stayed still for STABLE_SECONDS, pixel for pixel (a
        line fading in, a blinking arrow never are), lines not tried yet for this text. Looks as
        often as the probe, with its look (`Pipeline.look`)."""
        a = Handler.auto_state
        if now - a.get("probed", 0) < self.probe_every:
            return False
        a["probed"] = now
        if not LOCK.acquire(blocking=False):
            return self.probed(now, frame, "busy")
        try:
            session = self.session_of(label)
            found = self.pipeline.look(frame, session, now)
            new = added(found, text)
        finally:
            LOCK.release()
        if not new:
            a["grown"] = None
            return self.probed(now, frame, "shown")
        boxes = [l["box"] for l in new]
        here = (frame, lines_ink(frame, new))
        ready = a.pop("ready", None)
        if ready is not None and same_both((frame, lines_ink(frame, found)), ready):
            # Still since before the translation was shown (watch_work): settled already.
            a["grown"], a["grown_since"], a["grown_boxes"] = here, now - self.stable_seconds, boxes
        if a.get("grown") is None or not same_both(here, a["grown"]) or typed_on(boxes, a.get("grown_boxes")):
            a["grown"], a["grown_since"], a["grown_boxes"] = here, now, boxes
            self.grew_after(label, now)
            return self.probed(now, frame, "added, changing", boxes)
        if now - a["grown_since"] < self.wait(session):
            return self.probed(now, frame, "added, settling", boxes)
        lines = tuple(sorted(tuple(v // 4 for v in b) for b in boxes))  # a pixel's jitter is the same lines
        if lines in text["tried"]:
            return self.probed(now, frame, "added, handled", boxes)
        text["tried"].add(lines)
        return self.probed(now, frame, "added", boxes, True)

    def probed(self, now, frame, why, boxes=(), fire=False):
        """The probe's decision `fire`, logged with its reason when --trace-probe is on; the
        reason of the latest fire is kept (auto_state's "fired")."""
        if Handler.overlay is not None:  # text seen, waiting for it to be finished: one dot of ink
            Handler.overlay.set_watching(why.endswith("settling"))
        if fire:
            Handler.auto_state["fired"] = why
            Handler.auto_state["fired_boxes"] = [list(b) for b in boxes]
        if self.trace_probe:
            print(json.dumps({"probe": round(now, 2), "size": frame.shape[:2], "lines": len(boxes),
                              "moving": len(Handler.auto_state.get("moving") or ()), "why": why, "fire": fire}
                             | ({"boxes": [list(b) for b in boxes]} if why.startswith("added") else {})),
                  flush=True)
        return fire

    def in_frame_translate(self, frame, frame_png, label, key, earlier=(), ring=False, entry=None, request=None,
                           keep=None, shown=None, settle=False, differ=None):
        entry = entry or {"id": self.new_id(), "mode": "auto" if self.auto else "F10", "frame_png": frame_png,
                          "trace": {}, "key": key}

        def told(event):
            """The request ends with nothing new to show: the indicator plays `event` (if any)
            instead, and scrolling text kept on screen is followed again."""
            with SHOW:
                if current(request):
                    Handler.working.clear()
                    if event:
                        Handler.overlay.tell(event)
                    if keep is not None and Handler.shown is keep and keep[3]:
                        self.spawn(self.follow, label, keep)

        with LOCK:
            if key in self.cache and not differ:
                (translated, drawn), stats = self.cache[key], {"cached": True}
            else:
                # Past the limit, the memory and the local tier still translate: they cost no call.
                limited = calls_spent()
                session = self.session_of(label)
                block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": base64.b64encode(frame_png).decode()}}
                parts = {}
                try:
                    translated, stats = self.pipeline.run(frame, block, session, require_japanese=self.auto,
                                                          parts=parts, earlier=earlier, trace=entry["trace"],
                                                          api=not limited, shown=shown and shown["shown"],
                                                          settle=settle, differ=differ, gate=gate, seq=request)
                    stats["earlier"] = len(earlier)
                    if ring:
                        stats["ring"] = True
                except Exception as e:  # an error must reach the player, not only the log
                    words, event = trouble(e)
                    entry["traceback"], entry["errors"] = traceback.format_exc(), [words]
                    told(event)
                    if not current(request):  # an older request's, still in flight: shown all the same
                        Handler.overlay.tell(event)
                    return self.log(label, frame, None, {"error": repr(e)}, entry)
                if "translate" in stats and "model" in stats:
                    Handler.calls += 1
                if stats.get("stop") == TYPING and current(request):
                    # The next line began as the probe fired: it looks again from a whole look
                    # (its cheap look missed the line) and waits for the text to be still.
                    Handler.auto_state.pop("done", None)
                    session.looks.frame = None
                if translated is None:
                    # Nothing to show: what was shown stays (new lines of a text that gave nothing),
                    # and scrolling text is followed again. The call cap shows as the empty
                    # inkwell, in both modes; F10 on a screen with nothing to translate, as the
                    # quill tapping a blank page; automatic mode says nothing else.
                    entry["errors"] = [entry["trace"].get("stop") or "no text found"]
                    if self.auto and keep is None and entry["trace"].get("stop") == "no text read" and current(request):
                        # Text caught fading in, too dark to read: the probe takes the same
                        # text as handled once it is bright (its comparison allows fades),
                        # so it is not, and is tried again.
                        Handler.auto_state.pop("done", None)
                    told(WARN_BUDGET if stats.get("stop") == LIMIT else NOTHING if keep is None and not self.auto
                         else None)
                    return self.log(label, frame, None, stats, entry)
                if "info" in parts:
                    scroll = bool(parts.get("scroll"))
                    drawn = self.overlay_parts(frame, translated, parts) + (scroll,)
                    Handler.texts[key] = text_of(entry["trace"]), [i["region"] for i in parts["info"]]
                else:  # a notice: drawn as it is, with nothing to watch
                    drawn = (rgba_of(translated, frame), None, (), None, None, False)
                self.cache[key] = (translated, drawn)
        rgba, roles, boxes, shapes, plane, scroll = drawn
        # A translation that arrives after the screen changed would stay over the new one.
        # Scrolling text has moved by then: the core finds where, or takes it down if it cannot.
        held = False
        if roles is not None and not scroll and not frames.still_there(frame, (roles & GUARD) > 0):
            stats = {**stats, "stale": True}
            a = Handler.auto_state
            if not current(request):
                # An older request, answered after a newer one began: its blocks are in the
                # memory, nothing is drawn, and what automatic mode looks for is the newer one's.
                entry["cancelled"] = True
                return self.log(label, frame, None, stats, entry)
            if self.auto and not a.get("stale_retry"):
                # Automatic mode tries the screen once more when it settles (a blinking cursor, a
                # short animation), rather than showing what the player did not ask for.
                a["stale_retry"] = True
                a.pop("done", None)
                with SHOW:
                    if current(request):
                        Handler.working.clear()
                        Handler.overlay.hide(animate=False)
                        let_go(keep)
                return self.log(label, frame, None, stats, entry)
            if not self.auto:
                # The player asked for it: it is shown all the same, and they see that the screen
                # changed under it. With no guard the core keeps it up until the next F10.
                roles, held = roles & ~np.uint8(GUARD), True
            else:
                # Twice stale in automatic mode: nothing is shown (a notice in English over the
                # game told the player nothing they asked for); the journal keeps it.
                with SHOW:
                    if current(request):
                        Handler.working.clear()
                        Handler.overlay.hide(animate=False)
                        let_go(keep)
                return self.log(label, frame, None, stats, entry)
        if scroll and roles is not None and current(request):
            # The text went on scrolling while the translation was made (seconds: farther than
            # the core looks for it): its lines, now in the memory, are drawn where they are.
            now = self.placed_now(label, wait=1.0)
            if now is not None:
                frame, translated, rgba, roles, boxes, shapes, plane, _ = now
        revise = shown is not None and keep is not None and Handler.shown is keep and roles is not None and not scroll
        tried = shown["tried"] if revise else set()
        with SHOW:
            if not current(request):
                entry["cancelled"] = True  # another press came meanwhile: its result is shown
                return self.log(label, frame, translated, stats, entry)
            Handler.working.clear()
            if revise:
                # Lines added to the text shown: its translation is replaced in place, line by
                # line, with no animation of the whole (the glass is there already).
                Handler.revisions += 1
                shapes, plane, count = revision(keep, frame, translated, roles, Handler.texts[key][1],
                                                REVISION_ID + 100 * (Handler.revisions % 200), self.morph)
                if not self.morph:
                    shapes = plane = None
                stats = {**stats, "revised": count}
                Handler.overlay.show(rgba, roles, boxes, self.pipeline.frost or 0, animate=False, morph=shapes,
                                     reference=frame, lines=plane, revise=plane is not None)
            else:
                # A notice shows at once; a translation with the overlay's animation, if it has one.
                Handler.overlay.show(rgba, roles, boxes, self.pipeline.frost or 0,
                                     animate=None if roles is not None else False, morph=shapes,
                                     reference=frame if roles is not None else None,
                                     scroll=scroll and roles is not None, lines=plane)
            source = "memory" if stats.get("cached") else stats.get("tier")
            fell = self.pipeline.local_fell()
            if fell:  # the local model just set aside, its screens going to the API: told before the seal
                stats = {**stats, "local_fell": fell}
                Handler.overlay.tell(ERR_SLOW if fell == "slow" else ERR_NET)
            elif roles is not None and source in SEALS:  # the seal of where the translation came from
                Handler.overlay.tell(SEALS[source])
            if roles is not None and Handler.speech is not None:
                self.speak(label, entry["trace"], parts if not stats.get("cached") else {}, scroll, revise)
            shown = Handler.shown = (frame, translated, None if roles is None else (roles & TEXT) > 0,
                                     scroll and roles is not None)
            said = text_of(entry["trace"])["shown"] if entry["trace"].get("blocks") else \
                (Handler.texts.get(key) or ({},))[0].get("shown") or []
            Handler.last = None if roles is None else {"label": label, "frame": frame, "key": key, "png": frame_png,
                                                       "earlier": earlier, "blocks": said}
            # Still text is watched at its ink in the game's frames; scrolling text moves away from
            # it, and is found by `showing` instead.
            Handler.watch = None if roles is None or scroll or held else (frame, (roles & GUARD) > 0)
            if Handler.watch is not None and key in Handler.texts:
                text = Handler.texts[key][0]
                # Lines already tried for this text are not tried again (a line the translation
                # left out would be, at every look).
                Handler.text = shown, dict(text, tried=text["tried"] | tried)
        if roles is None:
            threading.Timer(NOTICE_SECONDS, self.take_down, args=(shown,)).start()
        elif scroll:
            self.spawn(self.follow, label, shown)
        self.log(label, frame, translated, stats, entry)

    @staticmethod
    def voice_of(session):
        """(seed, story) the voices of `session`'s game are kept with (speech.Cast)."""
        return (getattr(session, "seed", None), getattr(session, "story", None)) if session is not None else (None, None)

    def speak(self, label, trace, parts, scroll, revise):
        """A translation just shown, spoken (speech.py): its dialogue and narration, or the
        whole sentences of scrolling text."""
        session = self.sessions.get(label)
        seed, story = self.voice_of(session)
        if scroll:
            lines = {l["id"]: " ".join(l.get("text") or ()) for l in parts.get("lines") or () if "id" in l}
            passage = getattr(session, "passage", None)
            new = passage != getattr(Handler.speech, "passage_of", None)
            Handler.speech.passage_of = passage
            Handler.speech.scroll(lines, seed, story, new=new)
        else:
            Handler.speech.screen(trace.get("blocks") or [], seed, story, revise=revise)

    @staticmethod
    def set_speech(on=None, url=None):
        """The settings' speech and its service's address: on, off, or the service changed."""
        h = Handler
        if url is not None:
            h.speech_url = url
        if on is not None:
            h.speech_on = bool(on)
        want = bool(getattr(h, "speech_on", False) and getattr(h, "speech_url", None) and h.in_frame)
        if h.speech is not None and (not want or h.speech.url != h.speech_url.rstrip("/")):
            h.speech.cut()
            h.speech = None
        if want and h.speech is None:
            h.speech = speech.Speech(h.speech_url, h.overlay.path, h.overlay.tell,
                                     log=lambda line: print(line, flush=True), lang=h.pipeline.target)
        h.pipeline.speech = h.speech is not None

    @staticmethod
    def set_voice_subs(on=None, url=None):
        """The settings' voice subtitles and their service's address: on, off, or changed."""
        h = Handler
        if url is not None:
            h.voice_url = url
        if on is not None:
            h.voice_on = bool(on)
        want = bool(getattr(h, "voice_on", False) and getattr(h, "voice_url", None) and h.in_frame)
        if h.voice_subs is not None and (not want or h.voice_subs.url != h.voice_url.rstrip("/")):
            h.voice_subs.stop()
            h.voice_subs = None
        if want and h.voice_subs is None:
            try:
                h.voice_subs = voicesubs.VoiceSubs(h.voice_url, h.overlay, h.voice_context, h.voice_fonts,
                                                   h.pipeline.backend, h.pipeline.target, frames.DEFAULT,
                                                   log=lambda line: print(line, flush=True),
                                                   journal=str(h.log_dir / "voice.jsonl") if h.log_dir else None,
                                                   screen=voicesubs.Screen(h.overlay, lambda: h.voice_context()[0],
                                                                           h.shown_japanese, frames.DEFAULT))
            except Exception as e:  # never silent: the indicator and the log
                print(f"voice subtitles: cannot start: {type(e).__name__}: {e}", flush=True)
                h.overlay.tell(ERR_FAIL)
        if h.overlay is not None:
            h.overlay.set_voice(h.voice_subs is not None)

    @staticmethod
    def toggle_voice():
        """The voice subtitles on or off from their key or chord, as the settings page would
        (saved; the core's speech bubble follows). Not possible (no voice service address, not
        in-frame): the indicator says so."""
        on = Handler.voice_subs is None
        error = Handler.settings.set("voice_subs", on)
        print(json.dumps({"key": "voice", "voice_subs": on} if not error else {"key": "voice", "error": error}), flush=True)
        if error and Handler.overlay is not None:
            Handler.overlay.tell(ERR_FAIL)

    @staticmethod
    def shown_japanese():
        """The Japanese of the translation on screen, its blocks joined, or ""."""
        last = Handler.last if Handler.shown is not None else None
        return " ".join(b.get("japanese") or "" for b in (last or {}).get("blocks") or ())

    @staticmethod
    def voice_context():
        """(seed folder, glossary terms, target) of the game played, for the voice subtitles."""
        h = Handler
        session = h.sessions.get(h.last_label) if h.last_label else None
        if session is None and len(h.sessions) == 1:
            session = next(iter(h.sessions.values()))
        if session is None:  # no screen asked yet (a cutscene first): the game the core names
            pressed = keys.read(h.overlay.path + "-keys")
            if pressed and pressed[1]:
                session = h.session_of(h, f"core__{pressed[1]}")
        seed = getattr(session, "seed", None)
        g = getattr(session, "glossary", None)
        return (seed.folder if seed is not None else None), (dict(g.terms) if g is not None else {}), h.pipeline.target

    def follow(self, label, shown):
        """While scrolling text stays on screen (`shown`, until the player takes it away or
        another translation replaces it), redraw it from the memory every FOLLOW_SECONDS from the
        core's newest frame: lines that came in since, if known, are drawn, lines gone are
        dropped. The core moves what is drawn in between. Never reads with the other readers
        nor calls the API: a line the memory does not know stays as it is until F10, or in
        automatic mode is translated on its own request (`auto_miss`)."""
        while shown is not None and label in self.sessions:
            time.sleep(FOLLOW_SECONDS)
            shown = self.redraw(label, shown)

    def placed_now(self, label, wait=0.0, ring=None, now=None, trace=None):
        """Scrolling text drawn from the memory on the core's newest frame: (frame, translated,
        rgba, roles, boxes, morph planes, line numbers, each line's slot by its number), or None when some line on screen is not known yet, the text does
        not scroll, or another translation holds the pipeline for longer than `wait` seconds.
        Stage 3 follows the lines of the last look (`Pipeline.look`). `ring`: the core's frames
        ({seq: frame}), read from it when not given; `now`: the time, in seconds; `trace` (a
        dict): the pipeline's, with the lines found and the scrolling lines' keys."""
        ring = frames.read(slots=AUTO_SLOTS) if ring is None else ring
        if not ring or label not in self.sessions:
            return None
        if not (LOCK.acquire(timeout=wait) if wait else LOCK.acquire(blocking=False)):
            return None
        try:
            newest = max(ring)
            frame, earlier = ring[newest], frames.back_from(ring, newest)
            parts = {}
            session = self.sessions.get(label)  # gone when the language changed (`retarget`)
            if session is None:
                return None
            translated, _ = self.pipeline.run(frame, None, session, parts=parts, earlier=earlier,
                                              memory_only=True, now=time.monotonic() if now is None else now,
                                              trace=trace)
        finally:
            LOCK.release()
        if translated is None or not parts.get("scroll"):
            return None
        said = {l["id"]: tuple(l.get("text") or ()) for l in parts.get("lines") or ()}
        return (frame, translated) + self.overlay_parts(frame, translated, parts) + (said,)

    def overlay_parts(self, frame, translated, parts):
        """(rgba, roles, boxes, morph planes or None, line numbers or None) of a translated
        frame for the core. Scrolling lines get a plane of their numbers (the line's original,
        glass and slot), so the core shows each only while it is wholly on screen and, with
        --morph, morphs each in and out on its own."""
        rgba, roles, boxes = layers(frame, parts["erased"], translated, parts["info"], parts["holes"])
        if parts.get("found"):
            # The guard is the text's ink in its own characters (a pixel of margin): an icon that
            # blinks beside a name, in the same erased region, is not text. Unless none of it is
            # there (the text's colour taken wrong): a guard of nothing would never go.
            inside = np.zeros(roles.shape, bool)
            for x, y, w, h in parts["found"]:
                inside[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1] = True
            if (roles[inside] & GUARD).any():
                roles[~inside] &= np.uint8(~GUARD & 0xFF)
        plane = None
        if parts.get("lines"):
            plane = np.zeros(frame.shape[:2], np.uint16)
            regions = {i["block"]: i["region"] for i in parts["info"]}
            for l in parts["lines"]:
                for rect in (regions.get(l["block"]), l["slot"]):
                    if rect:
                        x0, y0, x1, y1 = rect
                        plane[y0:y1, x0:x1] = l["id"]
                hole = parts["holes"].get(l["block"])
                if hole is not None:
                    plane[hole] = l["id"]
            # Each line's glass too, grown over a translation longer than its original
            # (erase.cover): the core gives a box of glass to the line at its centre. Only on the
            # line's own rows and where no line is: where a line is stays as it was.
            panes = {i["block"]: i.get("glass") or () for i in parts["info"]}
            for l in parts["lines"]:
                rows = np.flatnonzero((plane == l["id"]).any(axis=1))
                for x0, y0, x1, y1 in panes.get(l["block"], ()) if len(rows) else ():
                    y0, y1 = max(y0, int(rows[0])), min(y1, int(rows[-1]) + 1)
                    part = plane[y0:y1, x0:x1]
                    part[part == 0] = l["id"]
        return rgba, roles, boxes, morph(frame, translated, roles) if self.morph else None, plane

    @staticmethod
    def game_gone(ring, now):
        """Whether the core's ring stopped for GAME_GONE seconds or went back to a smaller
        frame number (the core started again), from what the last call saw."""
        newest = max(ring) if ring else None
        seen, since = Handler.ring_seen
        if newest is None or newest == seen:
            return now - since >= GAME_GONE
        Handler.ring_seen = (newest, now)
        return seen is not None and newest < seen

    def redraw(self, label, shown, now=None):
        """One step of `follow`: what is shown after it, or None to stop following. `now`: the
        time, in seconds."""
        if Handler.shown is not shown or Handler.working.is_set():
            return None
        ring, trace = frames.read(slots=AUTO_SLOTS), {} if self.auto else None
        if self.game_gone(ring, time.monotonic() if now is None else now):
            # RetroArch closed or a new game started: what is followed is gone with it, and
            # automatic mode must look again (it does not while scrolling text is followed).
            with SHOW:
                if Handler.shown is shown:
                    Handler.overlay.hide(animate=False)
                    Handler.shown = Handler.watch = None
                    Handler.auto_state.clear()
            self.passage_ended(label)
            return None
        placed = self.placed_now(label, ring=ring, now=now, trace=trace)
        if placed is None:
            # Not all known, or not scrolling text: what is drawn goes on moving; in automatic
            # mode, new lines are translated and text gone is taken down.
            return self.auto_miss(label, shown, ring, trace) if self.auto and ring else shown
        frame, translated, rgba, roles, boxes, shapes, plane, said = placed
        Handler.auto_state["still"] = 0
        now = time.monotonic() if now is None else now
        with SHOW:
            if Handler.shown is not shown or Handler.working.is_set():
                return None
            # The same lines with the same slots as the overlay the core has: it moves them
            # itself. Another overlay would be placed afresh, a pixel off now and then: what the
            # player reads would jump. Sent again after a while all the same: the core may have
            # lost them.
            was, sent, at = Handler.shown_lines
            if was is shown and all(sent.get(i) == t for i, t in said.items()) and now - at < RESEND_SECONDS:
                return shown
            Handler.overlay.show(rgba, roles, boxes, self.pipeline.frost or 0, animate=False,
                                 reference=frame, scroll=True, morph=shapes, lines=plane)
            Handler.shown = (frame, translated, (roles & TEXT) > 0, True)
            Handler.shown_lines = (Handler.shown, said, now)
            if Handler.speech is not None:
                session = self.sessions.get(label)
                Handler.speech.scroll({i: " ".join(t) for i, t in said.items()}, *self.voice_of(session))
            return Handler.shown

    def passage_ended(self, label):
        """The scrolling text followed has stopped or left the screen: its passage is polished
        in the background (Pipeline.end_passage)."""
        session = self.sessions.get(label)
        if session is not None:
            self.pipeline.end_passage(session)
        if Handler.speech is not None:
            Handler.speech.passage_end(*self.voice_of(session))

    def auto_miss(self, label, shown, ring, trace):
        """Automatic mode, when the follow's look could not draw everything from the memory:
        a whole scrolling line no translation was started for yet is translated, the rest
        staying on screen meanwhile; with no text left, or none scrolling for SCROLL_GONE
        follow steps, the translation is taken down and the probe looks again."""
        if "lines" not in trace:
            return shown  # the pipeline was busy: no look was made
        a = Handler.auto_state
        a["still"] = 0 if trace.get("scroll") else a.get("still", 0) + 1
        if not trace["lines"] or a["still"] >= SCROLL_GONE:
            with SHOW:
                if Handler.shown is shown and not Handler.working.is_set():
                    Handler.overlay.hide()
                    Handler.shown = None
                    a["seen"], a["still"] = None, 0
            self.passage_ended(label)
            return None
        whole = [l for l in trace.get("scroll") or () if not l["cut"]]
        sent = a.setdefault("sent", set())
        if not any(not l["known"] and l["key"] not in sent for l in whole):
            return shown
        sent.update(l["key"] for l in whole)
        newest = max(ring)
        self.start_auto(ring[newest], label, frames.back_from(ring, newest), keep=shown)
        return None

    @staticmethod
    def key_pressed(key, game, count=None):
        """One of the in-game keys, or of the gamepad's gestures and chords, the wrapper core
        catches (keys.py), pressed in `game`; `count`, its count with this press."""
        print(json.dumps({"key": keys.NAMES[key] if key < len(keys.NAMES) else key, "game": game}), flush=True)
        if not Handler.in_frame:
            return
        if key == keys.AUTO:
            return Handler.toggle_auto()
        if key == keys.TRANSLATE:
            return KeyPress().translate_now(game)
        if key == keys.TAP:
            return KeyPress().tap(game, count)
        if key == keys.HIDE:
            return Handler.hide_shown()
        if key == keys.RETRANSLATE:
            return KeyPress().retranslate()
        if key == keys.BAD:
            return KeyPress().mark_bad()
        if key == keys.RESUME and Handler.pause is not None:
            return Handler.pause.tapped()
        if key in (keys.VOICE, keys.LEFT):  # its key, or the chord with Left or Y
            return Handler.toggle_voice()
        # PAUSE: the core paused or resumed the game itself; RIGHT: kept for later actions. Only logged.

    def tap(self, game, count):
        """The gamepad's tap with nothing shown: the screen translated now (`translate_now`). The
        core is told when its translation is over (the pause hiding the wait holds until then)."""
        self.translate_now(game)
        if Handler.pause is not None and count is not None:
            Handler.pause.after_work(Handler.working, lambda: Handler.shown, Handler.letters_shown, tap=count, lock=SHOW)

    @staticmethod
    def hide_shown():
        """The gamepad's tap on a translation (the core stopped drawing it already): taken away at
        once, and a translation being made forgotten. Automatic mode does not make it again: its
        text is handled."""
        with SHOW:
            Handler.working.clear()
            Handler.overlay.hide(animate=False)
            Handler.shown = Handler.watch = Handler.text = None
        if Handler.speech is not None:
            Handler.speech.cut()

    def retranslate(self):
        """The chord for another translation of the screen shown: the memory forgets its texts
        and the API is asked again, given the translation shown to depart from (Pipeline.run's
        `differ`). The new one is kept in the memory in its place."""
        last = Handler.last
        said = [b for b in (last or {}).get("blocks") or () if b.get("japanese")]
        if not said:
            return print(json.dumps({"key": "retranslate", "error": "no translation shown"}), flush=True)
        session = self.sessions.get(last["label"])
        if session is not None and session.memory is not None:
            with LOCK:
                session.memory.forget([b["japanese"] for b in said])
                session.memory.save()
        self.cache.pop(last["key"], None)
        frame = last["frame"]
        request = start_work(frame.shape)
        entry = {"id": self.new_id(), "mode": "retranslate", "frame_png": last["png"], "trace": {}, "key": last["key"],
                 "earlier": last["earlier"], "earlier_looked": True, "seq": ring_seq(frame)}
        Handler.pending = (frame, entry["trace"])
        Handler.shown = Handler.watch = Handler.text = None
        p = Handler.pause
        if p is not None and p.mode == "wait":
            p.hold("retranslate")
            p.after_work(Handler.working, lambda: Handler.shown, Handler.letters_shown, lock=SHOW)
        self.spawn(self.in_frame_translate, frame, last["png"], last["label"], last["key"], last["earlier"], False,
                   entry, request, None, None, False, said)

    def mark_bad(self):
        """The chord that marks the translation shown bad: taken away, written in the game's
        seed (the memory's rejected file, kept in the seed's history first, so the seed page
        lists it and can undo it), and its texts forgotten: never given again from the memory,
        translated anew the next time they are asked for."""
        last = Handler.last
        blocks = [b for b in (last or {}).get("blocks") or () if b.get("japanese") and b.get("translation_lines")]
        Handler.hide_shown()
        if not blocks:
            return print(json.dumps({"key": "bad", "error": "no translation shown"}), flush=True)
        session = self.sessions.get(last["label"])
        if session is None or session.memory is None:
            return print(json.dumps({"key": "bad", "error": "no memory for this game"}), flush=True)
        folder = session.seed.folder if session.seed is not None else None
        with LOCK:
            if folder is not None and session.memory.rejected_path.parent == folder:
                what = "bad translation: " + "; ".join(b["japanese"].replace("\n", " ")[:30] for b in blocks)
                history.keep(folder, session.memory.rejected_path.name, what)
            added = session.memory.reject(blocks, last["label"])
            said = {b["japanese"] for b in blocks}
            session.history = [h for h in session.history if h["japanese"] not in said]
        self.cache.pop(last["key"], None)
        Handler.last = None
        print(json.dumps({"key": "bad", "rejected": len(added), "game": last["label"],
                          "japanese": [b["japanese"] for b in blocks]}, ensure_ascii=False), flush=True)

    @staticmethod
    def ring_loop():
        """Automatic mode without RetroArch (unless --retroarch-auto): every AUTO_INTERVAL, the newest frame
        of the core's ring goes through the steps a frame from RetroArch would."""
        ring = frames.read(slots=AUTO_SLOTS)
        last = max(ring) if ring else None  # a ring left by a game played before the server started
        told_at = -ERROR_REPEAT  # when an unexpected error was last shown on the indicator
        while True:
            time.sleep(AUTO_INTERVAL)
            if not Handler.auto:
                continue
            if remote_core is not None and frames.newest() == last:
                continue  # over HTTP a look costs the frames' upload: only when the core moved on
            ring = frames.read(slots=AUTO_SLOTS)
            newest = max(ring) if ring else None
            if newest is None or newest == last:
                continue  # no game running: RetroArch closed or paused, or not started since the server
            last = newest
            pressed = keys.read(Handler.overlay.path + "-keys")
            label = Handler.last_label or (f"core__{pressed[1]}" if pressed and pressed[1] else None)
            if not ring or not label:
                continue
            try:
                KeyPress().auto_step(ring[max(ring)], None, label, None, time.monotonic(), ring)
            except Exception as e:  # the next look must still be made, and the player told
                traceback.print_exc()
                if time.monotonic() - told_at > ERROR_REPEAT:  # once a while, not at every look
                    told_at = time.monotonic()
                    Handler.overlay.tell(trouble(e)[1])

    @staticmethod
    def toggle_auto():
        """Automatic mode on or off from its key, as the settings page would (saved, the mark and
        the core's notice follow), and RetroArch's automatic requests with it (`sync_retroarch`)."""
        on = not Handler.auto
        error = Handler.settings.set("auto", on)
        print(json.dumps({"key": "auto", "auto": on} if not error else {"key": "auto", "error": error}), flush=True)
        if error:
            return
        if Handler.retroarch and not Handler.ring_auto:
            Handler.spawn(Handler.sync_retroarch, on)

    @staticmethod
    def sync_retroarch(on):
        """RetroArch's automatic requests started or stopped with automatic mode. Each AI_SERVICE
        command is a press of its hotkey: it stops the requests if they come, and otherwise
        sends one, after which a reply with automatic mode makes them go on. A press that only
        stopped them is followed by another until requests come and keep coming. Switched off,
        the requests stop on the next reply anyway (`leaving_auto`); the press then leaves
        RetroArch as after a stop, so that the next F10 translates at once, not on the second."""
        if not on:
            if time.monotonic() - Handler.last_request < AUTO_GAP:
                keys.command(Handler.retroarch, "AI_SERVICE")
            return

        def request_after(t):
            end = time.monotonic() + START_WAIT
            while time.monotonic() < end:
                if Handler.last_request > t:
                    return Handler.last_request
                time.sleep(0.05)
            return None

        for _ in range(START_TRIES):
            if not Handler.auto:
                return
            sent = time.monotonic()
            keys.command(Handler.retroarch, "AI_SERVICE")
            first = request_after(sent)
            if first is not None and request_after(first) is not None:
                return print(json.dumps({"key": "auto", "retroarch": "requests going"}), flush=True)
        print(json.dumps({"key": "auto", "error": f"no automatic requests from RetroArch at {Handler.retroarch}"}),
              flush=True)

    def translate_now(self, game):
        """The key that translates the screen now, on the game's newest frame in the core's ring:
        without automatic mode, as F10 does (on a translation shown, it takes it away); in
        automatic mode, whatever its probe says (text still settling, or already handled)."""
        ring = frames.read()
        label = Handler.last_label or (f"core__{game}" if game else None)
        if not ring or not label:
            return print(json.dumps({"key": "translate", "error": "no frame from the core yet"}), flush=True)
        seq = max(ring)
        frame, earlier = ring[seq], frames.back_from(ring, seq)
        if not Handler.auto:
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, format="PNG")
            return self.in_frame_request(frame, buf.getvalue(), label, hashlib.blake2b(frame.tobytes(),
                                                                                       digest_size=8).hexdigest())
        with SHOW:
            Handler.shown = Handler.watch = None
        self.start_auto(frame, label, earlier, mode="key")

    @staticmethod
    def take_down(shown):
        """Hide what is on screen if it is still `shown`: the core cannot tell when a notice is stale."""
        if Handler.shown is shown and not Handler.working.is_set():
            Handler.overlay.hide(animate=False)
            Handler.shown = None

    @staticmethod
    def retarget(target):
        """Translates into another language from the next screen on (the settings' `target`):
        once the translation in progress is done, the sessions are dropped, so each game's next
        screen opens the memory, lines and glossary of the new language, with a history of its
        own. What is shown stays until it is replaced."""
        with LOCK:
            Handler.pipeline.retarget(target)
            Handler.close_sessions()
        if Handler.overlay is not None:
            Handler.overlay.set_language(target)
        if Handler.speech is not None:
            Handler.speech.retarget(target)
        Handler.fonts_checked()

    @staticmethod
    def close_sessions(keep=None):
        """Ends the sessions but `keep`'s: each game's glossary gets its end-of-session pass
        (consolidate.py: variants merged, names spelt kana by kana marked)."""
        for label in [l for l in Handler.sessions if l != keep]:
            session = Handler.sessions.pop(label)
            if session.glossary is not None and session.seed is not None:
                merged, marked = session.glossary.consolidate()
                if merged or marked:
                    print(json.dumps({"glossary_consolidated": label, "merged": merged, "kana_for_kana": marked},
                                     ensure_ascii=False), flush=True)

    @staticmethod
    def fonts_checked():
        """Logs the characters of the language translated into that a font cannot draw: the
        writer leaves them out (or writes a substitute), so such a font is wrong for it."""
        lacking = Handler.pipeline.fonts_lacking()
        Handler.fonts_lack = lacking
        if lacking:
            print(json.dumps({"target": Handler.pipeline.target, "fonts_lack": lacking}, ensure_ascii=False), flush=True)

    def new_id(self):
        return self.journal.new_id() if self.journal else journal.new_id()

    def seed_post(self):
        """The seed page's changes: one change at /seed/edit (seedpage.Page.edit), a screen drawn
        with the seed's layouts at /seed/preview."""
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return self.send(b'{"error": "unreadable"}', "application/json", 400)
        action = urlparse(self.path).path
        if action in ("/seed/hold", "/seed/release"):
            return self.seed_sync(action, body)
        if action == "/seed/edit" and Handler.seed_hold.held:
            result = {"error": "a seed sync is under way: try again in a moment"}
        elif action == "/seed/edit":
            error = self.page.edit(body)
            if not error:
                print(json.dumps({"seed_edit": body.get("kind"), "action": body.get("action"), "game": body.get("game"),
                                  "window": body.get("window"), "slot": body.get("slot"), "term": body.get("term")},
                                 ensure_ascii=False), flush=True)
            result = {"error": error}
        elif action == "/seed/preview":
            result = self.seed_preview(body.get("game"), body.get("shot"))
        else:
            return self.send(b"not found", "text/plain", 404)
        self.send(json.dumps(result, ensure_ascii=False).encode(), "application/json", 400 if result.get("error") else 200)

    def seed_sync(self, action, body):
        """A seed sync's hold (seedsync.Hold): {"seconds"} at /seed/hold gives a token, which
        /seed/release takes (in the body or the query, `?token=`)."""
        query = parse_qs(urlparse(self.path).query)
        if action == "/seed/hold":
            token, closed, error = Handler.seed_hold.hold(LOCK, Handler, body.get("seconds") or
                                                          (query.get("seconds") or [None])[0])
            result = {"token": token, "closed": closed, "error": error}
        else:
            token = body.get("token") or (query.get("token") or [None])[0]
            result = {"released": Handler.seed_hold.release(LOCK, token), "error": None}
        print(json.dumps({"seed_sync": action.rsplit("/", 1)[-1], **result}), flush=True)
        self.send(json.dumps(result).encode(), "application/json", 409 if result["error"] else 200)

    def seed_preview(self, game, shot):
        """A screen of the game drawn again with its seed's layouts as they are now, translated from
        translations already made (preview.py): no call. {"image": base64 PNG, "matched", ...}."""
        folder = self.page.folder(game)
        if folder is None or not shot:
            return {"error": "no such game or screen"}
        answers = preview.Answers()
        frame, earlier = None, ()
        if journal.ID.match(shot) and self.journal:
            d = self.journal.folder / shot
            try:
                answers.record(json.loads((d / "record.json").read_text(encoding="utf-8")))
                frame = np.asarray(Image.open(d / "frame.png").convert("RGB"))
            except (OSError, ValueError):
                return {"error": "no such screen"}
            earlier = tuple(np.asarray(Image.open(d / f"earlier-{k}.png").convert("RGB"))
                            for k in (1, 2) if (d / f"earlier-{k}.png").exists())
        else:
            png = self.layout_png(shot)
            if png is None:
                return {"error": "no such screen"}
            frame = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        for f in sorted(folder.glob("memory.*.json")) + sorted(folder.glob("lines.*.json")):
            if f.name.count(".") == 2:
                answers.memory(f)
        size = templates.size_of(frame)
        try:
            drawn, info = preview.draw(self.pipeline, frame, earlier, templates.load(folder, size=size), answers)
        except Exception as e:  # shown on the page, not fatal to the server
            traceback.print_exc()
            return {"error": f"preview failed: {e!r}"}
        if drawn is None:
            return {"error": f"nothing drawn ({info.get('stop') or 'no text found'})", **info}
        return {"image": png_b64(drawn), **info}

    _shot_index = {}  # journal record folder -> (label, size, line boxes) or None, read once

    @classmethod
    def layout_shots(cls, labels, limit):
        """Screens of a game already seen in play, for the seed page: (key, (width, height), line
        boxes), newest first, of the records whose label is one of `labels`. The journal's
        records of the game when there is a journal, else the session's last screens with text
        (kept in memory, Session.shots)."""
        labels = {labels} if isinstance(labels, str) else set(labels)
        out = []
        if cls.journal:
            for d in sorted((x for x in cls.journal.folder.iterdir() if journal.ID.match(x.name)), reverse=True):
                if len(out) >= limit:
                    break
                if d.name not in cls._shot_index:
                    try:
                        r = json.loads((d / "record.json").read_text(encoding="utf-8"))
                        boxes = [l["box"] for l in r.get("lines") or () if l.get("box")]
                        cls._shot_index[d.name] = (r.get("label"), (r["size"][1], r["size"][0]), boxes) \
                            if boxes and (d / "frame.png").exists() else None
                    except (OSError, ValueError, KeyError, TypeError):
                        if (d / "record.json").exists():
                            cls._shot_index[d.name] = None  # unreadable: skipped from now on
                        continue
                got = cls._shot_index[d.name]
                if got and got[0] in labels:
                    out.append((d.name, got[1], got[2]))
        for label in labels:
            session = cls.sessions.get(label)
            if not out and session is not None:
                out = [(f"s{n}", templates.size_of(frame), boxes) for n, frame, boxes in reversed(session.shots)][:limit]
        return out

    @classmethod
    def layout_png(cls, key):
        """A screen of layout_shots as PNG: a journal record's frame, or a session screen."""
        if journal.ID.match(key) and cls.journal:
            f = cls.journal.folder / key / "frame.png"
            return f.read_bytes() if f.exists() else None
        for session in list(cls.sessions.values()):
            for n, frame, _ in session.shots:
                if f"s{n}" == key:
                    buf = io.BytesIO()
                    Image.fromarray(frame).save(buf, "PNG")
                    return buf.getvalue()
        return None

    @classmethod
    def layout_frame(cls, key):
        """A screen of layout_shots as an image (RGB array), or None."""
        if journal.ID.match(key) and cls.journal:
            f = cls.journal.folder / key / "frame.png"
            return np.asarray(Image.open(f).convert("RGB")) if f.exists() else None
        for session in list(cls.sessions.values()):
            for n, frame, _ in session.shots:
                if f"s{n}" == key:
                    return frame
        return None

    def log(self, label, frame, translated, stats, entry=None):
        """One JSON line on stdout; with --log, the frame and its translation side by side; with
        --journal, the screen's folder. `entry`: the request's ID, mode, frame as received,
        earlier frames and the pipeline's trace."""
        entry = entry or {}
        if stats.get("tier"):
            Handler.tiers[stats["tier"]] += 1
        Handler.last_game = label
        Handler.spend += journal.cost(stats) or 0.0
        if Handler.run and isinstance(stats.get("ocr"), (int, float)) and not stats.get("cached"):
            try:  # the reading time of each screen: its median is the witness of a loaded machine
                Handler.run.reading(stats["ocr"])
            except OSError:
                pass
        print(json.dumps({"id": entry.get("id"), "label": label, "size": list(frame.shape[:2]), **stats},
                         ensure_ascii=False), flush=True)
        if self.log_dir and translated is not None:
            name = time.strftime("%H%M%S")
            Image.fromarray(np.concatenate([frame, translated], axis=1)).save(self.log_dir / f"{name}.png")
        if not self.journal or "id" not in entry:
            return
        if stats.get("cached"):
            entry["same_as"] = Handler.ids.get(entry["key"])
        elif "key" in entry:
            Handler.ids[entry["key"]] = entry["id"]
        try:
            self.journal.write(record(label, frame, stats, entry), entry["frame_png"], entry.get("earlier", ()),
                               translated)
        except OSError as e:  # the journal must not stop the translation
            print(json.dumps({"id": entry["id"], "journal_error": repr(e)}), flush=True)

    def send(self, data, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def session_of(self, label):
        """The game's session, made on its first screen with its seed: found from the dump's path
        that the wrapper core gives (keys.content) when it names the same game, else from the label."""
        session = self.sessions.get(label)
        if session is None:
            path = None
            if Handler.overlay is not None:
                path = keys.content(Handler.overlay.path + "-keys")
                name = label.split("__", 1)[-1]
                if path and re.sub(r"[^0-9a-z]+", "", Path(path.split("#")[-1]).stem.lower()) != re.sub(r"[^0-9a-z]+", "", name.lower()):
                    path = None  # the core's file is of another game than the label's
            Handler.close_sessions()  # another game: the one played before has ended
            session = self.sessions.setdefault(label, self.pipeline.session(label, path, os.environ.get("PALIMPSEST_CORE")))
        return session

    def reply(self, payload):
        # Always 200: RetroArch drops the body of any other status.
        self.send(json.dumps(payload).encode(), "application/json")

    def log_message(self, *args):
        pass


class KeyPress(Handler):
    """The handler's methods for an in-game key, with no HTTP request to answer."""

    def __init__(self):
        pass

    def reply(self, payload):
        pass


class Listener(ThreadingHTTPServer):
    """The server's port, its own: on Windows SO_REUSEADDR would let a second server bind the
    same port, so it is asked for alone there (SO_EXCLUSIVEADDRUSE)."""

    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def listen(host, port):
    """The server's port, taken before anything else starts: a second server (one already runs
    on it) stops here, at once and with a clear word, before it writes the overlay or starts its
    threads; two servers flipping the same indicator made the core replay its events."""
    try:
        return Listener((host, port), Handler)
    except OSError as e:
        print(f"Port {port} is taken: another Palimpsest (or another program) is already running on it. "
              f"Close it, or start this one with --port. ({e})", flush=True)
        sys.exit(1)


def main():
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--font", required=True)
    p.add_argument("--lama")
    p.add_argument("--fallback", help="narrower font for text the main font cannot fit, as PATH:SIZE")
    p.add_argument("--port", type=int, default=4404)
    p.add_argument("--host", default=os.environ.get("PALIMPSEST_HOST", "127.0.0.1"),
                   help="the address to listen on: 127.0.0.1 (the default: this machine only), or 0.0.0.0 for a "
                        "container or another machine's core (a token is then needed; PALIMPSEST_HOST)")
    p.add_argument("--allow", default=os.environ.get("PALIMPSEST_ALLOW", "local"), metavar="WHO",
                   help="who may call: local (this machine, the default), lan (and the private networks), any, or "
                        "a list of addresses and networks such as 192.168.1.0/24,10.0.0.5 (PALIMPSEST_ALLOW)")
    p.add_argument("--no-token", action="store_true", default=os.environ.get("PALIMPSEST_NO_TOKEN") == "1",
                   help="no token even though the server listens beyond this machine (a network you trust)")
    p.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="a host name besides 127.0.0.1 and localhost at which the pages may change settings (repeatable)")
    p.add_argument("--target", default="fr", choices=sorted(DESTINATIONS),
                   help="language translated into: " + ", ".join(f"{k} ({v['name']})" for k, v in DESTINATIONS.items()))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--log", help="directory for before/after images")
    p.add_argument("--journal", help="directory for the debug journal: a folder per screen, shown at /journal")
    p.add_argument("--max-calls", type=int, default=60, help="API calls allowed before refusing")
    p.add_argument("--alpha", action="store_true", help="reply with a transparent overlay of changed pixels")
    p.add_argument("--upscale", type=int, default=4, help="nearest-neighbour scale of the reply, kept sharp")
    p.add_argument("--trace-requests", action="store_true",
                   help="log every request RetroArch sends (time, path, fields but the image)")
    p.add_argument("--trace-probe", action="store_true",
                   help="with --auto: log every look of the probe, with what it decided and why")
    p.add_argument("--auto", action="store_true",
                   help="with --in-frame: translate each screen once it is still, without the hotkey")
    p.add_argument("--probe-every", default=PROBE, type=float,
                   help="with --auto: seconds between two looks for text")
    p.add_argument("--stable-seconds", default=STABLE_SECONDS, type=float,
                   help="with --auto: seconds text must stay unchanged before it is translated")
    p.add_argument("--no-added-lines", action="store_true",
                   help="with --auto: lines that come in the text box of a translation shown are left untranslated "
                        "(by default the whole text is translated again, keeping what it can of the translation shown)")
    p.add_argument("--retroarch-auto", action="store_true",
                   help="with --auto: ask RetroArch for frames instead of looking at the core's ring "
                        "(each of RetroArch's requests stops the game for about 60 ms)")
    p.add_argument("--retroarch", default="127.0.0.1:55355", type=str,
                   help="RetroArch's network command port (network_cmd_port), as host:port")
    p.add_argument("--in-frame", action="store_true",
                   help="draw through the palimpsest wrapper core, inside the game's frames (shaders apply)")
    p.add_argument("--frost", type=float, default=4.0, help="blur radius of the frosted glass (without --lama)")
    p.add_argument("--no-animation", action="store_true",
                   help="with --in-frame: show and hide the translation at once, without fading")
    p.add_argument("--appear", type=int, default=APPEAR,
                   help="with --in-frame: frames (at 60 fps) for the glass's blur to grow in")
    p.add_argument("--text-in", type=int, default=TEXT_IN,
                   help="with --in-frame: frames, at the end of --appear, for the text to fade in")
    p.add_argument("--morph", action="store_true",
                   help="with --in-frame: the original text morphs into the translation as it appears")
    p.add_argument("--ladder", nargs="*", default=[],
                   help="fonts as PATH:SIZE to draw in by the original's glyph height, keeping one style "
                        "per window type in a game (the main font and the fallback are not used then)")
    p.add_argument("--taller", nargs="*", default=None,
                   help="with --ladder: taller fonts as PATH:SIZE, tried first in a window whose glyphs are as tall "
                        "and kept while its texts fit (off when not given; given alone: Galmuri 9 at 10, Galmuri 11 "
                        "at 12 and DotGothic16 at 16, found next to the ladder's fonts or in the repository's fonts)")
    p.add_argument("--weak-frames", action="store_true",
                   help="a learnt box whose frame is weak (fewer than three sides drawn: a see-through box over a "
                        "moving scene) also found on a screen that shows one of its sides, its lines on its rows")
    p.add_argument("--refresh-windows", action="store_true",
                   help="a box's window learnt from play brought up to what later screens show of it (more rows, "
                        "its pitch) when play proposes it again over the same place")
    p.add_argument("--regions", default="rules", choices=("rules", "detector", "taught", "both"),
                   help="where stage 3's regions come from: rules, today's stage 3 (the default, "
                        "nothing changes); detector (way A), taught (way B), or both (taught first, the detector on a "
                        "first sight): their windows give the blocks their window, room and kind")
    p.add_argument("--finder", default=os.environ.get("PALIMPSEST_FINDER", "meiki"), choices=("meiki", "dbnet"),
                   help="who finds the text (stage 3): meiki, MeikiOCR's own detection (the default), or dbnet, "
                        "DBNet with the tightening on top (dbfind.py), MeikiOCR reading each rectangle; "
                        "PALIMPSEST_FINDER in .env by default")
    p.add_argument("--regions-teacher", metavar="MODEL",
                   help="with --regions taught or both: the vision model asked once per kind of screen "
                        "(claude-haiku-5-5 by default; claude-sonnet-5-5 gets the kinds right more often, about 20 times dearer)")
    p.add_argument("--regions-budget", type=float, metavar="DOLLARS",
                   help="with --regions taught or both: what a session may spend on teaching, in US dollars (0.25 by "
                        "default); past it teaching stops for the session, told once")
    p.add_argument("--shorten", action="store_true",
                   help="with --ladder: translate again, once, blocks too long for their font (one more API call)")
    p.add_argument("--memory", help="folder for each game's translation memory, kept from one session to the next")
    p.add_argument("--no-fast", action="store_true",
                   help="standard speed for the API's translations (fast mode is about twice as fast, at twice the price)")
    p.add_argument("--parallel", type=int, choices=list(range(1, flight.MOST + 1)), default=flight.LIMIT, metavar="N",
                   help=f"translations asked at once, 1 to {flight.MOST}: a screen that comes while another is "
                        "being translated is asked at once, not after it")
    p.add_argument("--backend", choices=["api", "claude-code"], default="api",
                   help="where the model calls go: api (API) or claude-code (Subscription), a Claude Code process on the Claude subscription")
    p.add_argument("--no-classic", action="store_true",
                   help="find text with MeikiOCR's lines only, without the classic finder (faster, fewer blocks)")
    p.add_argument("--recheck", action="store_true",
                   help="translate a screen again, once, when its translation names someone the screen does not")
    p.add_argument("--threads", type=int, default=2,
                   help="intra-op threads of each onnxruntime session (MeikiOCR, PaddleOCR, LaMa), OpenCV on one; "
                        "0: each library's default, one per core")
    p.add_argument("--local", action="store_true",
                   help="local tier: new blocks the game's glyph table reads whole are translated by a local model")
    p.add_argument("--local-url", default=os.environ.get("PALIMPSEST_LOCAL_URL"),
                   help="the local model's llama.cpp server (llama-server), PALIMPSEST_LOCAL_URL in .env by default")
    p.add_argument("--speech", action="store_true",
                   help="with --in-frame: speak the translated dialogue and narration (docs/recipes/spoken-translation.md), through --speech-url")
    p.add_argument("--speech-url", default=os.environ.get("PALIMPSEST_SPEECH_URL"),
                   help="the TTS service (services/speech/service.py, docs/recipes/spoken-translation.md), PALIMPSEST_SPEECH_URL in .env by default")
    p.add_argument("--voice-subs", action="store_true",
                   help="with --in-frame: subtitle what the game says aloud (docs/recipes/voice-subtitles.md), through --voice-url")
    p.add_argument("--voice-url", default=os.environ.get("PALIMPSEST_VOICE_URL"),
                   help="the speech recognition service (services/voice/voice_server.py, docs/recipes/voice-subtitles.md), PALIMPSEST_VOICE_URL in .env by default")
    p.add_argument("--voice-font", nargs="*", default=[],
                   help="PATH:SIZE fonts of the voice subtitles, the largest first (default: the ladder's 12 and 10 px)")
    p.add_argument("--block-memory", action="store_true",
                   help="on a screen the memory knows in part, ask the API only for the blocks it does not know")
    p.add_argument("--steady-keys", action="store_true",
                   help="find a block the memory's key misses by its ink: the same but for specks or a cursor, "
                        "or a known text being typed out")
    p.add_argument("--live-figures", action="store_true",
                   help="leave figures out of the memory: a known block is drawn with the figures read on screen now")
    p.add_argument("--glossary", action="store_true",
                   help="per-game glossary: the translator lists the screen's terms and gets back those chosen before")
    p.add_argument("--no-disc-names", action="store_true",
                   help="no call to link a new disc game to its Western release (one call per game, under a cent)")
    p.add_argument("--no-names", action="store_true",
                   help="without the glossary, forget the names written as blocks of their own instead of giving them back")
    p.add_argument("--no-names-search", action="store_true",
                   help="no web search for a new game's names before play (one call per game)")
    p.add_argument("--story", action="store_true",
                   help="the game's sheet (tone, voices, tu/vous) prepared before play and the story so far given with each request")
    p.add_argument("--story-full", action="store_true",
                   help="with --story, the whole sheet (tone, narrator, notes) and the story so far, not only voices and tu/vous")
    p.add_argument("--no-polish", action="store_true",
                   help="no background polish of a scrolling passage once it ends (polish.py)")
    p.add_argument("--no-names-again", action="store_true",
                   help="a translation writing a name otherwise than the game's agreed names is corrected only, never asked again")
    p.add_argument("--no-boxes", action="store_true",
                   help="ask a dialogue box that scrolls a line at a time as a whole block each time, as before")
    p.add_argument("--pause", default="off", choices=pauses.MODES,
                   help="with --in-frame: when the wrapper core pauses the game")
    p.add_argument("--pause-sound", default="cloud", choices=pauses.SOUNDS,
                   help="with --in-frame: a paused game's sound, a cloud of its last second or silence")
    p.add_argument("--settings", help="settings file, data/settings.json by default")
    settings.annotate(p)
    a, saved, given, settings_file = settings.parse(p)
    server = listen(a.host, a.port)  # first: a second server must stop before it touches the overlay
    fb = a.fallback.rsplit(":", 1) if a.fallback else None
    Handler.pipeline = Pipeline(a.font, lama=a.lama, target=a.target, translate=not a.offline,
                                fallback=(fb[0], int(fb[1])) if fb else None, frost=a.frost,
                                recheck=a.recheck, shorten=a.shorten, classic=not a.no_classic, memory=a.memory,
                                threads=a.threads, local=a.local, local_url=a.local_url, block_memory=a.block_memory,
                                steady_keys=a.steady_keys, live_figures=a.live_figures, glossary=a.glossary,
                                names=not a.no_names, boxes=not a.no_boxes, disc_names=not a.no_disc_names,
                                fast=not a.no_fast, backend=a.backend, names_search=not a.no_names_search,
                                names_again=not a.no_names_again, story=a.story, story_full=a.story_full,
                                ladder=[(f.rsplit(":", 1)[0], int(f.rsplit(":", 1)[1])) for f in a.ladder],
                                taller=None if a.taller is None else True if not a.taller else
                                [(f.rsplit(":", 1)[0], int(f.rsplit(":", 1)[1])) for f in a.taller],
                                weak_frames=a.weak_frames, refresh_windows=a.refresh_windows,
                                regions=a.regions, finder=a.finder, region_options={
                                    k: v for k, v in (("model", a.regions_teacher), ("budget", a.regions_budget))
                                    if v is not None and a.regions in ("taught", "both")})
    Handler.sessions, Handler.cache = {}, {}
    Handler.pipeline.on_call = note_call
    Handler.pipeline.polish = not a.no_polish
    Handler.pipeline.on_error = tell_trouble
    Handler.pipeline.may_call = polish_call
    if a.memory:  # a memory folder of the earlier flat files becomes one folder per game (seed.py)
        Handler.pipeline.seeds = seeds.Seeds(a.memory)
        Handler.pipeline.seeds.migrate(log=lambda line: print(line, flush=True))
    Handler.log_dir = Path(a.log) if a.log else None
    code = journal.build()
    # Each record names the server start it was made in (`run`: its record under data/runs holds
    # the machine, its load, the tools' versions and the seed at that start).
    Handler.journal = journal.Journal(a.journal, stamp=lambda: {"build": code, "settings": Handler.settings.changed(),
                                                                "run": Handler.run.id if Handler.run else None}) \
        if a.journal else None
    Handler.max_calls = a.max_calls
    Handler.flight = flight.Flight(a.parallel, on_count=in_flight, on_backoff=backing_off)
    settings.parallel(Handler, a.parallel)
    Handler.allow_hosts = tuple(h.lower() for h in a.allow_host)
    Handler.alpha, Handler.upscale = a.alpha, a.upscale
    Handler.trace_requests = a.trace_requests
    Handler.trace_probe = a.trace_probe
    Handler.retroarch = a.retroarch
    if a.in_frame:
        Handler.in_frame, Handler.overlay, Handler.auto = True, voicesubs.SubtitledOverlay(animate=not a.no_animation, appear=a.appear, text_in=a.text_in, auto=a.auto), a.auto
        Handler.morph = a.morph
        Handler.probe_every, Handler.stable_seconds = a.probe_every, a.stable_seconds
        Handler.added_lines = not a.no_added_lines
        Handler.overlay.hide()
        Handler.overlay.set_language(Handler.pipeline.target)  # the indicator's error words
        Handler.overlay.heartbeat()  # the core greys its scroll out once the beats stop
        Handler.ring_auto = not a.retroarch_auto
        if Handler.ring_auto:
            threading.Thread(target=Handler.ring_loop, daemon=True).start()
    try:
        Handler.access = corenet.Access(a.allow)
    except ValueError as e:
        sys.exit(f"--allow {a.allow!r}: {e}")
    beyond = not corenet.is_loopback(a.host) or a.allow != "local"
    if beyond and not a.no_token:
        token, new = corenet.make_token()
        Handler.access = corenet.Access(a.allow, token)
        print(f"Token: {'made, kept in ' + str(corenet.token_file()) if new else 'set'} (the cores' PALIMPSEST_TOKEN, "
              f"or /login?token= in a browser; in a container: docker compose exec server cat /app/data/token)", flush=True)
    elif beyond:
        print("Warning: listening beyond this machine without a token", flush=True)
    if a.in_frame:
        Handler.remote = corenet.Remote(Handler.overlay.path, frames.DEFAULT, log=lambda line: print(line, flush=True))
        frames.remote = Handler.remote
        globals()["remote_core"] = Handler.remote
    if a.in_frame:
        Handler.pause = pauses.Pause(Handler.overlay.path, a.pause, log=lambda line: print(line, flush=True),
                                     sound=a.pause_sound)
    Handler.set_speech(a.speech, a.speech_url)
    Handler.voice_fonts = a.voice_font or voicesubs.fonts_from(a.ladder, a.font)
    Handler.set_voice_subs(a.voice_subs, a.voice_url)
    Handler.settings = settings.Settings(p, a, saved, given, settings_file, Handler)
    Handler.page = seedpage.Page(Handler)
    Handler.fonts_checked()
    try:  # this start's record: what `wb why` tells one play session from another by
        Handler.run = runrecord.start(
            "server", settings=Handler.settings.changed(), what={"set": "live play", "port": a.port},
            seed={"folder": str(a.memory) if a.memory else None, "state": "play's own, changed as it is played",
                  "sha256": runrecord.tree_digest(a.memory, lambda rel: "history" in rel.parts) if a.memory else None},
            translation=("offline: no call" if a.offline else a.backend) + (" and the local tier" if a.local else ""),
            tools=runrecord.tools(fonts=[a.font] + [f.rsplit(":", 1)[0] for f in a.ladder]))
    except Exception as e:  # noqa: BLE001  (the record must not stop play, and is told)
        print(json.dumps({"run_record_error": repr(e)}), flush=True)
        tell_trouble(e)
    if a.in_frame:
        keys.watch(Handler.overlay.path + "-keys", Handler.key_pressed)
    if Handler.log_dir:
        Handler.log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Palimpsest on http://{a.host}:{a.port}/" + (" (offline)" if a.offline else ""), flush=True)
    print(f"Settings on http://127.0.0.1:{a.port}/settings" + (f" (from {settings_file})" if saved else ""),
          flush=True)
    if Handler.journal:
        print(f"Journal on http://127.0.0.1:{a.port}/journal", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # stopped: the sessions end as on Ctrl-C
    try:
        server.serve_forever()
    finally:
        Handler.close_sessions()
        if Handler.run:
            Handler.run.finish("stopped")


if __name__ == "__main__":
    main()
