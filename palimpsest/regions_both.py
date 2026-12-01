# SPDX-License-Identifier: AGPL-3.0-only
"""`both`: the taught regions first, the detector's on a first sight.

Way B (`taught`, regions_taught.py) knows a kind of screen once a vision model has been asked
about it, and answers nothing on its first sight (the teaching runs in the background, the answer
lands about two seconds later). Way A (`detector`, regions_detector.py) answers every frame in a
few milliseconds, with better boxes than the rules but the window's kind right only half the
time. This provider asks the taught memory first and falls back to the detector:

- a kind already taught (or this very frame's kept answer): the taught windows, and only them.
  When the two disagree on a known kind, the taught windows win: they are what a model saw on a
  screen of that kind, the detector's are a guess of the moment (measured: the taught windows
  find more of the truth's windows and invent fewer). The detector is not run on such a frame.
- a taught answer with no window at all is no kind (nothing can be recognised again): the
  detector's windows are given there too;
- a first sight (the teaching starts, as `taught` alone does): the detector's windows for that
  screen. With `kind="box"` (the default) only its box is given and its kind is decided from
  its lines as the game memory decides a learnt window's (regions.kind_from_lines); with
  `kind="class"` each keeps the detector's class. Measured on the still level, the detector's
  windows alone: box only, `written` fails on 46 stills, `fits` on 4, `starts` on 20; with the
  class, 48, 8 and 26.
- the detector found nothing: None, so the rules draw that screen as they do today.

With the markup question (the taught provider's `ask="markup"`, its default), the answer is a
screen's document (screendoc.py, version 2): a known kind's or the frame's own, with rows; on a
first sight the detector's windows are a document too (`from_regions`: windows with nothing said
inside, the kind from the lines), which the hook lays out by the lines' geometry (docgroup.py).

Each region keeps its own `source` ("taught" or "detector"), so what drew a screen can be
counted; the screen's source is "both". Errors of a teaching reach `on_error` (the player's
indicator), as with `taught` alone. The detector's labels-to-keep head is not read (its own
default), and taught's "leave as drawn" marks are not given (its own default).
"""

import time

from palimpsest import regions as R
from palimpsest import regionsource
from palimpsest import screendoc as D

KINDS = ("box", "class")
KIND = "box"       # what of a detector's window is given on a first sight (measured on the corpus)
TEACHER = None     # the taught provider's model; None: regions_taught.MODEL (Haiku)


class Both(regionsource.Provider):
    name = "both"
    on_error = None  # the pipeline binds its error teller here; passed on to the taught provider

    def __init__(self, taught=None, detector=None, kind=None, model=None, **options):
        """`taught`, `detector`: providers already made (tests); by default made by name, the
        taught one with `model` (TEACHER, else its own default) and `options` (budget, replay,
        keep, client, wait). `kind`: "box" or "class" (KIND by default). Either one that cannot
        be made raises NotBuilt here, so the server refuses to start with `both` rather than play
        with half of it."""
        kind = kind or KIND
        if kind not in KINDS:
            raise ValueError(f"both: kind {kind!r} is not one of {', '.join(KINDS)}")
        self.kind = kind
        if taught is None:
            model = model or TEACHER
            taught = regionsource.get("taught", **(dict(options, model=model) if model else options))
        self.taught = taught
        self.detector = detector if detector is not None else regionsource.get("detector")
        self.taught.on_error = lambda e: self.on_error and self.on_error(e)
        self.stats = {"taught": 0, "detector": 0, "none": 0}

    def regions(self, frame, game=None, memory=None):
        t0 = time.perf_counter()
        got = self.taught.regions(frame, game=game, memory=memory)
        doc = got is not None and got.get("version") == D.VERSION
        if got is not None and (got["windows"] if doc else R.windows(got)):
            self.stats["taught"] += 1
            if doc:
                return dict(D.check(dict({k: v for k, v in got.items() if k != "ms"}, source="both")),
                            ms=round(1000 * (time.perf_counter() - t0), 2))
            return R.screen(got["size"], got["regions"], "both", ms=1000 * (time.perf_counter() - t0))
        found = self.detector.regions(frame, game=game, memory=memory)
        wins = R.windows(found) if found else []
        if not wins:
            self.stats["none"] += 1
            return None
        self.stats["detector"] += 1
        if self.kind == "box":
            wins = [dict(r, kind_from="lines") for r in wins]
        first = R.screen(found["size"], wins, "both", ms=1000 * (time.perf_counter() - t0))
        if getattr(self.taught, "asks", "flat") == "markup":  # the same kind of answer as a known kind's
            return dict(D.from_regions(first), ms=first["ms"])
        return first

    def keep_style(self, game, memory, kind, window, style):
        """A known kind's window's style, kept by the taught half (regions_taught.Taught.keep_style)."""
        keep = getattr(self.taught, "keep_style", None)
        return keep(game, memory, kind, window, style) if keep else False

    def close(self):
        for p in (self.taught, self.detector):
            try:
                p.close()
            except Exception:
                pass
