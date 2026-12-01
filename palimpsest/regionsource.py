# SPDX-License-Identifier: AGPL-3.0-only
"""Where a screen's regions come from: the providers, registered by name.

A provider is asked once per frame at stage 3 (Pipeline.regions_for), before the lines are
grouped into blocks:

    provider.regions(frame, game=None, memory=None) -> a screen's regions (regions.screen) or None

- `frame`: the frame as the core gives it, an array of height x width x 3 (RGB, uint8);
- `game`: the session's game, RetroArch's label (Session.label), or None;
- `memory`: the game's seed folder (a Path: what the game memory already holds, where a provider
  may keep what it learns of the game), or None when play keeps no memory (the still level);
- None: nothing to say on this frame; stage 3 then works as it does without regions.

A provider never raises for an ordinary frame; one that cannot work at all (no model, not built)
raises when it is made (`get`), so the server refuses to start with it rather than play without.

The providers:

- `rules`: today's stage 3. It gives nothing at the hook, so the product is unchanged; what stage
  3 decided (each block's window and room, the lines left as drawn) is in the format after each
  screen, in `Pipeline.run`'s `parts["regions"]` (regions.decided). The default.
- `detector`: way A, a small detector trained on model-made labels (regions_detector.py).
- `taught`: way B, a vision model asked once per kind of screen of a game, its answer kept in the
  game's memory (regions_taught.py).
- `both`: the taught memory first, the detector's windows on a first sight (regions_both.py).
- `truth`: the human truth's windows, for the bench only (registers it there).
"""

import importlib


class NotBuilt(RuntimeError):
    """A provider whose session has not delivered it yet."""


class Provider:
    """The interface. `name` is the registered name; `regions` as the module says."""
    name = ""

    def regions(self, frame, game=None, memory=None):
        raise NotImplementedError

    def close(self):
        """Lets go of what the provider holds (a model, a file); nothing by default."""


class Rules(Provider):
    """Today's stage 3: nothing given at the hook, so nothing changes; its decision is read
    after the screen from `parts["regions"]`."""
    name = "rules"

    def regions(self, frame, game=None, memory=None):
        return None


def _lazy(module, attr):
    def make(**options):
        return getattr(importlib.import_module(module), attr)(**options)
    return make


PROVIDERS = {
    "rules": Rules,
    "detector": _lazy("palimpsest.regions_detector", "Detector"),
    "taught": _lazy("palimpsest.regions_taught", "Taught"),
    "both": _lazy("palimpsest.regions_both", "Both"),
}
DEFAULT = "rules"


def register(name, factory):
    """A provider made by `factory(**options)` known under `name` (the bench's `truth`)."""
    PROVIDERS[name] = factory


def names():
    return sorted(PROVIDERS)


def get(name=None, **options):
    """The provider named `name` (DEFAULT when None), made with `options`. Unknown: ValueError.
    One that is not built raises NotBuilt, with what is missing."""
    name = name or DEFAULT
    if name not in PROVIDERS:
        raise ValueError(f"no region provider {name!r} (known: {', '.join(names())})")
    p = PROVIDERS[name](**options)
    if not getattr(p, "name", None):
        p.name = name
    return p
