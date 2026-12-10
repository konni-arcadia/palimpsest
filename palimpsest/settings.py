# SPDX-License-Identifier: AGPL-3.0-only
"""The server's options as the settings page shows them, at /settings.

OPTIONS is the inventory: for each command-line option, its section of the page, what changing
it means for the player (cost, latency, look) and, for those that can change while the server
runs, how to apply it. `annotate` adds that text to the option's `--help`, so the page and
`--help` say the same thing; an option missing here shows on the page as not described yet.

Settings changed on the page are saved to a JSON file (data/settings.json by default, ignored
by git) and loaded at the next start; an option given on the command line wins over the file.
"""

import argparse
import json
import os
import re
import shlex
import threading
import time
from pathlib import Path

from palimpsest import secretstore

SETTINGS = Path(__file__).resolve().parents[1] / "data" / "settings.json"
SECTIONS = ["Translation and cost", "Look", "Memory", "Modes", "Debugging"]
# Where the pages put an option: `common` on the home page and first on the settings page, what
# most players change; `standard` tested and kept, changed once when setting up; `experimental`
# less tested, in development or not always working; `developer` for debugging and measuring.
# The last two show in expert mode only.
LEVELS = ["common", "standard", "experimental", "developer"]


def _pipeline(attr, convert=lambda v: v):
    def apply(h, v):
        setattr(h.pipeline, attr, convert(v))
    return apply


def _handler(attr):
    def apply(h, v):
        setattr(h, attr, v)
    return apply


def _auto(h, v):
    """Automatic mode on or off while the server runs: the mark at the top right follows at
    once (the core tells the change on screen), and what automatic mode had seen is forgotten.
    RetroArch keeps sending frames until a reply without automatic mode reaches it
    (`Handler.leaving_auto`); the in-game key also starts and stops them (`Handler.toggle_auto`)."""
    h.auto, h.leaving_auto = v, not v
    h.auto_state.clear()
    h.overlay.set_auto(v)


def _backend(h, v):
    """Switches where the model calls go, from the next call on. The Claude Code process
    starts on its first call; the client left is closed once its call in flight is answered."""
    h.pipeline.backend = v
    renew_client(h)


def parallel(h, n):
    """The "Translations at once" setting: the model calls in flight (flight.py), and the Claude
    Code processes that may answer at the same time (claude_code.py, at most its MOST)."""
    h.flight.set_limit(n)
    c = getattr(h.pipeline, "client", None)
    if hasattr(c, "set_parallel"):
        c.set_parallel(n)


def renew_client(h):
    """A new model client for the pipeline's backend, with the environment as it is now (a key
    or token just set); nothing when offline, where no call is made."""
    p = h.pipeline
    if p.client is None:  # offline: nothing is asked; the choice holds for the next start
        return
    from palimpsest.ask.common import client  # context-translation, on the pipeline's path
    old, p.client = p.client, client(getattr(p, "backend", "api"))
    if hasattr(p.client, "set_parallel") and getattr(h, "flight", None) is not None:
        p.client.set_parallel(h.flight.limit)
    if hasattr(old, "close"):
        threading.Thread(target=old.close, daemon=True).start()


def secret_changed(h, var):
    """A key or token set or cleared on the page, applied at once: the API client and the
    Claude Code process read theirs when made, so the one in use is made again; the local
    model's key is read at each request."""
    backend = getattr(h.pipeline, "backend", "api")
    if var == "ANTHROPIC_API_KEY" and backend == "api" or var == "CLAUDE_CODE_OAUTH_TOKEN" and backend == "claude-code":
        renew_client(h)


def _overlay(h, attr, v):
    setattr(h.overlay, attr, v)
    h.overlay.text_in = min(h.overlay.text_in, h.overlay.appear)


# By option, in the page's order: `level` and `label`, its place and short name on the home
# page; `section`; `text`, its consequence; `apply(handler, value)` for what can change while the
# server runs (none: it needs a restart); `redo` when a change makes the screens already
# translated in this run worth translating again (their cached result is dropped, the memory is
# kept); `when(args)` says why the option does nothing with the other settings.
OPTIONS = {
    "shorten": dict(level="standard", label="Shorter translation when too long", section="Translation and cost", apply=_pipeline("shorten"), redo=True,
                    when=lambda a: None if a.ladder else "only with --ladder", text=(
        "When a translation is too long for its window's font, the API is asked once more for a "
        "shorter one: one more paid call on such screens, about 3 s more, kept in the memory "
        "afterwards. Off: the block is drawn in a narrower font of the ladder.")),
    "offline": dict(level="common", label="Offline (no API)", section="Translation and cost", text=(
        "No API call at all: the OCR reading is drawn in place of a translation. Costs nothing; "
        "checks the whole chain.")),
    "target": dict(level="common", label="Language", section="Translation and cost", apply=lambda h, v: h.retarget(v), redo=True, text=(
        "Language translated into, from the next screen on. Each language has its own memory file, "
        "scrolling lines and glossary per game; the glyph table, which reads the Japanese, is shared.")),
    "max_calls": dict(level="common", label="API call cap", section="Translation and cost", apply=_handler("max_calls"), text=(
        "API calls allowed in this run, about a cent each; past it the player sees a notice instead "
        "of a translation. The second calls of --shorten and --recheck are not counted.")),
    "recheck": dict(level="standard", label="Ask again on invented names", section="Translation and cost", apply=_pipeline("recheck"), redo=True, text=(
        "When a translation names someone found neither on the screen nor earlier in the session, "
        "the screen is asked again once, naming them: one more paid call on such screens, about "
        "3 s more. Off: those names are only logged.")),
    "local": dict(level="common", label="Local model", section="Translation and cost", apply=_pipeline("local"), redo=True, when=lambda a: None if a.local_url else "needs --local-url", text=(
        "Local tier: on a screen the memory does not know entirely, when the game's glyph table "
        "(learnt from the API's readings, kept with the memory) reads every new block exactly, a "
        "small model on the GPU machine's llama.cpp server translates them: no API call, about "
        "0.5 s instead of 3 s, but plainer translations that overrun their room more often "
        "(drawn in a narrower font, or asked again once). Anything unsure goes to the API. "
        "Useful on fixed-pitch kana games once the table has filled; it does nothing on kanji "
        "games. The table only learns while this is on.")),
    "local_url": dict(level="common", label="Local model address", section="Translation and cost", apply=_pipeline("local_url"), text=(
        "Address of the local model's llama.cpp server (llama-server, OpenAI-style API), usually "
        "an SSH tunnel to the GPU machine; PALIMPSEST_LOCAL_URL in .env by default. A screen it does "
        "not answer within a second goes to the API; when it cannot be reached, or after three "
        "slow answers in a row, the tier rests for 30 s.")),
    "speech": dict(level="experimental", label="Spoken translation", section="Modes", apply=lambda h, v: h.set_speech(on=v), redo=True,
                   when=lambda a: None if a.speech_url and a.in_frame else "needs --speech-url and --in-frame", text=(
        "The translated dialogue and narration are spoken by a TTS service on the GPU machine "
        "(docs/recipes/spoken-translation.md), in the game's own sound: one voice per character, from the speaker's name "
        "plate, kept in the game's seed; the narrator's voice otherwise. Menus, names, numbers and "
        "the interface are not spoken; scrolling text is spoken a whole sentence at a time; a new "
        "text on screen cuts the voice. The translator also says how each line is said (angry, "
        "whispered...), in the same call: slightly longer answers. Off by default.")),
    "speech_url": dict(level="experimental", label="Speech service address", section="Modes", apply=lambda h, v: h.set_speech(url=v), text=(
        "Address of the TTS service (services/speech/service.py, docs/recipes/spoken-translation.md), usually an SSH tunnel to the "
        "GPU machine; PALIMPSEST_SPEECH_URL in .env by default. When it cannot be reached, the "
        "indicator shows VOICE and the translation goes on silent.")),
    "voice_subs": dict(level="experimental", label="Subtitles for voices", section="Modes", apply=lambda h, v: h.set_voice_subs(on=v),
                       when=lambda a: None if a.voice_url and a.in_frame else "needs --voice-url and --in-frame", text=(
        "What the game says aloud, subtitled at the bottom of the screen (docs/recipes/voice-subtitles.md): the "
        "wrapper core hands the game's sound over, a speech service on the GPU machine transcribes "
        "each spoken line, and it is translated with the game's names. Each line is kept in the "
        "game's seed with its sound's fingerprint, and shown at its start the next time, with no "
        "call. A translation of the screen comes first: the subtitle waits under it. Off by default.")),
    "voice_url": dict(level="experimental", label="Voice service address", section="Modes", apply=lambda h, v: h.set_voice_subs(url=v), text=(
        "Address of the speech recognition service (services/voice/voice_server.py, docs/recipes/voice-subtitles.md), usually an "
        "SSH tunnel to the GPU machine; PALIMPSEST_VOICE_URL in .env by default. When it cannot be "
        "reached, the indicator shows the network error and lines already in the seed still show.")),
    "block_memory": dict(level="experimental", label="Memory block by block", section="Translation and cost", apply=_pipeline("block_memory"), redo=True, text=(
        "On a screen the memory knows only in part (a menu over a known window, a fight's panels), "
        "the known blocks are drawn from the memory and only the others are asked of the API, with "
        "the known ones' translations as context: fewer blocks per call and a shorter answer. Off: "
        "the whole screen is asked. Blocks the API found no text in are then remembered too.")),
    "steady_keys": dict(level="experimental", label="Find blocks by their ink", section="Translation and cost", apply=_pipeline("steady_keys"), redo=True, text=(
        "A block whose memory key is new is compared with the ink of the blocks kept at the same "
        "place: the same but for specks or a moved cursor, or the start of a known text being "
        "typed out, it is drawn from the memory (the whole text's translation). Keeps each "
        "block's ink in the memory (a few hundred bytes each). Most useful with block memory.")),
    "live_figures": dict(level="experimental", label="Figures read live", section="Translation and cost", apply=_pipeline("live_figures"), redo=True, text=(
        "Figures are left out of the memory: a panel whose labels are known (a unit's stats, HP, "
        "gold, a level) is drawn from the memory with the figures read on screen now, instead of "
        "being asked again for each new figure. A block whose figures cannot be placed for sure "
        "is asked. Each block is also kept under a key without its figures (a few more entries).")),
    "no_fast": dict(level="common", label="Fast mode", section="Translation and cost", apply=_pipeline("fast", lambda v: not v), text=(
        "Turns off what is done by default: the API's translations are asked in fast mode, about "
        "half the wait (about 1 s per call instead of 2.5 s, measured on 40 screens) at twice the "
        "price (about $0.011 a screen instead of $0.006). On fast mode's own rate limit, the call "
        "is made again at standard speed.")),
    "backend": dict(level="common", label="Model backend", section="Translation and cost", apply=_backend, text=(
        "Where the translations are asked. API: paid per call (about a cent a screen), fast mode "
        "about 1 s a screen. Subscription: a Claude Code process on the Claude subscription it is "
        "logged in with, no API cost, about 2.4 s a screen, no fast mode; it uses the "
        "subscription's usage limits, shared with your own Claude sessions. Changes from the next "
        "screen; the process starts on the first call.")),
    "parallel": dict(level="common", label="Translations at once", section="Translation and cost",
                     apply=lambda h, v: parallel(h, v), text=(
        "How many screens may be asked at the same time, 1 to 16. A screen that comes while another "
        "is being translated is asked at once rather than after it: in fast dialogue, each text "
        "shows its translation about a call sooner. Only the screen on show is drawn; an answer that "
        "comes after its screen has gone is kept in the memory (shown at once if the text comes "
        "back), so it is paid but not wasted. Small dots left of the scroll show how many are being "
        "asked (a gauge past four). On a rate limit fewer are asked for a while, by themselves (an "
        "hourglass). A screen asked while others are in flight lacks their translation in its "
        "context; the background polish of scrolling passages catches up. Subscription: up to 4 "
        "Claude Code processes answer at once (about 300 MB of memory each), more wait their turn.")),
    "no_classic": dict(level="developer", label="Classic text finder", section="Translation and cost", apply=_pipeline("classic", lambda v: not v), redo=True,
                       text=(
        "Finds text with MeikiOCR's lines only, without the classic finder: a little faster and "
        "fewer blocks, but text MeikiOCR misses (titles, unusual fonts) stays untranslated.")),
    "threads": dict(level="developer", label="Threads per model", section="Translation and cost", text=(
        "Threads each local model (MeikiOCR, PaddleOCR, LaMa) may use, OpenCV one: 2 by default; 0 "
        "for each library's default, one per core. More threads finish a reading a little sooner "
        "but spend more CPU, which the game and its sound share: on 2 threads a look at scrolling "
        "text costs about a fifth less CPU than on all cores, for about 25 ms more to the redraw; "
        "LaMa (--lama) takes 1.44 s instead of 1.32 s, for less than half the CPU.")),
    "font": dict(level="standard", label="Font", section="Look", text=(
        "Pixel font the translation is written in, when there is no --ladder.")),
    "fallback": dict(level="standard", label="Narrow font", section="Look", when=lambda a: "not used with --ladder" if a.ladder else None, text=(
        "Narrower font for text the main font cannot fit, as PATH:SIZE.")),
    "ladder": dict(level="standard", label="Fonts by glyph height", section="Look", text=(
        "Fonts chosen by the original's glyph height, one style per window type in a game, fixed "
        "by the first screen of that type; the translator is told each block's limits.")),
    "taller": dict(level="standard", label="Taller fonts", section="Look",
                   when=lambda a: None if a.ladder else "only with --ladder", text=(
        "Fonts with capitals close to the height of the game's glyphs (9, 11 and 13 pixels by "
        "default), tried first in a window whose glyphs are as tall. A window keeps the tallest "
        "its texts fit in: once a text fits a lower font and not that one, the window is drawn "
        "in the lower one from then on. Off unless given; given without a font: the default ones.")),
    "weak_frames": dict(level="experimental", label="See-through boxes", section="Look", text=(
        "A learnt box whose frame is weak (a see-through box over a moving scene, fewer than three "
        "sides drawn) is also found on a screen that shows one of its sides, when its lines are on "
        "its rows: its text drawn in its layout more often.")),
    "refresh_windows": dict(level="experimental", label="Windows brought up to play", section="Look", text=(
        "A box's window learnt from play is brought up to what later screens show of it (rows "
        "seen since, the line pitch) when play proposes it again over the same place.")),
    "regions": dict(level="developer", label="Screen regions", section="Look", text=(
        "Where the screen's regions (dialogue box, menu, panel, name plate, caption, labels to keep) "
        "come from: rules, today's finding (the default: nothing changes); detector, taught, or "
        "both (taught first, the detector on a first sight), the ways under trial. Their windows give each block its "
        "window, room and kind; the labels they mark are left as drawn.")),
    "lama": dict(level="standard", label="Erase over artwork with LaMa", section="Look", text=(
        "Erases text over artwork with LaMa instead of frosted glass: cleaner over pictures, "
        "about 1.4 s more on such screens; the model is loaded at start.")),
    "frost": dict(level="common", label="Frosted glass blur", section="Look", apply=_pipeline("frost"), redo=True,
                  when=lambda a: "not used with --lama" if a.lama else None, text=(
        "Blur radius of the frosted glass over the original text: higher hides it better, lower "
        "keeps more of the picture behind it.")),
    "morph": dict(level="common", label="Morph into the translation", section="Look", apply=_handler("morph"), redo=True,
                  when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "The original text melts into the translation as it appears, instead of a plain fade.")),
    "no_animation": dict(level="common", label="Animations", section="Look", apply=lambda h, v: _overlay(h, "animate", not v),
                         when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "Shows and hides the translation at once, without fading: snappier, harsher.")),
    "appear": dict(level="standard", label="Glass fade-in (frames)", section="Look", apply=lambda h, v: _overlay(h, "appear", v),
                   when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "Frames, at 60 fps, for the glass's blur to grow in (9 is 150 ms): the time the player "
        "waits for the translation once it is ready.")),
    "text_in": dict(level="standard", label="Text fade-in (frames)", section="Look", apply=lambda h, v: _overlay(h, "text_in", v),
                    when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "Frames at the end of --appear over which the text fades in; at most --appear.")),
    "alpha": dict(level="developer", label="Transparent reply", section="Look", apply=_handler("alpha"), when=lambda a: "not with --in-frame" if a.in_frame else None,
                  text=(
        "Replies with only the changed pixels opaque, when RetroArch asks for png-a: lines up "
        "only when no shader changes the game's geometry.")),
    "upscale": dict(level="developer", label="Reply upscale", section="Look", apply=_handler("upscale"),
                    when=lambda a: "not with --in-frame" if a.in_frame else None, text=(
        "Nearest-neighbour scale of the image sent back, so RetroArch's smoothing keeps it sharp.")),
    "memory": dict(level="common", label="Memory folder", section="Memory", text=(
        "Folder for each game's seed (one folder per game, found from the dump: translation memory, "
        "glossary, notes, glyph table): text seen before is drawn from it with no API "
        "call, from one session to the next. Without it, every new screen costs a call.")),
    "glossary": dict(level="experimental", label="Glossary per game", section="Memory", apply=_pipeline("glossary"), text=(
        "Per-game glossary: the translator lists each screen's names, items, stats and commands "
        "with the words it chose and one short form, and later screens showing a term get it "
        "back, so it is written the same way everywhere. Kept in the game's seed "
        "(game.json, glossary.<language>, editable; entries not marked \"api\" are never "
        "changed); without --memory, for this run only. Slower: about 0.5 to 1.3 s more a "
        "call, for the terms listed in each answer.")),
    "no_disc_names": dict(level="standard", label="Disc games linked to their Western release", section="Memory",
                          apply=_pipeline("disc_names", lambda v: not v), text=(
        "Turns off what is done by default: the first time a disc game (PlayStation, Saturn, Mega-CD, "
        "PC-FX...) is played, one API call asks the title of its Western release, so its Japanese and "
        "Western releases share one folder (cartridges are linked by No-Intro's lists, with no call). "
        "Under a cent, once per game; the answer is kept in data/seeds/disc-families.json and never "
        "asked again. Off, a disc game's regions keep separate folders.")),
    "no_names": dict(level="standard", label="Names kept per game", section="Memory", apply=_pipeline("names", lambda v: not v),
                     text=(
        "Turns off what is done by default: a name the translator writes as a block of its own (a "
        "speaker's tag, a name on a status panel, a place's sign) is kept in the game's glossary "
        "as first written and given back with every later screen showing it, in a sentence too, "
        "so a character keeps one name from screen to screen and after a restart. About 20 tokens "
        "a request, no time. Edit the glossary (the game's game.json in its seed, "
        "glossary.<language>) to choose a name: an entry marked other than \"api\" is never changed.")),
    "no_names_search": dict(level="standard", label="Names searched before play", section="Memory",
                            apply=_pipeline("names_search", lambda v: not v), text=(
        "Turns off what is done by default: the first time a game is identified, one call searches "
        "the web for its established names in the destination language (the official localisation, "
        "else the English one, else a known fan translation): characters, places, key items, "
        "factions. They go into the game's glossary, so a name is written the same way from the "
        "first screen. Runs in the background, never holds up a screen; through the model backend "
        "($0 on the subscription; on the API about $0.10 to $0.40 once per game, searches included). "
        "Names not met in play yet are masked on the seed page. The seed page can search again.")),
    "story": dict(level="experimental", label="Story context", section="Translation and cost", apply=_pipeline("story"),
                  redo=True, text=(
        "Each character's voice and who says tu or vous to whom, given with every screen: a sheet "
        "prepared once from the web when the game is identified, next to its names, editable on the "
        "seed page (characters not met yet are masked), updated in play by a summary every 25 blocks. "
        "A translation that says tu where the table says vous is asked again once. Measured on 80 "
        "screens of two games, no gain beyond the model's own variation: off by default. Through "
        "the model backend ($0 on the subscription; on the API about $0.30 once per game, a summary "
        "under a cent, about 900 more input tokens a screen, read from the cache).")),
    "story_full": dict(level="developer", label="Story context: whole sheet", section="Translation and cost",
                       apply=_pipeline("story_full"), redo=True, text=(
        "With the story context, the whole sheet (the game's tone, the narrator, notes) and the story "
        "so far too. Measured: it made the translator add names and facts from the context and cut "
        "long narration; kept for measuring.")),
    "no_polish": dict(level="standard", label="Scrolling text polished afterwards", section="Translation and cost",
                      apply=_pipeline("polish", lambda v: not v), text=(
        "Turns off what is done by default: scrolling narration (a prologue, credits) is translated "
        "line by line as it comes, each request revising the lines still on screen; once the passage "
        "ends, one call in the background translates it again whole, with the dialogue before it and "
        "the glossary, and its lines are served as they are from then on (never asked again). Lines "
        "you wrote yourself are never replaced; the seed page's Undo puts a polish back. Through the "
        "model backend ($0 on the subscription; on the API about 2 cents a passage).")),
    "no_names_again": dict(level="standard", label="Ask again on a name written otherwise", section="Translation and cost",
                           apply=_pipeline("names_again", lambda v: not v), text=(
        "Turns off what is done by default: when a translation writes a name of the game's glossary "
        "in another form (\"chef Taro\" where the glossary says \"Maire Taro\"), the screen is asked "
        "again once, naming it: one more call on such screens. A near spelling (\"Kealin\" for "
        "\"Kaelin\") is always corrected in place, at no cost. Off: only that correction.")),
    "no_boxes": dict(level="standard", label="Dialogue boxes line by line", section="Translation and cost",
                     apply=_pipeline("boxes", lambda v: not v), text=(
        "Turns off what is done by default for a dialogue box whose text moves up a line at a time "
        "(some RPGs): once the box has scrolled, it is asked one translation line per Japanese "
        "line, with the lines scrolled away above it, and a line still on screen keeps the words "
        "it was shown with, so a sentence reads on from line to line instead of being translated "
        "again in pieces. One call per new line, as before; turned on, each screen of the box is "
        "translated whole again.")),
    "in_frame": dict(level="standard", label="Draw inside the game's frames", section="Modes", text=(
        "Draws inside the game's frames through the wrapper core, so shaders apply and the glass "
        "follows what moves behind it. RetroArch must run the wrapper core; restart both.")),
    "allow_host": dict(level="standard", label="Other names for this machine", section="Modes", text=(
        "Changes (settings, keys, seed edits, RetroArch's requests) are taken only from 127.0.0.1 or "
        "localhost at this port, so a web page elsewhere cannot make them. A name given here (the "
        "machine's name on the local network) is also allowed, to use these pages from another "
        "computer. Needs a restart.")),
    "auto": dict(level="common", label="Automatic mode", section="Modes", apply=_auto, when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "Translates each screen once its text has stayed still (--stable-seconds), without the hotkey: every "
        "new text costs a call (or comes from the memory). Switched on here, it starts at the next "
        "press of the hotkey; switched off, the hotkey translates one screen per press again. "
        "In game, F12 switches it on and off at once, and Shift+F12 translates the screen now. "
        "Stop automatic mode in RetroArch before restarting the server.")),
    "probe_every": dict(level="experimental", label="Look for text every (s)", section="Modes", apply=_handler("probe_every"), when=lambda a: None if a.auto else "only with --auto", text=(
        "Seconds between two looks for text in automatic mode. Shorter: new text is seen sooner, "
        "for more work on the server (never on RetroArch).")),
    "stable_seconds": dict(level="experimental", label="Text still for (s)", section="Modes", apply=_handler("stable_seconds"), when=lambda a: None if a.auto else "only with --auto", text=(
        "Seconds text must stay unchanged before automatic mode translates it. Shorter: the "
        "translation starts sooner, but text typing out with a pause (a comma, an ellipsis) may "
        "be translated half-written, then again: more calls.")),
    "no_added_lines": dict(level="experimental", label="Lines added one after another", section="Modes", apply=lambda h, v: setattr(h, "added_lines", not v), when=lambda a: None if a.auto else "only with --auto", text=(
        "Turns off what is done by default for text whose lines come one after another (an "
        "intro's narration, a dialogue written line by line): while a translation is shown, "
        "automatic mode keeps looking, and when new lines "
        "in its text box have stayed still, the whole text is translated again, the translation "
        "shown given to keep as it is unless the new lines change it. Lines translated alike stay, "
        "changed ones morph into their new words (with --morph), new ones appear. One more call "
        "per line added (none when the memory knows the whole text), and a look every "
        "--probe-every while a translation is shown. Ticked: only the first lines are translated.")),
    "pause": dict(level="common", label="Pause the game", section="Modes",
                  apply=lambda h, v: h.pause is not None and h.pause.set_mode(v),
                  when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "The wrapper core pauses the game itself (the last frame shown with the translation, the "
        "sound faded out): off, the server never pauses it; manual, only the gamepad's chord (the "
        "Palimpsest button held, then L or R) does, as in every mode, and any button of the game resumes it; text, automatic mode pauses "
        "it as new dialogue in a learnt window is translated and resumes it once the translation "
        "has been read (a tap, or any button of the game, resumes it sooner); wait, the game is paused while a translation is "
        "being made. Changes at once.")),
    "pause_sound": dict(level="standard", label="Sound while paused", section="Modes",
                        apply=lambda h, v: h.pause is not None and h.pause.set_sound(v),
                        when=lambda a: None if a.in_frame else "only with --in-frame", text=(
        "What a game paused by Palimpsest sounds like: cloud, its last second of sound held as a "
        "muffled granular cloud that comes in and goes out softly; silence, muted. RetroArch's core "
        "options (Palimpsest: sound while paused) can choose silence too; either one silences it. "
        "Changes at the next pause.")),
    "retroarch_auto": dict(level="developer", label="Ask RetroArch for frames", section="Modes", when=lambda a: None if a.auto else "only with --auto", text=(
        "Automatic mode asks RetroArch for frames instead of looking at the wrapper core's ring: "
        "each request stops the game for 40 to 80 ms. For comparison only.")),
    "retroarch": dict(level="standard", label="RetroArch command port", section="Modes", apply=_handler("retroarch"), text=(
        "RetroArch's network command port (network_cmd_enable, network_cmd_port), as host:port. "
        "Automatic mode's in-game key (F12) uses it to start and stop RetroArch's requests; the "
        "settings page does not.")),
    "port": dict(level="standard", label="Server port", section="Modes", text=(
        "Port RetroArch's AI Service URL points to.")),
    "log": dict(level="developer", label="Before/after images folder", section="Debugging", text=(
        "Folder for each screen's before and after images, side by side.")),
    "journal": dict(level="developer", label="Journal folder", section="Debugging", text=(
        "Folder for the debug journal: a folder per screen with what each stage did, shown at "
        "/journal. About 120 kB per screen.")),
    "trace_requests": dict(level="developer", label="Log each request", section="Debugging", apply=_handler("trace_requests"), text=(
        "One log line per request RetroArch sends (time, path, fields but the image).")),
    "trace_probe": dict(level="developer", label="Log each look", section="Debugging", apply=_handler("trace_probe"), text=(
        "In automatic mode, one log line per look at the screen: lines seen, whether it "
        "translates, and why not (no lines, text changing, settling, already handled).")),
    "settings": dict(level="developer", label="Settings file", section="Debugging", text=(
        "File the settings changed on this page are saved to and loaded from at start.")),
}


PLAIN = {}  # each option's --help before annotate


def actions(parser):
    return [x for x in parser._actions if x.dest != "help"]


def annotate(parser):
    """Puts each option's consequence, and whether it can change live, in its --help."""
    for x in actions(parser):
        o = OPTIONS.get(x.dest)
        PLAIN[x.dest] = x.help
        if o:
            x.help = o["text"] + (" [live]" if o.get("apply") else " [restart]")


def parse(parser, path=None):
    """parse_args, with the saved settings in place of the defaults: what the command line gives
    wins. Returns (args, saved, the options given on the command line)."""
    given = parser.parse_args()
    path = Path(given.settings) if getattr(given, "settings", None) else SETTINGS
    saved = load(path)
    a = parser.parse_args(namespace=argparse.Namespace(**saved))
    cli = {d for d in vars(given) if getattr(given, d) != parser.get_default(d)}
    return a, saved, cli, path


def load(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if OPTIONS.get(k, {}).get("apply")}


class Settings:
    """The running server's settings: what the page shows and changes."""

    def __init__(self, parser, args, saved, cli, path, handler):
        self.parser, self.args, self.saved, self.cli, self.path, self.h = parser, args, saved, cli, path, handler

    def value(self, dest):
        return getattr(self.args, dest, None)

    def changed(self):
        """The settings in force that differ from their default, experimental ones included: what
        the journal keeps beside each screen, so a session can be told from another later."""
        out = {}
        for x in actions(self.parser):
            v = self.value(x.dest)
            if x.dest != "settings" and v != x.default and v is not None:
                out[x.dest] = v if isinstance(v, (bool, int, float, str, list)) else str(v)
        return out

    def state(self):
        h, out = self.h, []
        for x in actions(self.parser):
            o = OPTIONS.get(x.dest, {})
            out.append({"name": x.dest, "flag": max(x.option_strings, key=len), "section": o.get("section", "Debugging"),
                        "level": o.get("level", "developer"), "label": o.get("label", x.dest),
                        "help": PLAIN.get(x.dest, x.help), "text": o.get("text"), "kind": kind(x), "value": self.value(x.dest),
                        "default": x.default, "live": bool(o.get("apply")), "choices": choices(x),
                        "inactive": o["when"](self.args) if o.get("when") else None,
                        "cli": x.dest in self.cli, "saved": x.dest in self.saved})
        mem = Path(self.args.memory) if self.args.memory else None
        order = list(OPTIONS)
        out.sort(key=lambda o: order.index(o["name"]) if o["name"] in order else len(order))
        return {"options": out, "sections": SECTIONS, "levels": LEVELS, "command": self.command(), "file": str(self.path),
                "calls": h.calls, "max_calls": h.max_calls, "api": bool(h.pipeline.client), "tiers": dict(h.tiers),
                "key": bool(os.environ.get("ANTHROPIC_API_KEY")), "secrets": secretstore.status(),
                "memory": str(mem) if mem else None,
                "games": games(mem, self.args.target) if mem else []}

    def command(self):
        """The command line that would start a server with the current settings."""
        words = ["python", "-m", "palimpsest.server"]
        for x in actions(self.parser):
            v, flag = self.value(x.dest), max(x.option_strings, key=len)
            if x.dest == "settings" or v == x.default or v is None:
                continue
            if isinstance(x, argparse._StoreTrueAction):
                words.append(flag)
            elif isinstance(v, list):
                words += [flag, *map(str, v)]
            else:
                words += [flag, str(v)]
        return shlex.join(words)

    def set(self, dest, raw):
        """Changes a live option on the running server and saves it. Returns an error or None."""
        x = next((x for x in actions(self.parser) if x.dest == dest), None)
        o = OPTIONS.get(dest, {})
        if x is None or not o.get("apply"):
            return f"{dest} cannot change while the server runs"
        if o.get("when") and o["when"](self.args):
            return f"{dest}: {o['when'](self.args)}"
        try:
            v = bool(raw) if kind(x) == "bool" else (x.type or str)(raw)
        except (TypeError, ValueError):
            return f"{dest}: not a {kind(x)}"
        if x.choices and v not in x.choices:
            return f"{dest}: one of {', '.join(map(str, x.choices))}"
        if isinstance(v, str) and not v.strip():
            v = None  # an empty text field: the option unset
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
            return f"{dest}: must not be negative"
        o["apply"](self.h, v)
        setattr(self.args, dest, v)
        if o.get("redo"):
            self.h.cache.clear()
        self.saved[dest] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.saved, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        return None

    def flush(self, name):
        """Empties a game's translation memory: its file is renamed to a backup next to it, and
        the running sessions forget it. Returns (backup name, None) or (None, error)."""
        mem = Path(self.args.memory) if self.args.memory else None
        if not mem or name not in {g["file"] for g in games(mem, self.args.target)}:
            return None, "no such memory file"
        f = mem / name
        backup = f.with_name(f"{name[:-len('.json')]}.flushed-{time.strftime('%Y%m%d-%H%M%S')}.json")
        f.rename(backup)
        for s in self.h.sessions.values():
            m = s.memory
            if m is not None and Path(m.path).resolve() == f.resolve():
                m.blocks, m.texts, m.dirty = {}, {}, False
        self.h.cache.clear()
        return backup.name, None


def choices(x):
    """The values an option takes, with their names ([[value, name]]), when it has a list of them."""
    if not x.choices:
        return None
    names = dict(re.findall(r"([\w-]+) \(([^)]+)\)", PLAIN.get(x.dest) or ""))
    return [[c, names.get(c, c)] for c in x.choices]


def kind(x):
    if isinstance(x, argparse._StoreTrueAction):
        return "bool"
    if x.nargs in ("*", "+"):
        return "list"
    if x.choices:
        return "choice"
    return {int: "int", float: "float"}.get(x.type, "text")


def games(folder, target):
    """The games' memory files in the seeds of `folder` (seed.py) for language `target`, with
    their number of entries: `file` relative to the folder, `game` the seed's title."""
    out = []
    for f in sorted(Path(folder).glob(f"*/*/memory.{target}.json")):
        try:
            n = len(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            n = None
        try:
            title = json.loads((f.parent / "game.json").read_text(encoding="utf-8"))["identity"]["title"]
        except (OSError, ValueError, KeyError):
            title = f.parent.name
        out.append({"file": f.relative_to(folder).as_posix(), "game": title, "entries": n,
                    "kb": round(f.stat().st_size / 1024, 1)})
    return out
