# Translation inside the game's frames

**Question.** RetroArch draws the AI Service's image over the game without its shaders, so a
CRT shader is lost while the translation shows, and a partial overlay does not line up with a
shaded picture. Can the translation go into the game's own frames, before the shaders?

## How it works

- `palimpsest_core.c`: a libretro core that wraps another one. RetroArch loads it; it loads
  the real core named by `PALIMPSEST_CORE` and forwards every call. Each video frame is copied
  and an overlay is blended in before RetroArch gets it, so the shaders apply to it like to
  the rest of the game. Duplicate frames are re-blended from the last real frame.
- The overlay is a small file (`PALIMPSEST_OVERLAY`, default `/tmp/palimpsest-overlay`): a
  header and RGBA pixels at native resolution. The header can name a guard rectangle, the
  original text: the core remembers the game's pixels there and hides the overlay once more
  than 2% of them change, which happens when the game moves on to the next line.
  The file also carries boxes of frosted glass that the core
  recomputes from every frame, and a role per pixel; the guard is the original text's own
  ink instead of a rectangle, and the overlay can fade in and out.
- `overlay.py`: writes that file, pixels first and version last.
- Scrolling text: bit 8 of the header's `morph` field says the overlay
  follows its text. Each frame the core finds the shift at which a sample of the original's
  ink (the guard pixels) has its colours from the reference frame, within 64 px when the
  overlay arrives and 4 px of the last shift after, and draws the glass, the pixels and the
  guard moved by it; the overlay goes when no shift holds half the sample (the text is lost)
  or when most of the ink has left the screen. The guard's other check, other text in the
  ink's place, is left to that search for such an overlay: lines come in and leave, and the
  background moves behind the ink (a prologue's white letters over a light map made the
  translation blink). A new overlay of the text followed takes the shift that keeps the lines
  shown where they were (the median of their moves), when the ink holds there within 10% of the
  best shift: a redraw does not move what the player reads. Overlays
  without the bit are drawn as before.
  Bit 16 adds a uint16 plane of line numbers after the rest: each line (its original, glass and
  translation) shows only while its original is wholly on the screen, from frame to frame; with
  morph planes it morphs in from its original when it comes in and melts away as soon as it
  starts to leave. A line keeps its state from one overlay to the next by its number, so a
  redraw of the same text does not morph it in again. A line shown that a redraw leaves out, with a line of
  another number on its original (the server read the line a little off and started a
  translation for it, or a revision numbered its lines anew), is taken over: the new line
  morphs in from the translation shown, not from the original, and the old one does not vanish.
- The server's `--in-frame` mode answers RetroArch at once with no image (only an
  `error` string, which RetroArch logs): any image, even transparent, makes RetroArch use the
  next hotkey press to clear it instead of asking the server. The core's indicator shows it
  working (below), then the translation comes; a press while the frame shows our drawing takes
  it away.
- Two keys are caught by the core for the server: F12 switches automatic
  mode on and off, Shift+F12 translates the screen now. The core counts their presses in a file
  next to the overlay; the server reads it. A third key, Shift+F10 (`PALIMPSEST_KEY_VOICE`),
  switches the voice subtitles on and off, counted after the gamepad's
  button; R3 with Left or Y does the same.
- The indicator (`indicator.h`): a speech bubble while the voice subtitles are on (header bit 31;
  the server's heartbeat is 7 bits now), crossed out for two seconds when they go off. A scroll
  whose heartbeat never moves (the overlay file left by a server that stopped, read by a core
  started later) is greyed out like a server gone, rather than repeating what the file said: a
  quill writing for ever. The core and the server go together: a server from before counts its
  heartbeat on 8 bits, and its top bit would blink the bubble.
- The same file ends with the content's full path as RetroArch gave it: the
  server identifies the game from the dump, whatever its file is called.
- The gamepad (`pad.h`): one button the game does not use (R3 by default)
  for tap, hold, double tap and chords, counted in the same file; F12 takes the same gestures
  (it no longer switches automatic mode by itself: a double tap does). The core pauses the game
  itself, by a chord or when the server asks through `<overlay>-control`.
- The spoken translation (`voice.h`): the server writes the voice next to the
  overlay (`<overlay>-voice`: a header and int16 samples, streamed in); the core mixes it into
  the game's sound, the game lowered under it, and stops it when its overlay leaves the screen.
  Tested on its own by `test_voice.c` (`cc -O1 -Wall -Wextra -o /tmp/test_voice test_voice.c`).
- The help page's icons (`/help`, `palimpsest/indicator.json`) are drawn by `indicator.h` itself:
  `export_icons.py` compiles `indicator_icons.c`, which draws every state frame by frame. Run it
  again after a change to `indicator.h`; `tests/test_pages.py` fails until then.

```sh
clang -O2 -Wall -Wextra -shared -fPIC -o ../data/cores/palimpsest_libretro.dylib palimpsest_core.c
PALIMPSEST_CORE=<path to the real core> RetroArch -L ../data/cores/palimpsest_libretro.dylib <game>
```

RetroArch's "Pause during translation" must be off: the core only draws while the game runs.

`PALIMPSEST_PACING=<file>` logs where the time of each `retro_run` went, and `PALIMPSEST_BARE=1`
hands frames on untouched.

## Loading a game from RetroArch's menu (no environment variable)

Without `PALIMPSEST_CORE` the
wrapper reports the extensions of every installed core, and opens the real core only when the
game arrives (`retro_load_game`), choosing it in this order:

1. `PALIMPSEST_CORE`, as before;
2. `palimpsest-cores.txt` (beside the wrapper, in RetroArch's folder, or `PALIMPSEST_CORES_MAP`):
   lines `ext:chd = mednafen_saturn`, `system:sega_saturn = ...`, `path:Saturn = ...`,
   `name:Tengai = ...`; the first match wins, the core is a name or a library's path;
3. the installed cores whose info file lists the game's extension;
4. for an ambiguous disc (`.cue`, `.iso`...), the system the disc says it is, then the usual core
   of that system (`core_picker.h`, `preferred`). A `.chd` cannot be read: use the file above.

When nothing fits, RetroArch shows "Palimpsest: ..." on screen with what to add. Installed cores
are the `<name>_libretro.<dylib|so|dll>` of the wrapper's folder, `PALIMPSEST_CORES` and RetroArch's
cores folder, with their info file in RetroArch's info folder (`PALIMPSEST_INFO` to move it).

To set up once: build the wrapper, put it in RetroArch's cores folder, and run
`python3 make_info.py` (writes `palimpsest_libretro.info` to RetroArch's info folder; again after
installing a core). Then choose Palimpsest as the core of each playlist ("Set Core Association"),
or in "Load Content". Known limits: arcade zips (RetroArch unpacks them), subsystem content,
hardware-rendered cores; with "sort by core name" on, saves and states go under `Palimpsest/`.

The wrapper's own options (`core_options.h`) are added to the real core's in RetroArch's core
options menu; `wrapper_option_add` in `wrapper_declare_options` declares one.

Tests without RetroArch: `test_picker.c` (which core for which game),
`test_options.c` (the options merge).

## Results

A Super Famicom RPG on bsnes, RetroArch 1.22 with the Mega Bezel shader, 2026-10-28:

- The translation is drawn with the shader's scanlines and curvature, lined up with the game.
- Animated dots (since replaced by the indicator below) show as soon as the hotkey is pressed, then the translation 3 to 5 s later,
  while the game keeps running.
- Pressing the hotkey again on the same screen brings the original back; the guard hides the
  translation when the text box changes.
- Logos, credits and names in Latin letters are left alone: the translator marks them to keep.

## Conclusion

A wrapper core solves the shader problem and gives a place to show progress, with no change
to RetroArch and no cost per frame worth measuring. It also opens the way to the "complete
text" rule, since the core sees every frame. Limits: software-rendered cores only; the player
loads the wrapper instead of the core (a launcher or a core info file can hide that).

## The in-game indicator

`indicator.h`: a small parchment scroll in a corner, our own pixel art at the game's resolution
(12 by 11 pixels, a black outline, a fixed palette), drawn by the core over every frame. It
replaced the white A of automatic mode, its "AUTO ON/OFF" banner, the working dots (two kinds:
the server rewrote the whole overlay four times a second for its own, the core drew the other)
and the server's red band of errors over the game's top rows.

The server only flips bits in the overlay header's last word, in place (`overlay.py`): automatic
mode, working, watching, an event with its count, the error words' language, how many
translations are being asked at once (bits 19-23), and a heartbeat every second. The core plays each event and decides how long it lasts:

| State | Icon | Lasts |
| --- | --- | --- |
| Automatic mode on | the scroll open; unrolled when switched on, rolled up when switched off | while on |
| Text seen, waiting for its end | one dot of ink blinking | while the probe settles |
| Translating | a quill writing two lines, over what is shown | until the result |
| Translations in flight | a drop of ink beside the scroll per translation being asked (amber in a dark rim, on the side away from the screen's edge), up to three; past that a gauge of the same size (14 by 4 pixels), full at 16 | while they are asked |
| Source of the translation | a seal dropped on the page: amber memory (session cache too), green local model, blue API, grey offline | 2 s |
| Nothing found (F10) | the quill taps the blank page, which rolls up | 0.7 s |
| Too many requests | an hourglass (a warning: icon alone) | 2 s |
| API call cap reached | an empty inkwell, in automatic mode too (it said nothing before) | 2 s |
| Server gone | the scroll greys out, three seconds without a heartbeat | until it beats again |
| Error | a red blot and a word in the player's language: NO API KEY, NETWORK, TOO SLOW, SERVER BUSY, FAILED (French, Spanish, German, Italian, Portuguese too; English otherwise) | 4 s |
| Paused, chords | a red ribbon as a bookmark; the ink scraped off before writing again; a red cross for a translation marked bad | for the gamepad's pause and chords (`ind.paused`, `indicator_event`) |

The scroll sits at the top right, or in the first other corner no box of the translation shown
covers. Drawing costs about 0.1 µs a frame (a scratch harness over every state, 256×224). The
design and the inventory it came from were validated by the owner: the states the code has, what
each showed, which the player needs.

## Roadmap

- Done: the indicator above, in the core; the server's notices gone from the in-frame path
  (they stay drawn into RetroArch's image without `--in-frame`, where there is no core). An error
  is no longer cached with the screen in the in-frame path, so F10 again tries again.
- Next: wire the gamepad's pause and chords to `ind.paused` and
  `indicator_event` once both are merged, in place of its placeholder marks; see the scroll live
  on a 160-pixel-wide game and on the PC-98's 640×400.
- Open: the rhythm of a game (`palimpsest/rhythm.py`) only raises the wait up to 0.5 s, so with
  `--stable-seconds` at 1 s it changes nothing; check the owner's saved settings.

## The files over HTTP

With a server address (`PALIMPSEST_SERVER=http://host:4406`, or `server=` in `palimpsest.cfg`; a
token in `PALIMPSEST_TOKEN` or `token=`) the core touches no shared file: `net.h` moves the
overlay, the pause control, the key counts and the frames' ring to and from the server in the
files' own formats. The server may be a container or another machine
(`Dockerfile`, `docker-compose.yml`). Without an address everything works as above. Tests:
`test_net/test_net.py` (a dummy core, once per transport, no RetroArch) and `test_net/play.py`
(a real game through RetroArch).

