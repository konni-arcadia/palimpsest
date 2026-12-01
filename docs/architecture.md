# Architecture

How a game screen becomes a translated one. The chain is cut into stages; each has a fixed input
and output, so the tool that fills one can change without touching the others.

```mermaid
flowchart TD
    T[1. Trigger] --> R[2. Text ready?]
    R --> F[3. Find the text]
    F --> L[4. Read]
    L --> M[(5. Game memory)]
    M --> X[6. Translate]
    X --> C[7. Check]
    C --> W[8. Erase and write]
    W --> S[9. Show and watch]
    S --> D[10. Take down]
    L -. labels glyphs .-> M
    X -. translations, readings .-> M
    W -. window style .-> M
    M -. windows .-> F
    M -. glyph table .-> L
```

| # | Stage | Input, output | How |
|---|---|---|---|
| 1 | Trigger | the player or the frames, a frame to handle | a tap of F12 or R3, caught by the wrapper core; or the automatic mode, once text appears |
| 2 | Text ready? | frames, go or wait | automatic mode: the screen still for a moment, a box that types out followed as it fills |
| 3 | Find the text | a frame, lines and blocks with their boxes | MeikiOCR's text detection (or DBNet, `--finder dbnet`), lines grouped into blocks, menus into cells |
| 4 | Read | blocks, a reading per line | MeikiOCR, with PaddleOCR (and Apple Vision on a Mac) as second opinions; a game's glyph table once it has learnt the font |
| 5 | Game memory | blocks and readings, what is already known | translations kept per game, keyed on each block's ink: a screen seen again skips reading and the call |
| 6 | Translate | readings, the frame, the session's history, a translation per block | Claude reads the frame with the readings and the last screens and translates every block in one answer; a local model can take blocks the glyph table reads exactly |
| 7 | Check | translations, a fix or a retry | a name spelt otherwise than in the game's glossary corrected in place; with `--shorten`, a translation too long for its box asked again |
| 8 | Erase and write | the frame, blocks, translations, a layer | frosted glass over the original (or LaMa over artwork), the translation written in a pixel font fitted to the box, its layout read from the original |
| 9 | Show and watch | the layer, the frames | the wrapper core blends the layer into each frame before the shaders: live glass, appearing, scrolling text followed, fades and tints |
| 10 | Take down | frames, the player | the original's ink changes or goes, or the player taps again |

## What follows from the cut

- **Finding the text never goes away.** Erasing and writing in place need the blocks' boxes, so
  stage 3 runs locally whatever reads and translates.
- **Something already seen is recognised without reading it.** A pixel font gives the same text
  the same ink in its box over any background, so stage 5 can key a block on its ink, before
  stage 4, and skip both the reading and the call. Anti-aliased fonts of disc-era games need the
  readings as a looser key.
- **The memory is fed by the later stages.** Claude's reading labels the game's glyph table, each
  translation is kept, the writer keeps the style it chose for each window. The chain learns a
  game while it is played.
- **The memory feeds stages 3 and 4 back.** For a new game Claude reads every block; its text
  labels the glyph table and its boxes become the game's windows. On later screens stage 3 looks
  in the known windows first, and stage 4 reads with the table a block whose every glyph it knows
  for sure; the other blocks, and one local block in 20 as an audit, go to Claude. The switch is
  per block and never final: a block with one unknown glyph goes back, and rising disagreement
  sends every block back for a while.
- **Where each stage runs is a second axis:** locally, through the API, or through a Claude
  subscription, independently of the tool that fills it.

## The screen's document (experimental)

Behind `--regions`, stage 3 first works out the screen's structure before any reading: its
windows, rows and cells with their roles, and each window's style (font, line step, padding),
kept per kind of screen in the game's memory (never its text). Stage 8 then writes in the
window's style instead of choosing a font per block. Deciding, for each cell, whether it is text
to translate, text to keep as drawn (a logo, a figure, a name) or not text at all is the part
that is still the hardest.

## Where the time goes

A new screen: about 0.3 s for finding and reading, milliseconds for erasing and writing, and 2 to
4 s for the Claude call, depending on the route (API, fast mode, subscription). A screen from the memory shows at once. The target is under a second
in all, which needs exact local reading (stages 4 and 5) and a faster or streamed stage 6.

## In the code

- `palimpsest/server.py`: stages 1 and 2, the frame cache, the overlay for stage 9, the pages
  (settings, journal, help).
- `palimpsest/pipeline.py`: one method per stage, chained by `Pipeline.run`: `find` and `group`
  (3), `read` (4), `recall` and `remember` (5, with `palimpsest/memory.py`), `translate` (6),
  `check` (7), `prepare` and `write` (8).
- `palimpsest/read/`, `palimpsest/ask/`, `palimpsest/draw/`: the readers, the calls to Claude,
  erasing and writing.
- `palimpsest/journal.py`: a record per screen of what each stage found and decided, shown by the
  server at `/journal`.
- `core/palimpsest_core.c` and `core/frost.h`: stages 9 and 10, inside RetroArch.
