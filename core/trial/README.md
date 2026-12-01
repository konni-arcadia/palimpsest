# Trying the wrapper from RetroArch's menu, with the server in Docker

`make_kit.py` builds a separate RetroArch setup (its own config, playlist, cores, saves and
states: the player's RetroArch is not touched) in which the wrapper core is the core of every game
of the playlist, and the server is a container on its own port.

    docker build -t palimpsest-server .            # once, at the repository's root
    python core/trial/make_kit.py KIT --cores CORES --system BIOS --game ROM [--game ROM ...]
    KIT/start-server.sh                            # the server, on port 4408
    KIT/start-retroarch.sh                         # RetroArch on the kit's config, the menu open

In RetroArch: the playlist "Palimpsest" lists the games; a game of another system is loaded the
same way after "Close Content"; Quick Menu, Core Options has "Palimpsest server" (auto, files, the
addresses of `server=` lines in `KIT/system/palimpsest.cfg`). The choice is read when a game is
loaded: change it, then close the content and load the game again. `auto` follows the first
`server=` line (the kit's container), with its `token=`.

## What the trial showed (2026-11-30, the Mac, the server in a container)

- A game loaded from the playlist with no environment variable: the wrapper picks bsnes (SNES), mednafen_pce
  (PC Engine CD, by the disc's signature) and mednafen_saturn (Saturn), and the text is translated through the
  container (French drawn in the frames).
- "Palimpsest server" is in Quick Menu, Core Options, after the real core's own entries. The choice is read when
  a game is loaded. **A value saved with "Save Game Options" lands in `config/<real core>/` but RetroArch reads
  it from `config/Palimpsest/` at the next load** (the core name is the wrapper's before the game is known), so
  it does not come back by itself: copy the file there, or keep the address in `palimpsest.cfg`.
- RetroArch's network commands for the menu: `MENU_B` is OK and `MENU_A` is back (swapped), the menu bar's
  Command > Menu Toggle opens it when the keyboard cannot be sent to a background window.
- With the container stopped, the indicator turns to the grey scroll after three seconds and says the error's word
  ("RÉSEAU" in French) beside it for four seconds.

