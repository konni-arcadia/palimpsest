# Palimpsest

Translates Japanese retro games **inside the game's own picture**: the original text is erased
and the translation is written in its place, in a pixel font sized to the game's box, while you
play. It goes in **under the shader**: drawn into the frame before RetroArch's shaders, so a CRT
shader's scanlines, glow and blur fall on the translation like on the rest of the game. It looks
as if it had always been there.

A palimpsest is a manuscript whose text was scraped off and written over. Palimpsest does that to
a game screen, with the context of your whole play session: the characters' names, who speaks to
whom, what was said on the screens before.

**[Watch the demo (1 min 35)](https://youtu.be/KXlJoQmC850)**: four games, six languages at once, under a CRT shader.

> **Status: pre-release.** Used daily by its author, tested on few setups: expect rough edges in
> the installation, and please report what breaks.

## How it works

Two pieces work together:

- **The wrapper core**, a libretro core for RetroArch (`core/`). You load your games with it as
  usual; it loads the game's real core inside and blends the translation into each frame *before*
  RetroArch's shaders, so a CRT shader still applies to the translated text. It also draws a small
  indicator in a corner (working, done, errors) and catches the translation keys.
- **The server** (`palimpsest/`, Python). When asked, it finds the text on the screen, reads it,
  asks Claude for a translation with the session's history and the game's glossary, then sends
  back what to erase and what to write.

What it remembers:

- Every translated screen is kept in a **memory per game**. A screen seen again is drawn from the
  memory at once, with no call.
- The characters' names and the game's own terms are kept in a **glossary**, so they stay the
  same from one screen to the next.
- Scrolling text is followed line by line; a dialogue box that types out is translated as it
  fills.

Japanese in, 70-odd languages out (English, French, Spanish, German... and scripts such as
Chinese, Korean, Arabic or Thai). The indicator's words follow the language you translate into.

## Install

You need [RetroArch](https://www.retroarch.com/) with the cores for your games, and access to
Claude: an [Anthropic API key](https://console.anthropic.com/) (paid per screen) or a Claude
subscription through Claude Code. Claude is required: a local model can take part of the screens
(see Optional below), not all of them. Systems: macOS on Apple Silicon, Windows and Linux on x86-64.

**1. Download** the release for your system from the
[Releases](../../releases) page and unzip it anywhere. On macOS, the release is not signed:
macOS may refuse to open the launcher and RetroArch may refuse to load the wrapper core, because
they come from the internet. Clear that mark once, in Terminal, on the unzipped folder:

```sh
xattr -dr com.apple.quarantine <the unzipped folder>
```

**2. Put the wrapper core in RetroArch.** Copy `palimpsest_libretro.dylib` (macOS),
`palimpsest_libretro.dll` (Windows) or `palimpsest_libretro.so` (Linux) from the release's `core`
folder into RetroArch's cores folder (RetroArch shows where in Settings, Directory, Cores).

**3. Start Palimpsest.** Double-click `start.command` (macOS), `start.bat` (Windows), or run
`./start.sh` (Linux). Keep its window open while you play.

- The first start installs what it needs ([uv](https://docs.astral.sh/uv/), then Python and the
  libraries, inside the release's folder): a few minutes, about 300 MB. The next starts take
  seconds.
- It opens the settings page in your browser (`http://127.0.0.1:4406/settings`): set your API key
  or choose the subscription, and the language to translate into.

**4. Play.** In RetroArch, load a game with the core "Palimpsest": it runs the game's real core
inside by itself.

- **F12** (or **R3** on a gamepad): tap to translate the screen, tap again to take the
  translation away; hold to see the original; double tap to switch the automatic mode on or off
  (every new text translated as it appears). Automatic mode is on at first, and the original
  text morphs into its translation; both can be turned off on the settings page.
- The scroll in a corner of the game says what Palimpsest is doing: writing, done, or an error
  in a word.
- The journal (`http://127.0.0.1:4406/journal`) shows every screen: what was read, what was
  asked, what it cost.

### With Docker instead

If you already use Docker, the server can run in a container (step 3). Each release publishes
its image, `ghcr.io/konni-arcadia/palimpsest` (Intel and ARM). From the release's folder:

```sh
docker compose up -d                                 # pulls the image (add --build to build it here)
docker compose exec server cat /app/data/token      # the token the core needs
```

`PALIMPSEST_VERSION=0.1.1` in `.env` pins a version; without it, the latest is used.

Then write a file `palimpsest.cfg` in RetroArch's system folder with two lines,
`server=http://127.0.0.1:4406` and `token=<the token>`, and run `python3 core/make_info.py` once
(and again after installing a core) so that RetroArch offers the wrapper for your games.

### The server on another machine

By default the server only answers the machine it runs on. To play on one machine and run the
server on another (a more powerful one, say), start it open to your private network:

- from the release: `start.sh --host 0.0.0.0 --allow lan` (or the same after `start.bat`);
- with Docker: `PALIMPSEST_BIND=0.0.0.0` in `.env`, then `docker compose up -d`.

The server then asks every call for a token: it makes one at its first start and keeps it in
`data/token` (in the container, `/app/data/token`). On the machine you play on, write
`server=http://<the server's address>:4406` and `token=<the token>` in `palimpsest.cfg` in
RetroArch's system folder. Never open the port to the internet.

From source, and how to build the wrapper core: [`BUILDING.md`](BUILDING.md).

## Optional

Each of these runs on a machine of yours with a GPU. Palimpsest does not ship or host them; each
page explains how to set one up:

- [A local translation model](docs/recipes/local-model.md): some screens translated with no API
  call.
- [Subtitles for voices](docs/recipes/voice-subtitles.md): spoken lines transcribed, translated
  and shown at the bottom of the screen.
- [Spoken translation](docs/recipes/spoken-translation.md): the translation read aloud (early).

## Known limitations

- Japanese only, as the source language.
- A new screen takes a few seconds, depending on how you reach the model (about 2 to 4 s through
  the API or a subscription); screens from the memory show at once.
- Software-rendered cores only. A core drawing with the GPU (OpenGL or Vulkan; often an option
  in the core's settings) still runs inside the wrapper, but its picture is passed on untouched:
  nothing is translated. Pick its software renderer where it has one.
- Text drawn over artwork, very small fonts and compressed video (CD-era intros) are read less
  well.
- A screen goes to the cloud: see below.

## Privacy

Each screen that is not in the memory is sent to Anthropic as an image, with the recent text of
your session, to be read and translated; the game's title may be sent too, to look up its
established names. Nothing goes anywhere else. The server listens on
your machine only unless you open it (see "The server on another machine"); open to the network,
it asks every call for a token. The Docker container always asks for one.

## Not affiliated

Palimpsest is not affiliated with, endorsed by or connected to any game publisher, console maker,
the RetroArch / libretro project, or Anthropic. Game names belong to their owners. No game, ROM
or game text is part of this repository.

## AI

This project is built with the help of AI tools, and it uses Claude to translate.

## License

GNU Affero General Public License v3.0 only (`LICENSE`; SPDX `AGPL-3.0-only`). Third-party libraries, fonts and models keep
their own licenses: see [`docs/third-party-licenses.md`](docs/third-party-licenses.md).
