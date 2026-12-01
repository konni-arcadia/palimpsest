# Building Palimpsest from source

For developers. Players take a release instead: see the [README](README.md).

## The server

Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository's top:

```sh
uv sync --locked
uv run python -m palimpsest.start            # what the release's launchers run
uv run python -m palimpsest.server --help    # every option
uv run python -m unittest discover -s tests -t tests
```

`palimpsest.start` writes the wrapper core's info file, then starts the server with the usual
fonts on port 4406 and opens its settings page; options given after it replace its defaults.
`uv.lock` pins every library at the version the tests and benches were measured with, for macOS
(Apple Silicon), Linux (x86-64) and Windows (x86-64).

In a container: `docker compose up -d --build` (`docker-compose.yml` says what it takes).

## The wrapper core

One C file, `core/palimpsest_core.c`, no dependency:

```sh
cd core
clang -O2 -shared -fPIC -o palimpsest_libretro.dylib palimpsest_core.c                    # macOS
gcc -O2 -shared -fPIC -o palimpsest_libretro.so palimpsest_core.c                         # Linux
x86_64-w64-mingw32-gcc -O2 -shared -o palimpsest_libretro.dll palimpsest_core.c -lws2_32   # Windows
```

Put the built file in RetroArch's cores folder, then write its info file:

```sh
python3 core/make_info.py [--cores DIR] [--info DIR]
```

It lists the extensions of every installed core, so RetroArch offers the wrapper for all their
games; run it again after installing a core (the launchers do it at each start). Without
arguments it uses RetroArch's usual folders on each system.

How the core works, its files and its tests: [`core/README.md`](core/README.md).
