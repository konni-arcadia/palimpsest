# SPDX-License-Identifier: AGPL-3.0-only
"""Starts Palimpsest for a player, from the release's launchers (start.command, start.sh,
start.bat): the wrapper core's info file brought up to date in RetroArch's folders when they are
found, then the server with the usual fonts, on this machine only, and its settings page opened.

    python -m palimpsest.start [--no-browser] [server options...]

Any server option given after it replaces the default of the same name. A first start writes
the settings file with the player's defaults (automatic mode, the morph into the translation); the
settings page changes them from then on.
"""

import json
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = "4406"  # the wrapper core's usual address (core/net.h)
F = "fonts/"
DEFAULTS = ["--in-frame", "--port", PORT, "--memory", "data/memory",
            "--font", F + "PressStart2P-Regular.ttf",
            "--ladder", F + "PressStart2P-Regular.ttf:8", F + "ark-pixel-10px-proportional-latin.ttf:10",
            F + "ark-pixel-12px-proportional-latin.ttf:12", F + "Micro5-Regular.ttf:10"]
# What a player has on at first, written to the settings file when there is none yet: saved
# settings, not command-line options, so that the settings page can turn them off for good.
FIRST_SETTINGS = {"auto": True, "morph": True}


def first_settings(args):
    """The settings file written with FIRST_SETTINGS when it does not exist yet (the file
    --settings names, data/settings.json by default)."""
    path = Path(args[args.index("--settings") + 1]) if "--settings" in args[:-1] else Path("data/settings.json")
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(FIRST_SETTINGS, indent=1) + "\n", encoding="utf-8")


def info_file():
    """The wrapper core's info file written again in RetroArch's info folder (core/make_info.py),
    so that RetroArch offers it for the games of every installed core. A RetroArch kept
    elsewhere is said, not an error."""
    r = subprocess.run([sys.executable, str(ROOT / "core" / "make_info.py")], capture_output=True, text=True)
    if r.returncode == 0:
        print(r.stdout.strip(), flush=True)
    else:
        print("RetroArch's folders were not found where they usually are: run core/make_info.py with "
              "--cores and --info (BUILDING.md).", flush=True)


def main():
    os.chdir(ROOT)
    args = sys.argv[1:]
    browser = "--no-browser" not in args
    args = [a for a in args if a != "--no-browser"]
    info_file()
    first_settings(args)
    port = args[args.index("--port") + 1] if "--port" in args[:-1] else PORT
    if browser:
        url = f"http://127.0.0.1:{port}/settings"
        threading.Timer(4.0, webbrowser.open, [url]).start()
    sys.argv = [sys.argv[0]] + DEFAULTS + args
    from palimpsest import server
    server.main()


if __name__ == "__main__":
    main()
