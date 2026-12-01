# SPDX-License-Identifier: AGPL-3.0-only
"""Starts Palimpsest for a player, from the release's launchers (start.command, start.sh,
start.bat): the wrapper core's info file brought up to date in RetroArch's folders when they are
found, then the server with the usual fonts, on this machine only, and its settings page opened.

    python -m palimpsest.start [--no-browser] [server options...]

Any server option given after it replaces the default of the same name.
"""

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
    port = args[args.index("--port") + 1] if "--port" in args[:-1] else PORT
    if browser:
        url = f"http://127.0.0.1:{port}/settings"
        threading.Timer(4.0, webbrowser.open, [url]).start()
    sys.argv = [sys.argv[0]] + DEFAULTS + args
    from palimpsest import server
    server.main()


if __name__ == "__main__":
    main()
