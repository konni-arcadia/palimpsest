#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write palimpsest_libretro.info, the file RetroArch reads to know which content the wrapper takes.

    python3 make_info.py [--cores DIR]... [--info DIR] [--out DIR]

RetroArch lists the wrapper for a game, and filters its file browser, by the extensions in this
file, so it holds the extensions of every installed core (those with a `<name>_libretro.<ext>` in
the cores folders and an info file in the info folder). Run it again after installing a core.
Defaults: RetroArch's own folders (macOS, Linux, Windows); the file goes to its info folder.
"""
import argparse, os, re, sys

def ra_dir():
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/RetroArch")
    if sys.platform == "win32":
        return os.path.join(os.environ.get("APPDATA", ""), "RetroArch")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "retroarch")

SKIP = ("palimpsest", "crt_bridge", "groovy")  # as the wrapper skips them

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cores", action="append", help="a folder of cores (repeatable)")
    ap.add_argument("--info", help="RetroArch's info folder")
    ap.add_argument("--out", help="where to write (default: the info folder)")
    a = ap.parse_args()
    info = a.info or os.path.join(ra_dir(), "info")
    cores = a.cores or [os.path.join(ra_dir(), "cores")]
    exts, names = [], []
    for d in cores:
        for f in sorted(os.listdir(d)):
            m = re.fullmatch(r"(.+)_libretro\.(dylib|so|dll)", f)
            if not m or m[1].startswith(SKIP) or m[1] in names:
                continue
            try:
                text = open(os.path.join(info, m[1] + "_libretro.info"), encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            e = re.search(r'^supported_extensions\s*=\s*"([^"]*)"', text, re.M)
            if not e:
                continue
            names.append(m[1])
            exts += [x for x in e[1].split("|") if x and x not in exts]
    out = os.path.join(a.out or info, "palimpsest_libretro.info")
    open(out, "w").write(f'''display_name = "Palimpsest (translation overlay, any installed core)"
authors = "Palimpsest"
supported_extensions = "{'|'.join(exts)}"
corename = "Palimpsest"
categories = "Utility"
license = "AGPL-3.0-only"
permissions = ""
display_version = "1"

supports_no_game = "false"
hw_render = "false"
needs_fullpath = "true"
savestate = "true"
core_options = "true"

description = "Runs the real core that fits the game inside, and writes the translation into its frames. Cores found: {', '.join(names)}."
''')
    print(f"{out}: {len(exts)} extensions from {len(names)} cores")

main()
