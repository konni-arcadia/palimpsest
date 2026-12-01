#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""A separate RetroArch setup for trying the wrapper core from the menu, with the server anywhere,
touching nothing of the player's own RetroArch (its config, playlists, cores or states).

    python make_kit.py KIT_DIR --cores DIR --system DIR --game PATH [--game PATH ...] [--server URL]

Makes in KIT_DIR: cores/ (the wrapper built from this checkout, the real cores copied), info/,
system/ (links to the BIOS folder, plus palimpsest.cfg with the server's address and a token),
playlists/Palimpsest.lpl (the games, each launched through the wrapper), retroarch.cfg (a complete
config of its own: every folder is in KIT_DIR, nothing is saved on exit), token, start-server.sh
(the server in Docker on its own port) and start-retroarch.sh (RetroArch on that config, menu open).
"""

import argparse
import json
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RA = Path.home() / "Library/Application Support/RetroArch" if sys.platform == "darwin" else Path.home() / ".config/retroarch"
CORES = ("bsnes", "mednafen_pce", "mednafen_pce_fast", "mednafen_saturn", "mednafen_psx", "swanstation", "gambatte", "genesis_plus_gx")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kit")
    p.add_argument("--cores", required=True, help="folder with the real cores (<name>_libretro.dylib)")
    p.add_argument("--system", required=True, help="the BIOS folder to link into the kit's system folder")
    p.add_argument("--game", action="append", default=[], help="a game's file (.sfc, .cue...), repeatable")
    p.add_argument("--server", default="http://127.0.0.1:4408")
    p.add_argument("--server-env-file", help="the environment file the server's container reads (the API key); "
                   "handed to docker, never read here; the main checkout's by default")
    p.add_argument("--retroarch", default="/Applications/RetroArch.app/Contents/MacOS/RetroArch")
    a = p.parse_args()
    kit = Path(a.kit).resolve()
    for d in ("cores", "info", "system", "playlists", "saves", "states", "run", "config"):
        (kit / d).mkdir(parents=True, exist_ok=True)
    # The wrapper from this checkout, the real cores beside it.
    ext = "dylib" if sys.platform == "darwin" else "so"
    subprocess.run(["clang", "-O2", "-shared", "-fPIC", "-I", str(HERE.parent),
                    "-o", str(kit / "cores" / f"palimpsest_libretro.{ext}"), str(HERE.parent / "palimpsest_core.c")], check=True)
    for name in CORES:
        src = Path(a.cores) / f"{name}_libretro.{ext}"
        if src.exists():
            shutil.copy2(src, kit / "cores" / src.name)
            info = RA / "info" / f"{name}_libretro.info"
            if info.exists():
                shutil.copy2(info, kit / "info" / info.name)
    subprocess.run([sys.executable, str(HERE.parent / "make_info.py"), "--cores", str(kit / "cores"),
                    "--info", str(kit / "info"), "--out", str(kit / "info")], check=True)
    # The BIOS folder, linked file by file, with the wrapper's configuration beside it.
    for f in Path(a.system).iterdir():
        link = kit / "system" / f.name
        if not link.exists():
            link.symlink_to(f)
    token = kit / "token"
    if not token.exists():
        token.write_text("trial-" + secrets.token_urlsafe(18) + "\n")
        token.chmod(0o600)
    (kit / "system" / "palimpsest.cfg").write_text(
        f"# the wrapper core's settings (core/net.h)\nserver={a.server}\ntoken={token.read_text().strip()}\n")
    # Playlist: each game through the wrapper.
    wrapper = str(kit / "cores" / f"palimpsest_libretro.{ext}")
    items = [{"path": str(Path(g).resolve()), "label": Path(g).stem, "core_path": wrapper, "core_name": "Palimpsest",
              "crc32": "00000000|crc", "db_name": "Palimpsest.lpl"} for g in a.game]
    (kit / "playlists" / "Palimpsest.lpl").write_text(json.dumps(
        {"version": "1.5", "default_core_path": "", "default_core_name": "", "label_display_mode": 0, "right_thumbnail_mode": 0,
         "left_thumbnail_mode": 0, "sort_mode": 0, "items": items}, indent=2))
    start = Path(a.game[0]).resolve().parent if a.game else kit
    cfg = {
        "config_save_on_exit": "false", "ai_service_enable": "false", "pause_nonactive": "false",
        "libretro_directory": kit / "cores", "libretro_info_path": kit / "info", "system_directory": kit / "system",
        "playlist_directory": kit / "playlists", "savefile_directory": kit / "saves", "savestate_directory": kit / "states",
        "rgui_config_directory": kit / "config", "assets_directory": RA / "assets", "joypad_autoconfig_dir": RA / "autoconfig",
        "content_directory": start, "rgui_browser_directory": start,
        "video_fullscreen": "false", "savestate_auto_save": "false", "savestate_auto_load": "false",
        "network_cmd_enable": "true", "network_cmd_port": "55359", "network_remote_enable": "true", "network_remote_enable_user_p1": "true", "network_remote_base_port": "55400", "history_list_enable": "false",
        "sort_savefiles_by_content_enable": "false", "sort_savestates_by_content_enable": "false",
        "sort_savefiles_enable": "false", "sort_savestates_enable": "false",
    }
    (kit / "retroarch.cfg").write_text("".join(f'{k} = "{v}"\n' for k, v in cfg.items()))
    port = a.server.rsplit(":", 1)[-1]
    main_checkout = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=HERE,
                                        capture_output=True, text=True, check=True).stdout.strip()).parent
    given = Path(a.server_env_file) if a.server_env_file else main_checkout / (chr(46) + "env")
    envfile = f"--env-file '{given}' " if given.exists() else ""
    (kit / "start-server.sh").write_text(f"""#!/bin/sh
# The server in Docker on port {port} (not the live server's 4406), with this kit's token.
# What it learns stays in the volume palimpsest-trial-data. Build the image first, once:
#   docker build -t palimpsest-server <the repository>
docker rm -f palimpsest-trial >/dev/null 2>&1
docker run -d --name palimpsest-trial -p 127.0.0.1:{port}:{port} -e PALIMPSEST_PORT={port} \\
  -e PALIMPSEST_TOKEN="$(cat '{token}')" {envfile}-v palimpsest-trial-data:/app/data palimpsest-server --auto --morph --max-calls 60 --no-names-search --no-disc-names
echo "server on http://127.0.0.1:{port}/ ; its logs: docker logs -f palimpsest-trial"
""")
    (kit / "start-retroarch.sh").write_text(f"""#!/bin/sh
# RetroArch on this kit's own config, the menu open; the player's RetroArch is not touched.
pgrep -x RetroArch >/dev/null && {{ echo "RetroArch is already running: close it first"; exit 1; }}
cd '{kit}'
PALIMPSEST_OVERLAY='{kit}/run/overlay' exec '{a.retroarch}' --config '{kit}/retroarch.cfg' --verbose
""")
    for s in ("start-server.sh", "start-retroarch.sh"):
        (kit / s).chmod(0o755)
    print(f"kit ready in {kit}")


if __name__ == "__main__":
    main()
