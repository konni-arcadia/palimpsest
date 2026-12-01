# SPDX-License-Identifier: AGPL-3.0-only
"""One game through RetroArch and the wrapper core with the server somewhere else: the core talks
to PALIMPSEST_SERVER (a container, another machine) or, with `--files`, to a server of this machine
by the shared files. A stand-in for a player: it presses the game's A button now and then (the
network gamepad), and reads the delays from the server's own journal afterwards.

    python play.py --retroarch APP --wrapper CORE.dylib --inner INNER.dylib --rom ROM \
        --run RUN_DIR [--server http://127.0.0.1:4418 --token FILE | --files] [--seconds 120]

RetroArch's own configuration is never written (`config_save_on_exit` off, an appended config);
sound is muted; its network gamepad and commands use ports of their own. The server is started
by the caller: this script only plays.
"""

import argparse
import os
import socket
import struct
import subprocess
import time
from pathlib import Path

REMOTE = struct.Struct("<iiiiHxx")  # RetroArch's remote_message: port, device, index, id, state
JOYPAD = {"b": 0, "y": 1, "select": 2, "start": 3, "a": 8}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retroarch", default="/Applications/RetroArch.app/Contents/MacOS/RetroArch")
    p.add_argument("--wrapper", required=True)
    p.add_argument("--inner", required=True)
    p.add_argument("--rom", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--server", help="http://host:port of the server the core talks to (over HTTP)")
    p.add_argument("--token", help="a file with the server's token")
    p.add_argument("--files", action="store_true", help="the shared files, with a server on this machine")
    p.add_argument("--overlay", default="/tmp/palimpsest-overlay-nettest")
    p.add_argument("--system", help="RetroArch's system folder (BIOS)")
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--press-every", type=float, default=6.0)
    p.add_argument("--remote-port", type=int, default=55410)
    a = p.parse_args()
    run = Path(a.run)
    for d in ("states", "saves"):
        (run / d).mkdir(parents=True, exist_ok=True)
    cfg = run / "ra-append.cfg"
    cfg.write_text("\n".join([
        'config_save_on_exit = "false"', 'ai_service_enable = "false"', 'pause_nonactive = "false"',
        'audio_mute_enable = "true"', 'network_remote_enable = "true"', 'network_remote_enable_user_p1 = "true"',
        f'network_remote_base_port = "{a.remote_port}"', 'network_cmd_enable = "false"',
        f'savestate_directory = "{run / "states"}"', f'savefile_directory = "{run / "saves"}"',
        'savestate_auto_save = "false"', 'savestate_auto_load = "false"'] +
        ([f'system_directory = "{a.system}"'] if a.system else [])) + "\n")
    env = dict(os.environ, PALIMPSEST_CORE=a.inner, PALIMPSEST_OVERLAY=a.overlay,
               PALIMPSEST_FRAMES=a.overlay + "-frames", PALIMPSEST_AUDIO=a.overlay + "-audio",
               PALIMPSEST_CONFIG=str(run / "none"), OMP_NUM_THREADS="2")
    if a.server:
        env["PALIMPSEST_SERVER"] = a.server
        if a.token:
            env["PALIMPSEST_TOKEN"] = Path(a.token).read_text().strip()
    log = open(run / "ra.log", "w")
    ra = subprocess.Popen(["nice", "-n", "19", a.retroarch, "--verbose", "--appendconfig", str(cfg), "-L", a.wrapper, a.rom],
                          env=env, stdout=log, stderr=subprocess.STDOUT)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    start = time.time()
    try:
        while time.time() - start < a.seconds and ra.poll() is None:
            time.sleep(a.press_every)
            for on in (1, 0):  # a press of A
                sock.sendto(REMOTE.pack(0, 1, 0, JOYPAD["a"], on), ("127.0.0.1", a.remote_port))
                time.sleep(0.15)
    finally:
        ra.terminate()
        try:
            ra.wait(10)
        except subprocess.TimeoutExpired:
            ra.kill()
    print(f"played {time.time() - start:.0f} s; RetroArch's log: {run / 'ra.log'}")


if __name__ == "__main__":
    main()
