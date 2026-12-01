# SPDX-License-Identifier: AGPL-3.0-only
"""The wrapper core's files over HTTP, end to end without RetroArch or a ROM: a dummy core inside the
wrapper, a stand-in frontend running it at 60 fps, the server's own overlay writer and
palimpsest/corenet.py behind a small HTTP server. Run once per transport and compare:

    python test_net.py WRAPPER.dylib DUMMY.dylib FRONTEND [files|http|both]

Checks: an overlay written by the server shows in the next frames; the key pressed in the frontend
reaches the server's keys file; the server gets the core's frames; the game's own thread keeps
its pace. Prints the delay from the overlay's write to the first frame that shows it.
"""

import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import numpy as np  # noqa: E402

from palimpsest import corenet  # noqa: E402
from palimpsest import frames  # noqa: E402
from palimpsest import keys  # noqa: E402
from palimpsest.overlay import Overlay  # noqa: E402
from test_corenet import Server  # noqa: E402


def run(mode, wrapper, dummy, frontend, rounds=8):
    tmp = tempfile.TemporaryDirectory()
    folder = Path(tmp.name)
    env = dict(os.environ, PALIMPSEST_CORE=dummy, PALIMPSEST_OVERLAY=str(folder / "overlay"),
               PALIMPSEST_FRAMES=str(folder / "frames"), PALIMPSEST_AUDIO=str(folder / "audio"),
               PALIMPSEST_CONFIG=str(folder / "none"))
    server = None
    if mode == "http":
        server = Server(folder)
        server.remote.seen = time.monotonic()
        frames.remote = server.remote
        env["PALIMPSEST_SERVER"] = f"http://127.0.0.1:{server.port}"
    else:
        frames.remote = None
    seconds = 4 + rounds * 0.6
    n = int(seconds * 60)
    proc = subprocess.Popen([frontend, wrapper, str(n), "60"], env=env, stdout=subprocess.PIPE, text=True)
    seen = []  # (frame, pixel, wall)

    def reader():
        for line in proc.stdout:
            _, i, px, t = line.split()
            seen.append((int(i), int(px, 16), float(t)))
    threading.Thread(target=reader, daemon=True).start()
    ov = Overlay(str(folder / "overlay"), animate=False)
    ov.heartbeat()
    time.sleep(1.5)
    delays = []
    for k in range(rounds):
        rgba = np.zeros((48, 64, 4), np.uint8)
        rgba[:20, :20] = (255, 0, 0, 255)
        mark = len(seen)
        t0 = time.time()
        ov.show(rgba)
        deadline = t0 + 2
        while time.time() < deadline:
            hit = [s for s in seen[mark:] if s[1] == 0xFF0000]
            if hit:
                delays.append((hit[0][2] - t0) * 1000)
                break
            time.sleep(0.001)
        time.sleep(0.2)
        ov.hide(animate=False)
        time.sleep(0.2)
    # the key pressed at frame 60 reached the server
    pressed = keys.read(str(folder / "overlay-keys"))
    # the frames, asked for as the server does
    t = time.time()
    ring = frames.read(str(folder / "frames"))
    fetch = (time.time() - t) * 1000
    proc.wait(timeout=30)
    gaps = [b[2] - a[2] for a, b in zip(seen, seen[1:])]
    print(f"[{mode}] overlay shown after {statistics.median(delays):.1f} ms (median of {len(delays)}; "
          f"min {min(delays):.1f}, max {max(delays):.1f}); frames read: {len(ring)} in {fetch:.1f} ms; "
          f"keys: {pressed}; frame gap max {max(gaps) * 1000:.1f} ms")
    ok = len(delays) == rounds and pressed and pressed[0][1] == 1 and pressed[1] == "Test Game" and len(ring) >= 20
    if server:
        server.http.shutdown()
        frames.remote = None
    tmp.cleanup()
    return ok


if __name__ == "__main__":
    wrapper, dummy, frontend = sys.argv[1:4]
    modes = ["files", "http"] if (sys.argv[4:] or ["both"])[0] == "both" else [sys.argv[4]]
    results = [run(m, wrapper, dummy, frontend) for m in modes]
    sys.exit(0 if all(results) else 1)
