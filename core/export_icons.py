# SPDX-License-Identifier: AGPL-3.0-only
"""The in-game indicator's icons for the player's cheat sheet, from the core's own drawing code.

Usage: python export_icons.py [OUT]   (default: palimpsest/indicator.json)

Compiles indicator_icons.c (which includes indicator.h, the code the wrapper core draws the
indicator with), runs it, and writes each state's frames as JSON: the pixels the indicator
drew, cropped to the state's box, transparent elsewhere, a frame kept once with how many frames
it lasts (at 60 a second). Run it again whenever indicator.h changes; tests/test_pages.py
fails while the file is out of date.

    {"source": "core/indicator.h", "fps": 60,
     "states": {"<id>": {"w": 12, "h": 11, "frames": [{"d": 7, "px": "<base64 RGBA>"}]}}}
"""

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "palimpsest" / "indicator.json"
W, H = 128, 32
UNTOUCHED = (1, 2, 3)


def export():
    """The JSON's data, from the indicator's code as it is now."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "indicator_icons"
        subprocess.run(["clang", "-O1", "-Wall", "-I", str(HERE), "-o", str(exe),
                        str(HERE / "indicator_icons.c")], check=True)
        raw = subprocess.run([str(exe)], check=True, capture_output=True).stdout
    states, at = {}, 0
    while at < len(raw):
        end = raw.index(b"\n", at)
        sid, n = raw[at:end].decode().split()
        at = end + 1
        frames = []
        for _ in range(int(n)):
            rgb = np.frombuffer(raw[at:at + W * H * 3], np.uint8).reshape(H, W, 3)
            at += W * H * 3
            alpha = np.where(np.all(rgb == UNTOUCHED, axis=2), 0, 255).astype(np.uint8)
            frames.append(np.dstack([rgb, alpha]))
        drawn = np.any(np.stack([f[..., 3] for f in frames]) > 0, axis=0)
        ys, xs = np.nonzero(drawn)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        kept = []
        for f in frames:
            px = np.ascontiguousarray(f[y0:y1, x0:x1])
            if kept and kept[-1][1].tobytes() == px.tobytes():
                kept[-1][0] += 1
            else:
                kept.append([1, px])
        states[sid] = {"w": int(x1 - x0), "h": int(y1 - y0),
                       "frames": [{"d": d, "px": base64.b64encode(px.tobytes()).decode()} for d, px in kept]}
    return {"source": "core/indicator.h", "fps": 60, "states": states}


def text(data):
    """One line per state."""
    states = ",\n".join(f" {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in data["states"].items())
    return f'{{"source": {json.dumps(data["source"])}, "fps": {data["fps"]}, "states": {{\n{states}\n}}}}\n'


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    data = export()
    out.write_text(text(data))
    print(f"{out}: {len(data['states'])} states, {sum(len(s['frames']) for s in data['states'].values())} frames")
