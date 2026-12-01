# SPDX-License-Identifier: AGPL-3.0-only
"""The in-game keys the wrapper core (core/palimpsest_core.c) catches, and RetroArch's
network commands.

The core counts the presses of each key in a small file next to the overlay (the overlay's path
with "-keys" after it): a header, a count per key, the game's file name, then the content's full
path (`content`, for identity.py), then the counts of the gamepad's gestures and chords
(TAP and the others below; a double tap counts as AUTO). `watch` reads it
POLL times a second and calls back on each new press. `command` sends RetroArch one of its network
commands (`network_cmd_enable`, on UDP).
"""

import socket
import struct
import threading
import time
import traceback

HEADER = struct.Struct("<8s2I64s")  # magic, presses of each key, game
PATH = struct.Struct("<1024s")      # after the header: the content's path (cores built before have none)
MORE = struct.Struct("<8I")         # after the path: the gamepad's counts (cores built before have none)
AUTO, TRANSLATE = 0, 1              # the keys, in the order of their counts
# The gamepad's (and the gesture key's): tap on nothing shown, tap on a translation, the chords,
# a tap that resumed a paused game, and the chords kept for later actions.
TAP, HIDE, RETRANSLATE, BAD, PAUSE, RESUME, LEFT, RIGHT = range(2, 10)
BUTTON = struct.Struct("<I")        # after those: the gamepad's Palimpsest button, bits of RetroPad ids
VOICE_KEY = struct.Struct("<I")     # after it: the presses of the voice subtitles' key (cores built before have none)
VOICE = 10                          # that key, in the order of the counts
PAD_IDS = ("B", "Y", "Select", "Start", "Up", "Down", "Left", "Right", "A", "X", "L", "R", "L2", "R2", "L3", "R3")
NAMES = ("auto", "translate", "tap", "hide", "retranslate", "bad", "pause", "resume", "left", "right", "voice")
POLL = 0.02                         # seconds between two reads of the file (a tap waits for it)


def read(path):
    """(presses of each key, game) from the file, or None without one: the two keys' counts, then
    the gamepad's when the core writes them."""
    try:
        with open(path, "rb") as f:
            buf = f.read(HEADER.size + PATH.size + MORE.size + BUTTON.size + VOICE_KEY.size)
    except OSError:
        return None
    if len(buf) < HEADER.size:
        return None
    magic, auto, translate, game = HEADER.unpack_from(buf)
    if magic != b"PLMPKEY1":
        return None
    more = MORE.unpack_from(buf, HEADER.size + PATH.size) if len(buf) >= HEADER.size + PATH.size + MORE.size else ()
    at = HEADER.size + PATH.size + MORE.size + BUTTON.size
    if more and len(buf) >= at + VOICE_KEY.size:
        more += VOICE_KEY.unpack_from(buf, at)
    return (auto, translate) + more, game.split(b"\0", 1)[0].decode("utf-8", "replace")


def content(path):
    """The content's full path as RetroArch gave the core, or None (no file, or a core built
    before it was written)."""
    try:
        with open(path, "rb") as f:
            buf = f.read(HEADER.size + PATH.size)
    except OSError:
        return None
    if len(buf) < HEADER.size + PATH.size or buf[:8] != b"PLMPKEY1":
        return None
    return PATH.unpack_from(buf, HEADER.size)[0].split(b"\0", 1)[0].decode("utf-8", "replace") or None


def button(path):
    """The gamepad button the wrapper core chose for the game ("R3", "Select+R3", "none"), or
    None (no file, a core built before, or no game loaded yet)."""
    at = HEADER.size + PATH.size + MORE.size
    try:
        with open(path, "rb") as f:
            buf = f.read(at + BUTTON.size)
    except OSError:
        return None
    if len(buf) < at + BUTTON.size or buf[:8] != b"PLMPKEY1":
        return None
    bits = BUTTON.unpack_from(buf, at)[0]
    if not bits & 0x80000000:
        return None
    return "+".join(n for i, n in enumerate(PAD_IDS) if bits >> i & 1) or "none"


def watch(path, pressed):
    """Calls `pressed(key, game, count)` on its own thread for each press made from now on
    (`count`: the key's count with that press). Presses made before the server started are not
    taken; nor are counts that went back (a new file)."""
    def run():
        seen = read(path)
        last = seen[0] if seen else None
        while True:
            time.sleep(POLL)
            now = read(path)
            if now is None:
                continue
            counts, game = now
            if last is not None:
                for key, (a, b) in enumerate(zip(last, counts)):
                    for n in range(max(a, b - 4), b):  # a burst of presses is a few, at most
                        try:
                            pressed(key, game, n + 1)
                        except Exception:  # the next press must still be taken
                            traceback.print_exc()
            last = counts
    threading.Thread(target=run, daemon=True).start()


def command(address, text):
    """Sends RetroArch the network command `text` at `address` ("host:port"). It answers nothing."""
    host, _, port = address.rpartition(":")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(text.encode(), (host or "127.0.0.1", int(port)))
