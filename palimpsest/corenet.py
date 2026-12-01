# SPDX-License-Identifier: AGPL-3.0-only
"""The wrapper core's six shared files, over HTTP.

The server keeps the files it keeps today (the overlay, `-control`, `-keys`, the frames' ring) and
every other module reads and writes them as before. This module mirrors them to a core that is
not on this machine, in the files' own formats, under `/core/`:

    GET  /core/hello?p=1          protocol number and server name
    GET  /core/poll?...           held up to HOLD seconds, answered as soon as there is news:
                                  the overlay (whole, or its live word), the control block, a
                                  request for frames. The query says what the core holds, so the
                                  server keeps no state per core.
    POST /core/keys               the core's key counts (its `-keys` file, as is)
    POST /core/frames?id=N        the frames asked for: ring size, slot size, count, then each
                                  slot as its index and its bytes
    POST /core/state              the newest frame's number (8 bytes), a few times a second

A poll's answer is a run of sections: kind (1 byte), length (4 bytes, little endian), payload.
Nothing here opens a socket of its own: server.py calls `handle_get` and `handle_post` from its
request handler, after `Access.check`.

`Access` is who may call the server: from where (`local`, `lan`, a list of networks, `any`) and
with which token. A server that listens beyond this machine needs a token.
"""

import hmac
import ipaddress
import os
import secrets
import struct
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROTOCOL = 1
HOLD = 1.0           # seconds a poll waits for news before answering with nothing (the heartbeat)
TICK = 0.003         # seconds between two looks at the files while a poll waits
GONE = 4.0           # seconds without a poll after which no core is taken as connected
FETCH = 1.5          # seconds the server waits for the frames it asked for
OVERLAY_HEAD = struct.Struct("<8sIIIIIIIIfII")  # palimpsest/overlay.py
MORPH_AT = OVERLAY_HEAD.size - 4
CONTROL_SIZE = 32
KEYS_MIN = 1104      # the keys file's magic, counts, game and path: what a server needs of it
KEYS_MAX = 4096
FRAMES_MAX = 128 * 1024 * 1024
HEAD = struct.Struct("<8sII")  # the frames file: magic, ring, slot
SLOT_HEAD = 24                 # a slot's own header: seq, width, height, pitch, format
FULL, LIVE, CONTROL, WANT = 1, 2, 3, 4  # the sections of a poll's answer
DATA = Path(os.environ.get("PALIMPSEST_DATA") or Path(__file__).resolve().parents[1] / "data")
TOKEN_FILE = "token"
PRIVATE = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fc00::/7", "fe80::/10")


def section(kind, payload):
    return struct.pack("<BI", kind, len(payload)) + payload


def networks(spec):
    """The networks `spec` names: `local`, `lan` (this machine and the private ranges, which a
    container's published port arrives from), `any`, or a comma-separated list of addresses and
    networks (`192.168.1.0/24,10.0.0.5`). ValueError for what is none of these."""
    spec = (spec or "local").strip().lower()
    if spec == "any":
        return [ipaddress.ip_network("0.0.0.0/0"), ipaddress.ip_network("::/0")]
    out = [ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("::1/128")]
    if spec == "local":
        return out
    if spec == "lan":
        return out + [ipaddress.ip_network(n) for n in PRIVATE]
    return out + [ipaddress.ip_network(n.strip(), strict=False) for n in spec.split(",") if n.strip()]


def is_loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def token_file():
    return DATA / TOKEN_FILE


def make_token():
    """The server's token for a start that listens beyond this machine: PALIMPSEST_TOKEN, else
    the one kept in the data folder, else a new one kept there (mode 600). Returns (token, new)."""
    token = os.environ.get("PALIMPSEST_TOKEN")
    if token:
        return token, False
    path = token_file()
    try:
        saved = path.read_text().strip()
        if saved:
            return saved, False
    except OSError:
        pass
    token = secrets.token_urlsafe(24)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token, True


class Access:
    """Who may call: `allow` (see `networks`) and `token` (None: none asked for)."""

    COOKIE = "palimpsest_token"

    def __init__(self, allow="local", token=None):
        self.nets, self.token, self.spec = networks(allow), token, allow

    def client_ok(self, ip):
        try:
            addr = ipaddress.ip_address(ip.split("%")[0])
        except ValueError:
            return False
        if addr.version == 6 and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        return any(addr in n for n in self.nets)

    def given(self, handler, query):
        """The token the request carries: bearer header, `token` in the query, or the cookie."""
        auth = handler.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        if query.get("token"):
            return query["token"][0]
        for part in (handler.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == self.COOKIE:
                return v
        return ""

    def check(self, handler):
        """None when the request may go on, else (status, text)."""
        if not self.client_ok(handler.client_address[0]):
            return 403, "this address may not call this server"
        if self.token:
            query = parse_qs(urlparse(handler.path).query)
            if not hmac.compare_digest(self.given(handler, query).encode(), self.token.encode()):
                return 401, "a token is needed"
        return None


class Remote:
    """The mirror of the core's files for a core reached over HTTP."""

    def __init__(self, overlay_path, frames_path, log=print):
        self.overlay = Path(overlay_path)
        self.control = Path(f"{overlay_path}-control")
        self.keys = Path(f"{overlay_path}-keys")
        self.frames = Path(frames_path)
        self.log = log
        self.cv = threading.Condition()
        self.seen = 0.0          # when a poll was last held or answered
        self.want_id = self.done_id = 0
        self.want_n = 0
        self.newest = None       # the core's newest frame number, from its last state
        self.fetch_lock = threading.Lock()
        self.cores = {}          # session id -> when it was last heard
        self.fetches = []        # milliseconds each frames request took, None for one not answered

    def connected(self):
        return time.monotonic() - self.seen < GONE

    # --- the downlink -------------------------------------------------------------------------

    def read_overlay(self, held_version, held_live):
        """The section for the overlay: the whole file when its version is not `held_version`,
        the live word alone when only that is not `held_live`, else None."""
        try:
            with open(self.overlay, "rb") as f:
                head = f.read(OVERLAY_HEAD.size)
                if len(head) < OVERLAY_HEAD.size or head[:8] != b"PLMPSST2":
                    return None
                version = struct.unpack_from("<I", head, 8)[0]
                live = struct.unpack_from("<I", head, MORPH_AT)[0]
                if version != held_version:
                    body = head + f.read()
                    # A rename can fall between the two reads of one file: the file is whole.
                    if struct.unpack_from("<I", body, 8)[0] == version:
                        try:  # how long the overlay waited for the core's poll
                            self.log(f"core: overlay of {len(body)} bytes sent {1000 * (time.time() - os.stat(self.overlay).st_mtime):.0f} ms after it was written")
                        except OSError:
                            pass
                        return section(FULL, body)
                    return None
        except OSError:
            return None
        return section(LIVE, struct.pack("<II", version, live)) if live != held_live else None

    def read_control(self, held):
        try:
            data = self.control.read_bytes()[:CONTROL_SIZE]
        except OSError:
            return None
        return section(CONTROL, data) if len(data) == CONTROL_SIZE and data[:8] == b"PLMPCTL1" and data != held else None

    def poll(self, query):
        """The answer to one poll: held for HOLD seconds at most, the sections of what changed."""
        def num(name):
            try:
                return int(query.get(name, ["0"])[0]) & 0xFFFFFFFF
            except ValueError:
                return 0
        ctl = query.get("ctl", [""])[0]
        try:
            held_ctl = bytes.fromhex(ctl)
        except ValueError:
            held_ctl = b""
        ov, lw, served = num("ov"), num("lw"), num("w")
        sid = query.get("sid", ["?"])[0][:32]
        end = time.monotonic() + HOLD
        while True:
            self.seen = time.monotonic()
            self.cores[sid] = self.seen
            out = b""
            with self.cv:
                if self.want_id > served and self.want_id > self.done_id:
                    out += section(WANT, struct.pack("<II", self.want_id, self.want_n))
            for part in (self.read_overlay(ov, lw), self.read_control(held_ctl)):
                if part:
                    out += part
            if out or time.monotonic() >= end:
                return out
            with self.cv:
                self.cv.wait(TICK)

    # --- the uplink ---------------------------------------------------------------------------

    @staticmethod
    def replace(path, data):
        path = Path(path)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def put_keys(self, body):
        if not KEYS_MIN <= len(body) <= KEYS_MAX or body[:8] != b"PLMPKEY1":
            return False
        self.replace(self.keys, body)
        return True

    def put_frames(self, wid, body):
        """The frames the core sent for request `wid`, as the ring file the server reads."""
        if len(body) < 12:
            return False
        ring, slot, count = struct.unpack_from("<III", body)
        if not (0 < ring <= 256 and SLOT_HEAD < slot <= FRAMES_MAX // ring and count <= ring
                and len(body) == 12 + count * (4 + slot)):
            return False
        out = bytearray(HEAD.size + ring * slot)
        HEAD.pack_into(out, 0, b"PLMPFRM1", ring, slot)
        at = 12
        for _ in range(count):
            index = struct.unpack_from("<I", body, at)[0]
            if index >= ring:
                return False
            to = HEAD.size + index * slot
            out[to:to + slot] = body[at + 4:at + 4 + slot]
            at += 4 + slot
        self.replace(self.frames, bytes(out))
        with self.cv:
            self.done_id = max(self.done_id, wid)
            self.cv.notify_all()
        return True

    def put_state(self, body):
        if len(body) == 8:
            self.newest = struct.unpack("<Q", body)[0] or None
            return True
        return False

    def fetch_frames(self, slots):
        """Ask the core for its newest `slots` frames and wait for them to be in the ring file;
        False when there is no core to ask or it did not answer in time (the file then holds the
        last ones it sent)."""
        if not self.connected():
            return False
        with self.fetch_lock:
            t = time.monotonic()
            with self.cv:
                self.want_id += 1
                wid, self.want_n = self.want_id, slots
                self.cv.notify_all()
                ok = self.cv.wait_for(lambda: self.done_id >= wid, FETCH)
            ms = 1000 * (time.monotonic() - t)
            self.fetches.append(ms if ok else None)
            if len(self.fetches) % 100 == 0:
                done = sorted(f for f in self.fetches[-100:] if f is not None)
                if done:
                    self.log(f"core: last 100 frame requests: median {done[len(done) // 2]:.0f} ms, slowest {done[-1]:.0f} ms")
            if not ok or ms > 300:
                self.log(f"core: {slots} frames {'in %.0f ms' % ms if ok else 'not sent in time'}")
            return ok

    # --- the routes ---------------------------------------------------------------------------

    def handle_get(self, handler, path, query):
        """Answers a GET under /core/; False when it is not one."""
        if path == "/core/hello":
            body = f'{{"protocol": {PROTOCOL}, "server": "palimpsest"}}'.encode()
            p = query.get("p", [str(PROTOCOL)])[0]
            return handler.send(body, "application/json", 200 if p == str(PROTOCOL) else 426) or True
        if path == "/core/poll":
            return handler.send(self.poll(query), "application/octet-stream") or True
        return False

    def handle_post(self, handler, path, query):
        if not path.startswith("/core/"):
            return False
        size = int(handler.headers.get("Content-Length", 0) or 0)
        if size > FRAMES_MAX:
            handler.send(b"too large", "text/plain", 413)
            return True
        body = handler.rfile.read(size)
        if path == "/core/keys":
            ok = self.put_keys(body)
        elif path == "/core/frames":
            try:
                ok = self.put_frames(int(query.get("id", ["0"])[0]), body)
            except ValueError:
                ok = False
        elif path == "/core/state":
            ok = self.put_state(body)
        else:
            handler.send(b"not found", "text/plain", 404)
            return True
        handler.send(b"ok" if ok else b"refused", "text/plain", 200 if ok else 400)
        return True
