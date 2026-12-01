# SPDX-License-Identifier: AGPL-3.0-only
"""The core's files over HTTP (corenet.py): a stand-in for the core speaks the protocol to the
module behind a small HTTP server; no model, no RetroArch, a few seconds.

    python -m unittest discover -s tests -t tests -p test_corenet.py   (from the repository's top)
"""

import http.client
import struct
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from palimpsest import corenet
from palimpsest import frames

HEAD = struct.Struct("<8sIIIIIIIIfII")


def overlay_bytes(version, morph=0, extra=b""):
    return HEAD.pack(b"PLMPSST2", version, 0, 0, 0, 0, 0, 0, 0, 0.0, 0, morph) + extra


class Server:
    def __init__(self, folder, access=None):
        self.remote = corenet.Remote(folder / "overlay", folder / "frames")
        remote, outer = self.remote, access

        class H(BaseHTTPRequestHandler):
            def send(self, data, kind, status=200):
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def go(self):
                if outer:
                    why = outer.check(self)
                    if why:
                        if self.command == "POST":
                            self.rfile.read(int(self.headers.get("Content-Length", 0)))
                        return self.send(why[1].encode(), "text/plain", why[0])
                u = urlparse(self.path)
                (remote.handle_get if self.command == "GET" else remote.handle_post)(self, u.path, parse_qs(u.query))

            do_GET = do_POST = go

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        return r.status, r.read()


def sections(data):
    out, at = {}, 0
    while at < len(data):
        kind, n = struct.unpack_from("<BI", data, at)
        out[kind] = data[at + 5:at + 5 + n]
        at += 5 + n
    return out


class Core(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.s = Server(self.folder)

    def tearDown(self):
        self.s.http.shutdown()
        self.s.http.server_close()
        self.tmp.cleanup()

    def test_hello_checks_the_protocol(self):
        self.assertEqual(self.s.call("GET", "/core/hello?p=1")[0], 200)
        self.assertEqual(self.s.call("GET", "/core/hello?p=9")[0], 426)

    def test_the_overlay_comes_whole_then_by_its_live_word(self):
        (self.folder / "overlay").write_bytes(overlay_bytes(7, 0, b"xyz"))
        got = sections(self.s.call("GET", "/core/poll?ov=0&lw=0")[1])
        self.assertEqual(got[corenet.FULL], overlay_bytes(7, 0, b"xyz"))
        # held: nothing new, the poll waits its hold and answers with nothing
        t = time.monotonic()
        self.assertEqual(self.s.call("GET", "/core/poll?ov=7&lw=0")[1], b"")
        self.assertGreaterEqual(time.monotonic() - t, corenet.HOLD * 0.9)
        # the writer flips the live word in place: a short section, no new version
        (self.folder / "overlay").write_bytes(overlay_bytes(7, 0x100, b"xyz"))
        got = sections(self.s.call("GET", "/core/poll?ov=7&lw=0")[1])
        self.assertEqual(struct.unpack("<II", got[corenet.LIVE]), (7, 0x100))
        self.assertNotIn(corenet.FULL, got)

    def test_a_poll_is_answered_when_the_file_changes(self):
        (self.folder / "overlay").write_bytes(overlay_bytes(1))
        threading.Timer(0.2, lambda: (self.folder / "overlay").write_bytes(overlay_bytes(2))).start()
        t = time.monotonic()
        got = sections(self.s.call("GET", "/core/poll?ov=1&lw=0")[1])
        self.assertIn(corenet.FULL, got)
        self.assertLess(time.monotonic() - t, 0.5)

    def test_the_control_block_is_sent_when_it_differs(self):
        block = b"PLMPCTL1" + struct.pack("<6I", 2, 5, 1, 0, 0, 0)
        (self.folder / "overlay-control").write_bytes(block)
        got = sections(self.s.call("GET", "/core/poll?ctl=" + "00" * 32)[1])
        self.assertEqual(got[corenet.CONTROL], block)
        self.assertEqual(self.s.call("GET", "/core/poll?ctl=" + block.hex())[1], b"")

    def test_keys_are_written_as_the_core_made_them(self):
        body = b"PLMPKEY1" + bytes(1136)
        self.assertEqual(self.s.call("POST", "/core/keys", body)[0], 200)
        self.assertEqual((self.folder / "overlay-keys").read_bytes(), body)
        self.assertEqual(self.s.call("POST", "/core/keys", b"junk")[0], 400)

    def test_frames_asked_for_arrive_in_the_ring_file(self):
        frames.remote = self.s.remote
        self.s.remote.seen = time.monotonic()
        slot = corenet.SLOT_HEAD + 8
        out = []

        def core():  # the core: one poll, then the upload it was asked for
            got = sections(self.s.call("GET", "/core/poll?w=0")[1])
            wid, n = struct.unpack("<II", got[corenet.WANT])
            out.append(n)
            body = struct.pack("<III", 4, slot, 2)
            for index, seq in ((1, 9), (3, 10)):
                body += struct.pack("<I", index) + struct.pack("<QIIII", seq, 2, 1, 4, 1)[:corenet.SLOT_HEAD] + bytes(8)
            self.assertEqual(self.s.call("POST", f"/core/frames?id={wid}", body)[0], 200)

        t = threading.Thread(target=core)
        t.start()
        try:
            self.assertTrue(self.s.remote.fetch_frames(5))
        finally:
            t.join()
            frames.remote = None
        self.assertEqual(out, [5])
        data = (self.folder / "frames").read_bytes()
        self.assertEqual(struct.unpack_from("<8sII", data), (b"PLMPFRM1", 4, slot))
        self.assertEqual(struct.unpack_from("<Q", data, 16 + 3 * slot)[0], 10)
        self.assertEqual(struct.unpack_from("<Q", data, 16 + 0 * slot)[0], 0)

    def test_no_core_no_wait(self):
        t = time.monotonic()
        self.assertFalse(self.s.remote.fetch_frames(5))
        self.assertLess(time.monotonic() - t, 0.1)

    def test_a_bad_frames_upload_is_refused(self):
        self.assertEqual(self.s.call("POST", "/core/frames?id=1", struct.pack("<III", 4, 40, 1) + b"short")[0], 400)

    def test_state_gives_the_newest_frame(self):
        self.assertEqual(self.s.call("POST", "/core/state", struct.pack("<Q", 77))[0], 200)
        self.assertEqual(self.s.remote.newest, 77)


class Who(unittest.TestCase):
    def test_networks(self):
        a = corenet.Access("local")
        self.assertTrue(a.client_ok("127.0.0.1") and a.client_ok("::1") and not a.client_ok("192.168.1.5"))
        a = corenet.Access("lan")
        self.assertTrue(a.client_ok("192.168.65.1") and a.client_ok("10.1.2.3") and not a.client_ok("8.8.8.8"))
        a = corenet.Access("192.168.1.0/24, 8.8.8.8")
        self.assertTrue(a.client_ok("192.168.1.77") and a.client_ok("8.8.8.8") and not a.client_ok("192.168.2.1"))
        self.assertTrue(corenet.Access("any").client_ok("8.8.4.4"))
        with self.assertRaises(ValueError):
            corenet.Access("nonsense")

    def test_the_token_is_asked_and_the_address_checked(self):
        tmp = tempfile.TemporaryDirectory()
        s = Server(Path(tmp.name), corenet.Access("local", "s3cret-token"))
        try:
            self.assertEqual(s.call("GET", "/core/hello")[0], 401)
            self.assertEqual(s.call("GET", "/core/hello", headers={"Authorization": "Bearer wrong"})[0], 401)
            self.assertEqual(s.call("GET", "/core/hello", headers={"Authorization": "Bearer s3cret-token"})[0], 200)
            self.assertEqual(s.call("GET", "/core/hello?token=s3cret-token")[0], 200)
            self.assertEqual(s.call("GET", "/core/hello", headers={"Cookie": "palimpsest_token=s3cret-token"})[0], 200)
        finally:
            s.http.shutdown()
            s.http.server_close()
            tmp.cleanup()
        tmp = tempfile.TemporaryDirectory()
        s = Server(Path(tmp.name), corenet.Access("192.168.9.0/24"))  # the test's own address is not in it... but local is
        try:
            self.assertEqual(s.call("GET", "/core/hello")[0], 200)  # loopback is always allowed
        finally:
            s.http.shutdown()
            s.http.server_close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
