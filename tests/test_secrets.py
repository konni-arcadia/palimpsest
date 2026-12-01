# SPDX-License-Identifier: AGPL-3.0-only
"""Keys and tokens set from the settings page: write-only, never sent back or logged, kept in
the env file with its other lines; and the guard that refuses changes from other sites.

Usage: python test_secrets.py  (from palimpsest/, with its requirements installed)

Runs the server's handler on a free port with stand-ins, and a temporary env file
(PALIMPSEST_ENV_FILE): the machine's own .env is never opened.
"""

import contextlib
import http.client
import io
import json
import os
import stat
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="palimpsest-test-"))
os.environ["PALIMPSEST_ENV_FILE"] = str(TMP / ".env")

from palimpsest import secretstore  # noqa: E402
from palimpsest import server  # noqa: E402
from palimpsest import settings  # noqa: E402

KEY = "sk-test-0123456789abcdefWXYZ"  # gitleaks:allow (a made-up key)
TOKEN = "oat-test-token-9876543210qrst"
ORIGINAL = "# machine settings\nROM_ROOT=/somewhere\n\n# local model\nPALIMPSEST_LOCAL_KEY=old-local-key-1234\nexport OTHER=1\n"


class Settings:
    def state(self):
        return {"options": [], "secrets": secretstore.status()}


class Pipeline:
    client = None  # offline: no client is made again
    backend = "api"


class Secrets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for var in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "PALIMPSEST_LOCAL_KEY"):
            os.environ.pop(var, None)
        server.Handler.settings = Settings()
        server.Handler.pipeline = Pipeline()
        server.Handler.log_message = lambda *a: None
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def setUp(self):
        secretstore.env_file().write_text(ORIGINAL, encoding="utf-8")

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port)
        h = {"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json", **(headers or {})}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=h)
            r = c.getresponse()
            data = r.read().decode()
        c.close()
        return r.status, data, out.getvalue()

    def test_set_is_write_only(self):
        status, data, log = self.request("POST", "/settings/secret", {"name": "anthropic", "value": KEY})
        self.assertEqual(status, 200)
        self.assertNotIn(KEY, data)
        self.assertNotIn(KEY, log)
        got = json.loads(data)["secrets"]["anthropic"]
        self.assertEqual((got["set"], got["last4"]), (True, "WXYZ"))
        self.assertEqual(os.environ["ANTHROPIC_API_KEY"], KEY)  # in use at once
        _, state, _ = self.request("GET", "/settings/state.json")
        self.assertNotIn(KEY, state)
        self.assertNotIn(KEY[:-4], state)

    def test_env_file_keeps_its_other_lines(self):
        self.request("POST", "/settings/secret", {"name": "subscription", "value": TOKEN})
        self.request("POST", "/settings/secret", {"name": "local", "value": "new-local-key-5678"})
        text = secretstore.env_file().read_text(encoding="utf-8")
        self.assertEqual(text, ORIGINAL.replace("old-local-key-1234", "new-local-key-5678")
                         + f"CLAUDE_CODE_OAUTH_TOKEN={TOKEN}\n")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(secretstore.env_file().stat().st_mode), 0o600)
        self.request("POST", "/settings/secret", {"name": "subscription", "clear": True})
        text = secretstore.env_file().read_text(encoding="utf-8")
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", text)
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", os.environ)
        self.assertEqual(text, ORIGINAL.replace("old-local-key-1234", "new-local-key-5678"))
        self.assertEqual(sorted(p.name for p in TMP.iterdir()), [".env"])  # no temporary file left

    def test_crlf_duplicates_and_export(self):
        f = Path(tempfile.mkdtemp(prefix="palimpsest-test-")) / ".env"
        f.write_bytes(b"A=1\r\nexport PALIMPSEST_LOCAL_KEY=x\r\n# c\r\nPALIMPSEST_LOCAL_KEY=y\r\n")
        secretstore.write("PALIMPSEST_LOCAL_KEY", "z-new-value", f)
        self.assertEqual(f.read_bytes(), b"A=1\r\nPALIMPSEST_LOCAL_KEY=z-new-value\r\n# c\r\n")
        f.unlink()

    def test_bad_values_and_names(self):
        for value in ("short", "has space inside", "line\nINJECT=1", "with#hash-0123"):
            status, data, _ = self.request("POST", "/settings/secret", {"name": "anthropic", "value": value})
            self.assertEqual(status, 400, value)
        status, _, _ = self.request("POST", "/settings/secret", {"name": "nope", "value": KEY})
        self.assertEqual(status, 400)
        self.assertEqual(secretstore.env_file().read_text(encoding="utf-8"), ORIGINAL)

    def test_short_value_shows_no_characters(self):
        self.request("POST", "/settings/secret", {"name": "local", "value": "abcdefghij"})
        self.assertIsNone(secretstore.status()["local"]["last4"])

    def test_guard_refuses_other_sites(self):
        body = {"name": "anthropic", "value": KEY}
        for headers in ({"Host": f"evil.example:{self.port}"},  # a rebound name
                        {"Host": "127.0.0.1:1"},
                        {"Origin": "http://evil.example"},
                        {"Origin": "null"},
                        {"Origin": f"http://localhost:{self.port}"},  # not the same origin as the Host
                        {"Referer": "http://evil.example/page"}):
            for path in ("/settings/secret", "/settings/set", "/seed/edit", "/"):
                status, data, _ = self.request("POST", path, body, headers)
                self.assertEqual(status, 403, (path, headers))
        self.assertEqual(secretstore.env_file().read_text(encoding="utf-8"), ORIGINAL)
        self.assertNotIn("ANTHROPIC_API_KEY", os.environ)

    def test_guard_lets_this_origin_and_retroarch_through(self):
        status, _, _ = self.request("POST", "/settings/secret", {"name": "local", "value": "kept-local-key-0000"},
                                    {"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200)
        status, _, _ = self.request("POST", "/settings/glossary", {}, {"Host": f"localhost:{self.port}",
                                                                       "Origin": f"http://localhost:{self.port}"})
        self.assertEqual(status, 404)  # past the guard, an unknown route
        status, data, _ = self.request("POST", "/", {})  # RetroArch: no Origin
        self.assertEqual(status, 200)
        self.assertIn("unreadable", data)

    def test_allowed_host(self):
        server.Handler.allow_hosts = ("palimpsest-box",)
        try:
            status, _, _ = self.request("POST", "/settings/glossary", {}, {"Host": f"palimpsest-box:{self.port}"})
            self.assertEqual(status, 404)
        finally:
            server.Handler.allow_hosts = ()

    def test_new_client_with_the_new_key(self):
        made = []
        h = types.SimpleNamespace(pipeline=types.SimpleNamespace(client=object(), backend="api"))
        from palimpsest.ask import common
        real, common.client = common.client, lambda backend=None: made.append(backend) or object()
        try:
            settings.secret_changed(h, "ANTHROPIC_API_KEY")
            settings.secret_changed(h, "CLAUDE_CODE_OAUTH_TOKEN")  # not the backend in use
            settings.secret_changed(h, "PALIMPSEST_LOCAL_KEY")  # read at each request
        finally:
            common.client = real
        self.assertEqual(made, ["api"])


if __name__ == "__main__":
    unittest.main()
