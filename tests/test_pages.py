# SPDX-License-Identifier: AGPL-3.0-only
"""The owner's pages are one app: each loads the shared style and header, the shared files are
served, and the routes the pages no longer use are gone. No model, no game, no API call.

Usage: python test_pages.py  (from palimpsest/, with its requirements installed)

The server's handler runs on a free port with stand-ins for the pipeline, the settings and the
seed page, so only the routing and the pages themselves are tested.
"""

import importlib.util
import json
import re
import shutil
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from palimpsest import server

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "palimpsest"  # the pages
PAGES = {"/": "home.html", "/settings": "settings.html", "/seed": "seed.html", "/journal": "journal.html",
         "/help": "help.html"}


class Journal:
    folder = HERE  # no record is asked for

    def index(self, limit=None):
        return []


class Settings:
    def state(self):
        return {"options": [], "sections": [], "levels": [], "command": "python server.py", "file": "settings.json",
                "calls": 0, "max_calls": 60, "api": False, "tiers": {}, "key": False, "memory": None, "games": []}


class Page:
    def playing(self):
        return None

    def games(self):
        return []

    def state(self, game):
        return {"error": "no seed folder"}


class Pages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.Handler.journal = Journal()
        server.Handler.settings = Settings()
        server.Handler.page = Page()
        server.Handler.log_message = lambda *a: None
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.status, r.headers["Content-Type"], r.read().decode()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_every_page_loads_the_shared_style_and_header(self):
        for path, name in PAGES.items():
            status, kind, body = self.get(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(kind.startswith("text/html"), path)
            self.assertEqual(body, (PKG / name).read_text(encoding="utf-8"), path)
            self.assertIn('<link rel="stylesheet" href="/app.css">', body, path)
            self.assertIn('<script src="/app.js"></script>', body, path)
            self.assertNotIn("<header", body, f"{path} draws a header of its own")
            self.assertNotRegex(body, r":root\s*\{", f"{path} defines colours of its own")

    def test_shared_files_are_served(self):
        status, kind, css = self.get("/app.css")
        self.assertEqual((status, kind.split(";")[0]), (200, "text/css"))
        self.assertIn(':root:not([data-expert="on"]) .expert', css)
        status, kind, js = self.get("/app.js")
        self.assertEqual((status, kind.split(";")[0]), (200, "text/javascript"))
        for href in ("/", "/seed", "/settings", "/help", "/journal"):
            self.assertIn(f'["{href}",', js, f"the navigation leads to {href}")

    def test_indicator_icons_are_served_and_up_to_date(self):
        # The help page's icons are drawn by the core's indicator code (export_icons.py): the
        # file served must be what that code draws now.
        status, kind, body = self.get("/indicator.json")
        self.assertEqual((status, kind.split(";")[0]), (200, "application/json"))
        icons = json.loads(body)["states"]
        help_page = (PKG / "help.html").read_text(encoding="utf-8")
        for sid in re.findall(r'\["(\w+)", "', help_page.split("const STATES")[1].split("];")[0]):
            self.assertIn(sid, icons, f"the help page names {sid}, which the indicator does not draw")
        if shutil.which("clang") is None:
            self.skipTest("no clang to draw the icons again")
        spec = importlib.util.spec_from_file_location("export_icons", HERE.parent / "core" / "export_icons.py")
        export = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(export)
        self.assertEqual(export.text(export.export()), (PKG / "indicator.json").read_text(),
                         "indicator.h changed: run core/export_icons.py")

    def test_helpers_are_not_defined_twice(self):
        # esc, say and post come from app.js; a page defining them again would drift from it.
        for name in PAGES.values():
            text = (PKG / name).read_text(encoding="utf-8")
            for helper in ("esc", "say", "post"):
                self.assertIsNone(re.search(rf"(const|function|let)\s+{helper}\b", text), f"{name} defines {helper}")

    def test_old_routes_are_gone(self):
        # The glossary and layouts are corrected on the seed page (/seed/edit).
        self.assertEqual(self.post("/settings/glossary", {"term": "x", "translation": "y"}), 404)
        self.assertEqual(self.post("/settings/layouts", {"name": "x", "action": "undo"}), 404)


if __name__ == "__main__":
    unittest.main()
