# SPDX-License-Identifier: AGPL-3.0-only
"""The launcher's first start writes the player's defaults as saved settings, and never again."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from palimpsest import settings, start


class FirstSettingsTest(unittest.TestCase):
    def test_written_once_then_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s" / "settings.json"
            start.first_settings(["--settings", str(path)])
            self.assertEqual(json.loads(path.read_text()), {"auto": True, "morph": True})
            path.write_text(json.dumps({"auto": False}))
            start.first_settings(["--settings", str(path)])
            self.assertEqual(json.loads(path.read_text()), {"auto": False})

    def test_default_path(self):
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            os.chdir(d)
            try:
                start.first_settings([])
                self.assertTrue(Path("data/settings.json").exists())
            finally:
                os.chdir(here)

    def test_settings_keep_them(self):
        # both are settings the page saves and reads back (load keeps only those)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            path.write_text(json.dumps(start.FIRST_SETTINGS))
            self.assertEqual(settings.load(path), start.FIRST_SETTINGS)


if __name__ == "__main__":
    unittest.main()
