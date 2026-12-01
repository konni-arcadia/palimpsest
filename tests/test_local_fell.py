# SPDX-License-Identifier: AGPL-3.0-only
"""The local model set aside is told once, for the player's indicator (local.Translator.fallen).

    python -m unittest discover -s tests -t tests -p test_local_fell.py   (from the repository's top)
"""

import unittest
import urllib.error
from unittest import mock

from palimpsest import local


class Fell(unittest.TestCase):
    def test_an_unreachable_server_is_told_once(self):
        t = local.Translator("http://127.0.0.1:9", "English", "")
        self.assertIsNone(t.fallen())
        refused = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
        with mock.patch("urllib.request.urlopen", side_effect=refused), self.assertRaises(local.Down):
            t.ask([{"role": "user", "content": "x"}])
        self.assertFalse(t.up())
        self.assertEqual(t.fallen(), "unreachable")
        self.assertIsNone(t.fallen())


if __name__ == "__main__":
    unittest.main()
