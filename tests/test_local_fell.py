# SPDX-License-Identifier: AGPL-3.0-only
"""The local model set aside is told once, for the player's indicator (local.Translator.fallen).

    python -m unittest discover -s tests -t tests -p test_local_fell.py   (from the repository's top)
"""

import socket
import unittest

from palimpsest import local


def closed_port():
    """A port on this machine nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Fell(unittest.TestCase):
    def test_an_unreachable_server_is_told_once(self):
        t = local.Translator(f"http://127.0.0.1:{closed_port()}", "English", "")
        self.assertIsNone(t.fallen())
        with self.assertRaises(local.Down):
            t.ask([{"role": "user", "content": "x"}])
        self.assertFalse(t.up())
        self.assertEqual(t.fallen(), "unreachable")
        self.assertIsNone(t.fallen())


if __name__ == "__main__":
    unittest.main()
