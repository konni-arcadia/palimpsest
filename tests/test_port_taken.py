# SPDX-License-Identifier: AGPL-3.0-only
"""A second server on a port already taken stops at once, before it touches anything else."""

import io
import unittest
from contextlib import redirect_stdout

from palimpsest import server


class PortTaken(unittest.TestCase):
    def test_second_server_stops(self):
        first = server.listen("127.0.0.1", 0)
        try:
            port = first.server_address[1]
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit) as stop:
                server.listen("127.0.0.1", port)
            self.assertEqual(stop.exception.code, 1)
            self.assertIn(f"Port {port} is taken", out.getvalue())
        finally:
            first.server_close()

    def test_free_port_is_taken(self):
        s = server.listen("127.0.0.1", 0)
        try:
            self.assertGreater(s.server_address[1], 0)
        finally:
            s.server_close()


if __name__ == "__main__":
    unittest.main()
