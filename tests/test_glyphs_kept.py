# SPDX-License-Identifier: AGPL-3.0-only
"""A glyph table kept before the product became a package names its classes by the spikes' flat
module names (`simulate`, `glyphs`...): it is read as the package's (local.Unpickler).

    python -m unittest discover -s tests -t tests -p test_glyphs_kept.py   (from the repository's top)
"""

import pickle
import unittest

from palimpsest import local
from palimpsest.glyphs.simulate import BY_LINE, Memory


class OldNames(unittest.TestCase):
    def test_a_table_kept_under_the_old_names_is_read(self):
        state = {"taught": Memory(BY_LINE["forced"], BY_LINE["by_line"]), "since": 3, "pause": 0, "audits": []}
        new = pickle.dumps(state, protocol=0)  # protocol 0 names each class as text: "module\nname"
        self.assertIn(b"palimpsest.glyphs.simulate\n", new)
        old = new.replace(b"palimpsest.glyphs.simulate\n", b"simulate\n").replace(b"palimpsest.glyphs.glyphs\n", b"glyphs\n")
        self.assertNotIn(b"palimpsest.glyphs", old)
        with self.assertRaises(ModuleNotFoundError):
            pickle.loads(old)
        got = local.unpickled(old)
        self.assertIsInstance(got["taught"], Memory)
        self.assertEqual(got["since"], 3)


if __name__ == "__main__":
    unittest.main()
