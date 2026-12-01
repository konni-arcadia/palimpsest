# SPDX-License-Identifier: AGPL-3.0-only
"""The run record: a record comes back as written, two checkouts are told apart, uncommitted
changes are caught, and the comparison names a planted difference.

Run: python -m unittest discover -s tests -t tests -p test_runrecord.py   (from the repository's top)
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from palimpsest import runrecord


def git(folder, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                    *args], cwd=folder, check=True, capture_output=True)


class Checkouts(unittest.TestCase):
    """A repository with one commit and a linked worktree one commit ahead."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name).resolve()
        self.runs, self.main, self.other = base / "runs", base / "main", base / "other"
        self.main.mkdir()
        git(self.main, "init", "-q", "-b", "main")
        (self.main / "code.py").write_text("a = 1\n")
        git(self.main, "add", "code.py")
        git(self.main, "commit", "-q", "-m", "one")
        git(self.main, "worktree", "add", "-q", "-b", "side", str(self.other))
        (self.other / "code.py").write_text("a = 2\n")
        git(self.other, "commit", "-q", "-am", "two")

    def tearDown(self):
        self.tmp.cleanup()

    def run_in(self, checkout, **fields):
        fields.setdefault("tools", {"python": "3"})
        with runrecord.start("bench", root=self.runs, here=checkout, **fields) as run:
            pass
        return runrecord.find(run.id, self.runs)

    def test_round_trip(self):
        with runrecord.start("bench", root=self.runs, here=self.main, what={"cases": ["a-case"], "size": "light"},
                             settings={"taller": True}, seeds={"a-case": {"state": "frozen copy", "sha256": "ab" * 32}},
                             tools={"python": "3"}) as run:
            run.reading(0.4)
            run.reading(0.2)
            run.reading(0.9)
            (run.folder / "table.md").write_text("a table\n")
            run.set(results=["table.md"], outcome="worse")
        on_disk = json.loads((self.runs / run.id / "manifest.json").read_text())
        self.assertEqual(on_disk, runrecord.find(run.id[-4:], self.runs))
        self.assertEqual(on_disk, runrecord.find("last", self.runs))
        self.assertEqual(on_disk["outcome"], "worse")
        self.assertEqual(on_disk["reading"], {"median_ms": 400.0, "p90_ms": 900.0, "screens": 3})
        self.assertEqual(on_disk["what"], {"cases": ["a-case"], "size": "light"})
        self.assertEqual(on_disk["settings"], {"taller": True})
        self.assertEqual(on_disk["code"]["branch"], "main")
        self.assertFalse(on_disk["code"]["dirty"])
        self.assertIsNotNone(on_disk["end"])
        self.assertIsNotNone(on_disk["machine"]["load_end"])
        self.assertFalse((self.runs / run.id / "diff.patch").exists())
        self.assertRegex(run.id, r"^\d{8}-\d{6}-[a-z0-9-]+-[0-9a-f]{4}$")

    def test_two_worktrees_differ_where_expected(self):
        a, b = self.run_in(self.main), self.run_in(self.other)
        self.assertNotEqual(a["id"], b["id"])
        diff = runrecord.differences(a, b)
        self.assertEqual(set(diff) - {"Load and reading time"}, {"Code"})
        names = {k for k, _, _ in diff["Code"]}
        self.assertEqual(names, {"code.commit", "code.branch", "code.checkout", "code.path", "code.worktree"})
        text = runrecord.why(a, b)
        self.assertIn(f"code.commit: {a['code']['commit']}  ->  {b['code']['commit']}", text)
        self.assertIn("code.checkout: main  ->  other", text)
        self.assertIn("Comparable: only the code differs.", text)

    def test_dirty_tree_is_caught(self):
        clean = self.run_in(self.main)
        (self.main / "code.py").write_text("a = 3\n")
        edited = self.run_in(self.main)
        self.assertTrue(edited["code"]["dirty"])
        self.assertEqual(edited["code"]["changed"], ["code.py"])
        patch = (self.runs / edited["id"] / "diff.patch").read_text()
        self.assertIn("+a = 3", patch)
        (self.main / "new.py").write_text("b = 1\n")  # a file not tracked yet counts too
        added = self.run_in(self.main)
        self.assertEqual(added["code"]["changed"], ["code.py", "new.py"])
        self.assertNotEqual(added["code"]["diff_sha256"], edited["code"]["diff_sha256"])
        self.assertIn("b = 1", (self.runs / added["id"] / "diff.patch").read_text())
        self.assertIn("code.diff_sha256", runrecord.why(clean, edited))
        self.assertEqual(clean["code"]["commit"], edited["code"]["commit"])  # the commit alone would not tell

    def test_planted_differences_are_named(self):
        seed = {"a-case": {"state": "frozen copy", "sha256": "ab" * 32}}
        base = self.run_in(self.main, settings={}, seeds=seed, what={"cases": ["a-case"], "size": "light"})
        settings = self.run_in(self.main, settings={"taller": True}, seeds=seed, what={"cases": ["a-case"], "size": "light"})
        other_seed = self.run_in(self.main, settings={}, seeds={"a-case": {"state": "frozen copy", "sha256": "cd" * 32}},
                                 what={"cases": ["a-case"], "size": "light"})
        text = runrecord.why(base, settings)
        self.assertIn("settings.taller: none  ->  true", text)
        self.assertIn("NOT COMPARABLE unless this is what is compared: settings differ (settings.taller)", text)
        self.assertNotIn("\nSeed\n", text)
        text = runrecord.why(base, other_seed)
        self.assertIn("seeds.a-case.sha256: abababababab  ->  cdcdcdcdcdcd", text)
        self.assertIn("NOT COMPARABLE: the seeds differ (seeds.a-case.sha256)", text)
        self.assertNotIn("\nSettings\n", text)
        size = self.run_in(self.main, settings={}, seeds=seed, what={"cases": ["a-case"], "size": "full"})
        self.assertIn("NOT COMPARABLE: they did not run the same thing (what.size)", runrecord.why(base, size))

    def test_a_loaded_machine_is_told(self):
        quiet, loaded = self.run_in(self.main), self.run_in(self.main)
        quiet["reading"], loaded["reading"] = {"median_ms": 400.0, "screens": 50}, {"median_ms": 2500.0, "screens": 50}
        text = runrecord.why(quiet, loaded)
        self.assertIn("TIMES NOT COMPARABLE: the second read a screen 6.2 times slower", text)
        loaded["machine"]["name"] = "another"
        self.assertIn("TIMES NOT COMPARABLE: two machines", runrecord.why(quiet, loaded))

    def test_two_hosts_differ_by_machine_and_tools_only(self):
        """The same bench on two bench hosts: where the copy of the code lies and the film core
        as built there are the machine's, not the code's; the counts are checked apart."""
        def on(name, system, core, path, python):
            m = self.run_in(self.main, what={"cases": ["a-case"], "size": "light", "versions": [
                {"role": "new", "ref": "abc1234", "commit": "abc1234", "core": core, "core_source": "5" * 16}]},
                tools={"python": python})
            m["machine"].update(name=name, os=system)
            m["code"] = {"commit": None, "checkout": "abc1234", "path": path, "from": "copy"}
            m["launch"]["from"] = {"host": name, "machine": "here"}
            return m
        a, b = on("one", "Windows", "1" * 16, "D:\\bench\\trees\\abc1234", "3.12.10"), \
            on("two", "Linux", "2" * 16, "/home/bench/trees/abc1234", "3.12.13")
        text = runrecord.why(a, b)
        self.assertNotIn("\nCode\n", text)
        machine = text.split("\nMachine\n")[1]
        self.assertIn("measured.new.core: 1111111111111111  ->  2222222222222222", machine)
        self.assertIn("code.path", machine)
        self.assertIn("tools.python: 3.12.10  ->  3.12.13", text)
        self.assertIn("TIMES NOT COMPARABLE: two machines", text)
        self.assertIn("COUNTS: compare only if `wb counts`", text)
        b["tools"] = a["tools"]
        a["machine"]["arch"], b["machine"]["arch"] = "AMD64", "x86_64"  # one kind of processor under two names
        self.assertIn("COUNTS COMPARE", runrecord.why(a, b))
        b["machine"]["arch"] = "arm64"
        self.assertIn("COUNTS MAY DIFFER: two kinds of processor (x86_64, arm64)", runrecord.why(a, b))
        b["machine"]["arch"] = "x86_64"
        b["what"]["versions"][0]["core_source"] = "6" * 16  # not built from the same: the code's again
        self.assertIn("measured.new.core", runrecord.why(a, b).split("\nCode\n")[1].split("\n\n")[0])

    def test_counts_between_runs(self):
        def bench(rows):
            with runrecord.start("bench", root=self.runs, here=self.main, tools={}) as run:
                (run.folder / "counts.json").write_text(json.dumps({"old": "aaa", "new": "bbb", "size": "light", "rows": rows}))
            return runrecord.find(run.id, self.runs)
        one = {"moves": 1, "bare": 4, "ms50": 0.2, "ms99": 0.9}
        whole = bench({"a-case": [one, one], "b-case": [one, one]})
        part = bench({"b-case": [dict(one, ms50=0.5), dict(one, ms99=3.1)]})  # only the times moved
        text, agree = runrecord.counts([whole, part], self.runs)
        self.assertTrue(agree)
        self.assertIn("1 cases in common, every count the same", text)
        moved = bench({"a-case": [one, dict(one, bare=6)]})
        text, agree = runrecord.counts([whole, part, moved], self.runs)
        self.assertFalse(agree)
        self.assertIn("a-case at bbb: bare 4 -> 6", text)

    def test_a_failed_run_says_so(self):
        with self.assertRaises(RuntimeError):
            with runrecord.start("bench", root=self.runs, here=self.main, tools={}) as run:
                raise RuntimeError("no frozen seed")
        kept = runrecord.find(run.id, self.runs)
        self.assertEqual((kept["outcome"], kept["error"]), ("failed", "RuntimeError: no frozen seed"))
        with self.assertRaises(SystemExit):
            with runrecord.start("bench", root=self.runs, here=self.main, tools={}) as run:
                run.set(outcome="worse")
                raise SystemExit(1)
        self.assertEqual(runrecord.find(run.id, self.runs)["outcome"], "worse")

    def test_table_lists_by_code_case_and_machine(self):
        a = self.run_in(self.main, what={"cases": ["a-case"], "size": "light"})
        b = self.run_in(self.other, what={"cases": ["a-case", "b-case"], "size": "light"},
                        settings={"taller": True, "font": "/somewhere/a-font.ttf"})
        lines = runrecord.table(runrecord.manifests(self.runs)).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("Code"))
        for m, what in ((a, "bench light a-case"), (b, "bench light 2 cases")):
            line = next(l for l in lines if l.startswith(m["code"]["commit"]))
            self.assertIn(what, line)
            self.assertIn(m["code"]["checkout"], line)
            self.assertIn(m["machine"]["name"], line)
        self.assertIn("taller True, font", lines[2] + lines[3])
        self.assertNotIn("somewhere", lines[2] + lines[3])

    def test_a_copy_without_git(self):
        if not (Path(__file__).resolve().parents[1] / "palimpsest" / "copied.py").exists():
            self.skipTest("the bench's copies: private")
        copy = Path(self.tmp.name).resolve() / "trees" / "abc1234" / "prototype"
        copy.mkdir(parents=True)
        fields, patch = runrecord.code(copy)
        self.assertEqual((fields["commit"], fields["checkout"], fields["from"], patch), (None, "abc1234", "copy", None))


if __name__ == "__main__":
    unittest.main()
