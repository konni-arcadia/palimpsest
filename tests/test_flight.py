# SPDX-License-Identifier: AGPL-3.0-only
"""Translations in flight: the limiter and its backing off (flight.py), the server's gate, the
history, the glossary and the passage kept in screen order whatever order the answers come in
(pipeline.Session), the indicator's count in the overlay header, the Claude Code pool.

Run: python -m unittest discover -s tests -t tests -p test_flight.py   (from the repository's top)
"""

import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

from palimpsest import flight  # noqa: E402
from palimpsest import glossary  # noqa: E402
from palimpsest import pipeline  # noqa: E402
from palimpsest import story  # noqa: E402

from palimpsest.ask import claude_code  # noqa: E402
from palimpsest import overlay  # noqa: E402


class RateLimitError(Exception):
    pass


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FlightTest(unittest.TestCase):
    def test_calls_overlap_up_to_the_limit(self):
        f = flight.Flight(3)
        at_once, most, lock = [0], [0], threading.Lock()
        go = threading.Event()

        def call():
            with lock:
                at_once[0] += 1
                most[0] = max(most[0], at_once[0])
            go.wait(1.0)
            time.sleep(0.05)
            with lock:
                at_once[0] -= 1
            return "ok"

        threads = [threading.Thread(target=f.call, args=(call,)) for _ in range(7)]
        for t in threads:
            t.start()
        time.sleep(0.2)
        self.assertEqual(f.active, 3)
        self.assertEqual(f.count, 7)  # the dots count the ones waiting too
        self.assertFalse(f.room())
        go.set()
        for t in threads:
            t.join()
        self.assertEqual(most[0], 3)
        self.assertEqual(f.count, 0)
        self.assertTrue(f.room())

    def test_a_rate_limit_halves_the_cap_then_it_grows_back(self):
        clock = Clock()
        told = []
        f = flight.Flight(8, on_backoff=lambda: told.append(1), clock=clock, sleep=clock.sleep)
        tries = []

        def call():
            tries.append(1)
            if len(tries) < 3:
                raise RateLimitError("429 too many requests")
            return "done"

        self.assertEqual(f.call(call), "done")
        self.assertEqual(len(tries), 3)       # made again twice, after a wait each
        self.assertEqual(f.cap, 2)            # 8, 4, 2
        self.assertEqual(f.backoffs, 2)
        self.assertEqual(told, [1])           # one hourglass, not one per call
        clock.t = f.cool_until - 1
        f.room()
        self.assertEqual(f.cap, 2)            # still cooling
        clock.t += 1
        f.room()
        self.assertEqual(f.cap, 3)
        clock.t += flight.STEP
        f.room()
        self.assertEqual(f.cap, 4)
        f.set_limit(16)
        clock.t += 100 * flight.STEP
        for _ in range(20):
            clock.t += flight.STEP
            f.room()
        self.assertEqual(f.cap, 16)

    def test_other_errors_and_the_last_rate_limit_reach_the_caller(self):
        clock = Clock()
        f = flight.Flight(2, clock=clock, sleep=clock.sleep)
        with self.assertRaises(ValueError):
            f.call(lambda: (_ for _ in ()).throw(ValueError("bad answer")))
        with self.assertRaises(RateLimitError):
            f.call(lambda: (_ for _ in ()).throw(RateLimitError("rate limit")))
        self.assertEqual(f.count, 0)
        self.assertTrue(flight.rate_limited(claude_code.BackendError("rate limit (429): usage")))

    def test_the_server_gate_lets_go_of_the_lock_during_the_call(self):
        from palimpsest import server
        server.Handler.flight = flight.Flight(4)
        inside = threading.Barrier(3, timeout=2)

        def request():
            with server.LOCK:
                # Without the gate letting go of LOCK, the three calls could never meet.
                server.gate(lambda: inside.wait())

        threads = [threading.Thread(target=request) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(3)
        self.assertFalse(inside.broken)
        self.assertEqual(server.Handler.flight.most, 3)
        self.assertFalse(server.LOCK.locked())

    def test_scrolling_text_kept_is_let_go_with_a_stale_answer(self):
        # Automatic mode never looks while something is shown: the text kept while its new
        # lines were asked must go with the request taken down, or nothing is looked at again.
        from palimpsest import server
        keep = ("frame", "translated", None, True)
        server.Handler.shown, server.Handler.watch = keep, ("w",)
        server.let_go(("other",))
        self.assertIs(server.Handler.shown, keep)
        server.let_go(keep)
        self.assertIsNone(server.Handler.shown)
        self.assertIsNone(server.Handler.watch)


class OrderTest(unittest.TestCase):
    def session(self):
        s = pipeline.Session("game")
        s.story = story.Story()
        return s

    def say(self, s, seq, text):
        s.order = seq
        s.said({"japanese": text, "translation": text.upper()})

    def test_a_late_answer_goes_before_the_newer_screens(self):
        s = self.session()
        s.history = [{"japanese": "from before", "translation": "x"}]  # resumed from the seed: no number
        self.say(s, 1, "one")
        self.say(s, 3, "three")    # screen 3 answered before screen 2
        self.say(s, 2, "two")
        self.say(s, 4, "four")
        self.say(s, 2, "two bis")  # another block of screen 2
        self.assertEqual([h["japanese"] for h in s.history], ["from before", "one", "two", "two bis", "three", "four"])
        self.assertEqual([h["japanese"] for h in s.story.history], ["one", "two", "two bis", "three", "four"])
        self.assertNotIn("seq", s.story.history[0])  # the story kept in the seed has no run's numbers

    def test_a_text_a_newer_screen_said_is_not_said_twice(self):
        s = self.session()
        self.say(s, 2, "same line")
        self.say(s, 1, "same line")
        self.assertEqual([h["japanese"] for h in s.history], ["same line"])

    def test_out_of_the_server_answers_are_appended(self):
        s = self.session()
        s.said({"japanese": "a", "translation": "A"})
        s.said({"japanese": "b", "translation": "B"})
        self.assertEqual([h["japanese"] for h in s.history], ["a", "b"])
        self.assertTrue(s.latest())

    def test_only_the_newest_screen_sets_what_the_next_follows(self):
        s = self.session()
        s.order = 5
        self.assertTrue(s.latest())
        s.order = 4
        self.assertTrue(s.behind())
        self.assertFalse(s.latest())
        s.order = 6
        self.assertFalse(s.behind())
        self.assertTrue(s.latest())

    def test_box_history_finds_a_late_answers_block(self):
        s = self.session()
        self.say(s, 1, "line 1\nline 2")
        self.say(s, 2, "newer")
        s.order = 1
        groups = [{"block": 0, "lines": [0, 1], "box": {"shown": ["line 1"]}}]
        result = {"blocks": [{"block": 0, "japanese": "line 1\nline 2", "translation_lines": ["L1", "L2"]}]}
        pipeline.box_history(s, groups, result)
        self.assertEqual([h["japanese"] for h in s.history], ["line 2", "newer"])

    def test_the_glossary_keeps_the_earlier_screens_words(self):
        g = glossary.Glossary()
        g.learn([{"japanese": "マナ", "translation": "Mana"}], seq=7)
        g.learn([{"japanese": "マナ", "translation": "Manna"}], seq=5)  # screen 5 answered after 7
        self.assertEqual(g.terms["マナ"]["translation"], "Manna")
        g.learn([{"japanese": "マナ", "translation": "Mâna"}], seq=9)
        self.assertEqual(g.terms["マナ"]["translation"], "Manna")  # first in screen order stays
        g.terms["ルカ"] = {"translation": "Luka", "by": "player", "screens": 1}
        g.learnt["ルカ"] = 9
        g.learn([{"japanese": "ルカ", "translation": "Luca"}], seq=3)
        self.assertEqual(g.terms["ルカ"]["translation"], "Luka")  # what a person chose stays


class LinesTest(unittest.TestCase):
    def test_a_late_answer_does_not_undo_a_newer_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            from palimpsest import memory
            lm = memory.Lines(Path(tmp) / "lines.json")
            number = lm.put([("k1", (0, 0))], [{"w": 10, "h": 8, "japanese": "あいう", "slot": ["first"]}])
            entry = lm.get("k1")
            asked = time.time()
            time.sleep(0.25)
            lm.revise(entry, ["newer screen's"], why="revised in play")  # a newer screen came first
            p = object.__new__(pipeline.Pipeline)
            p.client, p.story, p.polish = "x", False, False
            s = pipeline.Session("game", lines=lm)
            s.order, s.newest, s.passage = 1, 2, number
            scroll = {"lines": [{"index": 0, "cut": False, "known": True, "entry": entry, "key": "k1",
                                 "box": [0, 0, 10, 8]}], "font": ["f", 8], "chars": 20, "slot_lines": 1,
                      "started": asked}
            p.remember_lines(None, s, scroll, {0: {"japanese": "あいう", "translation_lines": ["late"]}})
            self.assertEqual(entry["slot"], ["newer screen's"])
            self.assertNotIn("revised", scroll)


class OverlayTest(unittest.TestCase):
    def test_the_count_is_in_bits_19_to_23(self):
        with tempfile.TemporaryDirectory() as tmp:
            o = overlay.Overlay(path=str(Path(tmp) / "ov"))
            o.set_language("fr")
            o.hide(animate=False)
            o.set_flight(5)
            word = struct.unpack_from("<I", Path(o.path).read_bytes(), overlay.MORPH_AT)[0]
            self.assertEqual(word >> 19 & 31, 5)
            self.assertEqual(word >> 16 & 7, overlay.LANGUAGES["fr"])
            o.set_flight(40)
            word = struct.unpack_from("<I", Path(o.path).read_bytes(), overlay.MORPH_AT)[0]
            self.assertEqual(word >> 19 & 31, 31)


class ClaudeCodePoolTest(unittest.TestCase):
    def test_up_to_parallel_processes_then_calls_wait(self):
        started = []

        class FakeWorker:
            def __init__(self, cmd, env, cwd):
                started.append(self)
                self.busy = self.retired = False
                self.stopped = False

            def alive(self):
                return not self.stopped

            def stop(self):
                self.stopped = True

        real = claude_code.Worker
        claude_code.Worker = FakeWorker
        try:
            cc = claude_code.ClaudeCode(cwd=tempfile.gettempdir())
            cc.set_parallel(10)
            self.assertEqual(cc.parallel, claude_code.MOST)
            cc.set_parallel(2)
            a, cold_a = cc.worker("m", "low", None, 100, "sys")
            b, cold_b = cc.worker("m", "low", None, 100, "sys")
            self.assertTrue(cold_a and cold_b)
            self.assertIsNot(a, b)
            got = []
            t = threading.Thread(target=lambda: got.append(cc.worker("m", "low", None, 100, "sys")))
            t.start()
            time.sleep(0.1)
            self.assertEqual(got, [])  # a third call waits: two processes at most
            cc.done(a)
            t.join(1)
            self.assertIs(got[0][0], a)
            self.assertFalse(got[0][1])  # warm
            self.assertEqual(len(started), 2)
        finally:
            claude_code.Worker = real


if __name__ == "__main__":
    unittest.main()
