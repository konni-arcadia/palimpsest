# SPDX-License-Identifier: AGPL-3.0-only
"""The names agreed before play (names.py), with no model and no network.

    python -m unittest discover -s tests -t tests -p test_names.py   (from the repository's top)
"""

import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

from palimpsest import glossary as terms  # noqa: E402
from palimpsest import names  # noqa: E402
from palimpsest import seed as seeds  # noqa: E402
from palimpsest import seedsync  # noqa: E402

IDENT = {"id": "gba/hoshi-no-saiban", "title": "Hoshi no Saiban", "system": "gba", "how": "crc",
         "confidence": 1.0, "dump": "Hoshi no Saiban (Japan)"}
FOUND = [
    {"original": "星野", "kind": "character", "name": "Kaelin", "short": "", "source": "official",
     "url": "https://example.org/a", "confidence": 0.95},
    {"original": "綾瀬千夏", "kind": "character", "name": "Nina Fey", "short": "Nina", "source": "official",
     "url": "https://example.org/b", "confidence": 0.9},
    {"original": "矢野", "kind": "character", "name": "Lenny", "short": "", "source": "official",
     "url": "", "confidence": 0.9},
    {"original": "Kaelin", "kind": "character", "name": "Kaelin", "short": "", "source": "official",
     "url": "", "confidence": 0.9},  # no Japanese: dropped
    {"original": "ミナト村", "kind": "place", "name": "village de Minato", "short": "", "source": "official-en",
     "url": "", "confidence": 0.7},
    {"original": "村長タロウ", "kind": "character", "name": "Maire Taro", "short": "", "source": "official-en",
     "url": "", "confidence": 0.7},
]


def fake_ask(found, calls=None):
    def ask(c, system, content, schema, **kw):
        if calls is not None:
            calls.append(kw)
        return {"names": found}, {"model": "claude-opus-5-5", "backend": "claude-code", "input_tokens": 900,
                                  "output_tokens": 800, "web_searches": 3, "seconds": 1.0}
    return ask


def a_seed(tmp, glossary=None, **more):
    s = seeds.Seed(Path(tmp) / "gba" / "hoshi-no-saiban")
    s.update(lambda d: d.update(identity=dict(IDENT), glossary={"fr": glossary or {}}, **more))
    return s


class Agreeing(unittest.TestCase):
    def test_clean_keeps_one_entry_per_original_with_japanese(self):
        got = names.clean(FOUND + [{**FOUND[0], "name": "Kit", "confidence": 0.2}])
        self.assertEqual(sorted(e["original"] for e in got), sorted(["星野", "綾瀬千夏", "矢野", "ミナト村", "村長タロウ"]))
        self.assertEqual(next(e for e in got if e["original"] == "星野")["name"], "Kaelin")

    def test_apply_ranks_person_over_names_over_translator(self):
        g = {"星野": {"translation": "Hoshino", "by": "api", "screens": 4, "met": True},
             "矢野": {"translation": "Lenny Butz", "by": "owner", "confidence": 1.0, "met": True}}
        added, replaced, kept = names.apply(g, names.clean(FOUND))
        self.assertEqual((added, replaced, kept), (3, 1, 1))
        self.assertEqual(g["星野"]["translation"], "Kaelin")
        self.assertEqual(g["星野"]["by"], "names")
        self.assertTrue(g["星野"]["met"])          # met before: stays shown
        self.assertEqual(g["星野"]["screens"], 4)
        self.assertFalse(g["綾瀬千夏"]["met"])        # never on screen: masked
        self.assertEqual(g["矢野"]["translation"], "Lenny Butz")  # the owner's
        self.assertEqual(names.rank(g["矢野"]), 2)

    def test_a_search_made_again_keeps_the_better_source(self):
        g = {}
        names.apply(g, names.clean(FOUND))
        again = [{**FOUND[0], "name": "Kaelin W.", "source": "official-en", "confidence": 0.99},
                 {**FOUND[1], "name": "Nina F.", "confidence": 0.5},
                 {**FOUND[2], "name": "Lenny Butz", "confidence": 0.95}]
        self.assertEqual(names.apply(g, names.clean(again)), (0, 1, 2))
        self.assertEqual(g["星野"]["translation"], "Kaelin")   # official over official-en
        self.assertEqual(g["綾瀬千夏"]["translation"], "Nina Fey")  # more confident
        self.assertEqual(g["矢野"]["translation"], "Lenny Butz")   # same source, more confident

    def test_needed_only_for_an_identified_game_without_names(self):
        self.assertTrue(names.needed({"identity": IDENT}, "fr"))
        self.assertFalse(names.needed({"identity": {**IDENT, "how": "unknown", "id": ""}}, "fr"))
        self.assertFalse(names.needed({"identity": {**IDENT, "confidence": 0.4}}, "fr"))
        self.assertFalse(names.needed({"identity": IDENT, "names": {"fr": {"status": "done"}}}, "fr"))
        self.assertFalse(names.needed({"identity": IDENT, "glossary": {"fr": {"x": {"by": "names"}}}}, "fr"))
        self.assertFalse(names.needed({"identity": IDENT, "names": {"fr": {"status": "failed", "at": 1000}}},
                                      "fr", now=1500))
        self.assertTrue(names.needed({"identity": IDENT, "names": {"fr": {"status": "failed", "at": 1000}}},
                                     "fr", now=1000 + names.RETRY_AFTER + 1))
        self.assertTrue(names.needed({"identity": IDENT, "names": {"en": {"status": "done"}}}, "fr"))

    def test_run_writes_the_seed_the_journal_and_a_log_without_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp, {"星野": {"translation": "Hoshino", "by": "api", "screens": 2, "met": True},
                             "ヤノ": {"translation": "Lenny", "by": "api", "screens": 4, "met": True}},
                       names={"fr": {"seen": {"ゴウダ": 3, "ミナト": 5}}})
            records, lines, done, calls = [], [], [], []
            st = names.run(s, "fr", object(), journal=records.append, on_done=done.append,
                           ask=fake_ask(FOUND, calls), log=lambda line, **kw: lines.append(line))
            self.assertEqual(st["status"], "done")
            self.assertEqual(st["count"], 5)
            self.assertEqual(st["searches"], 3)
            self.assertEqual(st["cost"], 0.0)  # the subscription
            g = s.read()["glossary"]["fr"]
            self.assertEqual(g["綾瀬千夏"]["translation"], "Nina Fey")
            self.assertEqual(records[0]["kind"], "names")
            self.assertEqual(records[0]["id"], st["journal"])
            self.assertIn("Nina Fey", json.dumps(records[0], ensure_ascii=False))  # the journal may show them
            self.assertEqual(len(lines), 1)
            for e in FOUND:
                self.assertNotIn(e["name"], lines[0])  # the log never does
            self.assertEqual(done[0]["星野"]["translation"], "Kaelin")
            self.assertTrue(calls[0]["web"])
            self.assertEqual(calls[0]["model"], names.MODEL)
            # The translator's names first, then the words seen, the most frequent first.
            self.assertEqual(records[0]["seen"], ["星野", "ヤノ", "ミナト", "ゴウダ"])

    def test_run_failing_is_kept_and_retried_later(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp)
            def boom(*a, **k):
                raise RuntimeError("no network")
            st = names.run(s, "fr", object(), ask=boom, log=lambda *a, **k: None)
            self.assertEqual(st["status"], "failed")
            self.assertIn("no network", st["error"])
            self.assertFalse(names.needed(s.read(), "fr"))

    def test_start_runs_once_at_a_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp)
            gate = threading.Event()
            def slow(*a, **k):
                gate.wait(5)
                return fake_ask(FOUND)(*a, **k)
            th = names.start(s, "fr", object(), ask=slow, log=lambda *a, **k: None)
            self.assertIsNotNone(th)
            self.assertTrue(names.running(s, "fr"))
            self.assertIsNone(names.start(s, "fr", object(), ask=slow, log=lambda *a, **k: None))
            gate.set()
            th.join(5)
            self.assertFalse(names.running(s, "fr"))


class InPlay(unittest.TestCase):
    def glossary(self):
        g = terms.Glossary()
        names.apply(g.terms, names.clean(FOUND))
        return g

    def test_near_spelling_corrected(self):
        g = self.glossary()
        blocks = [{"block": 0, "japanese": "星野くん、がんばって！", "translation_lines": ["Courage, Kealin !"]}]
        fixed, wrong = names.check(blocks, g)
        self.assertEqual(blocks[0]["translation_lines"], ["Courage, Kaelin !"])
        self.assertEqual(fixed[0]["was"], "Kealin")
        self.assertEqual(wrong, {})
        self.assertTrue(g.terms["星野"]["met"])  # on screen: no longer masked

    def test_other_form_reported(self):
        g = self.glossary()
        blocks = [{"block": 0, "japanese": "村長タロウ\n「ようこそ", "translation_lines": ["Chef Taro « Bienvenue"]},
                  {"block": 1, "japanese": "ミナト村", "translation_lines": ["Minato"]},
                  {"block": 2, "japanese": "綾瀬千夏さんは", "translation_lines": ["Nina est"]},       # its short form
                  {"block": 3, "japanese": "矢野が来た", "translation_lines": ["Il est venu."]},      # left out: no re-ask
                  {"block": 4, "japanese": "ミナト村へ", "translation_lines": ["Vers le village de Minato"]}]
        fixed, wrong = names.check(blocks, g)
        self.assertEqual(fixed, [])
        self.assertEqual(sorted(wrong), [0, 1])
        self.assertEqual(wrong[0][0][0], "村長タロウ")
        self.assertIn('write 村長タロウ as "Maire Taro"', names.note(wrong))

    def test_a_translation_is_not_a_name(self):
        self.assertFalse(names.variant("Port", "Paris"))
        self.assertTrue(names.variant("Kealin", "Kaelin"))
        self.assertFalse(names.variant("kaelin", "Kaelin"))  # the same
        self.assertFalse(names.variant("Nina", "Nyna"[:2]))
        self.assertTrue(names.variant("Nyna", "Nina", loose=True))

    def test_speakers_learnt_from_the_plate(self):
        got = terms.speakers([
            {"speaker": "村長タロウ", "japanese": "村長タロウ\n「ようこそ", "translation_lines": ["Maire Taro « Bienvenue !"]},
            {"speaker": "マヨイ", "japanese": "マヨイ\nほしのくん！", "translation_lines": ["Maya", "Kit !"]},
            {"speaker": "マヨイ", "japanese": "マヨイ\nえっ", "translation_lines": ["« Hein ? »"]},
            {"speaker": "ハイ", "japanese": "ハイ\nはい", "translation_lines": ["Oui", "oui"]}])
        self.assertEqual([(t["japanese"], t["translation"]) for t in got],
                         [("村長タロウ", "Maire Taro"), ("マヨイ", "Maya")])

    def test_unknown_katakana_counted_for_a_later_search(self):
        g = self.glossary()
        self.assertEqual(names.unknown([{"japanese": "ゴウダさんとミナト村のマヨイ"}], g), ["ゴウダ", "マヨイ"])


class Seeded(unittest.TestCase):
    def test_met_in_play_is_kept_over_the_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp)
            s.update(lambda d: names.apply(d["glossary"]["fr"], names.clean(FOUND)))
            g = terms.Glossary.in_seed(s, "fr")
            g.on_screen(["星野だ"])
            g.meet(["ゴウダ"])
            g.save()
            d = s.read()
            self.assertTrue(d["glossary"]["fr"]["星野"]["met"])
            self.assertFalse(d["glossary"]["fr"]["綾瀬千夏"]["met"])
            self.assertEqual(d["names"]["fr"]["seen"], {"ゴウダ": 1})
            self.assertEqual(d["glossary"]["fr"]["星野"]["by"], "names")


class Synced(unittest.TestCase):
    def merge(self, a, b):
        notes = []
        return seedsync.merge_game_json(a, b, [], [], notes), notes

    def test_person_over_names_over_translator_and_met_shared(self):
        a = {"glossary": {"fr": {"星野": {"translation": "Hoshino", "by": "api", "screens": 9},
                                 "矢野": {"translation": "Lenny Butz", "by": "owner"},
                                 "綾瀬千夏": {"translation": "Nina Fey", "by": "names", "met": True}}},
             "names": {"fr": {"status": "done", "at": 100, "seen": {"ゴウダ": 2}}}}
        b = {"glossary": {"fr": {"星野": {"translation": "Kaelin", "by": "names", "met": False},
                                 "矢野": {"translation": "Lenny", "by": "names"},
                                 "綾瀬千夏": {"translation": "Nina", "by": "names", "met": False}}},
             "names": {"fr": {"status": "done", "at": 200, "seen": {"ゴウダ": 1, "マヨイ": 4}}}}
        out, notes = self.merge(a, b)
        g = out["glossary"]["fr"]
        self.assertEqual(g["星野"]["translation"], "Kaelin")
        self.assertEqual(g["矢野"]["translation"], "Lenny Butz")
        self.assertEqual(g["綾瀬千夏"]["translation"], "Nina")  # the newer search
        self.assertTrue(g["綾瀬千夏"]["met"])                  # met on one side
        self.assertEqual(out["names"]["fr"]["at"], 200)
        self.assertEqual(out["names"]["fr"]["seen"], {"ゴウダ": 2, "マヨイ": 4})
        again, _ = self.merge(out, out)
        self.assertEqual(again, out)


class Page(unittest.TestCase):
    def test_search_from_the_seed_page(self):
        from palimpsest import seedpage
        with tempfile.TemporaryDirectory() as tmp:
            a_seed(tmp)
            started = []
            pipe = types.SimpleNamespace(memory_dir=tmp, client=object(), target="fr", backend="api", on_call=None)
            h = types.SimpleNamespace(pipeline=pipe, sessions={}, cache={}, last_game=None)
            from palimpsest.ask import common
            old, names.start = names.start, lambda seed, target, client, **kw: started.append((seed, target)) or object()
            old_client, common.client = common.client, lambda backend=None: object()  # no key read, no call
            try:
                err = seedpage.Page(h).edit({"game": "gba/hoshi-no-saiban", "kind": "names", "action": "search"})
            finally:
                names.start, common.client = old, old_client
            self.assertIsNone(err)
            self.assertEqual(started[0][1], "fr")
            self.assertEqual(seedpage.Page(h).edit({"game": "gba/hoshi-no-saiban", "kind": "names", "action": "x"}),
                             "unknown action")
            pipe.client = None
            self.assertIn("offline", seedpage.Page(h).edit({"game": "gba/hoshi-no-saiban", "kind": "names",
                                                            "action": "search"}))


class Pipeline(unittest.TestCase):
    def test_keep_names_asks_again_once_for_another_form(self):
        from palimpsest import pipeline
        g = terms.Glossary()
        names.apply(g.terms, names.clean(FOUND))
        session = types.SimpleNamespace(glossary=g)
        p = types.SimpleNamespace(glossary=False, names=True, names_again=True, client=object(), fast=False,
                                  schema=lambda scroll=None: {})
        asked = []
        def ask(c, system, parts, schema, **kw):
            asked.append(parts[-1]["text"])
            return {"blocks": [{"block": 1, "japanese": "村長タロウ\n「ようこそ", "translation_lines": ["Maire Taro « Bienvenue"]}]}, \
                {"input_tokens": 10, "output_tokens": 5, "seconds": 0.5}
        old, pipeline.ask = pipeline.ask, ask
        try:
            result = {"blocks": [{"block": 0, "japanese": "星野！", "translation_lines": ["Kealin !"]},
                                 {"block": 1, "japanese": "村長タロウ\n「ようこそ", "translation_lines": ["Chef Taro « Bienvenue"]}]}
            stats = {"input_tokens": 100, "output_tokens": 50}
            out = pipeline.Pipeline.keep_names(p, session, result, stats, "system", [{"type": "text", "text": "x"}])
        finally:
            pipeline.ask = old
        self.assertEqual(len(asked), 1)
        self.assertIn("Maire Taro", asked[0])
        self.assertEqual(out["blocks"][0]["translation_lines"], ["Kaelin !"])
        self.assertEqual(out["blocks"][1]["translation_lines"], ["Maire Taro « Bienvenue"])
        self.assertEqual(stats["names_wrong"], 1)
        self.assertEqual(stats["names_still"], 0)
        self.assertEqual(stats["input_tokens"], 110)
        self.assertEqual(stats["names_fixed"], ["Kealin→Kaelin"])

    def test_translator_entries_are_corrected_never_asked_again(self):
        from palimpsest import pipeline
        g = terms.Glossary()
        g.terms["村長タロウ"] = {"translation": "Maire Taro", "by": "api", "screens": 1}
        p = types.SimpleNamespace(glossary=False, names=True, names_again=True, client=None, fast=False,
                                  schema=lambda scroll=None: {})
        result = {"blocks": [{"block": 1, "japanese": "村長タロウ\n「ようこそ", "translation_lines": ["Chef Taro « Bienvenue"]}]}
        stats = {}
        pipeline.Pipeline.keep_names(p, types.SimpleNamespace(glossary=g), result, stats, "s", [])
        self.assertNotIn("names_wrong", stats)


if __name__ == "__main__":
    unittest.main()
