# SPDX-License-Identifier: AGPL-3.0-only
"""The game's sheet and the story so far (story.py), with no model and no network.

    python -m unittest discover -s tests -t tests -p test_story.py   (from the repository's top)
"""

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent

from palimpsest import glossary as terms  # noqa: E402
from palimpsest import seed as seeds  # noqa: E402
from palimpsest import seedsync  # noqa: E402
from palimpsest import story  # noqa: E402

IDENT = {"id": "gba/hoshi-no-saiban", "title": "Hoshi no Saiban", "system": "gba", "how": "crc",
         "confidence": 1.0, "dump": "Hoshi no Saiban (Japan)"}
VOICE = {"age": "", "register": "", "politeness": "", "tics": "", "dialect": "", "catchphrases": "", "notes": ""}
SHEET = {
    "tone": {"genre": "courtroom comedy", "era": "near future Japan", "register": "plain", "humour": "puns",
             "darkness": "light, murders", "notes": ""},
    "narrator": "terse, present tense",
    "characters": [
        {"original": "星野", **VOICE, "name": "Kaelin", "register": "earnest rookie", "tics": "inner jokes"},
        {"original": "矢野", **VOICE, "name": "Lenny", "also": "ヤノ", "register": "slangy"},
        {"original": "千夏", **VOICE, "name": "Nina", "politeness": "warm, formal at court"},
        {"original": "Kaelin", **VOICE, "name": "Kaelin"},  # no Japanese: dropped
    ],
    "address": [{"a": "Kaelin", "b": "矢野", "form": "familiar", "why": "school friends"},  # by name: resolved
                {"a": "星野", "b": "千夏", "form": "formal", "why": "his mentor"},
                {"a": "星野", "b": "星野", "form": "formal", "why": ""}],  # to himself: dropped
}


def fake_ask(answer, calls=None):
    def ask(c, system, content, schema, **kw):
        if calls is not None:
            calls.append({"system": system, "content": content, **kw})
        return answer, {"model": kw.get("model"), "backend": "claude-code", "input_tokens": 900,
                        "output_tokens": 800, "web_searches": 2, "seconds": 1.0}
    return ask


def a_seed(tmp, **more):
    s = seeds.Seed(Path(tmp) / "gba" / "hoshi-no-saiban")
    s.update(lambda d: d.update({"identity": dict(IDENT), "glossary": {"fr": {}}, **more}))
    return s


def prepared(tmp):
    s = a_seed(tmp)
    with redirect_stdout(io.StringIO()):
        story.run(s, "fr", object(), ask=fake_ask(SHEET))
    return s


class Sheet(unittest.TestCase):
    def test_needed_only_for_a_game_identified_without_a_sheet(self):
        self.assertTrue(story.needed({"identity": IDENT}, "fr"))
        self.assertFalse(story.needed({"identity": {**IDENT, "confidence": 0.3}}, "fr"))
        self.assertFalse(story.needed({"identity": IDENT, "sheet": {"fr": {"status": "done"}}}, "fr"))
        self.assertFalse(story.needed({"identity": IDENT, "sheet": {"fr": {"status": "failed", "at": 1000}}}, "fr",
                                      now=1500))
        self.assertTrue(story.needed({"identity": IDENT, "sheet": {"fr": {"status": "failed", "at": 1000}}}, "fr",
                                     now=1000 + story.RETRY_AFTER + 1))

    def test_run_writes_the_sheet_and_logs_counts_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp, glossary={"fr": {"星野": {"translation": "Kaelin Ward", "by": "names", "kind": "character"}}})
            calls, records, out = [], [], io.StringIO()
            with redirect_stdout(out):
                story.run(s, "fr", object(), journal=records.append, ask=fake_ask(SHEET, calls))
            sh = s.read()["sheet"]["fr"]
            self.assertEqual(sh["status"], "done")
            self.assertEqual(sorted(sh["characters"]), ["千夏", "星野", "矢野"])
            self.assertFalse(any(c["met"] for c in sh["characters"].values()))
            self.assertEqual(sorted(sh["address"]), ["星野|千夏", "星野|矢野"])
            self.assertEqual(sh["tone"]["by"], "sheet")
            self.assertTrue(calls[0]["web"])
            self.assertIn("星野 → Kaelin Ward", calls[0]["content"][0]["text"])  # the names agreed
            line = out.getvalue()
            self.assertNotIn("Kaelin", line)
            self.assertNotIn("星野", line)
            self.assertEqual(json.loads(line)["characters"], 3)
            self.assertEqual(records[0]["kind"], "sheet")

    def test_a_new_sheet_keeps_the_owners_entries_and_what_was_met(self):
        old = {"tone": {"genre": "mine", "by": "owner"},
               "characters": {"星野": {"name": "Kit", "by": "owner", "met": True},
                              "矢野": {"name": "Lenny", "by": "sheet", "met": True}},
               "address": {"星野|矢野": {"a": "星野", "b": "矢野", "form": "formal", "by": "story"}}}
        story.apply(old, SHEET)
        self.assertEqual(old["tone"]["genre"], "mine")
        self.assertEqual(old["characters"]["星野"]["name"], "Kit")
        self.assertTrue(old["characters"]["矢野"]["met"])
        self.assertEqual(old["address"]["星野|矢野"]["form"], "formal")  # play said so since
        self.assertEqual(old["address"]["星野|千夏"]["form"], "formal")

    def test_a_failed_call_is_stated(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp)

            def boom(*a, **k):
                raise RuntimeError("quota")
            with redirect_stdout(io.StringIO()):
                story.run(s, "fr", object(), ask=boom)
            sh = s.read()["sheet"]["fr"]
            self.assertEqual(sh["status"], "failed")
            self.assertIn("quota", sh["error"])


class InPlay(unittest.TestCase):
    def test_history_is_kept_and_resumed_after_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = a_seed(tmp)
            st = story.Story(s, "fr")
            for i in range(story.KEPT + 5):
                st.said({"japanese": f"行{i}", "translation": f"ligne {i}", "speaker": "星野"})
            st.save()
            again = story.Story(s, "fr")
            self.assertEqual(again.count, story.KEPT + 5)
            self.assertEqual(len(again.history), story.KEPT)
            back = again.resume()
            self.assertEqual(len(back), story.RESUME)
            self.assertEqual(back[-1], {"japanese": f"行{story.KEPT + 4}", "translation": f"ligne {story.KEPT + 4}",
                                        "speaker": "星野"})

    def test_meeting_unmasks_characters_and_their_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = prepared(tmp)
            st = story.Story(s, "fr")
            self.assertEqual(st.meet(["星野です"]), ["星野"])
            d = s.read()["sheet"]["fr"]
            self.assertTrue(d["characters"]["星野"]["met"])
            self.assertFalse(d["address"]["星野|矢野"]["met"])
            st.meet(speakers=["ヤノ"])  # the plate, in katakana where the dialogue has kanji
            d = s.read()["sheet"]["fr"]
            self.assertTrue(d["characters"]["矢野"]["met"])
            self.assertTrue(d["address"]["星野|矢野"]["met"])
            self.assertFalse(d["characters"]["千夏"]["met"])

    def test_plates_learnt_in_play(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = prepared(tmp)
            st = story.Story(s, "fr")
            got = st.plates([{"speaker": "チナツ", "japanese": "チナツ\n「ほしのくん！", "translation_lines": ["Nina", "Kaelin !"]},
                             {"speaker": "サイバンカン", "japanese": "サイバンカン\n「では", "translation_lines": ["Juge", "Bien."]},
                             {"speaker": "", "japanese": "ヤノ", "translation_lines": ["Lenny"]},  # known already
                             {"speaker": "", "japanese": "マヨイ", "translation_lines": ["Maya"]}])
            self.assertEqual(got, [("チナツ", "千夏")])  # the judge is no character of this sheet
            self.assertEqual(st.who("チナツ"), "千夏")
            self.assertIn("チナツ", s.read()["sheet"]["fr"]["characters"]["千夏"]["also"])
            st.meet(speakers=["チナツ"])
            self.assertTrue(s.read()["sheet"]["fr"]["characters"]["千夏"]["met"])

    def test_context_gives_only_what_was_met(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = prepared(tmp)
            st = story.Story(s, "fr")
            st.meet(["星野", "矢野"])
            text = st.context("Hoshi no Saiban")
            self.assertIn(story.RULES, text)
            self.assertIn("courtroom comedy", text)
            self.assertIn("星野 (Kaelin)", text)
            self.assertIn("星野 → 矢野: tu", text)
            self.assertNotIn("千夏", text)  # not met: neither given nor its row
            self.assertEqual(story.Story(target="fr").context(), "")
            short = st.context("Hoshi no Saiban", reduced=True)
            self.assertIn("星野 → 矢野: tu", short)
            self.assertIn("earnest rookie", short)
            self.assertNotIn("courtroom comedy", short)  # no tone, narrator or summary
            self.assertNotIn("terse", short)

    def test_summary_every_n_blocks_with_an_address_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = prepared(tmp)
            st = story.Story(s, "fr")
            st.meet(["星野", "矢野", "千夏"])
            s.update(lambda d: d["sheet"]["fr"]["address"].__setitem__(
                "矢野|星野", {"a": "矢野", "b": "星野", "form": "familiar", "by": "owner", "met": True}))
            st.reload()
            for i in range(story.EVERY - 1):
                st.said({"japanese": f"行{i}", "translation": f"ligne {i}"})
            self.assertFalse(st.due())
            st.said({"japanese": "千夏さん…", "translation": "Nina…", "speaker": "星野"})
            self.assertTrue(st.due())
            answer = {"summary": "Kaelin defends Lenny.", "address": [
                {"a": "星野", "b": "千夏", "form": "familiar", "changed": True, "why": "she asked him to"},
                {"a": "矢野", "b": "星野", "form": "formal", "changed": True, "why": "angry"},  # the owner's
                {"a": "Lenny", "b": "Kaelin", "form": "familiar", "changed": False, "why": ""}]}
            calls = []
            with redirect_stdout(io.StringIO()):
                st.summarize(object(), ask=fake_ask(answer, calls))
            self.assertEqual(calls[0]["model"], story.SUMMARY_MODEL)
            self.assertIn("[星野] 千夏さん… → Nina…", calls[0]["content"][0]["text"])
            self.assertFalse(st.due())
            row = s.read()["sheet"]["fr"]["address"]["星野|千夏"]
            self.assertEqual((row["form"], row["was"], row["since"], row["by"]), ("familiar", "formal", story.EVERY, "story"))
            self.assertEqual(s.read()["sheet"]["fr"]["address"]["矢野|星野"]["form"], "familiar")
            self.assertEqual(story.Story(s, "fr").summary["text"], "Kaelin defends Lenny.")
            self.assertIn("Kaelin defends Lenny.", story.Story(s, "fr").context())

    def test_address_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = story.Story(prepared(tmp), "fr")
            self.assertEqual(story.form_of("Tu sais, je t'aime bien.", "fr"), "familiar")
            self.assertEqual(story.form_of("Vous êtes sûr ?", "fr"), "formal")
            self.assertEqual(story.form_of("Tiens !", "fr"), None)
            self.assertIsNone(story.form_of("You", "en"))
            history = [{"japanese": "おい", "translation": "Hé", "speaker": "矢野"}]
            blocks = [{"block": 0, "japanese": "星野\n「お前…", "speaker": "星野",
                       "translation_lines": ["Kaelin « Vous… »"]},  # to Lenny: maybe a plural
                      {"block": 1, "japanese": "星野\n「千夏さん", "speaker": "星野",
                       "translation_lines": ["Kaelin « Tu es là ? »"]}]  # to Nina (named): vous
            wrong = story.check(blocks, st, history)
            self.assertEqual(list(wrong), [1])
            self.assertIn('Kaelin says "vous" to Nina', story.note(wrong, st))


class Pipeline(unittest.TestCase):
    def test_keep_address_asks_again_once(self):
        from palimpsest import pipeline
        with tempfile.TemporaryDirectory() as tmp:
            st = story.Story(prepared(tmp), "fr")
            session = types.SimpleNamespace(story=st, history=[{"japanese": "x", "translation": "x", "speaker": "千夏"}])
            p = types.SimpleNamespace(story=True, client=object(), fast=False, schema=lambda scroll=None: {})
            asked = []

            def ask(c, system, parts, schema, **kw):
                asked.append(parts[-1]["text"])
                return {"blocks": [{"block": 0, "japanese": "星野\n「お前", "speaker": "星野",
                                    "translation_lines": ["Kaelin « Vous… »"]}]}, {"input_tokens": 10}
            old, pipeline.ask = pipeline.ask, ask
            try:
                result = {"blocks": [{"block": 0, "japanese": "星野\n「お前", "speaker": "星野",
                                      "translation_lines": ["Kaelin « Toi… »"]}]}
                stats = {"input_tokens": 100}
                out = pipeline.Pipeline.keep_address(p, session, result, stats, "system", [{"type": "text", "text": "x"}])
            finally:
                pipeline.ask = old
            self.assertEqual(len(asked), 1)
            self.assertEqual(out["blocks"][0]["translation_lines"], ["Kaelin « Vous… »"])
            self.assertEqual((stats["address_wrong"], stats["address_still"], stats["input_tokens"]), (1, 0, 110))

    def test_request_puts_the_story_first_as_a_cached_block(self):
        from palimpsest import pipeline
        with tempfile.TemporaryDirectory() as tmp:
            s = prepared(tmp)
            st = story.Story(s, "fr")
            session = types.SimpleNamespace(story=st, seed=s, glossary=terms.Glossary(), history=[],
                                            game=types.SimpleNamespace(notes=""))
            p = types.SimpleNamespace(story=True, story_full=False, glossary=False, names=False)
            p.story_context = lambda sess, lines: pipeline.Pipeline.story_context(p, sess, lines)
            lines = [{"index": 0, "box": [0, 0, 10, 10], "meiki": "星野「よし", "paddle": "", "vision": ""}]
            groups = [{"block": 0, "lines": [0], "max_lines": 3, "max_chars": 20}]
            parts = pipeline.Pipeline.request(p, {"type": "text", "text": "frame"}, lines, groups, session)
            self.assertIn("cache_control", parts[0])
            self.assertIn("星野 (Kaelin)", parts[0]["text"])
            self.assertIn("Hoshi no Saiban", parts[0]["text"])
            p.story = False
            self.assertNotIn("cache_control", pipeline.Pipeline.request(p, {"type": "text", "text": "frame"}, lines,
                                                                        groups, session)[0])


class Synced(unittest.TestCase):
    def test_owner_first_then_the_latest_change_and_met_shared(self):
        a = {"sheet": {"fr": {"at": 100, "tone": {"genre": "mine", "by": "owner"},
                              "characters": {"星野": {"name": "Kaelin", "by": "sheet", "met": True}},
                              "address": {"星野|千夏": {"a": "星野", "b": "千夏", "form": "formal", "by": "sheet",
                                                       "at": 100}}}}}
        b = {"sheet": {"fr": {"at": 200, "tone": {"genre": "web", "by": "sheet"},
                              "characters": {"星野": {"name": "Kaelin Ward", "by": "sheet", "met": False},
                                             "矢野": {"name": "Lenny", "by": "sheet", "met": False}},
                              "address": {"星野|千夏": {"a": "星野", "b": "千夏", "form": "familiar", "by": "story",
                                                       "at": 300}}}}}
        notes = []
        out = seedsync.merge_game_json(a, b, [], [], notes)["sheet"]["fr"]
        self.assertEqual(out["tone"]["genre"], "mine")
        self.assertEqual(out["characters"]["星野"]["name"], "Kaelin Ward")  # the newer call
        self.assertTrue(out["characters"]["星野"]["met"])
        self.assertIn("矢野", out["characters"])
        self.assertEqual(out["address"]["星野|千夏"]["form"], "familiar")
        self.assertEqual(seedsync.merge_game_json({"sheet": {"fr": out}}, {"sheet": {"fr": out}}, [], [], [])["sheet"]["fr"], out)

    def test_story_file_from_the_side_that_translated_more(self):
        fa = {"game.json": b"{}", "story.fr.json": json.dumps({"count": 10}).encode()}
        fb = {"game.json": b"{}", "story.fr.json": json.dumps({"count": 40}).encode()}
        out_a, out_b, _ = seedsync.merge_game(fa, fb)
        self.assertEqual(json.loads(out_a["story.fr.json"])["count"], 40)
        self.assertNotIn("story.fr.json", out_b)


class Page(unittest.TestCase):
    def test_edits_are_the_owners_and_the_state_has_what_to_mask(self):
        from palimpsest import seedpage
        with tempfile.TemporaryDirectory() as tmp:
            s = prepared(tmp)
            pipe = types.SimpleNamespace(memory_dir=tmp, client=None, target="fr", backend="api", on_call=None, story=True,
                                         writer=types.SimpleNamespace(ladder=[]))
            h = types.SimpleNamespace(pipeline=pipe, sessions={}, cache={}, last_game=None,
                                      layout_shots=lambda labels, n: [])
            page = seedpage.Page(h)
            g = "gba/hoshi-no-saiban"
            self.assertIsNone(page.edit({"game": g, "kind": "sheet", "action": "character", "original": "矢野",
                                         "name": "Paul Defès", "register": "bavard"}))
            self.assertIsNone(page.edit({"game": g, "kind": "sheet", "action": "address", "a": "星野", "b": "千夏",
                                         "form": "familiar", "why": "test"}))
            self.assertIsNone(page.edit({"game": g, "kind": "sheet", "action": "tone", "genre": "farce"}))
            self.assertIsNone(page.edit({"game": g, "kind": "sheet", "action": "delete", "which": "character", "key": "千夏"}))
            self.assertIn("offline", page.edit({"game": g, "kind": "sheet", "action": "search"}))
            sh = s.read()["sheet"]["fr"]
            self.assertEqual((sh["characters"]["矢野"]["by"], sh["characters"]["矢野"]["name"]), ("owner", "Paul Defès"))
            self.assertEqual(sh["address"]["星野|千夏"]["by"], "owner")
            self.assertEqual(sh["tone"], {**{k: "" for k in story.TONE}, "genre": "farce", "by": "owner"})
            self.assertNotIn("千夏", sh["characters"])
            with redirect_stdout(io.StringIO()):  # a new sheet leaves the owner's edits
                story.run(s, "fr", object(), ask=fake_ask(SHEET))
            sh = s.read()["sheet"]["fr"]
            self.assertEqual(sh["characters"]["矢野"]["name"], "Paul Defès")
            self.assertEqual(sh["tone"]["genre"], "farce")
            state = page.state(g)["sheet"]
            self.assertFalse(state["characters"]["星野"]["met"])  # the page masks it
            self.assertEqual(state["words"], ["tu", "vous"])
            self.assertTrue(any(e["what"].startswith("sheet fr: character") for e in page.state(g)["history"]))


if __name__ == "__main__":
    unittest.main()
