# SPDX-License-Identifier: AGPL-3.0-only
"""Tests of the spoken translation's rules and voice file (speech.py). No TTS service, no model.

    python test_speech.py
"""

import json
import os
import struct
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pathlib import Path


from palimpsest import speech  # noqa: E402
from palimpsest.speech import Cast, Passage, Speech, VoiceFile, clean, sentences, utterances  # noqa: E402


def read(path):
    with open(path, "rb") as f:
        return f.read()


def block(lines, **kw):
    return {"block": kw.pop("n", 0), "japanese": kw.pop("japanese", "テスト"), "translation_lines": lines,
            "speaker": kw.pop("speaker", ""), "keep": False, **kw}


class Rules(unittest.TestCase):
    def test_menus_panels_captions_are_quiet(self):
        blocks = [block(["Objet", "Magie", "Équipement"], window="menu-1", kind="menu", role="text"),
                  block(["Épée longue"], window="panel-1", kind="panel", role="text"),
                  block(["Village de Pottle"], window="card", kind="caption", role="text")]
        self.assertEqual(utterances(blocks), [])

    def test_dialogue_spoken_with_its_plate(self):
        blocks = [block(["Kaelin"], japanese="星野", window="dialogue", kind="dialogue", role="tag"),
                  block(["Attendez ! Ce témoin", "ment, j'en suis sûr."], window="dialogue", kind="dialogue", role="text",
                        tone="shout")]
        u = utterances(blocks)
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0]["text"], "Attendez ! Ce témoin ment, j'en suis sûr.")
        self.assertEqual(u[0]["speaker"], "星野")
        self.assertEqual(u[0]["tone"], "shout")

    def test_plate_as_first_line(self):
        u = utterances([block(["Kaelin", "", "(Ouh... Je suis nerveux)"], speaker="ホシノ")])
        self.assertEqual(u[0]["text"], "(Ouh... Je suis nerveux)")
        u = utterances([block(["Mais toi", "tu viens ?"], speaker="ホシノ")])
        self.assertEqual(u[0]["text"], "Mais toi tu viens ?")

    def test_translator_says_none(self):
        self.assertEqual(utterances([block(["Tu as obtenu 300 pièces d'or."], say="none")]), [])

    def test_unknown_layout_needs_a_sentence(self):
        self.assertEqual(utterances([block(["Potion"]), block(["HP 120/300"]), block(["Lv 12"])]), [])
        u = utterances([block(["Le roi t'attend au château depuis ce matin."])])
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0]["say"], "narration")

    def test_joined_parts_and_keeps(self):
        blocks = [block(["Il était une fois un royaume en paix."], n=1), block([], n=2, part_of=1),
                  block(["SQUARESOFT"], n=3, keep=True)]
        self.assertEqual([u["text"] for u in utterances(blocks)], ["Il était une fois un royaume en paix."])

    def test_dropped_and_cells(self):
        self.assertEqual(utterances([block(["Une longue phrase que personne ne dit."], dropped="no answer"),
                                     block(["Une autre longue phrase en cases."], cells=[1, 2])]), [])


class Growing(unittest.TestCase):
    def test_continuation(self):
        from palimpsest.speech import continuation
        self.assertEqual(continuation("Merci pour aujourd'hui.", "Merci pour aujourd'hui, alors que vous êtes si occupée...."),
                         "alors que vous êtes si occupée....")
        self.assertEqual(continuation("Bonjour.", "Bonjour."), "")
        self.assertIsNone(continuation("Bonjour.", "Au revoir."))

    def test_plan(self):
        s = Speech("http://127.0.0.1:9", "/nonexistent/ov", lambda e: None, log=lambda line: None)
        todo, go_on = s.plan([block(["Merci pour aujourd'hui."], speaker="ホシノ")])
        self.assertEqual(([u["text"] for u in todo], go_on), (["Merci pour aujourd'hui."], False))
        todo, go_on = s.plan([block(["Merci pour aujourd'hui,", "alors que vous êtes si occupée."], speaker="ホシノ")],
                             revise=True)
        self.assertEqual(([u["text"] for u in todo], go_on), (["alors que vous êtes si occupée."], True))
        todo, go_on = s.plan([block(["Mais non, ce n'est rien."], speaker="チナツ")])
        self.assertEqual(([u["text"] for u in todo], go_on), (["Mais non, ce n'est rien."], False))
        # Added lines with the whole box worded anew: only the sentences not heard.
        s.plan([block(["Je suis nerveux.", "Très nerveux."], speaker="ホシノ")])
        todo, _ = s.plan([block(["Je suis drôlement nerveux.", "Très nerveux.", "Et toi ?"], speaker="ホシノ")], revise=True)
        self.assertEqual([u["text"] for u in todo], ["Je suis drôlement nerveux. Et toi ?"])


class Clean(unittest.TestCase):
    def test_marks_cursors_and_heads(self):
        self.assertEqual(clean(["◆Lucas « Tu viens avec ⟦1|moi⟧ ? »▼"]), "Tu viens avec moi ?")
        self.assertEqual(clean(["Nina : Je t'attendais."]), "Je t'attendais.")
        self.assertEqual(clean(["Je t'atten-", "dais depuis hier."]), "Je t'attendais depuis hier.")
        self.assertEqual(clean(["Kaelin", "Objection !"], "Kaelin"), "Kaelin Objection !")

    def test_head_only_with_quote_or_colon(self):
        self.assertEqual(clean(["Bonjour, voyageur."]), "Bonjour, voyageur.")
        self.assertEqual(clean(["« Où vas-tu ? »"]), "Où vas-tu ?")

    def test_sentences(self):
        self.assertEqual(sentences("Il pleuvait. Le roi dormait et"), ("Il pleuvait.", "Le roi dormait et"))
        self.assertEqual(sentences("Rien"), ("", "Rien"))
        self.assertEqual(sentences("« Viens ! » dit-il."), ("« Viens ! » dit-il.", ""))


class Scrolling(unittest.TestCase):
    def test_whole_sentences_once(self):
        p = Passage()
        self.assertEqual(p.feed({1: "Il y a bien longtemps, un"}), "")
        self.assertEqual(p.feed({1: "Il y a bien longtemps, un", 2: "roi régnait sur la terre."}),
                         "Il y a bien longtemps, un roi régnait sur la terre.")
        self.assertEqual(p.feed({2: "roi régnait sur la terre.", 3: "Puis vint la guerre"}), "")
        self.assertEqual(p.feed({3: "Puis vint la guerre"}), "")
        self.assertEqual(p.flush(), "Puis vint la guerre")


class Seed:
    def __init__(self):
        self.data = {}

    def read(self):
        return json.loads(json.dumps(self.data))

    def update(self, change):
        change(self.data)


class Story:
    def who(self, name):
        return {"ホシノ": "星野"}.get(name, name if name == "星野" else None)


class Voices(unittest.TestCase):
    POOL = [{"id": f"v{i}"} for i in range(4)]

    def test_kept_and_shared_by_aliases(self):
        seed = Seed()
        c = Cast(seed, "kyutai", "fr", self.POOL, narrator="v0")
        a = c.voice("星野", Story())
        self.assertNotEqual(a, "v0")
        self.assertEqual(c.voice("ホシノ", Story()), a)
        b = c.voice("御剣", Story())
        self.assertNotIn(b, (a, "v0"))
        self.assertEqual(c.voice(""), "v0")
        again = Cast(seed, "kyutai", "fr", self.POOL, narrator="v0")
        self.assertEqual(again.voice("星野", Story()), a)

    def test_gender_from_the_sheet(self):
        pool = [{"id": "m1", "gender": "male"}, {"id": "f1", "gender": "female"}, {"id": "m2", "gender": "male"},
                {"id": "f2", "gender": "female"}]
        sheet = types.SimpleNamespace(sheet={"characters": {"Nina Fey": {"sound": "a young woman, calm"},
                                                            "Kaelin Ward": {"sound": "a young man, nervous"}}},
                                      who=lambda name: None)
        seed = Seed()
        seed.data = {"glossary": {"fr": {"チナツ": {"translation": "Nina Fey"}, "ホシノ": {"translation": "Kaelin Ward"}}}}
        c = Cast(seed, "kyutai", "fr", pool, narrator="m1")
        self.assertTrue(c.voice("チナツ", sheet).startswith("f"))
        self.assertTrue(c.voice("Nina", sheet).startswith("f"))
        self.assertEqual(c.voice("Nina", sheet), c.voice("チナツ", sheet))
        self.assertEqual(c.voice("ホシノ", sheet), "m2")  # m1 is the narrator's

    def test_owner_wins(self):
        seed = Seed()
        seed.data = {"voices": {"kyutai/fr": {"narrator": {"voice": "v3", "by": "owner"},
                                              "characters": {"星野": {"voice": "v2", "by": "owner"}}}}}
        c = Cast(seed, "kyutai", "fr", self.POOL, narrator="v0")
        self.assertEqual(c.voice("星野"), "v2")
        self.assertEqual(c.voice(""), "v3")
        c.voice("御剣")
        self.assertEqual(seed.data["voices"]["kyutai/fr"]["narrator"], {"voice": "v3", "by": "owner"})


class File(unittest.TestCase):
    def test_header_stream_and_cut(self):
        with tempfile.TemporaryDirectory() as d:
            f = VoiceFile(os.path.join(d, "ov-voice"))
            vid = f.start(24000, b"\1\0\2\0")
            self.assertTrue(f.append(vid, b"\3\0"))
            raw = read(f.path)
            magic, i, rate, frames, flags, gain, duck, _ = speech.VOICE_HEADER.unpack_from(raw)
            self.assertEqual((magic, i, rate, frames, flags), (b"PLMPVOX1", vid, 24000, 3, 3))
            self.assertEqual(struct.unpack("<3h", raw[speech.VOICE_HEADER.size:]), (1, 2, 3))
            f.append(vid, b"", streaming=False)
            self.assertEqual(speech.VOICE_HEADER.unpack_from(read(f.path))[4], 1)
            f.cut()
            self.assertFalse(f.append(vid, b"\4\0"))  # cut: the old voice cannot go on
            self.assertEqual(speech.VOICE_HEADER.unpack_from(read(f.path))[3], 0)


class Service(unittest.TestCase):
    """A fake TTS service: the voice file gets its samples; a dead service tells the indicator."""

    def setUp(self):
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"engine": "fake"} if self.path == "/health" else
                                  [{"id": "nar", "lang": "fr"}, {"id": "a", "lang": "fr"}]).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("X-Rate", "16000")
                self.end_headers()
                for _ in range(3):
                    self.wfile.write(b"\1\0" * 1600)

            def log_message(self, *a):
                pass
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_spoken_into_the_file(self):
        told, done = [], threading.Event()
        with tempfile.TemporaryDirectory() as d:
            s = Speech(f"http://127.0.0.1:{self.srv.server_port}", os.path.join(d, "ov"), told.append,
                       log=lambda line: done.set() if "first audio" in line else None)
            s.screen([block(["Bonjour, je suis ravi de te voir ici."], window="w", kind="dialogue")], Seed())
            self.assertTrue(done.wait(5))
            for _ in range(50):
                h = speech.VOICE_HEADER.unpack_from(read(os.path.join(d, "ov-voice")))
                if h[4] == 1:
                    break
                threading.Event().wait(0.02)
            self.assertEqual((h[2], h[3], h[4]), (16000, 4800, 1))
            self.assertEqual(told, [])
            # The same text again (a redraw) is not spoken again; lines added speak the rest only.
            s.screen([block(["Bonjour, je suis ravi de te voir ici."], window="w", kind="dialogue")], Seed(), revise=True)
            self.assertEqual(len(s.timings), 1)

    def test_unreachable_shows_on_the_indicator(self):
        told = []
        with tempfile.TemporaryDirectory() as d:
            s = Speech("http://127.0.0.1:9", os.path.join(d, "ov"), told.append, log=lambda line: None)
            s._speak(1, [{"text": "Bonjour à toi.", "speaker": "", "tone": "neutral"}], None, None, False)
        from palimpsest.overlay import ERR_VOICE
        self.assertEqual(told, [ERR_VOICE])


if __name__ == "__main__":
    unittest.main()
